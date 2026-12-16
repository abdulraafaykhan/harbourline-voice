"""Eval knowledge routing, offline with fake databases: the bank's rows are read-only from knowledge_db, everything else is on the eval database."""
import pytest

from app.ingest import store as store_module
from eval import knowledge, run as eval_run, runner
from eval.config import load_eval_config
from eval.knowledge import KnowledgeStore, ReadOnly, forbid_search_index_changes
from tests.memory_store import matches, project

CFG = load_eval_config()
BANK_CHUNK = {"chunk_id": "c1", "doc_id": "d1", "namespace": "bank", "owner_key": "bank", "text": "fee schedule"}
BANK_DOC = {"doc_id": "d1", "namespace": "bank", "owner_key": "bank", "title": "Fees"}
MY_CHUNK = {"chunk_id": "c9", "doc_id": "d9", "namespace": "user", "owner_key": "sid-1", "text": "my upload"}
MY_DOC = {"doc_id": "d9", "namespace": "user", "owner_key": "sid-1", "title": "slip"}


class Cursor(list):
    def sort(self, keys):
        for key, direction in reversed(keys):
            super().sort(key=lambda row: row.get(key), reverse=direction < 0)
        return self

    def limit(self, count):
        return Cursor(self[:count])


class FakeCollection:
    """Records every call as (database, collection, method) so a test can say which database was touched."""

    def __init__(self, database: str, name: str, log: list, rows: list[dict]):
        self.database, self.name, self.log, self.rows = database, name, log, rows

    def _note(self, method):
        self.log.append((self.database, self.name, method))

    def find(self, query, projection=None):
        self._note("find")
        return Cursor(project(dict(row), projection) for row in self.rows if matches(row, query))

    def find_one(self, query, **kwargs):
        self._note("find_one")
        return next((dict(row) for row in self.rows if matches(row, query)), None)

    def count_documents(self, query, **kwargs):
        self._note("count_documents")
        return sum(matches(row, query) for row in self.rows)

    def aggregate(self, pipeline):
        self._note("aggregate")
        first = pipeline[0]
        query = first["$vectorSearch"]["filter"] if "$vectorSearch" in first else {k: v for k, v in first["$match"].items() if k != "$text"}
        return iter([dict(row) for row in self.rows if matches(row, query)])

    def replace_one(self, identity, value, upsert=False):
        self._note("replace_one")
        self.rows[:] = [row for row in self.rows if not matches(row, identity)] + [dict(value)]

    def update_one(self, query, update, upsert=False):
        self._note("update_one")

    def delete_many(self, query):
        self._note("delete_many")
        before = len(self.rows)
        self.rows[:] = [row for row in self.rows if not matches(row, query)]
        return type("Deleted", (), {"deleted_count": before - len(self.rows)})

    def __getattr__(self, name):
        # Anything else (inserts, index calls) is recorded so a test sees a write the run should never make.
        def record(*args, **kwargs):
            self._note(name)
        return record


class FakeDatabase:
    def __init__(self, label: str, log: list, data: dict[str, list[dict]]):
        self.label, self.log, self.data = label, log, data

    def __getitem__(self, name):
        return FakeCollection(self.label, name, self.log, self.data.setdefault(name, []))


@pytest.fixture
def world(monkeypatch):
    log: list = []
    knowledge_data = {"chunks": [BANK_CHUNK], "documents": [BANK_DOC], "sections": [], "users": [{"user_id": "knowledge-must-not-be-read"}]}
    eval_data = {"chunks": [MY_CHUNK], "documents": [MY_DOC], "users": [{"user_id": "usr_001"}]}
    knowledge_db, eval_db = FakeDatabase("knowledge", log, knowledge_data), FakeDatabase("eval", log, eval_data)
    # The app's Store reaches the eval_ collections through app.db.collection; point it at the fake.
    monkeypatch.setattr(store_module, "collection", lambda name: eval_db[name])
    return KnowledgeStore(knowledge_db, CFG.knowledge_collections), log, knowledge_data, eval_data


def touched(log, database):
    return {(name, method) for db, name, method in log if db == database}


def test_the_default_config_reads_knowledge_from_the_apps_own_collections_in_the_one_database():
    assert runner.app_db_name() == "harbourline_voice"
    assert not hasattr(CFG, "db_name") and not hasattr(CFG, "knowledge_db")
    assert set(CFG.knowledge_collections) == {"chunks", "sections", "documents", "rate_rows", "rate_tables"}


def test_the_banks_rows_come_from_the_knowledge_database_and_a_customers_own_upload_from_the_eval_one(world):
    store, log, *_ = world
    assert store.count("chunks", {"namespace": "bank", "owner_key": "bank"}) == 1
    assert store.one("documents", {"namespace": "bank", "doc_type": "facts"}) is None
    assert [row["chunk_id"] for row in store.find("chunks", {"namespace": "user", "owner_key": "sid-1"})] == ["c9"]
    assert touched(log, "knowledge") == {("chunks", "count_documents"), ("documents", "find_one")}
    assert touched(log, "eval") == {("chunks", "find")}


def test_a_lookup_by_id_alone_finds_a_row_in_either_database(world):
    store, *_ = world
    assert store.one("documents", {"doc_id": "d1"})["title"] == "Fees"
    assert store.one("documents", {"doc_id": "d9"})["title"] == "slip"
    assert store.one("documents", {"doc_id": "missing"}) is None
    assert sorted(row["doc_id"] for row in store.find("documents", {"lifecycle": {"$exists": False}}, sort=[("doc_id", 1)])) == ["d1", "d9"]
    assert store.count("chunks", {"doc_id": "d1"}) == 1


def test_other_collections_are_only_ever_read_from_the_eval_database(world):
    store, log, *_ = world
    assert store.one("users", {})["user_id"] == "usr_001"
    assert touched(log, "knowledge") == set()


def test_retrieval_pipelines_go_where_the_rows_are_and_a_vector_search_never_hits_the_eval_database(world):
    store, log, *_ = world
    bank_vector = [{"$vectorSearch": {"index": "chunks_vector", "filter": {"namespace": "bank", "owner_key": "bank"}}}, {"$match": {}}]
    my_vector = [{"$vectorSearch": {"index": "chunks_vector", "filter": {"namespace": "user", "owner_key": "sid-1"}}}]
    my_keywords = [{"$match": {"namespace": "user", "owner_key": "sid-1", "$text": {"$search": "upload"}}}]
    bank_keywords = [{"$match": {"namespace": "bank", "owner_key": "bank", "$text": {"$search": "fee"}}}]
    assert [row["chunk_id"] for row in store.aggregate("chunks", bank_vector)] == ["c1"]
    assert [row["chunk_id"] for row in store.aggregate("chunks", bank_keywords)] == ["c1"]
    assert store.aggregate("chunks", my_vector) == []
    assert [row["chunk_id"] for row in store.aggregate("chunks", my_keywords)] == ["c9"]
    assert touched(log, "knowledge") == {("chunks", "aggregate")}
    assert [call for call in log if call[0] == "eval" and call[2] == "aggregate"] == [("eval", "chunks", "aggregate")]


def test_writes_go_to_the_eval_database_and_the_knowledge_database_is_never_written(world):
    store, log, knowledge_data, eval_data = world
    store.put("documents", {"doc_id": "d10"}, {"doc_id": "d10", "namespace": "user", "owner_key": "sid-2"})
    store.patch("sessions", {"session_id": "s"}, {"$set": {"a": 1}})
    assert store.delete("chunks", {"doc_id": "d9", "owner_key": "sid-1"}) == 1
    assert {row["doc_id"] for row in eval_data["documents"]} == {"d9", "d10"}
    assert knowledge_data["documents"] == [BANK_DOC] and knowledge_data["chunks"] == [BANK_CHUNK]
    assert not [call for call in log if call[0] == "knowledge" and call[2] not in {"find", "find_one", "count_documents", "aggregate"}]


@pytest.mark.parametrize("act", [
    lambda store: store.put("chunks", {"chunk_id": "c1"}, {"chunk_id": "c1", "namespace": "bank", "owner_key": "bank"}),
    lambda store: store.put("documents", {"doc_id": "d1", "owner_key": "bank"}, {"doc_id": "d1"}),
    lambda store: store.patch("documents", {"namespace": "bank"}, {"$set": {"title": "x"}}),
    lambda store: store.delete("chunks", {"namespace": "bank", "owner_key": "bank"}),
])
def test_a_write_aimed_at_the_banks_rows_is_refused_before_any_database_call(world, act):
    store, log, *_ = world
    with pytest.raises(runner.EvalError, match="never writes the bank"):
        act(store)
    assert log == []


@pytest.mark.parametrize("method", ["insert_one", "replace_one", "update_one", "delete_many", "create_index", "create_search_index", "drop_search_index"])
def test_a_knowledge_collection_handle_offers_only_reads(method):
    handle = ReadOnly(FakeCollection("knowledge", "chunks", [], []))
    with pytest.raises(runner.EvalError, match="read-only"):
        getattr(handle, method)
    assert handle.count_documents({}) == 0


def test_search_index_changes_are_blocked_but_listing_them_is_not():
    class Collection:
        def list_search_indexes(self):
            return ["chunks_vector"]
        def create_search_index(self, model): return "made"
        def create_search_indexes(self, models): return "made"
        def update_search_index(self, name, definition): return "changed"
        def drop_search_index(self, name): return "dropped"

    forbid_search_index_changes(Collection)
    target = Collection()
    for call in (lambda: target.create_search_index("m"), lambda: target.create_search_indexes(["m"]),
                 lambda: target.update_search_index("n", {}), lambda: target.drop_search_index("n")):
        with pytest.raises(runner.EvalError, match="never creates, changes or drops a search index"):
            call()
    assert target.list_search_indexes() == ["chunks_vector"]


def test_use_eval_db_installs_the_search_index_guard(monkeypatch):
    from eval import live
    seen = []
    monkeypatch.setattr(knowledge, "forbid_search_index_changes", lambda *args: seen.append("guard"))
    monkeypatch.setattr("app.db.collection", lambda name: type("Coll", (), {"name": "eval_" + name})())
    from app.config import get_settings
    previous = get_settings().database.collection_prefix
    try:
        live.use_eval_db()
        assert get_settings().database.collection_prefix == "eval_"
    finally:
        get_settings().database.collection_prefix = previous
    assert seen == ["guard"]


def test_the_bank_is_ready_only_when_the_knowledge_database_has_bank_chunks(world):
    store, _, knowledge_data, _ = world
    assert store.bank_ready() is True
    knowledge_data["chunks"].clear()
    assert store.bank_ready() is False


def test_the_dry_run_says_where_knowledge_is_read_and_rebuild_bank_only_prints_a_note(monkeypatch, capsys):
    monkeypatch.setattr(eval_run, "execute", lambda *args: pytest.fail("a dry run must not execute"))
    assert eval_run.main(["--smoke", "--dry-run", "--limit", "1", "--rebuild-bank"]) == 0
    out = capsys.readouterr().out
    assert "in database 'harbourline_voice'" in out and "'eval_*' collections" in out and "No search index is created" in out
    assert "--rebuild-bank is no longer needed" in out
    from eval import live
    assert not hasattr(live, "rebuild_bank_documents") and not hasattr(live, "bank_documents_ready")
