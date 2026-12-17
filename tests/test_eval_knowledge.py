"""Eval knowledge routing, offline with fakes: the bank's rows are read-only from the app's own collections, everything else is in the eval storage."""
import pytest

from app import qdrant_store
from app.ingest.store import Store
from eval import run as eval_run, runner
from eval.config import load_eval_config
from eval.knowledge import KnowledgeStore
from tests.memory_store import MemoryStore

CFG = load_eval_config()
BANK_CHUNK = {"chunk_id": "c1", "doc_id": "d1", "namespace": "bank", "owner_key": "bank", "lifecycle": "active", "text": "fee schedule"}
BANK_DOC = {"doc_id": "d1", "namespace": "bank", "owner_key": "bank", "title": "Fees"}
MY_CHUNK = {"chunk_id": "c9", "doc_id": "d9", "namespace": "user", "owner_key": "sid-1", "lifecycle": "active", "text": "my upload"}
MY_DOC = {"doc_id": "d9", "namespace": "user", "owner_key": "sid-1", "title": "slip"}


class FakeBank:
    """Stands for the app's own collections as the eval run sees them: five reads, each recorded."""

    def __init__(self, log, data):
        self.log, self.inner = log, MemoryStore()
        self.inner.data.update(data)
        self.data = self.inner.data

    def _read(self, method, name, *args, **kwargs):
        self.log.append(("knowledge", name, method))
        return getattr(self.inner, method)(name, *args, **kwargs)

    def find(self, name, *args, **kwargs): return self._read("find", name, *args, **kwargs)
    def one(self, name, *args, **kwargs): return self._read("one", name, *args, **kwargs)
    def count(self, name, *args, **kwargs): return self._read("count", name, *args, **kwargs)
    def vector_search(self, name, *args, **kwargs): return self._read("vector_search", name, *args, **kwargs)
    def keyword_search(self, name, *args, **kwargs): return self._read("keyword_search", name, *args, **kwargs)


@pytest.fixture
def world(monkeypatch):
    log: list = []
    eval_side = MemoryStore()
    eval_side.data.update({"chunks": [dict(MY_CHUNK)], "documents": [dict(MY_DOC)], "users": [{"user_id": "usr_001"}]})
    bank = FakeBank(log, {"chunks": [dict(BANK_CHUNK)], "documents": [dict(BANK_DOC)], "sections": [], "users": [{"user_id": "knowledge-must-not-be-read"}]})
    # The eval side is what the app's Store does with the eval storage: route every Store method to an in-memory stand-in and record it.
    for method in ("one", "find", "count", "put", "put_many", "patch", "delete", "vector_search", "keyword_search"):
        def make(method):
            def routed(self, name, *args, **kwargs):
                log.append(("eval", name, method))
                return getattr(eval_side, method)(name, *args, **kwargs)
            return routed
        monkeypatch.setattr(Store, method, make(method))
    return KnowledgeStore(bank, CFG.knowledge_collections), log, bank.data, eval_side.data


def touched(log, side):
    return {(name, method) for who, name, method in log if who == side}


def test_the_default_config_reads_knowledge_from_the_apps_own_collections():
    assert not hasattr(CFG, "db_name") and not hasattr(CFG, "knowledge_db")
    assert set(CFG.knowledge_collections) == {"chunks", "sections", "documents", "rate_rows", "rate_tables"}


def test_the_banks_rows_come_from_the_app_collections_and_a_customers_own_upload_from_the_eval_storage(world):
    store, log, *_ = world
    assert store.count("chunks", {"namespace": "bank", "owner_key": "bank"}) == 1
    assert store.one("documents", {"namespace": "bank", "doc_type": "facts"}) is None
    assert [row["chunk_id"] for row in store.find("chunks", {"namespace": "user", "owner_key": "sid-1"})] == ["c9"]
    assert touched(log, "knowledge") == {("chunks", "count"), ("documents", "one")}
    assert touched(log, "eval") == {("chunks", "find")}


def test_a_lookup_by_id_alone_finds_a_row_in_either_place(world):
    store, *_ = world
    assert store.one("documents", {"doc_id": "d1"})["title"] == "Fees"
    assert store.one("documents", {"doc_id": "d9"})["title"] == "slip"
    assert store.one("documents", {"doc_id": "missing"}) is None
    assert sorted(row["doc_id"] for row in store.find("documents", {"lifecycle": {"$exists": False}}, sort=[("doc_id", 1)])) == ["d1", "d9"]
    assert store.count("chunks", {"doc_id": "d1"}) == 1


def test_other_collections_are_only_ever_read_from_the_eval_storage(world):
    store, log, *_ = world
    assert store.one("users", {})["user_id"] == "usr_001"
    assert touched(log, "knowledge") == set()


def test_searches_go_where_the_rows_are(world):
    store, log, *_ = world
    bank, mine = {"namespace": "bank", "owner_key": "bank", "lifecycle": "active"}, {"namespace": "user", "owner_key": "sid-1", "lifecycle": "active"}
    assert [row["chunk_id"] for row in store.vector_search("chunks", [0.1], bank, 5)] == ["c1"]
    assert [row["chunk_id"] for row in store.keyword_search("chunks", "fee", bank, 5)] == ["c1"]
    # A customer's upload is searched in the eval storage, by both vectors.
    assert [row["chunk_id"] for row in store.vector_search("chunks", [0.1], mine, 5)] == ["c9"]
    assert [row["chunk_id"] for row in store.keyword_search("chunks", "upload", mine, 5)] == ["c9"]
    assert touched(log, "knowledge") == {("chunks", "vector_search"), ("chunks", "keyword_search")}
    assert touched(log, "eval") == {("chunks", "vector_search"), ("chunks", "keyword_search")}


def test_writes_go_to_the_eval_storage_and_the_banks_collections_are_never_written(world):
    store, log, knowledge_data, eval_data = world
    store.put("documents", {"doc_id": "d10"}, {"doc_id": "d10", "namespace": "user", "owner_key": "sid-2"})
    store.patch("sessions", {"session_id": "s"}, {"$set": {"a": 1}}, upsert=True)
    assert store.delete("chunks", {"doc_id": "d9", "owner_key": "sid-1"}) == 1
    assert {row["doc_id"] for row in eval_data["documents"]} == {"d9", "d10"}
    assert knowledge_data["documents"] == [BANK_DOC] and knowledge_data["chunks"] == [BANK_CHUNK]
    assert not [call for call in log if call[0] == "knowledge"]


@pytest.mark.parametrize("act", [
    lambda store: store.put("chunks", {"chunk_id": "c1"}, {"chunk_id": "c1", "namespace": "bank", "owner_key": "bank"}),
    lambda store: store.put_many("chunks", "chunk_id", [{"chunk_id": "c1", "namespace": "bank", "owner_key": "bank"}]),
    lambda store: store.put("documents", {"doc_id": "d1", "owner_key": "bank"}, {"doc_id": "d1"}),
    lambda store: store.patch("documents", {"namespace": "bank"}, {"$set": {"title": "x"}}),
    lambda store: store.delete("chunks", {"namespace": "bank", "owner_key": "bank"}),
])
def test_a_write_aimed_at_the_banks_rows_is_refused_before_any_database_call(world, act):
    store, log, *_ = world
    with pytest.raises(runner.EvalError, match="never writes the bank"):
        act(store)
    assert log == []


@pytest.mark.parametrize("method", ["put", "put_many", "patch", "delete", "set_embeddings", "ensure_schema", "rebuild_chunks"])
def test_the_knowledge_view_offers_only_reads(method):
    view = qdrant_store.ReadOnly()
    with pytest.raises(PermissionError, match="read-only"):
        getattr(view, method)
    assert callable(view.find) and callable(view.vector_search) and callable(view.keyword_search)


def test_use_eval_db_points_the_process_at_the_eval_storage_and_checks_it(monkeypatch, tmp_path):
    from app import db
    from app.config import get_settings
    from app.ingest import store as store_module
    from eval import live
    from eval.config import EVAL_DB
    calls = []
    # Qdrant is not reachable in a unit test; only the SQLite side and the prefix are real here.
    monkeypatch.setattr(store_module.qdrant_store, "ensure_schema", lambda *args: calls.append("collections"))
    monkeypatch.setattr(store_module, "setup_storage", lambda: calls.append("setup"))
    previous = get_settings().database.collection_prefix
    try:
        live.use_eval_db()
        assert get_settings().database.collection_prefix == "eval_" and db.path() == EVAL_DB.resolve()
        assert store_module.storage_names()["qdrant_chunks"] == "eval_chunks"
    finally:
        get_settings().database.collection_prefix = previous
        db.use_path(None)
    assert calls == ["setup"]


def test_the_eval_storage_check_refuses_the_apps_own_storage():
    from eval.config import EVAL_DB
    runner.assert_eval_storage({"sqlite": str(EVAL_DB), "app_sqlite": "data/harbourline.db", "qdrant_chunks": "eval_chunks"})
    with pytest.raises(runner.EvalError, match="not the eval database"):
        runner.assert_eval_storage({"sqlite": "data/harbourline.db", "app_sqlite": "data/harbourline.db", "qdrant_chunks": "eval_chunks"})
    with pytest.raises(runner.EvalError, match="not an eval_"):
        runner.assert_eval_storage({"sqlite": str(EVAL_DB), "app_sqlite": "data/harbourline.db", "qdrant_chunks": "chunks"})


def test_the_bank_is_ready_only_when_the_app_collections_have_bank_chunks(world):
    store, _, knowledge_data, _ = world
    assert store.bank_ready() is True
    knowledge_data["chunks"].clear()
    assert store.bank_ready() is False


def test_the_dry_run_says_where_knowledge_is_read_and_rebuild_bank_only_prints_a_note(monkeypatch, capsys):
    monkeypatch.setattr(eval_run, "execute", lambda *args: pytest.fail("a dry run must not execute"))
    assert eval_run.main(["--smoke", "--dry-run", "--limit", "1", "--rebuild-bank"]) == 0
    out = capsys.readouterr().out
    assert "read-only from the app's own Qdrant collections" in out and "'eval_*' Qdrant collections" in out and "never written" in out
    assert "--rebuild-bank is no longer needed" in out
    from eval import live
    assert not hasattr(live, "rebuild_bank_documents") and not hasattr(live, "bank_documents_ready")
