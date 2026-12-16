"""The bank's documents come from the app's own collections, read-only; everything else lives in the eval_ collections.

Atlas M0 allows very few search indexes for the whole cluster, so the eval_ collections cannot have their own vector index. The chat store
below reads the bank's rows of the knowledge collections (config/eval.yaml knowledge_collections) from the app's collections (same database,
no prefix) and sends every write, and every read of a customer's own upload, to the eval_ collections. Nothing here creates, changes or drops
a search index.
"""
from app.ingest.store import Store
from app.log import log
from eval.config import EVAL_PREFIX, EvalConfig
from eval.runner import EvalError, app_db_name

SEARCH_INDEX_METHODS = ("create_search_index", "create_search_indexes", "update_search_index", "drop_search_index")


def forbid_search_index_changes(collection_class=None) -> None:
    """Any attempt to change a search index in this process raises. Reading them (list_search_indexes) stays possible."""
    if collection_class is None:
        from pymongo.collection import Collection as collection_class

    def refuse(*args, **kwargs):
        raise EvalError("the eval run never creates, changes or drops a search index")
    for method in SEARCH_INDEX_METHODS:
        setattr(collection_class, method, refuse)


class ReadOnly:
    """What the eval run may call on a knowledge collection: four reads. Anything else (insert, update, delete, indexes) raises."""

    def __init__(self, target):
        self._target = target

    def find(self, *args, **kwargs):
        return self._target.find(*args, **kwargs)

    def find_one(self, *args, **kwargs):
        return self._target.find_one(*args, **kwargs)

    def count_documents(self, *args, **kwargs):
        return self._target.count_documents(*args, **kwargs)

    def aggregate(self, *args, **kwargs):
        return self._target.aggregate(*args, **kwargs)

    def __getattr__(self, name):
        raise EvalError(f"the knowledge database is read-only: '{name}' is not allowed")


def scope(query: dict) -> str | None:
    """Whose rows a filter asks for: 'bank' (the app's own collections), 'mine' (a customer's upload, eval_ collections) or None (unknown, so both)."""
    owner = query.get("owner_key")
    if query.get("namespace") == "bank" or owner == "bank":
        return "bank"
    if query.get("namespace") == "user" or isinstance(owner, str):
        return "mine"
    return None


def pipeline_scope(pipeline: list[dict]) -> str | None:
    first = pipeline[0] if pipeline else {}
    return scope(first["$vectorSearch"].get("filter", {})) if "$vectorSearch" in first else scope(first.get("$match", {}))


class KnowledgeStore(Store):
    """The app's Store, with the knowledge collections split as described above. Only this class decides where a row is read or written."""

    def __init__(self, knowledge_database, names: list[str]):
        self.database, self.names = knowledge_database, set(names)

    def _read(self, name: str) -> ReadOnly:
        return ReadOnly(self.database[name])

    def bank_ready(self) -> bool:
        return self._read("chunks").count_documents({"namespace": "bank"}, limit=1) > 0

    # ---- reads: the bank's rows from the app's own collections, a customer's own from the eval_ collections

    def one(self, name, query, **kwargs):
        if name not in self.names:
            return super().one(name, query, **kwargs)
        where = scope(query)
        row = None if where == "bank" else super().one(name, query, **kwargs)
        if row is not None or where == "mine":
            return row
        with log.span("DB", "find one", collection=name, source="knowledge"):
            return self._read(name).find_one(query, **kwargs)

    def find(self, name, query, *, sort=None, limit=0, projection=None):
        if name not in self.names:
            return super().find(name, query, sort=sort, limit=limit, projection=projection)
        where = scope(query)
        rows = [] if where == "bank" else super().find(name, query, sort=sort, limit=limit, projection=projection)
        if where != "mine":
            with log.span("DB", "find", collection=name, source="knowledge"):
                cursor = self._read(name).find(query, projection)
                cursor = cursor.sort(sort) if sort else cursor
                rows += list(cursor.limit(limit) if limit else cursor)
        if where is None and rows and sort:
            for key, direction in reversed(sort):
                rows.sort(key=lambda row: (row.get(key) is None, row.get(key)), reverse=direction < 0)
        return rows[:limit] if limit else rows

    def count(self, name, query):
        if name not in self.names:
            return super().count(name, query)
        where, total = scope(query), 0
        if where != "bank":
            total += super().count(name, query)
        if where != "mine":
            with log.span("DB", "count", collection=name, source="knowledge"):
                total += self._read(name).count_documents(query)
        return total

    def aggregate(self, name, pipeline):
        if name not in self.names:
            return super().aggregate(name, pipeline)
        where, vector = pipeline_scope(pipeline), "$vectorSearch" in pipeline[0]
        rows = []
        if where != "bank":
            if vector:
                # The eval_ collections have no vector index; a customer's upload is found by keywords (and by section for small files).
                log.step("RAG", "vector search skipped on the eval database; keyword search only", collection=name)
            else:
                rows += super().aggregate(name, pipeline)
        if where != "mine":
            with log.span("DB", "aggregate", collection=name, source="knowledge"):
                rows += list(self._read(name).aggregate(pipeline))
        return rows

    # ---- writes: always the eval_ collections, and never a row of the bank's

    @staticmethod
    def _refuse_bank(*parts: dict) -> None:
        if any(scope(part) == "bank" for part in parts):
            raise EvalError("the eval run never writes the bank's documents")

    def put(self, name, identity, value):
        if name in self.names:
            self._refuse_bank(identity, value)
        return super().put(name, identity, value)

    def patch(self, name, query, update, *, upsert=False):
        if name in self.names:
            self._refuse_bank(query)
        return super().patch(name, query, update, upsert=upsert)

    def delete(self, name, query):
        if name in self.names:
            self._refuse_bank(query)
        return super().delete(name, query)


def describe(cfg: EvalConfig) -> str:
    """Printed by --dry-run and at the start of a run: where each kind of data is read from and written to."""
    return (f"Knowledge ({', '.join(cfg.knowledge_collections)}): read-only from the app's own collections in database '{app_db_name()}'; "
            f"nothing to rebuild. Everything else, and every write, goes to the '{EVAL_PREFIX}*' collections of the same database. "
            "No search index is created, changed or dropped.")
