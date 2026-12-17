"""The bank's documents come from the app's own Qdrant collections, read-only; everything else lives in the eval run's own storage.

The chat store below reads the bank's rows of the knowledge collections (config/eval.yaml knowledge_collections) from the app's real
collections and sends every write, and every read of a customer's own upload, to the eval run's storage: its own SQLite file and the
eval_* Qdrant collections. A customer's upload there gets the same hybrid (dense and BM25) search as in the app.
"""
from app.ingest.store import Store, knowledge_view
from app.log import log
from eval.config import EVAL_DB, EVAL_PREFIX, EvalConfig
from eval.runner import EvalError


def scope(query: dict) -> str | None:
    """Whose rows a filter asks for: 'bank' (the app's own collections), 'mine' (a customer's upload, eval storage) or None (unknown, so both)."""
    owner = query.get("owner_key")
    if query.get("namespace") == "bank" or owner == "bank":
        return "bank"
    if query.get("namespace") == "user" or isinstance(owner, str):
        return "mine"
    return None


class KnowledgeStore(Store):
    """The app's Store, with the knowledge collections split as described above. Only this class decides where a row is read or written."""

    def __init__(self, bank, names: list[str]):
        # `bank` is the read-only view of the app's real collections (app.ingest.store.knowledge_view()).
        self.bank, self.names = bank, set(names)

    def bank_ready(self) -> bool:
        return self.bank.count("chunks", {"namespace": "bank"}) > 0

    # ---- reads: the bank's rows from the app's own collections, a customer's own from the eval storage

    def one(self, name, query, **kwargs):
        if name not in self.names:
            return super().one(name, query, **kwargs)
        where = scope(query)
        row = None if where == "bank" else super().one(name, query, **kwargs)
        if row is not None or where == "mine":
            return row
        with log.span("DB", "find one", collection=name, source="knowledge"):
            return self.bank.one(name, query, **kwargs)

    def find(self, name, query, *, sort=None, limit=0, projection=None):
        if name not in self.names:
            return super().find(name, query, sort=sort, limit=limit, projection=projection)
        where = scope(query)
        rows = [] if where == "bank" else super().find(name, query, sort=sort, limit=limit, projection=projection)
        if where != "mine":
            with log.span("DB", "find", collection=name, source="knowledge"):
                rows += self.bank.find(name, query, sort=sort, limit=limit, projection=projection)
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
                total += self.bank.count(name, query)
        return total

    def vector_search(self, name, vector, filters, limit):
        if scope(filters) == "bank":
            with log.span("DB", "vector search", collection=name, source="knowledge"):
                return self.bank.vector_search(name, vector, filters, limit)
        return super().vector_search(name, vector, filters, limit)

    def keyword_search(self, name, text, filters, limit):
        if scope(filters) == "bank":
            with log.span("DB", "keyword search", collection=name, source="knowledge"):
                return self.bank.keyword_search(name, text, filters, limit)
        return super().keyword_search(name, text, filters, limit)

    # ---- writes: always the eval storage, and never a row of the bank's

    @staticmethod
    def _refuse_bank(*parts: dict) -> None:
        if any(scope(part) == "bank" for part in parts):
            raise EvalError("the eval run never writes the bank's documents")

    def put(self, name, identity, value):
        if name in self.names:
            self._refuse_bank(identity, value)
        return super().put(name, identity, value)

    def put_many(self, name, key, rows):
        if name in self.names:
            self._refuse_bank(*rows)
        return super().put_many(name, key, rows)

    def patch(self, name, query, update, *, upsert=False):
        if name in self.names:
            self._refuse_bank(query)
        return super().patch(name, query, update, upsert=upsert)

    def delete(self, name, query):
        if name in self.names:
            self._refuse_bank(query)
        return super().delete(name, query)


def make_knowledge_store(cfg: EvalConfig) -> KnowledgeStore:
    return KnowledgeStore(knowledge_view(), cfg.knowledge_collections)


def describe(cfg: EvalConfig) -> str:
    """Printed by --dry-run and at the start of a run: where each kind of data is read from and written to."""
    return (f"Knowledge ({', '.join(cfg.knowledge_collections)}): bank rows are read-only from the app's own Qdrant collections; nothing to rebuild. "
            f"Everything else, and every write, goes to the eval run's own storage: SQLite file {EVAL_DB.name} and the '{EVAL_PREFIX}*' Qdrant collections. "
            "The app's own SQLite file and collections are never written.")
