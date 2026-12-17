"""Logged database operations shared by ingestion, retrieval and cleanup.

Records live in two places and this class hides which: the tables in db.TABLES are SQLite (app/db.py), the collections in
qdrant_store.COLLECTIONS are Qdrant (app/qdrant_store.py). Queries and updates are written in the MongoDB-style vocabulary both
understand: equality, $or, $and, $in, $ne, $exists, $gt/$gte/$lt/$lte; and $set, $setOnInsert, $unset, $inc, $max, $push, $addToSet, $pull.

Every method here blocks. Call them from a worker thread (a plain `def` route, run_in_threadpool, asyncio.to_thread), never from the event loop.
"""
import asyncio
from contextlib import contextmanager
from datetime import datetime

from app import db, qdrant_store
from app.config import get_settings
from app.log import log


def _off_loop() -> None:
    """A database call on the event loop would freeze every other request and every voice call until it returns."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    log.step("DB", "blocking database call on the event loop", level="WARNING", why="move it to a worker thread")


def _backend(name: str):
    if name in qdrant_store.COLLECTIONS:
        return qdrant_store
    if name in db.TABLES or name in db.EVAL_TABLES:
        return db
    raise ValueError(f"unknown collection {name}")


class Store:
    def one(self, name: str, query: dict, **kwargs):
        _off_loop()
        with log.span("DB", "find one", collection=name):
            return _backend(name).one(name, query, **kwargs)

    def find(self, name: str, query: dict, *, sort=None, limit: int = 0, projection=None):
        _off_loop()
        with log.span("DB", "find", collection=name):
            return _backend(name).find(name, query, sort=sort, limit=limit, projection=projection)

    def put(self, name: str, identity: dict, value: dict):
        _off_loop()
        with log.span("DB", "upsert", collection=name):
            _backend(name).put(name, identity, value)

    def put_many(self, name: str, key: str, rows: list[dict]):
        """Many records at once (Qdrant: a few requests; SQLite: one transaction)."""
        _off_loop()
        with log.span("DB", "upsert many", collection=name, count=len(rows)):
            if _backend(name) is qdrant_store:
                return qdrant_store.put_many(name, key, rows)
            with db.transaction():
                for row in rows:
                    db.put(name, {key: row[key]}, row)
            return len(rows)

    def patch(self, name: str, query: dict, update: dict, *, upsert=False):
        _off_loop()
        with log.span("DB", "update", collection=name):
            return _backend(name).patch(name, query, update, upsert=upsert)

    def delete(self, name: str, query: dict) -> int:
        _off_loop()
        with log.span("DB", "delete", collection=name):
            return _backend(name).delete(name, query)

    def insert_many(self, name: str, rows: list[dict]) -> int:
        """New SQLite rows, saved in one transaction (the demo-data seeders)."""
        _off_loop()
        with log.span("DB", "insert many", collection=name, count=len(rows)):
            return db.insert_many(name, rows)

    def clear(self, name: str) -> int:
        """Every row of one SQLite table (the eval run's reset). Qdrant collections are emptied with delete()."""
        _off_loop()
        with log.span("DB", "clear", collection=name):
            return db.clear(name)

    def count(self, name: str, query: dict) -> int:
        _off_loop()
        with log.span("DB", "count", collection=name):
            return _backend(name).count(name, query)

    @contextmanager
    def transaction(self):
        """SQLite changes made inside (any store call on a db.TABLES table) are saved together, or none are. Qdrant cannot join in."""
        _off_loop()
        with db.transaction():
            yield self

    def vector_search(self, name: str, vector: list[float], filters: dict, limit: int) -> list[dict]:
        _off_loop()
        with log.span("DB", "vector search", collection=name):
            return qdrant_store.vector_search(name, vector, filters, limit)

    def keyword_search(self, name: str, text: str, filters: dict, limit: int) -> list[dict]:
        _off_loop()
        with log.span("DB", "keyword search", collection=name):
            return qdrant_store.keyword_search(name, text, filters, limit)

    def reusable_vector(self, content_hash: str, model: str):
        _off_loop()
        with log.span("DB", "find embedding", collection="chunks"):
            return qdrant_store.reusable_vector(content_hash, model)

    def set_embeddings(self, chunk_ids: list[str], vectors: list[list[float]], payload: dict):
        _off_loop()
        with log.span("DB", "attach embeddings", collection="chunks", count=len(chunk_ids)):
            qdrant_store.set_embeddings(chunk_ids, vectors, payload)

    def reserve(self, owner: str, field: str, amount: int, limit: int) -> bool:
        if amount < 0 or amount > limit:
            return False
        if amount == 0:
            return True
        _off_loop()
        # Check and add in one transaction, so concurrent uploads cannot both squeeze under the session budget.
        with log.span("DB", "reserve upload allowance", field=field), db.transaction():
            row = db.find_one("sessions", {"session_id": owner}) or {}
            used = (row.get("counters") or {}).get(field)
            if used is not None and used > limit - amount:
                return False
            db.patch("sessions", {"session_id": owner}, {"$inc": {f"counters.{field}": amount}}, upsert=True)
            return True

    def expire(self, now: datetime | None = None) -> dict[str, int]:
        """Stands in for MongoDB's TTL indexes: delete expired SQLite rows and expired Qdrant points. Run at startup and every minute."""
        _off_loop()
        with log.span("DB", "expire"):
            removed = db.cleanup_expired(get_settings().observability.retention_days)
            removed.update({f"qdrant.{name}": n for name, n in qdrant_store.delete_expired(now).items()})
            return removed

    def health(self) -> dict:
        """{ready, missing}: SQLite tables and Qdrant collections, vectors and indexes that are not in place yet."""
        missing = [f"table {name}" for name in db.missing_tables()] + qdrant_store.health()["missing"]
        return {"ready": not missing, "missing": missing}


def rebuild_chunks(**kwargs) -> str:
    """See scripts/rebuild_chunks.py."""
    return qdrant_store.rebuild_chunks(**kwargs)


def normalize_dates() -> dict[str, int]:
    """Rewrite every registered date field, in SQLite and in Qdrant, to the one fixed stored format. Safe to repeat."""
    return {"sqlite rows": db.normalize_dates(), "qdrant points": qdrant_store.normalize_dates()}


def db_tables() -> list[str]:
    return list(db.TABLES)


def qdrant_collections() -> list[str]:
    return list(qdrant_store.COLLECTIONS)


def ping() -> None:
    """Fails when SQLite or Qdrant cannot be reached."""
    with log.span("DB", "ping"):
        db.ping()
        qdrant_store.client().get_collections()


def close_db() -> None:
    db.close_db()
    qdrant_store.close_db()


def setup_storage() -> None:
    """Create whatever is missing: the SQLite tables and indexes, the Qdrant collections and payload indexes. Safe to repeat."""
    db.setup(eval_tables=db.path() != db.default_path())
    qdrant_store.ensure_schema()


def use_eval_storage(sqlite_path, qdrant_prefix: str) -> None:
    """Point this whole process at the eval run's own SQLite file and Qdrant collections, and make sure they exist."""
    from app.config import get_settings
    db.use_path(sqlite_path)
    get_settings().database.collection_prefix = qdrant_prefix
    setup_storage()


@contextmanager
def reading(sqlite_path):
    """In this thread, SQLite reads come from another file, read only (the app showing an evaluation run's results)."""
    with db.on(sqlite_path, read_only=True):
        yield


def knowledge_view() -> qdrant_store.ReadOnly:
    """The app's real knowledge collections, reads only."""
    return qdrant_store.ReadOnly()


def storage_names() -> dict:
    """Where this process reads and writes (for the eval run's printout and its safety checks)."""
    return {"sqlite": str(db.path()), "app_sqlite": str(db.default_path()), "qdrant_chunks": qdrant_store.physical("chunks")}
