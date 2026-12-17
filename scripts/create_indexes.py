"""Create the SQLite tables and indexes and the Qdrant collections and payload indexes that are missing. Safe to repeat.

It never changes an existing collection's vectors: a `chunks` collection without the BM25 sparse vector needs scripts/rebuild_chunks.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingest.store import Store, close_db, setup_storage
from app.log import log

if __name__ == "__main__":
    try:
        setup_storage()
        state = Store().health()
        log.step("DB", "storage status", **state)
        if not state["ready"]:
            raise SystemExit("Still missing: " + "; ".join(state["missing"]))
    except Exception as exc:
        log.step("DB", "index creation failed", error=type(exc).__name__, level="ERROR")
        raise SystemExit(1) from None
    finally:
        close_db()
