"""Idempotently upsert committed demo fixtures without clearing existing data."""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import ROOT
from app.ingest.store import Store, close_db, ping, setup_storage
from app.log import log


def seed() -> None:
    ping()
    setup_storage()
    store = Store()
    for name, identity in (
        ("users", "user_id"),
        ("accounts", "account_id"),
        ("cards", "card_id"),
        ("transactions", "txn_id"),
    ):
        values = json.loads(
            (ROOT / "seed" / f"{name}.json").read_text(encoding="utf-8")
        )
        for value in values:
            for field in ("created_at", "posted_at"):
                if field in value:
                    value[field] = datetime.fromisoformat(value[field])
        with log.span("DB", "seed upsert", collection=name, count=len(values)):
            store.put_many(name, identity, values)


if __name__ == "__main__":
    try:
        seed()
    except Exception as exc:
        log.step("DB", "seed failed", error=type(exc).__name__, level="ERROR")
        raise SystemExit(1) from None
    finally:
        close_db()
