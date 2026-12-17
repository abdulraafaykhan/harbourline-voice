"""The new SQLite-backed Store and the in-memory test double must answer the same queries and updates the same way."""
from datetime import datetime, timedelta, timezone

import pytest

from app import db, records
from app.ingest.store import Store
from tests.memory_store import MemoryStore

NOW = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)


def hours(n):
    return NOW + timedelta(hours=n)


@pytest.fixture
def stores(tmp_path):
    db.use_path(tmp_path / "parity.db")
    db.setup()
    yield Store(), MemoryStore()
    db.close_db()
    db.use_path(None)


def session(i, **extra):
    return {"session_id": f"s{i}", "created_at": hours(-i), "expires_at": hours(5 - 3 * i), "last_active_at": hours(-i),
            "counters": {"tokens": {"in": i}, "uploads_count": 0}, "attachments": [{"id": f"a{i}"}], "auth": {"state": "ANONYMOUS"}, **extra}


def script(store):
    """Every step returns what it saw; the two stores must return the same thing."""
    seen = []
    ids = [("session_id", 1)]
    for i, extra in enumerate([{}, {"client_id": "c2", "auth": {"state": "AWAITING_OTP", "locked_until": hours(2)}}, {"client_id": "c3"}, {"lease_until": hours(1)}], 1):
        store.put("sessions", {"session_id": f"s{i}"}, session(i, **extra))
    store.put("sessions", {"session_id": "s1"}, session(1, note="replaced"))          # put replaces the whole record

    seen.append(store.find("sessions", {}, sort=ids))
    seen.append(store.find("sessions", {"expires_at": {"$gt": NOW}}, sort=ids))
    seen.append(store.find("sessions", {"$or": [{"client_id": {"$exists": False}}, {"client_id": "c2"}, {"last_active_at": {"$lte": hours(-4)}}]}, sort=ids))
    seen.append(store.find("sessions", {"session_id": {"$in": ["s1", "s3", "nope"]}}, sort=ids))
    seen.append(store.find("sessions", {"client_id": {"$ne": "c2"}}, sort=ids))
    seen.append(store.find("sessions", {"auth.state": "AWAITING_OTP"}))
    seen.append(store.find("sessions", {"counters.tokens.in": {"$gte": 2, "$lt": 4}}, sort=ids))
    seen.append(store.find("sessions", {"client_id": {"$exists": True}}, sort=[("last_active_at", -1)], limit=1))
    seen.append(store.find("sessions", {}, sort=ids, projection={"session_id": 1, "client_id": 1}))
    seen.append(store.find("sessions", {}, sort=ids, projection={"attachments": 0, "counters": 0, "auth": 0}))
    seen.append(store.count("sessions", {"expires_at": {"$lte": NOW}}))
    seen.append(store.one("sessions", {"session_id": "missing"}))

    def patch(query, update, **kw):
        result = store.patch("sessions", query, update, **kw)
        seen.append((result.matched_count, result.modified_count))
        seen.append(store.find("sessions", {}, sort=ids))

    patch({"session_id": "s1"}, {"$set": {"last_seen": hours(3), "auth.state": "VERIFIED"}})
    patch({"session_id": "s1"}, {"$set": {"last_seen": hours(3)}})                      # nothing changes: modified_count 0
    patch({"session_id": "s1"}, {"$inc": {"counters.tokens.out": 7, "counters.uploads_count": 1}})
    patch({"session_id": "s1"}, {"$addToSet": {"attachments": {"id": "a9"}, "uploads": "d1"}})
    patch({"session_id": "s1"}, {"$addToSet": {"uploads": "d1"}})                       # already there: modified_count 0
    patch({"session_id": "s1"}, {"$push": {"history": {"$each": [{"n": 1}, {"n": 2}]}}, "$max": {"peak": 5}})
    patch({"session_id": "s1"}, {"$pull": {"attachments": {"id": "a9"}, "uploads": "d1"}})
    patch({"session_id": "s2"}, {"$unset": {"client_id": "", "lease_until": ""}})
    patch({"session_id": "nope"}, {"$set": {"x": 1}})
    patch({"session_id": "s9"}, {"$setOnInsert": {"counters": {}, "created_at": hours(9)}, "$inc": {"counters.x": 2}}, upsert=True)
    # The lease: only one caller may take it while it has not expired.
    lease = {"session_id": "s3", "$or": [{"lease_until": {"$exists": False}}, {"lease_until": {"$lte": NOW}}]}
    patch(lease, {"$set": {"lease_token": "t1", "lease_until": hours(1)}})
    patch(lease, {"$set": {"lease_token": "t2", "lease_until": hours(1)}})

    seen.append([store.reserve("sessions-owner", "uploads_count", 1, 2) for _ in range(3)])
    seen.append(store.one("sessions", {"session_id": "sessions-owner"}))

    store.put("obs_traces", {"trace_id": "t1"}, {"trace_id": "t1", "started_at": hours(1), "models_used": ["m1", "m2"], "reason_codes": [], "eval_run_id": None, "status": "ok"})
    store.put("obs_traces", {"trace_id": "t2"}, {"trace_id": "t2", "started_at": hours(2), "models_used": ["m3"], "reason_codes": ["x"], "status": "error"})
    for query in ({"models_used": "m2"}, {"models_used": {"$in": ["m3", "m9"]}}, {"reason_codes": "x"}, {"eval_run_id": None},
                  {"started_at": {"$gte": hours(1), "$lte": hours(1.5)}}):
        seen.append(store.find("obs_traces", query, sort=[("started_at", 1)]))

    seen.append(store.delete("sessions", {"expires_at": {"$lte": NOW}}))
    seen.append(store.find("sessions", {}, sort=ids))
    return seen


def test_sqlite_store_and_memory_store_agree(stores):
    sqlite_store, memory_store = stores
    assert script(sqlite_store) == script(memory_store)


def test_dates_come_back_aware_in_one_stored_format(stores):
    store, _ = stores
    store.put("sessions", {"session_id": "d"}, {"session_id": "d", "expires_at": datetime(2026, 1, 1, 12, 30)})    # naive counts as UTC, as in MongoDB
    got = store.one("sessions", {"session_id": "d"})["expires_at"]
    assert got == datetime(2026, 1, 1, 12, 30, tzinfo=timezone.utc) and got.utcoffset() == timedelta(0)
    with db.transaction() as c:
        assert c.execute("SELECT json_extract(doc, '$.expires_at') FROM sessions").fetchone()[0] == "2026-01-01T12:30:00.000000+00:00"
    # A string that merely looks like a date is not a date field: it stays a string.
    store.put("requests", {"idempotency_key": "k"}, {"idempotency_key": "k", "expected_by": "2026-02-03", "created_at": hours(0)})
    assert store.one("requests", {"idempotency_key": "k"})["expected_by"] == "2026-02-03"
    with pytest.raises(ValueError, match="DATE_FIELDS"):
        store.put("requests", {"idempotency_key": "j"}, {"idempotency_key": "j", "surprise_at": hours(0)})


def test_a_failed_transaction_changes_nothing(stores):
    store, _ = stores
    store.put("sessions", {"session_id": "t"}, {"session_id": "t", "counters": {"n": 1}})
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.patch("sessions", {"session_id": "t"}, {"$inc": {"counters.n": 5}})
            raise RuntimeError("boom")
    assert store.one("sessions", {"session_id": "t"})["counters"]["n"] == 1


def test_unique_rules_still_hold(stores):
    store, _ = stores
    store.put("users", {"user_id": "u1"}, {"user_id": "u1", "mobile": "1", "created_at": hours(0)})
    with pytest.raises(db.DuplicateKey):
        db.insert("users", "other", {"user_id": "u2", "mobile": "1"})


def test_normalize_rewrites_old_iso_strings_only_in_date_fields():
    row = {"expires_at": "2026-01-01T12:30:00+00:00", "effective_date": "2026-01-01T00:00:00+00:00"}
    assert records.normalize("documents", row) and row == {"expires_at": "2026-01-01T12:30:00.000000+00:00", "effective_date": "2026-01-01T00:00:00+00:00"}
