"""SQLite for records. Each table holds: id (text) and doc (the record as JSON)."""
import json, os, sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB_PATH = Path(os.getenv("SQLITE_PATH", "data/harbourline.db"))

TABLES = ["accounts", "users", "cards", "transactions", "requests", "pending_actions",
          "sessions", "quota_usage", "audit_log", "obs_config_snapshots", "obs_documents",
          "obs_events", "obs_previews", "obs_sessions", "obs_spans", "obs_traces"]
UNIQUE = {"accounts": ["account_number", "account_id"], "users": ["mobile", "user_id"],
          "cards": ["card_id"], "transactions": ["txn_id"], "requests": ["idempotency_key"],
          "pending_actions": ["token"], "sessions": ["session_id"], "quota_usage": ["day"],
          "obs_config_snapshots": ["snapshot_id"], "obs_documents": ["doc_id"],
          "obs_previews": ["preview_id"], "obs_sessions": ["session_id"], "obs_traces": ["trace_id"]}
LOOKUP = {"transactions": ["account_id", "posted_at"], "requests": ["user_id", "submitted_at"],
          "obs_events": ["trace_id", "at"], "obs_spans": ["trace_id"],
          "obs_traces": ["session_id", "started_at"]}
# table -> (date field, how long after that date a row is removed)
EXPIRY = {"audit_log": ("expires_at", 0), "pending_actions": ("expires_at", 0),
          "sessions": ("expires_at", 0), "obs_events": ("at", 30),
          "obs_sessions": ("started_at", 30), "obs_spans": ("started_at", 30),
          "obs_traces": ("started_at", 30)}


def _table(name):
    if name not in TABLES:
        raise ValueError(f"unknown table {name}")
    return name


def _field(name):
    if not name.isidentifier():
        raise ValueError(f"bad field name {name}")
    return f"json_extract(doc, '$.{name}')"


@contextmanager
def transaction():
    """All changes inside are saved together, or none are."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def setup():
    with transaction() as c:
        for t in TABLES:
            c.execute(f"CREATE TABLE IF NOT EXISTS {t} (id TEXT PRIMARY KEY, doc TEXT NOT NULL)")
            for f in UNIQUE.get(t, []):
                c.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS ux_{t}_{f} ON {t} ({_field(f)})")
        for t, fields in LOOKUP.items():
            cols = ", ".join(_field(f) for f in fields)
            c.execute(f"CREATE INDEX IF NOT EXISTS ix_{t} ON {t} ({cols})")


def _where(filters):
    sql = " AND ".join(f"{_field(k)} IS ?" for k in filters)
    return (f" WHERE {sql}" if sql else ""), list(filters.values())


def insert(conn, table, record_id, record):
    conn.execute(f"INSERT INTO {_table(table)} VALUES (?, ?)", (record_id, json.dumps(record)))


def find(conn, table, order_by=None, descending=False, limit=None, **filters):
    where, args = _where(filters)
    sql = f"SELECT doc FROM {_table(table)}{where}"
    if order_by:
        sql += f" ORDER BY {_field(order_by)}" + (" DESC" if descending else "")
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return [json.loads(row[0]) for row in conn.execute(sql, args)]


def find_one(conn, table, **filters):
    rows = find(conn, table, limit=1, **filters)
    return rows[0] if rows else None


def update(conn, table, changes, **filters):
    where, args = _where(filters)
    rows = conn.execute(f"SELECT id, doc FROM {_table(table)}{where}", args).fetchall()
    for record_id, doc in rows:
        conn.execute(f"UPDATE {table} SET doc = ? WHERE id = ?",
                     (json.dumps({**json.loads(doc), **changes}), record_id))
    return len(rows)


def delete(conn, table, **filters):
    if not filters:
        raise ValueError("refusing to delete everything")
    where, args = _where(filters)
    return conn.execute(f"DELETE FROM {_table(table)}{where}", args).rowcount


def cleanup_expired():
    """Stands in for MongoDB's auto-expiry. Run at startup and every minute."""
    now = datetime.now(timezone.utc)
    with transaction() as c:
        for t, (field, days) in EXPIRY.items():
            cutoff = (now - timedelta(days=days)).isoformat()
            c.execute(f"DELETE FROM {t} WHERE {_field(field)} < ?", (cutoff,))