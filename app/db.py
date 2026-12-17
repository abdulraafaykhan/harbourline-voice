"""SQLite for records, and the only module that talks to SQLite. Each table holds: id (text) and doc (the record as JSON).

Queries and updates use the small MongoDB-style vocabulary the app already speaks (see app/ingest/store.py), compiled to SQL here.
Dates are stored in one fixed UTC text format and read back as timezone-aware datetimes (app/records.py).
"""
import json, re, sqlite3, threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from app import records

TABLES = ["accounts", "users", "cards", "transactions", "requests", "pending_actions",
          "sessions", "quota_usage", "audit_log", "obs_config_snapshots", "obs_documents",
          "obs_events", "obs_previews", "obs_sessions", "obs_spans", "obs_traces"]
# Only the eval database has these: results of evaluation runs.
EVAL_TABLES = ["eval_runs", "eval_case_results", "eval_judgments", "eval_ocr_results"]
UNIQUE = {"accounts": ["account_number", "account_id"], "users": ["mobile", "user_id"],
          "cards": ["card_id"], "transactions": ["txn_id"], "requests": ["idempotency_key"],
          "pending_actions": ["token"], "sessions": ["session_id"], "quota_usage": ["day"],
          "obs_config_snapshots": ["snapshot_id"], "obs_documents": ["doc_id"],
          "obs_previews": ["preview_id"], "obs_sessions": ["session_id"], "obs_traces": ["trace_id"],
          "eval_runs": ["run_id"], "eval_judgments": ["key"]}
LOOKUP = {"transactions": [["account_id", "posted_at"]], "requests": [["user_id", "submitted_at"]],
          "audit_log": [["user_id", "created_at"]], "sessions": [["last_active_at"]],
          "obs_events": [["trace_id", "at"]], "obs_spans": [["trace_id"], ["started_at"]],
          "obs_traces": [["session_id", "started_at"], ["started_at"]], "obs_sessions": [["started_at"]],
          "eval_case_results": [["run_id", "case_id"]], "eval_ocr_results": [["run_id", "type", "mode"]]}
# Fields that hold a list: a query for one value also matches a record whose list contains it.
LISTS = {"obs_traces": ["models_used", "reason_codes"]}
# table -> date field; a row goes when that date has passed (what MongoDB's TTL indexes did).
EXPIRY = {"audit_log": "expires_at", "pending_actions": "expires_at", "sessions": "expires_at"}
# table -> date field; a row goes when that date is older than observability.retention_days.
OBS_EXPIRY = {"obs_events": "at", "obs_sessions": "started_at", "obs_spans": "started_at", "obs_traces": "started_at"}

DuplicateKey = sqlite3.IntegrityError

_local = threading.local()
_lock = threading.Lock()
_open: list[sqlite3.Connection] = []
_path: Path | None = None


# ---------------------------------------------------------------- where the file is

def default_path() -> Path:
    from app.config import ROOT, get_storage
    given = Path(get_storage().sqlite_path)
    return (given if given.is_absolute() else ROOT / given).resolve()


def path() -> Path:
    if getattr(_local, "path", None):
        return _local.path
    return _path or default_path()


def use_path(new: Path | None) -> None:
    """Point this whole process at another database file (the eval run); None goes back to the configured one."""
    global _path
    _path = Path(new).resolve() if new else None


@contextmanager
def on(other: Path, *, read_only: bool = False):
    """This thread only: use another database file for a while (the app reading evaluation results)."""
    previous = getattr(_local, "path", None), getattr(_local, "read_only", False)
    _local.path, _local.read_only = Path(other).resolve(), read_only
    try:
        yield
    finally:
        _local.path, _local.read_only = previous


def _busy_seconds() -> float:
    from app.config import get_settings
    return get_settings().database.sqlite_busy_seconds


def _conn() -> sqlite3.Connection:
    """One connection per thread and file: a connection per call would pay the open cost on every read."""
    where, read_only = path(), getattr(_local, "read_only", False)
    conns = _local.__dict__.setdefault("conns", {})
    key = (str(where), read_only)
    if key not in conns:
        if read_only:
            conn = sqlite3.connect(where.as_uri() + "?mode=ro", uri=True, timeout=_busy_seconds(), isolation_level=None, check_same_thread=False)
        else:
            where.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(where, timeout=_busy_seconds(), isolation_level=None, check_same_thread=False)
            # WAL lets readers run while one writer writes; the chat, the obs writer and the upload worker all share the file.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        conns[key] = conn
        with _lock:
            _open.append(conn)
    return conns[key]


def close_db() -> None:
    with _lock:
        for conn in _open:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        _open.clear()
    _local.__dict__.pop("conns", None)


@contextmanager
def transaction():
    """All changes inside are saved together, or none are. Nested calls join the outer transaction."""
    conn = _conn()
    active = _local.__dict__.setdefault("active", set())
    key = (str(path()), getattr(_local, "read_only", False))
    if key in active:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE")
    active.add(key)
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        active.discard(key)


# ---------------------------------------------------------------- schema

def _table(name: str) -> str:
    if name not in TABLES and name not in EVAL_TABLES:
        raise ValueError(f"unknown table {name}")
    return name


def _expr(field: str) -> str:
    parts = field.split(".")
    if not all(part and '"' not in part for part in parts):
        raise ValueError(f"bad field name {field}")
    # The plain form matches how the indexes below are written, so SQLite can use them.
    path_text = "$." + ".".join(parts) if all(re.fullmatch(r"\w+", part) for part in parts) else "$." + ".".join(f'"{part}"' for part in parts)
    return f"json_extract(doc, '{path_text}')"


def _path_text(field: str) -> str:
    return _expr(field).split("'")[1]


def setup(*, eval_tables: bool = False) -> None:
    names = TABLES + (EVAL_TABLES if eval_tables else [])
    with transaction() as c:
        for t in names:
            c.execute(f"CREATE TABLE IF NOT EXISTS {t} (id TEXT PRIMARY KEY, doc TEXT NOT NULL)")
            for f in UNIQUE.get(t, []):
                c.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS ux_{t}_{f} ON {t} ({_expr(f)})")
            for number, fields in enumerate(LOOKUP.get(t, [])):
                cols = ", ".join(_expr(f) for f in fields)
                c.execute(f"CREATE INDEX IF NOT EXISTS ix_{t}_{number} ON {t} ({cols})")


def missing_tables(*, eval_tables: bool = False) -> list[str]:
    have = {row[0] for row in _conn().execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    return [t for t in TABLES + (EVAL_TABLES if eval_tables else []) if t not in have]


def ping() -> None:
    _conn().execute("SELECT 1").fetchone()


# ---------------------------------------------------------------- queries

def _equals(table: str, field: str, value, args: list) -> str:
    expr = _expr(field)
    if value is None:
        return f"{expr} IS NULL"
    args.append(records.query_value(value))
    if field in LISTS.get(table, []):
        args.append(args[-1])
        return f"({expr} = ? OR EXISTS (SELECT 1 FROM json_each(doc, '{_path_text(field)}') WHERE json_each.value = ?))"
    return f"{expr} = ?"


def _operator(table: str, field: str, op: str, value, args: list) -> str:
    expr = _expr(field)
    if op in {"$gt", "$gte", "$lt", "$lte"}:
        args.append(records.query_value(value))
        return f"{expr} {({'$gt': '>', '$gte': '>=', '$lt': '<', '$lte': '<='})[op]} ?"
    if op == "$ne":
        args.append(records.query_value(value))
        return f"{expr} IS NOT ?"
    if op == "$exists":
        return f"json_type(doc, '{_path_text(field)}') IS {'NOT ' if value else ''}NULL"
    if op == "$in":
        if not value:
            return "0"
        parts = [_equals(table, field, item, args) for item in value]
        return "(" + " OR ".join(parts) + ")"
    raise ValueError(f"unsupported query operator {op}")


def _where(table: str, query: dict | None, args: list) -> str:
    clauses = []
    for key, condition in (query or {}).items():
        if key in {"$or", "$and"}:
            parts = [_where(table, sub, args) or "1" for sub in condition]
            clauses.append("(" + (" OR " if key == "$or" else " AND ").join(parts) + ")")
        elif isinstance(condition, dict) and condition and all(k.startswith("$") for k in condition):
            clauses.extend(_operator(table, key, op, value, args) for op, value in condition.items())
        else:
            clauses.append(_equals(table, key, condition, args))
    return " AND ".join(clauses)


def _select(table: str, query, sort, limit, columns="doc") -> tuple[str, list]:
    args: list = []
    where = _where(table, query, args)
    sql = f"SELECT {columns} FROM {_table(table)}" + (f" WHERE {where}" if where else "")
    if sort:
        sql += " ORDER BY " + ", ".join(f"{_expr(field)} {'DESC' if direction < 0 else 'ASC'}" for field, direction in sort)
    if limit:
        sql += f" LIMIT {int(limit)}"
    return sql, args


def _load(table: str, text: str) -> dict:
    return records.decode(table, json.loads(text))


def find(table: str, query: dict | None = None, *, sort=None, limit: int = 0, projection: dict | None = None) -> list[dict]:
    sql, args = _select(table, query, sort, limit)
    return [records.project(_load(table, row[0]), projection) for row in _conn().execute(sql, args)]


def find_one(table: str, query: dict | None = None, *, sort=None, projection: dict | None = None):
    rows = find(table, query, sort=sort, limit=1, projection=projection)
    return rows[0] if rows else None


one = find_one


def count(table: str, query: dict | None = None) -> int:
    args: list = []
    where = _where(table, query, args)
    return _conn().execute(f"SELECT COUNT(*) FROM {_table(table)}" + (f" WHERE {where}" if where else ""), args).fetchone()[0]


# ---------------------------------------------------------------- writes

def _dump(table: str, record: dict) -> str:
    return json.dumps(records.encode(table, record), ensure_ascii=False)


def insert(table: str, record_id: str, record: dict) -> None:
    with transaction() as c:
        c.execute(f"INSERT INTO {_table(table)} VALUES (?, ?)", (record_id, _dump(table, record)))


def insert_many(table: str, rows: list[dict]) -> int:
    """Many new records in one transaction, so a batch costs one commit."""
    with transaction() as c:
        c.executemany(f"INSERT INTO {_table(table)} VALUES (?, ?)", [(uuid4().hex, _dump(table, row)) for row in rows])
    return len(rows)


def put(table: str, identity: dict, record: dict) -> None:
    """Replace the record found by `identity`, or add it."""
    with transaction() as c:
        found = c.execute(*_select(table, identity, None, 1, "id")).fetchone()
        if found:
            c.execute(f"UPDATE {table} SET doc = ? WHERE id = ?", (_dump(table, record), found[0]))
        else:
            c.execute(f"INSERT INTO {table} VALUES (?, ?)", (uuid4().hex, _dump(table, record)))


def patch(table: str, query: dict, update: dict, *, upsert: bool = False) -> SimpleNamespace:
    """Update the first matching record (all or nothing). modified_count is 0 when the update changed nothing, as in MongoDB."""
    with transaction() as c:
        found = c.execute(*_select(table, query, None, 1, "id, doc")).fetchone()
        if found:
            old = _load(table, found[1])
            new = records.apply_update(old, update)
            if new == old:
                return SimpleNamespace(matched_count=1, modified_count=0, upserted=False)
            c.execute(f"UPDATE {table} SET doc = ? WHERE id = ?", (_dump(table, new), found[0]))
            return SimpleNamespace(matched_count=1, modified_count=1, upserted=False)
        if not upsert:
            return SimpleNamespace(matched_count=0, modified_count=0, upserted=False)
        c.execute(f"INSERT INTO {table} VALUES (?, ?)", (uuid4().hex, _dump(table, records.apply_update(records.upsert_base(query), update, inserting=True))))
        return SimpleNamespace(matched_count=0, modified_count=0, upserted=True)


def delete(table: str, query: dict) -> int:
    if not query:
        raise ValueError("refusing to delete everything; use clear()")
    args: list = []
    where = _where(table, query, args)
    with transaction() as c:
        return c.execute(f"DELETE FROM {_table(table)} WHERE {where}", args).rowcount


def clear(table: str) -> int:
    with transaction() as c:
        return c.execute(f"DELETE FROM {_table(table)}").rowcount


# ---------------------------------------------------------------- upkeep

def cleanup_expired(retention_days: int) -> dict[str, int]:
    """Stands in for MongoDB's auto-expiry. Run at startup and every minute."""
    now = datetime.now(timezone.utc)
    old = records.stored_text(now - timedelta(days=retention_days))
    now_text, removed = records.stored_text(now), {}
    with transaction() as c:
        for table, field in EXPIRY.items():
            removed[table] = c.execute(f"DELETE FROM {table} WHERE {_expr(field)} < ?", (now_text,)).rowcount
        for table, field in OBS_EXPIRY.items():
            removed[table] = c.execute(f"DELETE FROM {table} WHERE {_expr(field)} < ?", (old,)).rowcount
    return {table: count for table, count in removed.items() if count}


def normalize_dates() -> int:
    """Rewrite every registered date field to the fixed stored format. Safe to repeat."""
    changed = 0
    with transaction() as c:
        for table in TABLES:
            for record_id, text in c.execute(f"SELECT id, doc FROM {table}").fetchall():
                doc = json.loads(text)
                if records.normalize(table, doc):
                    c.execute(f"UPDATE {table} SET doc = ? WHERE id = ?", (json.dumps(doc, ensure_ascii=False), record_id))
                    changed += 1
    return changed
