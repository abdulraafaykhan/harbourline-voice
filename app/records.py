"""Rules for a stored record that SQLite (app/db.py) and Qdrant (app/qdrant_store.py) share.

A record is a plain dict. Dates are the one type JSON cannot hold, so this module owns how they are stored and read back.
"""

import copy
import re
from datetime import datetime, timezone

# One fixed UTC text format: it sorts as text, so SQLite and Qdrant range filters work without parsing.
STORED_FORMAT = "%Y-%m-%dT%H:%M:%S.%f+00:00"
STORED = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:\+00:00|Z)$")

# The fields that held real BSON dates in MongoDB (taken from mongo_backup/), plus the ones that code writes but no backup row
# had (sessions, pending_actions, user uploads and the eval tables were empty or absent then). "[]" means every item of a list.
# Anything else that looks like a date (effective_date, expected_by, day, opened_on) was a string in MongoDB and stays one.
DATE_FIELDS: dict[str, tuple[str, ...]] = {
    "users": ("created_at",),
    "transactions": ("posted_at",),
    "requests": ("created_at", "submitted_at"),
    "pending_actions": ("expires_at",),
    "sessions": ("created_at", "expires_at", "last_active_at", "last_seen", "lease_until", "auth.otp_expires_at", "auth.locked_until",
                 "auth.verified_at", "active_flow.updated_at", "ui_history[].created_at", "last_submission.created_at", "last_submission.submitted_at"),
    "quota_usage": ("updated_at",),
    "audit_log": ("created_at", "expires_at"),
    "obs_config_snapshots": ("created_at",),
    "obs_documents": ("created_at", "expires_at"),
    "obs_events": ("at",),
    "obs_previews": ("created_at", "expires_at"),
    "obs_sessions": ("started_at", "ended_at", "last_activity_at", "auth_state_history[].at"),
    "obs_spans": ("started_at",),
    "obs_traces": ("started_at",),
    "documents": ("created_at", "expires_at", "retry_after", "job.updated_at"),
    "chunks": ("created_at", "expires_at"),
    "sections": ("created_at", "expires_at"),
    "rate_rows": ("created_at", "expires_at"),
    "rate_tables": ("created_at", "expires_at"),
    "extractions": ("created_at", "expires_at"),
    "embed_cache": ("created_at", "expires_at"),
    "eval_runs": ("started_at", "ended_at"),
    "eval_case_results": ("started_at", "ended_at"),
    "eval_judgments": (),
    "eval_ocr_results": ("created_at", "started_at", "ended_at"),
}


def stored_text(value: datetime) -> str:
    """A naive datetime counts as UTC, as MongoDB treated it."""
    value = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return value.strftime(STORED_FORMAT)


def read_date(text: str) -> datetime:
    """Every date comes back timezone-aware in UTC, which is what the MongoDB client (tz_aware=True) returned."""
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def query_value(value):
    """A datetime in a query or an update becomes the stored text, so it compares like the stored values."""
    if isinstance(value, datetime):
        return stored_text(value)
    if isinstance(value, (list, tuple)):
        return [query_value(item) for item in value]
    if isinstance(value, dict):
        return {key: query_value(item) for key, item in value.items()}
    return value


def encode(table: str, record: dict) -> dict:
    """The JSON-ready copy of a record. A datetime anywhere but a registered date field is a bug: it would read back as text."""
    allowed = set(DATE_FIELDS.get(table, ()))

    def walk(value, path):
        if isinstance(value, datetime):
            if path not in allowed:
                raise ValueError(f"{table}.{path} holds a datetime but is not in records.DATE_FIELDS; add it so it reads back as a datetime")
            return stored_text(value)
        if isinstance(value, dict):
            return {key: walk(item, f"{path}.{key}" if path else key) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [walk(item, path + "[]") for item in value]
        return value

    return walk(record, "")


def decode(table: str, record: dict) -> dict:
    """Turn the registered date fields of a freshly loaded record back into datetimes (in place)."""
    for path in DATE_FIELDS.get(table, ()):
        _read(record, path.replace("[]", ".[]").split("."))
    return record


def _read(node, parts):
    head, rest = parts[0], parts[1:]
    if head == "[]":
        if isinstance(node, list):
            for index, item in enumerate(node):
                if rest:
                    _read(item, rest)
                elif isinstance(item, str) and STORED.match(item):
                    node[index] = read_date(item)
        return
    if not isinstance(node, dict) or head not in node:
        return
    if rest:
        _read(node[head], rest)
    elif isinstance(node[head], str):
        try:
            node[head] = read_date(node[head])
        except ValueError:
            pass


def normalize(table: str, record: dict) -> bool:
    """Rewrite the registered date fields of a stored record to the fixed format; True when anything changed."""
    fixed = encode(table, decode(table, copy.deepcopy(record)))
    changed = fixed != record
    record.clear()
    record.update(fixed)
    return changed


# ---------------------------------------------------------------- dotted paths

def get_path(record, path: str):
    for part in path.split("."):
        if not isinstance(record, dict) or part not in record:
            return None
        record = record[part]
    return record


def set_path(record: dict, path: str, value) -> None:
    keys = path.split(".")
    for key in keys[:-1]:
        child = record.get(key)
        if not isinstance(child, dict):
            child = record[key] = {}
        record = child
    record[keys[-1]] = value


def unset_path(record: dict, path: str) -> None:
    keys = path.split(".")
    for key in keys[:-1]:
        record = record.get(key)
        if not isinstance(record, dict):
            return
    record.pop(keys[-1], None)


# ---------------------------------------------------------------- queries in plain Python

def matches(record: dict, query: dict) -> bool:
    """The same MongoDB-style query vocabulary as app/db.py, evaluated on one loaded record (Qdrant uses it to double-check its filters)."""
    for key, expected in query.items():
        if key == "$or":
            if not any(matches(record, sub) for sub in expected):
                return False
        elif key == "$and":
            if not all(matches(record, sub) for sub in expected):
                return False
        elif not _field_matches(get_path(record, key), expected):
            return False
    return True


def _same(value, wanted) -> bool:
    # A scalar also matches a list that contains it, as in MongoDB.
    return value == wanted or (isinstance(value, list) and not isinstance(wanted, list) and wanted in value)


def _field_matches(value, expected) -> bool:
    if not (isinstance(expected, dict) and expected and all(k.startswith("$") for k in expected)):
        return value is None if expected is None else _same(value, expected)
    for op, target in expected.items():
        if op == "$exists" and (value is not None) != bool(target):
            return False
        if op == "$ne" and _same(value, target):
            return False
        if op == "$in" and not any((value is None) if item is None else _same(value, item) for item in target):
            return False
        if op in {"$gt", "$gte", "$lt", "$lte"}:
            if value is None or isinstance(value, (list, dict)):
                return False
            try:
                if not {"$gt": value > target, "$gte": value >= target, "$lt": value < target, "$lte": value <= target}[op]:
                    return False
            except TypeError:
                return False
    return True


# ---------------------------------------------------------------- updates and projection

def _matches_item(item, condition) -> bool:
    return all(item.get(key) == value for key, value in condition.items()) if isinstance(item, dict) and isinstance(condition, dict) else item == condition


def apply_update(record: dict, update: dict, *, inserting: bool = False) -> dict:
    """A copy of `record` with a MongoDB-style update applied: $set, $setOnInsert, $unset, $inc, $max, $push ($each), $addToSet, $pull."""
    row = copy.deepcopy(record)
    for operator, fields in update.items():
        for path, value in fields.items():
            if operator == "$set" or (operator == "$setOnInsert" and inserting):
                set_path(row, path, copy.deepcopy(value))
            elif operator == "$setOnInsert":
                continue
            elif operator == "$unset":
                unset_path(row, path)
            elif operator == "$inc":
                set_path(row, path, (get_path(row, path) or 0) + value)
            elif operator == "$max":
                current = get_path(row, path)
                set_path(row, path, value if current is None or value > current else current)
            elif operator in {"$push", "$addToSet"}:
                items = list(get_path(row, path) or [])
                new = value["$each"] if isinstance(value, dict) and "$each" in value else [value]
                for item in new:
                    if operator == "$push" or item not in items:
                        items.append(copy.deepcopy(item))
                set_path(row, path, items)
            elif operator == "$pull":
                set_path(row, path, [item for item in (get_path(row, path) or []) if not _matches_item(item, value)])
            else:
                raise ValueError(f"unsupported update operator {operator}")
    return row


def upsert_base(query: dict) -> dict:
    """What a record created by an upsert starts from: the plain equality fields of the query."""
    row: dict = {}
    for key, value in query.items():
        if not key.startswith("$") and not (isinstance(value, dict) and any(k.startswith("$") for k in value)):
            set_path(row, key, value)
    return row


def project(record: dict, projection: dict | None) -> dict:
    """Top-level field projection: 1 keeps only the named fields, 0 drops them ("_id" is never stored)."""
    if not projection:
        return record
    if any(flag for key, flag in projection.items() if key != "_id"):
        return {key: record[key] for key in record if projection.get(key)}
    return {key: value for key, value in record.items() if projection.get(key, 1)}
