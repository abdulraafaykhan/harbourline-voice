"""Small logged-store fake for pipeline code paths; no network or embeddings."""

import copy
import re
from collections import defaultdict
from contextlib import contextmanager
from threading import RLock
from types import SimpleNamespace


def get(row, path):
    for part in path.split("."):
        if not isinstance(row, dict) or part not in row:
            return None
        row = row[part]
    return row


def matches(row, query):
    for key, expected in query.items():
        if key == "$or":
            if not any(matches(row, child) for child in expected):
                return False
            continue
        value = get(row, key)
        if isinstance(expected, dict):
            for op, target in expected.items():
                if op == "$exists" and (value is not None) != target:
                    return False
                if op == "$in" and value not in target and not (isinstance(value, list) and set(value) & set(target)):
                    return False
                if op == "$ne" and value == target:
                    return False
                if op == "$lte" and (value is None or value > target):
                    return False
                if op == "$gt" and (value is None or value <= target):
                    return False
                if op == "$gte" and (value is None or value < target):
                    return False
                if op == "$lt" and (value is None or value >= target):
                    return False
        # Mongo matches a scalar against an array field when any element equals it.
        elif value != expected and not (isinstance(value, list) and expected in value):
            return False
    return True


def project(row, projection):
    if not projection:
        return row
    if any(flag for key, flag in projection.items() if key != "_id"):
        return {key: row[key] for key in row if projection.get(key)}
    return {key: value for key, value in row.items() if projection.get(key, 1)}


def set_value(row, path, value):
    keys = path.split(".")
    for key in keys[:-1]:
        row = row.setdefault(key, {})
    row[keys[-1]] = value


class MemoryStore:
    def __init__(self):
        self.data = defaultdict(list)
        self.lock = RLock()

    def one(self, name, query, **kwargs):
        values = self.find(name, query, **kwargs)
        return values[0] if values else None

    def find(self, name, query, *, sort=None, limit=0, projection=None):
        values = [copy.deepcopy(row) for row in self.data[name] if matches(row, query)]
        if sort:
            for key, direction in reversed(sort):
                values.sort(key=lambda row: get(row, key) or "", reverse=direction < 0)
        values = values[:limit] if limit else values
        return [project(row, projection) for row in values]

    def put(self, name, identity, value):
        with self.lock:
            for index, row in enumerate(self.data[name]):
                if matches(row, identity):
                    self.data[name][index] = copy.deepcopy(value)
                    return
            self.data[name].append(copy.deepcopy(value))

    def patch(self, name, query, update, *, upsert=False):
        with self.lock:
            row = self.one(name, query)
            new = row is None
            if new and not upsert:
                return SimpleNamespace(modified_count=0, matched_count=0)
            row = row or {key: value for key, value in query.items() if not key.startswith("$") and not isinstance(value, dict)}
            before = copy.deepcopy(row)
            for operation, fields in update.items():
                for key, value in fields.items():
                    if operation == "$set" or operation == "$setOnInsert" and new:
                        set_value(row, key, value)
                    elif operation == "$unset":
                        row.pop(key, None)
                    elif operation == "$inc":
                        set_value(row, key, (get(row, key) or 0) + value)
                    elif operation == "$max":
                        current = get(row, key)
                        set_value(row, key, value if current is None or value > current else current)
                    elif operation == "$push":
                        values = get(row, key) or []
                        set_value(row, key, [*values, *(value["$each"] if isinstance(value, dict) and "$each" in value else [value])])
                    elif operation == "$addToSet":
                        values = get(row, key) or []
                        for item in value["$each"] if isinstance(value, dict) and "$each" in value else [value]:
                            if item not in values:
                                values.append(item)
                        set_value(row, key, values)
                    elif operation == "$pull":
                        set_value(
                            row,
                            key,
                            [
                                item
                                for item in (get(row, key) or [])
                                if not (matches(item, value) if isinstance(value, dict) else item == value)
                            ],
                        )
            if not new and row == before:
                return SimpleNamespace(modified_count=0, matched_count=1)
            self.put(name, query, row)
            return SimpleNamespace(modified_count=0 if new else 1, matched_count=0 if new else 1)

    def count(self, name, query):
        return len(self.find(name, query))

    def delete(self, name, query):
        previous = len(self.data[name])
        self.data[name] = [row for row in self.data[name] if not matches(row, query)]
        return previous - len(self.data[name])

    def reserve(self, owner, field, amount, limit):
        with self.lock:
            row = self.one("sessions", {"session_id": owner}) or {
                "session_id": owner,
                "counters": {},
            }
            used = row["counters"].get(field, 0)
            if used + amount > limit:
                return False
            row["counters"][field] = used + amount
            self.put("sessions", {"session_id": owner}, row)
            return True

    @contextmanager
    def transaction(self):
        with self.lock:
            yield self

    def put_many(self, name, key, rows):
        for row in rows:
            self.put(name, {key: row[key]}, row)
        return len(rows)

    def vector_search(self, name, vector, filters, limit):
        # Above retrieval.min_score so the stored rows count as relevant; tests that need other scores override vector_search.
        return [{**row, "vector_score": 0.9} for row in self.find(name, filters)][:limit]

    def keyword_search(self, name, text, filters, limit):
        words = set(re.findall(r"\w+", text.lower()))
        hits = sorted(
            [row for row in self.find(name, filters) if words & set(row["text"].lower().split())],
            key=lambda row: len(words & set(row["text"].lower().split())),
            reverse=True,
        )
        # A stand-in BM25 score: more matched words, higher score; two words reach the keyword gate (retrieval.keyword_min_score), one does not.
        return [{**row, "keyword_score": 3.0 * len(words & set(row["text"].lower().split()))} for row in hits][:limit]

    def reusable_vector(self, content_hash, model):
        row = self.one("chunks", {"content_hash": content_hash, "embedding_model": model, "embedding": {"$exists": True}})
        return row["embedding"] if row else None

    def set_embeddings(self, chunk_ids, vectors, payload):
        for chunk_id, vector in zip(chunk_ids, vectors, strict=True):
            self.patch("chunks", {"chunk_id": chunk_id}, {"$set": {"embedding": vector, **payload}})

    def expire(self, now=None):
        return {}
