"""Copy the record collections from MongoDB to SQLite and verify. MongoDB is only read.
Usage: uv run --env-file .env python to_sqlite.py
"""
import json, sys
from pymongo import MongoClient

import db as store
from migrate import DB_NAME, MONGO_URI, plain


def rows(mongo, table):
    for doc in mongo[table].find():
        record = plain({k: v for k, v in doc.items() if k != "_id"})
        yield str(doc["_id"]), record


def run(mongo):
    store.setup()
    failures = 0
    for t in store.TABLES:
        with store.transaction() as c:
            for record_id, record in rows(mongo, t):
                c.execute(f"INSERT INTO {t} VALUES (?, ?) "
                          "ON CONFLICT(id) DO UPDATE SET doc = excluded.doc",
                          (record_id, json.dumps(record)))
        with store.transaction() as c:
            saved = {i: json.loads(d) for i, d in c.execute(f"SELECT id, doc FROM {t}")}
        source = dict(rows(mongo, t))
        ok = saved == source
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {t}: mongo={len(source)} sqlite={len(saved)}")
    print("ALL GOOD" if not failures else f"{failures} table(s) differ")
    return failures


if __name__ == "__main__":
    sys.exit(1 if run(MongoClient(MONGO_URI)[DB_NAME]) else 0)