"""Copy the record collections from MongoDB to SQLite and verify. MongoDB is only read.
Usage: uv run --env-file .env python to_sqlite.py --force [--verify-only]
--verify-only compares without writing.
"""
import json, sys
from pymongo import MongoClient

from app import db as store
from migrate import DB_NAME, MONGO_URI, plain


def rows(mongo, table):
    for doc in mongo[table].find():
        record = plain({k: v for k, v in doc.items() if k != "_id"})
        yield str(doc["_id"]), record


def run(mongo, verify_only=False):
    if not verify_only:
        store.setup()
    failures = 0
    for t in store.TABLES:
        if not verify_only:
            with store.transaction() as c:
                for record_id, record in rows(mongo, t):
                    # Raw ISO strings, as the first copy wrote them; the app normalises dates on its own writes.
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
    # SQLite is the live store now; re-running the copy would overwrite newer rows with old MongoDB data.
    if "--force" not in sys.argv:
        sys.exit("Refusing to run: the app no longer uses MongoDB. Add --force only if you mean it.\n" + __doc__)
    sys.exit(1 if run(MongoClient(MONGO_URI)[DB_NAME], "--verify-only" in sys.argv) else 0)