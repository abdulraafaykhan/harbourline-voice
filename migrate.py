"""Copy MongoDB to Qdrant. MongoDB is only ever read.
Usage: uv run python migrate.py inventory | backup | copy | verify --force
"""
import base64, datetime, math, os, sys, uuid
from pathlib import Path

from bson import Binary, Decimal128, ObjectId, json_util
from pymongo import MongoClient
from qdrant_client import QdrantClient, models

MONGO_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGODB_DB", "harbourline")
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
BACKUP_DIR = Path("mongo_backup")
# collection -> field that holds the embedding. Fill in from "inventory".
VECTOR_FIELDS = {
    "chunks": "embedding",
    "embed_cache": "embedding",
}


def plain(v):
    """Turn MongoDB types into JSON-friendly ones."""
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [plain(x) for x in v]
    if isinstance(v, datetime.datetime):
        if v.tzinfo is None:  # pymongo returns UTC without saying so
            v = v.replace(tzinfo=datetime.timezone.utc)
        return v.isoformat()
    if isinstance(v, (ObjectId, Decimal128, uuid.UUID)):
        return str(v)
    if isinstance(v, (bytes, Binary)):
        return {"base64": base64.b64encode(v).decode()}
    return v


def point_id(collection, mongo_id):
    # Same input gives the same id, so re-running never duplicates.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection}/{mongo_id!r}"))


def split(name, doc):
    field = VECTOR_FIELDS.get(name)
    payload = plain({k: v for k, v in doc.items() if k not in ("_id", field)})
    payload["mongo_id"] = str(doc["_id"])
    vector = doc.get(field) if field else None
    return point_id(name, doc["_id"]), vector, payload


def names(db):
    return sorted(n for n in db.list_collection_names() if not n.startswith("system."))


def inventory(db):
    for name in names(db):
        col = db[name]
        sample = col.find_one() or {}
        guess = [k for k, v in sample.items()
                 if isinstance(v, list) and len(v) >= 64 and isinstance(v[0], float)]
        print(f"{name}: {col.count_documents({})} docs, fields={list(sample)}, vector guess={guess}")
        for index, info in col.index_information().items():
            if index != "_id_":
                print(f"    index {index}: {info}")


def backup(db):
    BACKUP_DIR.mkdir(exist_ok=True)
    for name in names(db):
        count = 0
        with open(BACKUP_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for doc in db[name].find():
                f.write(json_util.dumps(doc, json_options=json_util.CANONICAL_JSON_OPTIONS) + "\n")
                count += 1
        print(f"backed up {name}: {count}")


def copy(db, q):
    for name in names(db):
        field = VECTOR_FIELDS.get(name)
        config = {}  # no vectors: a payload-only collection
        if field:
            first = db[name].find_one({field: {"$exists": True, "$ne": None}})
            if not first:
                sys.exit(f"{name}: no document has '{field}'. Check VECTOR_FIELDS.")
            config = {"dense": models.VectorParams(size=len(first[field]),
                                                   distance=models.Distance.COSINE)}
        if not q.collection_exists(name):
            q.create_collection(name, vectors_config=config)
        batch, total = [], 0
        for doc in db[name].find():
            pid, vector, payload = split(name, doc)
            batch.append(models.PointStruct(id=pid, vector={"dense": vector} if vector else {},
                                            payload=payload))
            if len(batch) == 100:
                q.upsert(name, points=batch, wait=True)
                total, batch = total + len(batch), []
        if batch:
            q.upsert(name, points=batch, wait=True)
            total += len(batch)
        print(f"copied {name}: {total}")


def same_direction(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return len(a) == len(b) and (norm == 0 or dot / norm > 0.9999)


def verify(db, q):
    failures = 0
    for name in names(db):
        if not q.collection_exists(name):
            print(f"FAIL {name}: missing in Qdrant")
            failures += 1
            continue
        mongo_count = db[name].count_documents({})
        qdrant_count = q.count(name, exact=True).count
        bad, batch, done = 0, [], 0

        def check(docs):
            expected = [split(name, d) for d in docs]
            found = {str(p.id): p for p in q.retrieve(name, [e[0] for e in expected],
                                                      with_payload=True, with_vectors=True)}
            wrong = 0
            for pid, vector, payload in expected:
                p = found.get(pid)
                if not p or p.payload != payload:
                    wrong += 1
                elif vector and not same_direction(vector, (p.vector or {}).get("dense", [])):
                    wrong += 1
            return wrong

        for doc in db[name].find():
            batch.append(doc)
            if len(batch) == 100:
                bad += check(batch)
                done, batch = done + len(batch), []
                if done % 1000 == 0:
                    print(f"  {name}: checked {done}/{mongo_count}", flush=True)
        if batch:
            bad += check(batch)
        ok = bad == 0 and mongo_count == qdrant_count
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name}: mongo={mongo_count} qdrant={qdrant_count} mismatched={bad}")
    print("ALL GOOD" if not failures else f"{failures} collection(s) failed")
    return failures


if __name__ == "__main__":
    # Qdrant and SQLite are the live stores now; "copy" would overwrite newer rows with old MongoDB data.
    if "--force" not in sys.argv:
        sys.exit("Refusing to run: the app no longer uses MongoDB. Add --force only if you mean it.\n" + __doc__)
    sys.argv.remove("--force")
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step not in ("inventory", "backup", "copy", "verify"):
        sys.exit(__doc__)
    db = MongoClient(MONGO_URI)[DB_NAME]
    if step == "inventory":
        inventory(db)
    elif step == "backup":
        backup(db)
    elif step == "copy":
        copy(db, QdrantClient(url=QDRANT_URL))
    else:
        sys.exit(1 if verify(db, QdrantClient(url=QDRANT_URL)) else 0)