from migrate import *

db = MongoClient(MONGO_URI)[DB_NAME]
q = QdrantClient(url=QDRANT_URL)
for doc in db["obs_sessions"].find():
    pid, _, payload = split("obs_sessions", doc)
    stored = q.retrieve("obs_sessions", [pid])[0].payload
    for key in payload.keys() | stored.keys():
        if payload.get(key) != stored.get(key):
            print(doc["session_id"], key, "mongo:", payload.get(key), "qdrant:", stored.get(key))