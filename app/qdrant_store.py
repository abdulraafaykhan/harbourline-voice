"""Qdrant for documents, sections, chunks, extractions, rate tables and rows (and the unused embed_cache); the only module that talks to Qdrant.

Queries and updates use the same MongoDB-style vocabulary as app/db.py. Qdrant filters are only a first cut: every row they return is
checked again in Python (records.matches), so a condition Qdrant cannot express never lets a wrong row through.

Chunks carry two vectors: "dense" (the embedding, cosine) and "sparse" (BM25; Qdrant's IDF modifier supplies the IDF part).
Every search needs namespace, owner_key and lifecycle, so one customer's upload can never be returned to another.
"""
import hashlib, re, threading, uuid
from datetime import datetime, timezone
from functools import lru_cache

from qdrant_client import QdrantClient, models

from app import records

COLLECTIONS = ["chunks", "sections", "documents", "extractions", "embed_cache", "rate_tables", "rate_rows"]
DENSE, SPARSE = "dense", "sparse"
# What makes a record "the same one": used for the point id of a record that is not stored yet, so a repeated write lands on the same point.
KEYS = {"chunks": ("chunk_id",), "sections": ("section_id",), "documents": ("file_hash", "owner_key"), "extractions": ("extraction_id",),
        "rate_rows": ("row_id",), "rate_tables": ("table_id",), "embed_cache": ("key",)}
# The old unique indexes: documents (file_hash, owner_key) and extractions (extraction_id).
UNIQUE = {"documents": ("file_hash", "owner_key"), "extractions": ("extraction_id",)}
SCOPE = ("namespace", "owner_key", "lifecycle")
KEYWORD_FIELDS = ["namespace", "owner_key", "lifecycle", "doc_type", "product", "doc_id", "chunk_id", "section_id", "content_hash",
                  "embedding_model", "file_hash", "extraction_id", "image_hash", "row_id", "table_id", "processing_state", "embedding_state",
                  "attachment.id", "job.state", "storage_path", "key"]
DATETIME_FIELDS = ["expires_at", "created_at", "effective_date", "retry_after", "job.updated_at"]
# MongoDB had a TTL index on every one of these except embed_cache (unused, kept as copied).
EXPIRING = ["chunks", "sections", "documents", "extractions", "rate_tables", "rate_rows"]
PAGE = 256

DuplicateKey = type("DuplicateKey", (Exception,), {})
_client: QdrantClient | None = None
_client_lock = threading.Lock()


# ---------------------------------------------------------------- client and names

def client() -> QdrantClient:
    global _client
    with _client_lock:
        if _client is None:
            from app.config import get_settings, get_storage
            # One client for the process: it keeps its HTTP connections open between calls.
            _client = QdrantClient(url=get_storage().qdrant_url, timeout=int(get_settings().database.qdrant_timeout_seconds))
        return _client


def close_db() -> None:
    global _client
    with _client_lock:
        if _client is not None:
            _client.close()
            _client = None


def physical(name: str, prefix: str | None = None) -> str:
    """The collection's real name: the logical name with this process's prefix (eval runs only). Already-prefixed names are kept."""
    if prefix is None:
        from app.config import get_settings
        prefix = get_settings().database.collection_prefix
    return name if not prefix or name.startswith(prefix) else prefix + name


def _check(name: str) -> str:
    if name not in COLLECTIONS:
        raise ValueError(f"unknown collection {name}")
    return name


# ---------------------------------------------------------------- BM25

@lru_cache(maxsize=1)
def _bm25():
    """The BM25 settings, the stopwords and the codes that are never stemmed, read once from config."""
    from app.config import get_settings
    rules = get_settings().knowledge["retrieval"]["bm25"]
    return rules, set(rules["stopwords"]), set(rules["keep"])


_TOKEN = re.compile(r"\d+(?:[.,]\d+)+|\w+(?:[-/]\w+)+|\w+")


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif word.endswith("sses"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    # "charge", "charges" and "charging" all end up as "charg".
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def tokens(text: str) -> list[str]:
    """The index terms of a text. Numbers, codes with digits, listed bank codes and product names keep their exact (lowercased) form."""
    _, stop, kept = _bm25()
    found = []
    for raw in _TOKEN.findall(text):
        if raw[0].isdigit() and re.fullmatch(r"[\d.,]+", raw):
            found.append(raw.replace(",", ""))
            continue
        parts = [raw, *re.split(r"[-/]", raw)] if re.search(r"[-/]", raw) else [raw]
        for part in parts:
            word = part.lower()
            if word in stop:
                continue
            keep = any(ch.isdigit() for ch in part) or word in kept or "-" in part or "/" in part
            found.append(word if keep else _stem(word))
    return found


def _index(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big") & 0x7FFFFFFF


def sparse(text: str, *, query: bool = False) -> models.SparseVector:
    """BM25 weights: a document word is weighted by its length-normalised frequency, a query word counts once."""
    rules, _, _ = _bm25()
    counts: dict[int, int] = {}
    words = tokens(text)
    for word in words:
        counts[_index(word)] = counts.get(_index(word), 0) + 1
    if query:
        weights = {index: 1.0 for index in counts}
    else:
        k1, b, avg = rules["k1"], rules["b"], rules["avg_len"]
        norm = k1 * (1 - b + b * len(words) / avg)
        weights = {index: count * (k1 + 1) / (count + norm) for index, count in counts.items()}
    return models.SparseVector(indices=list(weights), values=[float(v) for v in weights.values()])


# ---------------------------------------------------------------- schema

def ensure_schema(prefix: str | None = None) -> None:
    """Create any missing collection and payload index. Safe to repeat. Never changes an existing collection's vectors."""
    from app.config import get_settings
    dims, c = get_settings().models.embed_dims, client()
    for name in COLLECTIONS:
        real = physical(name, prefix)
        if not c.collection_exists(real):
            vectors = {DENSE: models.VectorParams(size=dims, distance=models.Distance.COSINE)} if name in {"chunks", "embed_cache"} else {}
            extra = {"sparse_vectors_config": {SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)}} if name == "chunks" else {}
            c.create_collection(real, vectors_config=vectors, **extra)
        have = set(c.get_collection(real).payload_schema)
        wanted = {**{f: models.PayloadSchemaType.KEYWORD for f in KEYWORD_FIELDS}, **{f: models.PayloadSchemaType.DATETIME for f in DATETIME_FIELDS},
                  "dims.tenure_months": models.PayloadSchemaType.INTEGER, "needs_review": models.PayloadSchemaType.BOOL}
        for field, kind in wanted.items():
            if field not in have:
                c.create_payload_index(real, field, field_schema=kind, wait=True)


def health(prefix: str | None = None) -> dict:
    """{ready, missing}: what is not in place yet. A collection without its payload indexes still works but is slow, so it counts as missing."""
    c, missing = client(), []
    for name in COLLECTIONS:
        real = physical(name, prefix)
        if not c.collection_exists(real):
            missing.append(f"{real}: collection")
            continue
        info = c.get_collection(real)
        if name == "chunks" and SPARSE not in (info.config.params.sparse_vectors or {}):
            missing.append(f"{real}: sparse vector (run scripts/rebuild_chunks.py)")
        for field in ("owner_key", "namespace", "lifecycle", "expires_at"):
            if field not in info.payload_schema:
                missing.append(f"{real}: index {field}")
    return {"ready": not missing, "missing": missing}


# ---------------------------------------------------------------- filters

def _condition(field: str, op, value):
    """(Qdrant condition or None, exact). None means "cannot say": the row is checked in Python instead."""
    if op is None:
        return (models.IsEmptyCondition(is_empty=models.PayloadField(key=field)), False) if value is None else (None, False)
    if op == "eq":
        if isinstance(value, bool) or isinstance(value, (str, int)):
            return models.FieldCondition(key=field, match=models.MatchValue(value=value)), True
        return None, False
    if op == "$in":
        items = [records.query_value(i) for i in value]
        if items and all(isinstance(i, (str, int)) and not isinstance(i, bool) for i in items):
            return models.FieldCondition(key=field, match=models.MatchAny(any=items)), True
        return None, False
    if op == "$ne":
        inner, exact = _condition(field, "eq", value)
        return (models.Filter(must_not=[inner]), exact) if inner else (None, False)
    if op in {"$gt", "$gte", "$lt", "$lte"}:
        key = op[1:]
        if isinstance(value, datetime) or (isinstance(value, str) and field in DATETIME_FIELDS):
            return models.FieldCondition(key=field, range=models.DatetimeRange(**{key: records.query_value(value) if isinstance(value, datetime) else value})), True
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return models.FieldCondition(key=field, range=models.Range(**{key: value})), True
        return None, False
    if op == "$exists":
        # IsEmpty also matches an empty list, so "exists: False" is a superset (rechecked) and "exists: True" cannot be expressed.
        return (models.IsEmptyCondition(is_empty=models.PayloadField(key=field)), False) if not value else (None, False)
    return None, False


def to_filter(name: str, query: dict | None) -> tuple[models.Filter | None, bool]:
    """A Qdrant filter that returns at least every row matching `query`, and whether it returns nothing else."""
    must, exact = [], True
    for key, expected in (query or {}).items():
        if key == "$or":
            branches = [to_filter(name, sub) for sub in expected]
            if all(f is not None for f, _ in branches):
                must.append(models.Filter(should=[f for f, _ in branches]))
                exact = exact and all(e for _, e in branches)
            else:
                exact = False
        elif key == "embedding" and isinstance(expected, dict) and "$exists" in expected:
            # The embedding is the "dense" vector, not a payload field.
            has = models.HasVectorCondition(has_vector=DENSE)
            must.append(has if expected["$exists"] else models.Filter(must_not=[has]))
        elif isinstance(expected, dict) and expected and all(k.startswith("$") for k in expected):
            for op, value in expected.items():
                condition, sure = _condition(key, op, value)
                if condition is not None:
                    must.append(condition)
                exact = exact and sure and condition is not None
        else:
            condition, sure = _condition(key, "eq" if expected is not None else None, expected)
            if condition is not None:
                must.append(condition)
            exact = exact and sure and condition is not None
    return (models.Filter(must=must) if must else None), exact


def _scope(filters: dict) -> dict:
    """A search must name whose rows it may see."""
    for key in SCOPE:
        if not isinstance(filters.get(key), str) or not filters[key]:
            raise ValueError(f"a search needs {key}: refusing to search without a scope")
    return filters


# ---------------------------------------------------------------- reading

def _row(name: str, point, *, vector: bool = False) -> dict:
    payload = dict(point.payload or {})
    payload.pop("mongo_id", None)
    row = records.decode(name, payload)
    if vector and isinstance(point.vector, dict) and point.vector.get(DENSE) is not None:
        row["embedding"] = point.vector[DENSE]
    return row


def _scroll(name: str, flt, *, prefix=None, vector=False, limit=0):
    """Every point matching the filter, as (id, row)."""
    c, real, offset, found = client(), physical(name, prefix), None, []
    while True:
        points, offset = c.scroll(real, scroll_filter=flt, limit=min(PAGE, limit - len(found)) if limit else PAGE, offset=offset,
                                  with_payload=True, with_vectors=[DENSE] if vector else False)
        found += [(str(p.id), _row(name, p, vector=vector)) for p in points]
        if offset is None or (limit and len(found) >= limit):
            return found


def _sorted(rows: list[dict], sort) -> list[dict]:
    for field, direction in reversed(sort or []):
        rows.sort(key=lambda row: (records.get_path(row, field) is None, records.get_path(row, field)), reverse=direction < 0)
    return rows


def find(name: str, query: dict | None = None, *, sort=None, limit: int = 0, projection: dict | None = None, prefix=None) -> list[dict]:
    _check(name)
    flt, exact = to_filter(name, query)
    vector = bool(projection and projection.get("embedding"))
    # With nothing to re-check or sort, Qdrant can stop at the limit; otherwise read everything that matches, then cut.
    found = _scroll(name, flt, prefix=prefix, vector=vector, limit=limit if exact and not sort else 0)
    rows = [row for _, row in found if records.matches(row, query or {})]
    rows = _sorted(rows, sort)
    return [records.project(row, projection) for row in (rows[:limit] if limit else rows)]


def one(name: str, query: dict, *, sort=None, projection: dict | None = None, prefix=None):
    rows = find(name, query, sort=sort, limit=1, projection=projection, prefix=prefix)
    return rows[0] if rows else None


def count(name: str, query: dict | None = None, *, prefix=None) -> int:
    _check(name)
    flt, exact = to_filter(name, query)
    if exact:
        return client().count(physical(name, prefix), count_filter=flt, exact=True).count
    return len(find(name, query, prefix=prefix))


def reusable_vector(content_hash: str, model: str):
    """The stored embedding of a chunk with this exact text and model, if any (so the same text is never embedded twice)."""
    flt = models.Filter(must=[models.FieldCondition(key="content_hash", match=models.MatchValue(value=content_hash)),
                              models.FieldCondition(key="embedding_model", match=models.MatchValue(value=model)),
                              models.HasVectorCondition(has_vector=DENSE)])
    for _, row in _scroll("chunks", flt, vector=True, limit=1):
        if not row.get("expires_at") or row["expires_at"] > datetime.now(timezone.utc):
            return row["embedding"]
    return None


def _ranked(name: str, points, score: str) -> list[dict]:
    return [{**_row(name, p), score: p.score} for p in points]


def vector_search(name: str, vector: list[float], filters: dict, limit: int, *, prefix=None) -> list[dict]:
    """The nearest rows by cosine similarity (score "vector_score" is the plain cosine)."""
    _check(name)
    flt, _ = to_filter(name, _scope(filters))
    found = client().query_points(physical(name, prefix), query=vector, using=DENSE, query_filter=flt, limit=limit, with_payload=True)
    return [row for row in _ranked(name, found.points, "vector_score") if records.matches(row, filters)]


def keyword_search(name: str, text: str, filters: dict, limit: int, *, prefix=None) -> list[dict]:
    """The best BM25 matches (score "keyword_score")."""
    _check(name)
    flt, _ = to_filter(name, _scope(filters))
    query = sparse(text, query=True)
    if not query.indices:
        return []
    found = client().query_points(physical(name, prefix), query=query, using=SPARSE, query_filter=flt, limit=limit, with_payload=True)
    return [row for row in _ranked(name, found.points, "keyword_score") if records.matches(row, filters)]


# ---------------------------------------------------------------- writing

def _point_id(name: str, values) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{name}/" + "|".join(str(v) for v in values)))


def _vectors(name: str, record: dict) -> dict:
    vectors = {}
    if name == "chunks" and record.get("text"):
        vectors[SPARSE] = sparse(record["text"])
    if record.get("embedding"):
        vectors[DENSE] = record["embedding"]
    return vectors


def _struct(name: str, point_id: str, record: dict) -> models.PointStruct:
    payload = records.encode(name, {k: v for k, v in record.items() if k != "embedding"})
    return models.PointStruct(id=point_id, vector=_vectors(name, record), payload=payload)


def _existing_id(name: str, identity: dict, record: dict, prefix) -> str:
    """The point this write replaces: the one the identity finds; else the one with the same unique key; else a new, key-derived id."""
    found = _scroll(name, to_filter(name, identity)[0], prefix=prefix, limit=PAGE)
    found = [pid for pid, row in found if records.matches(row, identity)]
    unique = UNIQUE.get(name)
    if unique and all(record.get(f) is not None for f in unique):
        same = [pid for pid, _ in _scroll(name, to_filter(name, {f: record[f] for f in unique})[0], prefix=prefix, limit=PAGE)]
        if found and same and found[0] != same[0]:
            raise DuplicateKey(f"{name} already has a record with {dict((f, record[f]) for f in unique)}")
        if not found and same:
            raise DuplicateKey(f"{name} already has a record with {dict((f, record[f]) for f in unique)}")
    if found:
        return found[0]
    key = [record[f] for f in KEYS[name] if record.get(f) is not None] or [identity[f] for f in identity]
    return _point_id(name, key)


def put(name: str, identity: dict, record: dict, *, prefix=None) -> None:
    """Replace the record found by `identity`, or add it (vectors and payload are replaced together)."""
    _check(name)
    client().upsert(physical(name, prefix), points=[_struct(name, _existing_id(name, identity, record, prefix), record)], wait=True)


def put_many(name: str, key: str, rows: list[dict], *, prefix=None) -> int:
    """Many records identified by one field (chunk_id, section_id, row_id...) in a few requests instead of one each."""
    _check(name)
    c, real, done = client(), physical(name, prefix), 0
    for start in range(0, len(rows), 100):
        batch = rows[start:start + 100]
        values = [row[key] for row in batch]
        known = {row[key]: pid for pid, row in _scroll(name, to_filter(name, {key: {"$in": values}})[0], prefix=prefix) if row.get(key) in values}
        c.upsert(real, points=[_struct(name, known.get(row[key]) or _point_id(name, [row[key]]), row) for row in batch], wait=True)
        done += len(batch)
    return done


def patch(name: str, query: dict, update: dict, *, upsert: bool = False, prefix=None):
    """Update the first matching record. Plain top-level $set goes straight to Qdrant (so concurrent patches of different fields cannot undo each other)."""
    from types import SimpleNamespace
    _check(name)
    c, real = client(), physical(name, prefix)
    found = _scroll(name, to_filter(name, query)[0], prefix=prefix, limit=PAGE)
    found = [(pid, row) for pid, row in found if records.matches(row, query)]
    if not found:
        if not upsert:
            return SimpleNamespace(matched_count=0, modified_count=0, upserted=False)
        record = records.apply_update(records.upsert_base(query), update, inserting=True)
        put(name, {f: record[f] for f in KEYS[name] if f in record} or query, record, prefix=prefix)
        return SimpleNamespace(matched_count=0, modified_count=0, upserted=True)
    pid, old = found[0]
    new = records.apply_update(old, update)
    if new == old:
        return SimpleNamespace(matched_count=1, modified_count=0, upserted=False)
    plain_set = set(update) <= {"$set"} and not any("." in key for key in update.get("$set", {}))
    if plain_set:
        c.set_payload(real, payload=records.encode(name, update["$set"]), points=[pid], wait=True)
    else:
        c.overwrite_payload(real, payload=records.encode(name, new), points=[pid], wait=True)
    return SimpleNamespace(matched_count=1, modified_count=1, upserted=False)


def set_embeddings(chunk_ids: list[str], vectors: list[list[float]], payload: dict, *, prefix=None) -> None:
    """Attach the dense vectors to chunks that were stored without one, in two requests for the whole batch."""
    c, real = client(), physical("chunks", prefix)
    ids = {row["chunk_id"]: pid for pid, row in _scroll("chunks", to_filter("chunks", {"chunk_id": {"$in": chunk_ids}})[0], prefix=prefix)}
    c.update_vectors(real, points=[models.PointVectors(id=ids[chunk], vector={DENSE: vector}) for chunk, vector in zip(chunk_ids, vectors, strict=True)], wait=True)
    c.set_payload(real, payload=payload, points=[ids[chunk] for chunk in chunk_ids], wait=True)


def delete(name: str, query: dict, *, prefix=None) -> int:
    if not query:
        raise ValueError("refusing to delete everything")
    _check(name)
    c, real = client(), physical(name, prefix)
    flt, exact = to_filter(name, query)
    if exact:
        total = c.count(real, count_filter=flt, exact=True).count
        if total:
            c.delete(real, points_selector=models.FilterSelector(filter=flt), wait=True)
        return total
    ids = [pid for pid, row in _scroll(name, flt, prefix=prefix) if records.matches(row, query)]
    for start in range(0, len(ids), PAGE):
        c.delete(real, points_selector=models.PointIdsList(points=ids[start:start + PAGE]), wait=True)
    return len(ids)


def delete_expired(now: datetime | None = None, *, prefix=None) -> dict[str, int]:
    """Stands in for MongoDB's auto-expiry: remove every point whose expires_at has passed."""
    query = {"expires_at": {"$lte": now or datetime.now(timezone.utc)}}
    removed = {name: delete(name, query, prefix=prefix) for name in EXPIRING}
    return {name: n for name, n in removed.items() if n}


def normalize_dates(*, prefix=None) -> int:
    """Rewrite every registered date field to the fixed stored format. Safe to repeat."""
    c, changed = client(), 0
    for name in COLLECTIONS:
        offset = None
        while True:
            points, offset = c.scroll(physical(name, prefix), limit=PAGE, offset=offset, with_payload=True, with_vectors=False)
            for point in points:
                payload = dict(point.payload or {})
                if records.normalize(name, payload):
                    c.overwrite_payload(physical(name, prefix), payload=payload, points=[point.id], wait=True)
                    changed += 1
            if offset is None:
                break
    return changed


# ---------------------------------------------------------------- rebuilding chunks with the BM25 vector

def _has_sparse(name: str) -> bool:
    c = client()
    return c.collection_exists(name) and SPARSE in (c.get_collection(name).config.params.sparse_vectors or {})


def _all_points(name: str):
    offset = None
    while True:
        points, offset = client().scroll(name, limit=64, offset=offset, with_payload=True, with_vectors=True)
        yield from points
        if offset is None:
            return


def _dense_of(point):
    return point.vector.get(DENSE) if isinstance(point.vector, dict) else None


def _copy_chunks(source: str, target: str) -> int:
    """Copy every point (same id, same payload, same stored dense vector) and add the BM25 vector computed from its text."""
    batch, total = [], 0

    def flush():
        client().upsert(target, points=batch, wait=True)

    for point in _all_points(source):
        payload = dict(point.payload or {})
        records.normalize("chunks", payload)
        vector = {}
        if _dense_of(point) is not None:
            vector[DENSE] = _dense_of(point)
        if payload.get("text"):
            vector[SPARSE] = sparse(payload["text"])
        batch.append(models.PointStruct(id=point.id, vector=vector, payload=payload))
        total += 1
        if len(batch) == 64:
            flush()
            batch.clear()
    if batch:
        flush()
    return total


def _verify_chunks(source: str, target: str) -> list[str]:
    """Problems found between a source and its copy: missing points, changed payloads, changed dense vectors, missing BM25 vectors."""
    problems, c = [], client()
    expected = {str(p.id): p for p in _all_points(source)}
    found = {str(p.id): p for p in _all_points(target)}
    if set(expected) != set(found):
        problems.append(f"ids differ: {len(expected)} in {source}, {len(found)} in {target}")
    for pid, old in expected.items():
        new = found.get(pid)
        if new is None:
            continue
        payload = dict(old.payload or {})
        records.normalize("chunks", payload)
        if payload != new.payload:
            problems.append(f"{pid}: payload differs")
        before, after = _dense_of(old), _dense_of(new)
        if (before is None) != (after is None) or (before is not None and max(abs(a - b) for a, b in zip(before, after, strict=True)) > 1e-6):
            problems.append(f"{pid}: dense vector differs")
        if payload.get("text") and not (isinstance(new.vector, dict) and new.vector.get(SPARSE) is not None):
            problems.append(f"{pid}: no BM25 vector")
    return problems


def rebuild_chunks(*, prefix=None, dry_run: bool = False, say=print) -> str:
    """Give the chunks collection its BM25 sparse vector next to the dense one, reusing the stored embeddings (nothing is re-embedded).

    Qdrant cannot add a vector to an existing collection, so: copy to `<chunks>_rebuild` and check it, recreate chunks with both vectors,
    copy back and check, then drop the copy. Safe to repeat: it does nothing when chunks is already complete, and it carries on from the
    copy when an earlier run stopped half way. Run it with the app stopped.
    """
    c = client()
    real = physical("chunks", prefix)
    temp = real + "_rebuild"
    have_real, have_temp = c.collection_exists(real), c.collection_exists(temp)
    if have_real and _has_sparse(real) and not have_temp:
        missing = [p for p in _all_points(real) if (p.payload or {}).get("text") and not (isinstance(p.vector, dict) and p.vector.get(SPARSE) is not None)]
        if not missing:
            return f"nothing to do: {real} already has dense and BM25 vectors on all {c.count(real, exact=True).count} points"
        if dry_run:
            return f"would add the BM25 vector to {len(missing)} point(s) of {real}"
        # The collection already has the sparse vector; a few points just lack it (stored by an older version). Only that vector is written.
        c.update_vectors(real, points=[models.PointVectors(id=p.id, vector={SPARSE: sparse(p.payload["text"])}) for p in missing], wait=True)
        return f"added the BM25 vector to {len(missing)} point(s) of {real}"
    if not have_real and not have_temp:
        return f"{real} does not exist; run scripts/create_indexes.py"
    if dry_run:
        return f"would rebuild {real}: real exists={have_real}, copy exists={have_temp}, points in real={c.count(real, exact=True).count if have_real else 'n/a'}"

    def build(name: str, dims: int) -> None:
        c.create_collection(name, vectors_config={DENSE: models.VectorParams(size=dims, distance=models.Distance.COSINE)},
                            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)})

    if have_real and not _has_sparse(real):
        # Step 1: a verified copy that already has both vectors.
        dims = c.get_collection(real).config.params.vectors[DENSE].size
        if have_temp:
            c.delete_collection(temp)
        build(temp, dims)
        say(f"copied {_copy_chunks(real, temp)} point(s) {real} -> {temp}")
        problems = _verify_chunks(real, temp)
        if problems:
            raise RuntimeError(f"the copy does not match, {real} was left untouched: {problems[:5]}")
        # Step 2: recreate chunks with both vectors.
        c.delete_collection(real)
        have_real = False
    if not have_real:
        ensure_schema(prefix)
    say(f"copied {_copy_chunks(temp, real)} point(s) {temp} -> {real}")
    problems = _verify_chunks(temp, real)
    if problems:
        raise RuntimeError(f"{real} does not match {temp}, which was kept: {problems[:5]}")
    c.delete_collection(temp)
    return f"rebuilt {real}: {c.count(real, exact=True).count} point(s) with dense and BM25 vectors; {temp} removed"


# ---------------------------------------------------------------- the knowledge collections, read only

class ReadOnly:
    """The real (unprefixed) collections for the eval run: reads only. Anything else raises."""

    def __init__(self):
        self.find = lambda *a, **k: find(*a, prefix="", **k)
        self.one = lambda *a, **k: one(*a, prefix="", **k)
        self.count = lambda *a, **k: count(*a, prefix="", **k)
        self.vector_search = lambda *a, **k: vector_search(*a, prefix="", **k)
        self.keyword_search = lambda *a, **k: keyword_search(*a, prefix="", **k)

    def __getattr__(self, name):
        raise PermissionError(f"the knowledge collections are read-only: '{name}' is not allowed")
