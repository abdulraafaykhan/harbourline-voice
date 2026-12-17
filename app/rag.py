"""Tenant-filtered hybrid retrieval and exact structured-rate lookup."""

import math
import re
from datetime import date
from time import perf_counter

from pydantic import BaseModel, Field

from app import locations
from app.config import get_settings
from app.ingest.embeddings import Embeddings
from app.ingest.store import Store
from app.log import log, mask_text, traced
from app.llm import QuotaExceeded
from app.money import format_money
from app.names import phrase_in, same_name, tokens, within_one


class SearchArgs(BaseModel):
    query: str
    doc_type: str | None = None
    product: str | None = None
    top_k: int | None = None


class RateArgs(BaseModel):
    product: str
    tenure_months: int | None = Field(default=None, ge=1)
    amount_rupees: int | None = Field(default=None, ge=0)
    segment: str | None = None
    as_of: date | None = None


def envelope(code, data=None, display="", hint=""):
    return {
        "ok": code == "OK",
        "code": code,
        "data": data or {},
        "hint": hint,
        "display": display,
    }


def expand_query(query: str) -> str:
    """The keyword search matches words only, so a query naming one member of a synonym group also gets the others."""
    rules = get_settings().knowledge["retrieval"]
    seen = lambda term: re.search(rf"\b{re.escape(term.lower())}\b", query.lower())
    extra = [term for group in rules["query_synonyms"] if any(seen(term) for term in group) for term in group if not seen(term)]
    # "homeloan" and "home-loan" match no indexed word: a product named in any spelling also searches for its label.
    labels = [get_settings().products["products"][product]["label"] for product in named_products(query)]
    extra += [label for label in labels if not seen(label)]
    return " ".join([query, *dict.fromkeys(extra)])[: rules["max_query_chars"]]


def rrf(vector: list[dict], keyword: list[dict], k: int):
    rows, scores = {}, {}
    for source in (vector, keyword):
        for rank, row in enumerate(source, 1):
            key = row["chunk_id"]
            rows.setdefault(key, row)
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    return [
        {**rows[key], "rrf_score": score}
        for key, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ]


@traced('RAG', 'search knowledge', type='retrieval')
def search_knowledge(
    query: str,
    *,
    namespace="bank",
    owner_key="bank",
    doc_id=None,
    doc_type=None,
    product=None,
    top_k=None,
    store=None,
    embeddings=None,
):
    cfg = get_settings()
    rules = cfg.knowledge["retrieval"]
    args = SearchArgs(query=query, doc_type=doc_type, product=product, top_k=top_k)
    top_k = args.top_k or rules["top_k"]
    if (
        not rules["min_query_chars"] <= len(query) <= rules["max_query_chars"]
        or not 1 <= top_k <= rules["max_top_k"]
        or namespace not in {"bank", "user"}
        or namespace == "user"
        and owner_key == "bank"
    ):
        return envelope("INVALID_ARGUMENT")
    if (
        product
        and product not in cfg.products["products"]
        or doc_type
        and doc_type not in {"faq", "policy", "rate_card", "offer"}
    ):
        return envelope("INVALID_ARGUMENT")
    store = store or Store()
    filters = {
        "namespace": namespace,
        "owner_key": "bank" if namespace == "bank" else owner_key,
        "lifecycle": "active",
    }
    if product:
        filters["product"] = product
    if doc_type:
        filters["doc_type"] = doc_type
    if doc_id:
        filters["doc_id"] = doc_id
    if namespace == "user":
        from app.ingest.models import utcnow
        filters["expires_at"] = {"$gt": utcnow()}
    filter_retry = False
    if not store.count("chunks", filters) and (product or doc_type):
        # A category the model guessed (for example product=cheque_book) can match no document at all; that is
        # a wrong guess, not an empty library, so search everything instead of reporting "no documents".
        log.step("RAG", "category filter matched nothing; searching without it", product=product, doc_type=doc_type)
        filters, filter_retry = {key: value for key, value in filters.items() if key not in {"product", "doc_type"}}, True
    # The vector search embeds the customer's words; the keyword index also gets the configured synonyms.
    keyword_query = expand_query(query)
    log.attrs(query_original=query, query_used=keyword_query, filters=filters, top_k=top_k, filter_retry=filter_retry)
    if not store.count("chunks", filters):
        log.attrs(no_good_match=True, hits=[])
        return envelope(
            "NO_DOCUMENTS",
            {"items": [], "no_good_match": True},
            cfg.messages["tools"]["no_documents_bank" if namespace == "bank" else "no_documents_own"],
        )
    embeddings = embeddings or Embeddings(store)
    mark = perf_counter()
    try:
        vector = embeddings.embed([query], query=True)[0]
    except QuotaExceeded:
        vector = None
        log.step("RAG", "embedding quota exhausted; keyword-only retrieval")
    embed_ms, mark = (perf_counter() - mark) * 1000, perf_counter()
    # vector_score is the plain cosine similarity; keyword_score is BM25. Both legs apply every filter, including the owner's.
    vector_rows = store.vector_search("chunks", vector, filters, cfg.retrieval["candidates_each"]) if vector is not None else []
    vector_ms, mark = (perf_counter() - mark) * 1000, perf_counter()
    keyword_rows = store.keyword_search("chunks", keyword_query, filters, cfg.retrieval["candidates_each"])
    keyword_ms, mark = (perf_counter() - mark) * 1000, perf_counter()
    merged = rrf(vector_rows, keyword_rows, cfg.retrieval["rrf_k"])
    if cfg.features["reranker"]:
        from sentence_transformers import CrossEncoder

        with log.span("RAG", "local rerank"):
            scores = CrossEncoder(cfg.models.reranker).predict(
                [(query, row["text"]) for row in merged]
            )
        merged = [
            row
            for _, row in sorted(
                zip(scores, merged, strict=True), key=lambda item: item[0], reverse=True
            )
        ]
    fuse_ms = (perf_counter() - mark) * 1000
    items, seen, used = [], set(), 0
    vector_scores = {row["chunk_id"]: row.get("vector_score", 0) for row in vector_rows}
    for row in merged:
        if row["section_id"] in seen:
            continue
        parent = store.one(
            "sections",
            {
                "section_id": row["section_id"],
                **{k: filters[k] for k in ("namespace", "owner_key", "lifecycle")},
            },
        )
        text = parent["text"] if parent else row["text"]
        cost = len(text) // cfg.chunking["chars_per_token"]
        if used + cost > cfg.retrieval["context_token_budget"]:
            continue
        document = store.one("documents", {"doc_id": row["doc_id"]}) or {}
        items.append(
            {
                "n": len(items) + 1,
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "text": text,
                "doc_title": document.get("title", ""),
                "page": row["page"],
                "version": row["version"],
                "effective_date": row["effective_date"],
                "confidence": row["confidence"],
                "needs_review": row.get("needs_review", False),
                "label": "bank" if namespace == "bank" else "your file",
                "score": row["rrf_score"],
            }
        )
        used += cost
        seen.add(row["section_id"])
        if len(items) >= min(top_k, cfg.retrieval["parents_to_model"]):
            break
    # Relevance comes from absolute scores, never from RRF rank (rank is relative: the best of bad hits still ranks first).
    best = max(vector_scores.values(), default=0.0)
    best_keyword = max((row.get("keyword_score") or 0 for row in keyword_rows), default=0.0)
    # Customer uploads are one small file searched on its own, so they have their own thresholds (see settings.yaml).
    prefix = "upload_" if namespace == "user" else ""
    min_score, min_keyword = cfg.retrieval[prefix + "min_score"], cfg.retrieval[prefix + "keyword_min_score"]
    low = best < min_score and best_keyword < min_keyword
    if namespace == "user" and low:
        # A vague question ("what does this say") scores low; the file's own
        # best-matching sections still answer it. Its text is session-scoped and still untrusted.
        items = _best_sections(store, filters, keyword_query, min(top_k, cfg.retrieval["parents_to_model"]))
        low = not items
        log.step("RAG", "own upload section fallback", items=len(items), why="weak match on the customer's own file; its best-matching sections are used")
    used_ids = {item["chunk_id"] for item in items}
    keyword_scores = {row["chunk_id"]: row.get("keyword_score") for row in keyword_rows}
    log.attrs(
        embed_ms=round(embed_ms, 2), vector_ms=round(vector_ms, 2), keyword_ms=round(keyword_ms, 2),
        fuse_ms=round(fuse_ms, 2), no_good_match=low, best_score=round(best, 4), min_score=min_score, best_keyword_score=round(best_keyword, 4), keyword_min_score=min_keyword,
        hits=[
            {"doc": row["doc_id"], "chunk": row["chunk_id"], "vector_score": vector_scores.get(row["chunk_id"]), "keyword_score": keyword_scores.get(row["chunk_id"]), "rrf_rank": rank, "used": row["chunk_id"] in used_ids,
             "document": row.get("filename") or row.get("doc_title"), "location": locations.of_chunk(row), "snippet": _snippet(row)}
            for rank, row in enumerate(merged[: cfg.observability.max_hits], 1)
        ],
    )
    log.step(
        "RAG",
        "hybrid search",
        why='dense and BM25 sparse vectors provide complementary candidates; Python RRF merges them',
        filters=filters,
        vector=len(vector_rows),
        keyword=len(keyword_rows),
        merged=len(merged),
        no_good_match=low,
    )
    return envelope("OK", {"items": [] if low else items, "no_good_match": low})


def _snippet(row):
    """The start of the chunk's own text (not its "title > section > Page n" line), masked, for the dashboard."""
    first, _, rest = row["text"].partition("\n")
    body = rest if rest and " > " in first else row["text"]
    return mask_text(body.strip())[: get_settings().observability.previews["snippet_chars"]]


def _words(text):
    # A crude singular ("rights" -> "right") lets a question match the wording of the file.
    return {word[:-1] if len(word) > 3 and word.endswith("s") else word for word in re.findall(r"\w+", text.lower())}


def _window(text, words, size):
    """At most `size` characters of a section, starting near the first line that mentions a question word (keeping the title line)."""
    title, _, body = text.partition("\n")
    hits = [match.start() for word in words if (match := re.search(re.escape(word), body, re.I))]
    start = max(0, min(hits, default=0) - 200)
    return title + "\n" + body[start : start + max(0, size - len(title) - 1)]


def _best_sections(store, filters, query, limit):
    """The file's own sections ranked by how much of the question they cover, trimmed to the retrieved-text budget; never the whole file."""
    cfg = get_settings()
    rules, per_token = cfg.retrieval, cfg.chunking["chars_per_token"]
    scope = {key: filters[key] for key in ("namespace", "owner_key", "lifecycle", "doc_id") if key in filters}
    sections = store.find("sections", scope, sort=[("page_start", 1)])
    asked = _words(query) - _words(" ".join(cfg.knowledge["retrieval"]["stopwords"]))
    word_sets = [_words(section["text"]) for section in sections]
    # A word found in few sections says more about where the answer is (privacy) than one found everywhere (customer).
    weight = {word: math.log(1 + len(sections) / df) for word in asked if (df := sum(word in found for found in word_sets))}
    ranked = []
    for section, found in zip(sections, word_sets):
        score = sum(weight[word] for word in weight if word in found)
        headings = [line for line in section["text"].splitlines()[1:] if 0 < len(line.strip()) <= rules["heading_max_chars"]]
        score += rules["section_heading_weight"] * sum(weight[word] for word in weight if any(word in _words(line) for line in headings))
        if score >= rules["section_min_score"]:
            ranked.append((score, section))
    items, used = [], 0
    for score, section in sorted(ranked, key=lambda pair: pair[0], reverse=True)[:limit]:
        room = rules["context_token_budget"] - used
        if room < rules["min_passage_tokens"]:
            break
        text = section["text"] if len(section["text"]) // per_token <= room else _window(section["text"], weight, room * per_token)
        document = store.one("documents", {"doc_id": section["doc_id"]}) or {}
        items.append(
            {
                "n": len(items) + 1,
                "chunk_id": section["section_id"],
                "doc_id": section["doc_id"],
                "text": text,
                "doc_title": document.get("title", ""),
                "page": section.get("page_start"),
                "version": section.get("version"),
                "effective_date": section.get("effective_date"),
                "confidence": section.get("confidence", 1.0),
                "needs_review": False,
                "label": "your file",
                "score": round(score, 3),
            }
        )
        used += len(text) // per_token
    return items


def product_names() -> dict[str, list[str]]:
    """Every name a product goes by: its id, label and aliases (config/products.yaml) and the members of any query synonym group that holds one of them."""
    cfg = get_settings()
    groups, names = cfg.knowledge["retrieval"]["query_synonyms"], {}
    for product, entry in cfg.products["products"].items():
        own = [product.replace("_", " "), entry["label"], *entry["aliases"]]
        joined = lambda name: "".join(tokens(name))
        names[product] = [*own, *(member for group in groups if any(same_name(joined(member), joined(name)) for member in group for name in own) for member in group)]
    return names


def named_products(text: str) -> list[str]:
    """The products a message names, whatever the spacing, case, hyphens, plural or one-letter typo ("homeloan", "home-loans", "FD")."""
    return [product for product, names in product_names().items() if any(phrase_in(text, name) for name in names)]


def named_dims(text: str) -> dict:
    """The tenure (in months) and segment a customer named in a message; empty when they named none (words in config/products.yaml).

    "15 year", "15-year", "15yrs", "15 yr", "180 months" and a one-letter typo of the unit all read the same way."""
    cfg, found = get_settings().products, {}
    units = cfg["tenure_units"]
    for number, word in re.findall(r"(?<![\d.])(\d{1,3})\s*-?\s*([a-z]+)", text.lower()):
        unit = word if word in units else next((name for name in units if len(name) >= 4 and within_one(word, name)), None)
        if unit:
            found["tenure_months"] = int(number) * units[unit]
            break
    segment = next((name for name, words in cfg["segment_words"].items() if any(phrase_in(text, word) for word in words)), None)
    if segment:
        found["segment"] = segment
    return found


def tenure_text(months: int) -> str:
    knowledge = get_settings().knowledge
    if months % 12 == 0 and months >= knowledge["retrieval"]["rate_years_from_months"]:
        return knowledge["messages"]["rate_tenure_years"].format(n=months // 12)
    return knowledge["messages"]["rate_tenure_months"].format(n=months)


def join_words(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + get_settings().knowledge["messages"]["rate_join"] + words[-1]


def rate_statement(product: str, row: dict) -> str:
    """The rate in words, built by code from the row it came from: product, tenure, segment, value and date."""
    cfg = get_settings()
    messages, dims = cfg.knowledge["messages"], row["dims"]
    parts = [tenure_text(dims["tenure_months"]) if "tenure_months" in dims else "", messages["rate_segment"].format(segment=dims["segment"].replace("_", " ")) if "segment" in dims else ""]
    shown = [messages["rate_value"][key].format(value=format_money(int(value)) if key == "amount_paise" else value) for key, value in row["values"].items() if key in messages["rate_value"]]
    return messages["rate_line"].format(product=cfg.products["products"][product]["label"], qualifiers="".join(", " + part for part in parts if part), value=", ".join(shown), effective_date=row["effective_date"])


def rate_stated(reply: str, dims: dict) -> bool:
    """True when a reply already names the tenure and segment of the rate row it is about."""
    text = reply.lower()
    months = dims.get("tenure_months")
    if months and not (re.search(rf"\b{months}[ -]?months?\b", text) or months % 12 == 0 and re.search(rf"\b{months // 12}[ -]?(?:years?|yrs?)\b", text)):
        return False
    words = get_settings().products["segment_words"].get(dims.get("segment"), [])
    return not dims.get("segment") or any(re.search(rf"\b{re.escape(word)}\b", text) for word in [*words, dims["segment"].replace("_", " ")])


def rate_listing(product: str, rows: list[dict]) -> str:
    """One line with every segment's rate for a product and tenure, built by code from the rows (the newest row of each segment)."""
    cfg = get_settings()
    messages, label = cfg.knowledge["messages"], cfg.products["products"][product]["label"]
    latest = {}
    for row in rows:                                    # rows come newest first
        latest.setdefault(row["dims"].get("segment"), row)
    chosen = sorted(latest.values(), key=lambda row: row["dims"].get("segment") or "")
    first = chosen[0]["dims"]
    qualifiers = ", " + tenure_text(first["tenure_months"]) if "tenure_months" in first else ""
    dates = {row["effective_date"] for row in chosen}
    entry = messages["rate_listing_entry"] if len(dates) == 1 else messages["rate_listing_entry_dated"]
    shown = lambda row: ", ".join(messages["rate_value"][key].format(value=format_money(int(value)) if key == "amount_paise" else value) for key, value in row["values"].items() if key in messages["rate_value"])
    entries = messages["rate_listing_join"].join(entry.format(segment=row["dims"]["segment"].replace("_", " "), value=shown(row), effective_date=row["effective_date"]) for row in chosen)
    line = messages["rate_listing"] if len(dates) == 1 else messages["rate_listing_dated"]
    return line.format(product=label, qualifiers=qualifiers, entries=entries, effective_date=chosen[0]["effective_date"])


def _not_listed(store, query: dict, product: str, tenure_months, segment):
    """No row matches: say which tenures (or segments) the table lists for this product instead of answering from another row."""
    cfg = get_settings()
    messages, label = cfg.knowledge["messages"], cfg.products["products"][product]["label"]
    every = store.find("rate_rows", {key: value for key, value in query.items() if key not in {"dims.tenure_months", "dims.segment"}})
    tenures = sorted({row["dims"]["tenure_months"] for row in every if "tenure_months" in row["dims"]})
    if tenure_months is not None and tenures and tenure_months not in tenures:
        display = messages["tenure_not_listed"].format(product=label, tenures=join_words([tenure_text(months) for months in tenures]), asked=tenure_text(tenure_months))
        return envelope("NOT_FOUND", {"not_listed": "tenure", "listed_tenure_months": tenures}, display)
    if segment is not None:
        same = [row for row in every if tenure_months is None or row["dims"].get("tenure_months") == tenure_months]
        segments = sorted({row["dims"]["segment"] for row in same if "segment" in row["dims"]})
        if segments and segment not in segments:
            tenure = messages["rate_for_tenure"].format(tenure=tenure_text(tenure_months)) if tenure_months is not None else ""
            display = messages["segment_not_listed"].format(product=label, tenure=tenure, segments=join_words([name.replace("_", " ") for name in segments]), segment=segment.replace("_", " "))
            return envelope("NOT_FOUND", {"not_listed": "segment", "listed_segments": segments}, display)
    return envelope("NOT_FOUND")


@traced('RAG', 'lookup rate', type='lookup_rate')
def lookup_rate(
    product: str,
    *,
    tenure_months=None,
    amount_rupees=None,
    segment=None,
    as_of=None,
    store=None,
):
    cfg = get_settings()
    args = RateArgs(
        product=product,
        tenure_months=tenure_months,
        amount_rupees=amount_rupees,
        segment=segment,
        as_of=as_of,
    )
    if (
        product not in cfg.products["products"]
        or args.tenure_months
        and args.tenure_months > cfg.knowledge["retrieval"]["tenure_max_months"]
        or segment
        and segment not in cfg.products["segments"]
    ):
        return envelope("INVALID_ARGUMENT")
    store = store or Store()
    log.attrs(product=product, dims_given={name: value for name, value in (("tenure_months", tenure_months), ("amount_rupees", amount_rupees), ("segment", segment)) if value is not None})
    query = {
        "namespace": "bank",
        "owner_key": "bank",
        "product": product,
        "lifecycle": "active",
        "effective_date": {"$lte": (args.as_of or date.today()).isoformat()},
        "needs_review": False,
    }
    if tenure_months is not None:
        query["dims.tenure_months"] = tenure_months
    if segment is not None:
        query["dims.segment"] = segment
    rows = store.find("rate_rows", query, sort=[("effective_date", -1)])
    if amount_rupees is not None:
        rows = [
            row
            for row in rows
            if row["dims"].get("amount_min_rupees", 0)
            <= amount_rupees
            <= row["dims"].get("amount_max_rupees", amount_rupees)
        ]
    if not rows:
        return _not_listed(store, query, product, tenure_months, segment)
    missing = [
        field
        for field in cfg.products["products"][product]["dims"]
        if getattr(args, field, None) is None
        and len({row["dims"].get(field) for row in rows}) > 1
    ]
    if missing:
        # Rows that differ only by segment: the model and the rate step both get every segment's rate, built by code.
        listing = {"listing": rate_listing(product, rows)} if missing == ["segment"] and all("segment" in row["dims"] for row in rows) else {}
        return envelope(
            "NEEDS_MORE_INFO",
            {"missing": missing, **listing},
            cfg.knowledge["messages"]["missing_dimensions"].format(
                fields=", ".join(missing)
            ),
        )
    latest = rows[0]
    if (
        len(
            {
                str(row["values"])
                for row in rows
                if row["effective_date"] == latest["effective_date"]
            }
        )
        > 1
    ):
        return envelope(
            "NEEDS_MORE_INFO", {"missing": cfg.products["products"][product]["dims"]}
        )
    log.attrs(row_id=latest["row_id"])
    return envelope(
        "OK",
        {
            "rate": latest["values"],
            "dims": latest["dims"],
            "effective_date": latest["effective_date"],
            "source": latest["source"],
            "row": latest["raw"],
        },
        rate_statement(product, latest),
    )
