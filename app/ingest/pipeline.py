"""Resumable ingestion shared by bank scripts and upload processing."""

import base64
import json
import re
from datetime import timedelta
from pathlib import Path

from app import previews
from app.config import ROOT, get_settings
from app.ingest.chunking import chunk_elements, rate_records
from app.ingest.embeddings import Embeddings
from app.ingest.images import ImageCascade
from app.ingest.models import DocumentMeta, Element, digest, utcnow
from app.ingest.parsers import parse_file
from app.ingest.store import Store
from app.ingest.validation import validate_file
from app.llm import QuotaExceeded, FakeLLM
from app.log import log
from app.reasons import upload_reason


def image_notes(flags):
    """Plain-words notes about images inside a file: one per distinct problem, naming the field or table cell, never a generic "readings disagree"."""
    messages, notes = get_settings().knowledge["messages"], []
    for flag in flags:
        kind, _, detail = flag["reason"].partition(":")
        cell = re.fullmatch(r"(\d+):(\d+)", detail)
        if cell and kind in {"numeric_disagreement", "unreadable_cell"}:
            key = "cell_mismatch" if kind == "numeric_disagreement" else "cell_unreadable"
        elif kind in {"field_mismatch", "numeric_disagreement"}:
            key = "field_mismatch"
        else:
            key = {"unreadable_field": "field_unreadable", "truncated": "cut_off", "unreadable_image": "image_unreadable", "vlm_only": "vlm_only", "vlm_page_limit": "vlm_limit"}.get(kind, "check_value")
        field = detail.strip(".").removesuffix(".value").replace("_", " ").replace(".", " / ")
        notes.append(messages[key].format(page=flag["page"], field=field, row=int(cell[1]) + 1 if cell else "", col=int(cell[2]) + 1 if cell else ""))
    notes = list(dict.fromkeys(notes))
    shown = get_settings().knowledge["retrieval"]["max_notes"]
    return notes if len(notes) <= shown else [*notes[:shown], messages["notes_more"].format(count=len(notes) - shown)]


def image_elements(element, result):
    """The table or text elements an image becomes once it has been read; nothing when it held no readable text."""
    structured = result.get("structured")
    common = {
        "page": element.page,
        "section": element.section,
        "bbox": element.bbox,
        "source_method": result["method"],
        "confidence": result["confidence"],
        "needs_review": result["needs_review"],
        "flags": result["flags"],
        "extraction_id": result.get('extraction_id'),
    }
    if structured and isinstance(structured.get("rows"), list):
        found = [Element(type="table", content=structured, **common)]
        if structured.get("notes"):
            found.append(Element(type="text", content="\n".join(structured["notes"]), **common))
        return found
    if result["text"] and "unreadable_image" not in result["flags"]:
        return [Element(type="text", content=result["text"], **common)]
    return []


def describe(detail):
    cell = re.fullmatch(r"(\d+):(\d+)", detail)
    if cell:
        return f"row {int(cell[1]) + 1}, column {int(cell[2]) + 1}"
    return detail.strip(".").removesuffix(".value").replace("_", " ").replace(".", " / ")


def status_reasons(page, result):
    """status_reason entries for one image: why the image reader failed and what its review flags mean. Flags of one kind on a page are grouped."""
    cfg = get_settings()
    where, found, grouped = f"page {page}", [], {}
    if result.get("failure"):
        found.append(upload_reason(result["failure"], where))
    for flag in result["flags"]:
        kind, _, detail = flag.partition(":")
        code = cfg.reasons["flag_codes"].get(kind)
        # A failed reader already explains an unreadable image.
        if code and not (code == "unreadable_image" and result.get("failure")):
            grouped.setdefault(code, []).append(describe(detail) if detail else "")
    for code, details in grouped.items():
        details = [detail for detail in details if detail]
        found.append(upload_reason(code, where + (f", {details[0]}" if len(details) == 1 else f", {len(details)} values" if details else "")))
    if result.get("method") == "ocr" and 0 < result.get("confidence", 1) < cfg.ocr["min_confidence"] and result.get("classification") != "decorative":
        found.append(upload_reason("ocr_low_confidence", where))
    return found


class Pipeline:
    def __init__(self, store=None, *, images=None, embeddings=None):
        self.store = store or Store()
        self.images = images or ImageCascade(self.store)
        self.embeddings = embeddings or Embeddings(self.store)

    def save_job(self, document, job):
        document['job'] = job
        self.store.patch('documents', {'doc_id': document['doc_id']}, {'$set': {'job': job}})

    def ingest(
        self,
        path: Path,
        meta: DocumentMeta,
        *,
        owner_key="bank",
        defer_embeddings=False,
    ):
        cfg = get_settings()
        customer = owner_key != "bank"
        with log.span("INGEST", "validate", type="ingest_stage", stage="validate", bytes=path.stat().st_size):
            ext = validate_file(path, customer=customer)
        file_hash = digest(path.read_bytes())
        identity = {"file_hash": file_hash, "owner_key": owner_key}
        document = self.store.one("documents", identity)
        if document and document["processing_state"] in {"ready", "partial"}:
            if not defer_embeddings and document.get("embedding_state") != "ready":
                try:
                    self.embed_document(document["doc_id"])
                except QuotaExceeded:
                    return {**document, "paused_quota": True}
            log.step("INGEST", "unchanged document skipped", doc=document["doc_id"])
            return {**document, "skipped": True}
        if document is None:
            doc_id = "doc_" + digest(f"{owner_key}|{file_hash}")[:24]
            document = {
                **meta.model_dump(),
                **identity,
                "doc_id": doc_id,
                "namespace": "user" if customer else "bank",
                "filename": path.name,
                "mime": ext,
                "size_bytes": path.stat().st_size,
                "storage_path": str(path.resolve()),
                "processing_state": "queued",
                "created_at": utcnow(),
                "counts": {},
                "review_flags": [],
            }
            if customer:
                document["expires_at"] = utcnow() + timedelta(
                    hours=cfg.uploads["expiry_hours"]
                )
            self.store.put("documents", identity, document)
        job = document.get('job') or {
            "state": "queued",
            "stage": "parse",
            "cursor": 0,
            "attempts": 0,
            "chunks_total": 0,
            "chunks_done": 0,
            "last_error": None,
        }
        job.update(state="running", attempts=job["attempts"] + 1, updated_at=utcnow())
        self.save_job(document, job)
        checkpoint = ROOT / "data/ingest" / f"{document['doc_id']}.json"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        try:
            if job["stage"] == "parse":
                if checkpoint.exists():
                    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                    elements = [
                        Element.model_validate(value) for value in saved["elements"]
                    ]
                    total, processed = saved["total"], saved["processed"]
                else:
                    with log.span("INGEST", "parse", type="ingest_stage", stage="parse", doc=document["doc_id"]) as stage:
                        elements, total, processed = parse_file(path, customer=customer)
                        stage.update(pages=total, pages_processed=processed, elements=len(elements), images=sum(element.type == "image" for element in elements))
                    checkpoint.write_text(
                        json.dumps(
                            {
                                "elements": [value.model_dump() for value in elements],
                                "total": total,
                                "processed": processed,
                                "expires_at": document.get("expires_at").isoformat()
                                if document.get("expires_at")
                                else None,
                            }
                        ),
                        encoding="utf-8",
                    )
                resolved, vlm_pages, ocr_pages = [], 0, 0

                def budget():
                    nonlocal vlm_pages
                    if customer:
                        if vlm_pages >= cfg.uploads["vlm_pages_per_file"]:
                            return False
                        if not self.store.reserve(
                            owner_key,
                            "vlm_pages_used",
                            1,
                            cfg.uploads["vlm_pages_per_session"],
                        ):
                            return False
                    vlm_pages += 1
                    return True

                flags, unreadable_pages, found = [], set(), []
                for element in elements:
                    if element.type != "image":
                        resolved.append(element)
                        continue
                    embedded = bool(element.content.get("embedded"))
                    with log.span("INGEST", "image", type="ingest_stage", stage="image", doc=document["doc_id"], page=element.page, embedded=embedded):
                        result = self.images.extract(
                            base64.b64decode(element.content["base64"]),
                            owner_key,
                            mode="online" if customer else "ingest",
                            budget=budget,
                            doc_id=document['doc_id'], filename=document['filename'], page=element.page,
                            bbox=element.bbox, namespace=document['namespace'], embedded=embedded,
                        )
                    if result.get("needs_retry"):
                        # Keep the parse checkpoint so a resume only retries failed crops.
                        document["status_reason"] = [upload_reason(result.get("failure") or "vlm_error", f"page {element.page}")]
                        document.update(processing_state="needs_retry", retry_after=utcnow() + timedelta(seconds=cfg.knowledge["images"]["retry_cooldown_seconds"]))
                        self.store.put("documents", identity, document)
                        job.update(state="needs_retry", stage="parse", updated_at=utcnow())
                        self.save_job(document, job)
                        return document
                    ocr_pages += result["method"] != "decorative"
                    found.extend(status_reasons(element.page, result))
                    flags.extend(
                        {"page": element.page, "reason": flag}
                        for flag in result["flags"]
                    )
                    # A page that is only a picture and could not be read is missing text; a problem with a picture inside a page of text is not.
                    if not embedded and "unreadable_image" in result["flags"]:
                        unreadable_pages.add(element.page)
                    resolved.extend(image_elements(element, result))
                document.update(
                    pages_total=total,
                    pages_processed=processed,
                    review_flags=flags,
                    warnings=[],
                    counts={"ocr_pages": ocr_pages, "vlm_pages": vlm_pages},
                )
                # "Partial" means some of the file's text is missing; image notes never change the status.
                incomplete = []
                if processed < total:
                    incomplete.append(cfg.knowledge["messages"]["partial"].format(done=processed, total=total))
                if unreadable_pages:
                    incomplete.append(cfg.knowledge["messages"]["unreadable_pages"].format(count=len(unreadable_pages), total=total))
                notes = image_notes([flag for flag in flags if not (flag["reason"] == "unreadable_image" and flag["page"] in unreadable_pages)])
                log.step('INGEST', 'stage', doc=document['doc_id'], stage='chunk')
                with log.span('CHUNK', 'build chunks', type='ingest_stage', stage='chunk', doc=document['doc_id']) as stage:
                    sections, chunks = chunk_elements(resolved, document)
                    stage.update(chunks=len(chunks), sections=len(sections))
                    for extraction_id in dict.fromkeys(row.get('extraction_id') for row in chunks if row.get('extraction_id')):
                        extracted = self.store.one('extractions', {'extraction_id': extraction_id}) or {}
                        log.step('CHUNK', 'extraction provenance', extraction=extraction_id, source=extracted.get('selected_source'), why=extracted.get('selected_reason', 'image cascade result'), flags=extracted.get('flags', []))
                if customer:
                    session = (
                        self.store.one("sessions", {"session_id": owner_key}) or {}
                    )
                    used = session.get("counters", {}).get("embed_chunks_used", 0)
                    available = min(
                        cfg.uploads["chunks_per_file"],
                        cfg.uploads["chunks_per_session"] - used,
                        cfg.uploads["user_chunks_total"]
                        - self.store.count("chunks", {"namespace": "user"}),
                    )
                    if len(chunks) > available:
                        chunks = chunks[: max(0, available)]
                        incomplete.append(cfg.knowledge["messages"]["chunks_partial"])
                        found.append(upload_reason("chunk_limit", f"{len(chunks)} chunks"))
                    # Reserve only new chunks; resume overwrites deterministic identities.
                    new_chunks = len(chunks) - self.store.count(
                        "chunks", {"doc_id": document["doc_id"]}
                    )
                    if new_chunks > 0 and not self.store.reserve(
                        owner_key,
                        "embed_chunks_used",
                        new_chunks,
                        cfg.uploads["chunks_per_session"],
                    ):
                        raise QuotaExceeded("Session chunk allowance exhausted")
                tables_count = 0
                with log.span("INGEST", "store", type="ingest_stage", stage="store", doc=document["doc_id"]) as stage:
                    # Each kind is written in batches (not one request per row); a chunk also gets its BM25 vector here, its dense one when embedded.
                    self.store.put_many("sections", "section_id", sections)
                    self.store.put_many("chunks", "chunk_id", [{**chunk, "created_at": utcnow()} for chunk in chunks])
                    all_tables, all_rows = [], []
                    for element in resolved:
                        tables, rows = rate_records(element, document)
                        all_tables += tables
                        all_rows += rows
                    self.store.put_many("rate_tables", "table_id", all_tables)
                    self.store.put_many("rate_rows", "row_id", all_rows)
                    tables_count += len(all_tables)
                    # The reasons a file is Partial were only on the document row, which is deleted with the session; keep them on the trace.
                    stage.update(sections=len(sections), chunks=len(chunks), tables=tables_count, partial_reasons=incomplete, unreadable_pages=sorted(unreadable_pages))
                document["counts"].update(chunks=len(chunks), tables=tables_count)
                document["embedding_state"] = "pending"
                document["warnings"] = [*incomplete, *notes]
                if processed < total:
                    found.append(upload_reason("page_limit", f"{processed} of {total} pages"))
                found.extend(upload_reason("page_unreadable", f"page {page}") for page in sorted(unreadable_pages))
                # A page that is only an unreadable picture is reported once, as an unreadable page.
                found = [item for item in found if not (item["code"] == "unreadable_image" and item["where"] in {f"page {page}" for page in unreadable_pages})]
                document["status_reason"] = list({(item["code"], item["where"]): item for item in found}.values())
                document["processing_state"] = "partial" if incomplete else "ready"
                self.store.put("documents", identity, document)
                previews.record_document(self.store, document, resolved)
                job.update(
                    stage="embed", cursor=0, chunks_total=len(chunks), chunks_done=0
                )
                self.save_job(document, job)
            if defer_embeddings:
                job.update(state="queued", updated_at=utcnow())
                self.save_job(document, job)
                return document
            self.embed_document(document["doc_id"])
            return self.store.one("documents", {"doc_id": document["doc_id"]})
        except QuotaExceeded:
            job.update(state="paused_quota", updated_at=utcnow())
            self.save_job(document, job)
            log.step(
                "INGEST", "paused quota", doc=document["doc_id"], stage=job["stage"]
            )
            return {**document, "processing_state": "queued", "paused_quota": True}
        except Exception as exc:
            job.update(
                state="failed", last_error=type(exc).__name__, updated_at=utcnow()
            )
            self.save_job(document, job)
            raise

    def embed_document(self, doc_id: str):
        document = self.store.one("documents", {"doc_id": doc_id})
        if not document:
            raise ValueError("Unknown document")
        if document.get("processing_state") == "needs_retry":
            log.step("INGEST", "image retry required before completing job", doc=doc_id)
            return
        job = document.get('job')
        missing = self.store.find(
            "chunks", {"doc_id": doc_id, "embedding": {"$exists": False}}
        )
        size = get_settings().knowledge["embedding"]["batch_size"]
        try:
            for start in range(0, len(missing), size):
                batch = missing[start : start + size]
                with log.span('EMBED', 'embed chunks', type='ingest_stage', stage='embed', doc=doc_id, count=len(batch)):
                    vectors = self.embeddings.embed(
                        [row["text"] for row in batch], upload=document["namespace"] == "user")
                # The whole batch at once: its dense vectors in one request, the shared fields in another.
                self.store.set_embeddings(
                    [row["chunk_id"] for row in batch], vectors,
                    {'embedding_dims': len(vectors[0]), 'embedding_model': ('fake|' if isinstance(getattr(self.embeddings, 'llm', None), FakeLLM) else '') + get_settings().models.embed})
                if job:
                    job.update(
                        stage="embed",
                        cursor=job.get("cursor", 0) + len(batch),
                        chunks_done=job.get("chunks_done", 0) + len(batch),
                        updated_at=utcnow(),
                    )
                    self.save_job(document, job)
                log.step(
                    "INGEST",
                    "embedding progress",
                    doc=doc_id,
                    chunks_done=job.get("chunks_done", 0) if job else len(batch),
                    chunks_total=document["counts"]["chunks"],
                )
        except QuotaExceeded:
            if job:
                job.update(state="paused_quota", updated_at=utcnow())
                self.save_job(document, job)
            raise
        self.store.patch(
            "documents", {"doc_id": doc_id}, {"$set": {"embedding_state": "ready"}}
        )
        if job:
            job.update(state="done", stage="store", updated_at=utcnow())
            self.save_job(document, job)
