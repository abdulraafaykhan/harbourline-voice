"""File previews for the dashboard: the file the system worked on, how well it was read, and where a chunk came from.

Local demo with fake data. A customer upload is copied unchanged to data/obs_files/originals/{doc_id}/original.{ext} at upload time
(previews.customer_uploads = original) and kept for previews.customer_retention_days, separate from the session files that are deleted
at idle timeout. Bank documents are read from their own folder and never copied. The database holds metadata only (obs_documents, obs_previews);
every preview is rendered on demand from the stored original and cached on disk. Uploaded content is untrusted: nothing is rendered as
HTML and nothing is run (the only subprocess is LibreOffice converting a pptx, when it is installed and configured).
"""

import io
import json
import re
import shutil
import subprocess
from datetime import timedelta
from pathlib import Path

from app.config import ROOT, get_settings
from app.ingest.models import utcnow
from app.log import mask_text

DOC_ID = re.compile(r"doc_[0-9a-f]{24}")
PREVIEW_ID = re.compile(r"(doc_[0-9a-f]{24})-p(\d{1,5})")
VARIANTS = ("thumb", "page", "full")
IMAGE_TYPES = {"png", "jpg", "jpeg", "webp"}
MB = 1024 * 1024


class PreviewError(Exception):
    status = 400


class PreviewMissing(PreviewError):
    status = 404


class PreviewExpired(PreviewError):
    """The stored original is gone: past retention, evicted for space, or never kept because customer_uploads is off."""
    status = 410


class PreviewTooLarge(PreviewError):
    status = 413


def settings() -> dict:
    return get_settings().observability.previews


def root() -> Path:
    return (ROOT / settings()["files_dir"]).resolve()


def enabled() -> bool:
    return get_settings().observability.enabled


def _quiet(function):
    """A preview write never breaks an upload or a turn."""
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            from app import obs
            obs.writer._warn(exc)
            return None
    wrapper.__doc__ = function.__doc__
    return wrapper


# ---------------------------------------------------------------- originals

def original_target(doc_id: str, ext: str) -> Path:
    """Where a customer's original lives: originals/{doc_id}/original.{ext}, the extension kept so parsers can open it."""
    return root() / "originals" / doc_id / f"original.{ext}"


@_quiet
def keep_original(doc_id: str, path: Path, ext: str) -> str | None:
    """Copy an upload for previews. None when customer_uploads is off, the file is too big, or the copy failed."""
    cfg = settings()
    if not enabled() or cfg["customer_uploads"] != "original" or not DOC_ID.fullmatch(doc_id) or not re.fullmatch(r"[a-z0-9]{1,5}", ext):
        return None
    if path.stat().st_size > cfg["max_original_mb"] * MB:
        return None
    target = original_target(doc_id, ext)
    target.parent.mkdir(parents=True, exist_ok=True)
    # A new upload under an old id must not be shown through previews cached from the old file.
    _remove_dir("previews", doc_id)
    shutil.copyfile(path, target)
    return target.relative_to(root()).as_posix()


def original_path(row: dict) -> Path | None:
    """The stored original of a document row, looked up by its id; never a path from a request."""
    if row.get("owner") == "bank":
        for folder in settings()["bank_dirs"]:
            base = (ROOT / folder).resolve()
            path = (base / Path(row["name"]).name).resolve()
            if path.is_relative_to(base) and path.is_file():
                return path
        return None
    if not DOC_ID.fullmatch(row.get("doc_id", "")) or not re.fullmatch(r"[a-z0-9]{1,5}", row.get("type", "")):
        return None
    path = original_target(row["doc_id"], row["type"]).resolve()
    return path if path.is_relative_to(root()) and path.is_file() else None


def soffice() -> str | None:
    cfg = settings()
    if cfg["pptx_mode"] == "text":
        return None
    found = shutil.which("soffice")
    return found or next((path for path in cfg["soffice_paths"] if Path(path).is_file()), None)


def kind_of(file_type: str) -> str:
    """What a preview of this file type is: a rendered image, a table, or text."""
    if file_type in IMAGE_TYPES or file_type == "pdf" or (file_type == "pptx" and soffice()):
        return "image"
    return "table" if file_type in {"xlsx", "csv"} else "text"


# ---------------------------------------------------------------- document rows

def _text_of(element) -> str:
    if element.type == "table":
        content = element.content
        return mask_text("\n".join(" | ".join(row) for row in [content["columns"], *content["rows"]]))
    return mask_text(str(element.content))


def _normalized(points, size) -> list[float]:
    xs, ys = [point[0] for point in points], [point[1] for point in points]
    width, height = size
    return [round(min(max(value, 0), limit) / limit, 4) for value, limit in ((min(xs), width), (min(ys), height), (max(xs), width), (max(ys), height))]


def _ocr_item(row: dict) -> dict | None:
    """One OCR/VLM pass over an image, boxes normalised to 0..1 so they fit any rendering of the same image."""
    cfg = settings()
    result = row.get("result", {})
    if result.get("method") == "decorative" or not row.get("ocr", {}).get("ran"):
        return None
    blocks = row["ocr"].get("blocks", [])
    size = row["ocr"].get("size") or result.get("size") or [max([point[0] for block in blocks for point in block["bbox"]] or [1]), max([point[1] for block in blocks for point in block["bbox"]] or [1])]
    size = [max(1, size[0]), max(1, size[1])]
    fields = [{"field": item["field"], "ocr": item.get("ocr"), "vlm": item.get("vlm"), "match": item["match"], "resolved_by": item.get("resolved_by"),
               "box": _normalized([item["box"][:2], item["box"][2:]], size) if item.get("box") else None} for item in row.get("compare", {}).get("fields", [])]
    return {"extraction_id": row.get("extraction_id"), "embedded": row.get("bbox") is not None, "size": size, "method": result.get("method"), "classification": result.get("classification"),
            "confidence": result.get("confidence"), "flags": result.get("flags", []), "vlm_ran": bool(row.get("vlm", {}).get("ran")), "compare_status": row.get("compare", {}).get("status"),
            "blocks": [{"box": _normalized(block["bbox"], size), "text": block["text"], "conf": round(block["conf"], 4)} for block in blocks[: cfg["max_blocks"]]], "fields": fields}


def _summary(items: list[dict]) -> dict | None:
    blocks = [block for item in items for block in item["blocks"]]
    fields = [field for item in items for field in item["fields"]]
    count = lambda *names: sum(field["match"] in names for field in fields)
    return {"avg_confidence": round(sum(block["conf"] for block in blocks) / len(blocks), 4) if blocks else None, "blocks": len(blocks), "matched": count("match"), "mismatched": count("mismatch"),
            "ocr_only": count("ocr_only"), "vlm_only": count("vlm_only"), "method": items[0]["method"], "classification": items[0]["classification"], "images": len(items)} if items else None


def _page_list(file_type: str, document: dict, elements) -> list[dict]:
    """The units a viewer steps through: pages, slides or sheets; one entry for everything else."""
    cap = settings()["max_pages"]
    if file_type in {"pdf", "pptx"}:
        label, names = ("page" if file_type == "pdf" else "slide"), [None] * min(cap, max(1, document.get("pages_total") or 1))
    elif file_type in {"xlsx", "csv"}:
        names = list(dict.fromkeys(element.sheet for element in elements if element.sheet))[:cap] or [None]
        label = "sheet"
    else:
        label, names = ("page" if file_type in IMAGE_TYPES else "section"), [None]
    return [{"index": index, "label": label, "name": name} for index, name in enumerate(names)]


def build_row(document: dict, elements=(), extractions=()) -> dict:
    """The obs_documents row of an upload or a bank document. `elements` are the parsed elements with images already read; page text is
    masked exactly like trace text. `extractions` are the stored OCR/VLM rows of the document's images."""
    cfg = settings()
    owner = "bank" if document["owner_key"] == "bank" else "customer"
    file_type = document["mime"]
    elements = [element for element in elements if element.type != "image"]
    items: dict[int, list] = {}
    for extraction in extractions:
        item = _ocr_item(extraction)
        if item:
            items.setdefault(extraction.get("page") or 1, []).append(item)
    pages = _page_list(file_type, document, elements)
    for page in pages:
        number = page["index"] + 1
        if page["label"] == "sheet":
            mine = [element for element in elements if element.sheet == page["name"]]
        else:
            mine = elements if page["label"] == "section" else [element for element in elements if element.page == number]
        found = [] if page["label"] == "sheet" else items.get(number, [])
        flags = [entry["reason"] for entry in document.get("review_flags", []) if entry.get("page") == number and page["label"] in {"page", "slide"}]
        flags += [reason["code"] for reason in document.get("status_reason", []) if re.match(rf"page {number}\b", reason.get("where") or "") and page["label"] in {"page", "slide"}]
        page.update(text="\n".join(_text_of(element) for element in mine)[: cfg["page_text_chars"]], flags=list(dict.fromkeys(flags)), preview_id=f"{document['doc_id']}-p{page['index']}",
                    ocr_summary=_summary(found), ocr=found)
    created = document.get("created_at") or utcnow()
    state = document.get("processing_state", "queued")
    attachment = document.get("attachment") or {}
    has_copy = owner == "customer" and original_path({"doc_id": document["doc_id"], "type": file_type, "owner": owner}) is not None
    row = {"doc_id": document["doc_id"], "name": document["filename"], "type": file_type, "size": document.get("size_bytes"), "owner": owner,
           "session_id": document["owner_key"] if owner == "customer" else None, "status": attachment.get("status") or {"ready": "Ready", "partial": "Partial"}.get(state, state.replace("_", " ").title()),
           "status_reason": document.get("status_reason", []), "counts": {"pages": document.get("pages_total") or len(pages), "chunks": document.get("counts", {}).get("chunks", 0),
           "ocr_pages": document.get("counts", {}).get("ocr_pages", 0), "vlm_pages": document.get("counts", {}).get("vlm_pages", 0)}, "pages": pages,
           "preview": "bank" if owner == "bank" else "original" if has_copy else "off", "created_at": created,
           "expires_at": created + timedelta(days=cfg["customer_retention_days"]) if owner == "customer" else None}
    return row


@_quiet
def record_document(store, document: dict, elements=(), extractions=None) -> dict | None:
    """Write (or refresh) the obs_documents row. Called after parsing, and once at upload time with no elements."""
    if not enabled():
        return None
    if extractions is None:
        extractions = store.find("extractions", {"doc_id": document["doc_id"], "owner_key": document["owner_key"]})
    row = build_row(document, elements, extractions)
    store.put("obs_documents", {"doc_id": document["doc_id"]}, row)
    return row


@_quiet
def update_status(store, doc_id: str, status: str, reasons: list | None) -> None:
    if enabled():
        store.patch("obs_documents", {"doc_id": doc_id}, {"$set": {"status": status, **({"status_reason": reasons} if reasons is not None else {})}})


# ---------------------------------------------------------------- rendering

def _jpeg(image, quality: int) -> bytes:
    output = io.BytesIO()
    image.convert("RGB").save(output, format="JPEG", quality=quality, optimize=True)
    return output.getvalue()


def _width(variant: str) -> tuple[int, int]:
    cfg = settings()
    return {"thumb": (cfg["thumbnail_width"], cfg["thumbnail_quality"]), "page": (cfg["page_width"], cfg["page_quality"]), "full": (cfg["full_width"], cfg["page_quality"])}[variant]


def _render_pdf(path: Path, index: int, variant: str) -> tuple[bytes, int, int]:
    import pymupdf
    from PIL import Image

    width, quality = _width(variant)
    with pymupdf.open(path) as book:
        if index >= len(book):
            raise PreviewMissing()
        page = book[index]
        zoom = width / page.rect.width
        pixels = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return _jpeg(Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples), quality), pixels.width, pixels.height


def _render_image(path: Path, variant: str) -> tuple[bytes, int, int]:
    from PIL import Image

    width, quality = _width(variant)
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > width:
            image = image.resize((width, max(1, round(image.height * width / image.width))))
        return _jpeg(image, quality), image.width, image.height


def _slides_pdf(path: Path, doc_id: str) -> Path:
    """LibreOffice turns the deck into a PDF once; slides are then rendered from it like any PDF."""
    target = root() / "previews" / doc_id / "slides.pdf"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([soffice(), "--headless", "--convert-to", "pdf", "--outdir", str(target.parent), str(path)], check=True, timeout=settings()["soffice_timeout_seconds"], capture_output=True)
        (target.parent / f"{path.stem}.pdf").replace(target)
    return target


def _cap_lines(lines: list[str]) -> dict:
    cfg = settings()
    cut = lines[: cfg["text_line_cap"]]
    return {"lines": [line if len(line) <= cfg["text_line_chars"] else line[: cfg["text_line_chars"]] + "\u2026" for line in cut], "total_lines": len(lines), "truncated": len(lines) > len(cut)}


def _group(shape):
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for child in shape.shapes:
            yield from _group(child)
    else:
        yield shape


def _slide_text(path: Path, index: int) -> list[str]:
    """What a slide says when it cannot be drawn: title, text, tables, notes."""
    from pptx import Presentation

    slides = Presentation(path).slides
    if index >= len(slides):
        raise PreviewMissing()
    slide = slides[index]
    title = slide.shapes.title
    lines = [title.text, ""] if title is not None and title.text.strip() else []
    for top in slide.shapes:
        for shape in _group(top):
            if title is not None and shape.shape_id == title.shape_id:
                continue
            if shape.has_table:
                lines += [" | ".join(cell.text for cell in row.cells) for row in shape.table.rows]
            elif shape.has_text_frame and shape.text.strip():
                lines += shape.text.splitlines()
    notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
    return lines + (["", "Notes:", *notes.splitlines()] if notes.strip() else [])


def _dump(value, path: str, lines: list, spans: dict, depth=0, key=None, last=True) -> None:
    """Pretty-print JSON line by line, remembering which lines each JSON path covers."""
    from app.ingest.parsers import json_path

    start, pad, comma = len(lines) + 1, "  " * depth, "" if last else ","
    prefix = pad + (json.dumps(key, ensure_ascii=False) + ": " if isinstance(key, str) else "")
    pairs = list(value.items()) if isinstance(value, dict) else list(enumerate(value)) if isinstance(value, list) else None
    if pairs:
        lines.append(prefix + ("{" if isinstance(value, dict) else "["))
        for number, (child_key, child) in enumerate(pairs):
            _dump(child, json_path(path, child_key), lines, spans, depth + 1, child_key if isinstance(value, dict) else None, number == len(pairs) - 1)
        lines.append(pad + ("}" if isinstance(value, dict) else "]") + comma)
    else:
        lines.append(prefix + json.dumps(value, ensure_ascii=False) + comma)
    spans[path] = [start, len(lines)]


def _json_lines(path: Path) -> tuple[list[str], dict]:
    lines, spans = [], {}
    _dump(json.loads(path.read_text(encoding="utf-8-sig")), "$", lines, spans)
    return lines, spans


def json_lines(path: Path, json_path: str) -> list[int] | None:
    """The lines a JSON path covers in the pretty-printed preview."""
    return _json_lines(path)[1].get(json_path)


def _table(path: Path, name: str | None) -> dict:
    from app.ingest.parsers import parse_file

    cap = settings()["table_row_cap"]
    elements = [element for element in parse_file(path)[0] if element.type == "table" and (name is None or element.sheet == name)]
    if not elements:
        return {"kind": "table", "title": name, "columns": [], "rows": [], "total_rows": 0, "truncated": False}
    content = elements[0].content
    return {"kind": "table", "title": name, "columns": content["columns"], "rows": content["rows"][:cap], "total_rows": len(content["rows"]), "truncated": len(content["rows"]) > cap}


def _text(path: Path, file_type: str, index: int) -> dict:
    note = None
    if file_type == "json":
        lines = _json_lines(path)[0]
    elif file_type == "pptx":
        lines, note = _slide_text(path, index), "text_only"
    elif file_type in {"md", "txt"}:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    else:
        from app.ingest.parsers import parse_file

        lines = []
        for element in parse_file(path)[0]:
            if element.type == "text":
                lines += str(element.content).splitlines()
            elif element.type == "table":
                lines += [" | ".join(row) for row in [element.content["columns"], *element.content["rows"]]]
    return {"kind": "text", "note": note, **_cap_lines(lines)}


def _cached(doc_id: str, index: int, kind: str, variant: str) -> Path:
    name = f"{index}-{variant}.jpg" if kind == "image" else f"{index}.json"
    return root() / "previews" / doc_id / name


def get_preview(store, preview_id: str, variant: str = "page"):
    """('image', jpeg bytes) or ('table'|'text', dict) for a preview id, rendered from the stored original and cached on disk."""
    found = PREVIEW_ID.fullmatch(preview_id or "")
    if not found or variant not in VARIANTS:
        raise PreviewMissing()
    doc_id, index = found[1], int(found[2])
    row = store.one("obs_documents", {"doc_id": doc_id})
    page = next((item for item in (row or {}).get("pages", []) if item["index"] == index), None)
    if page is None:
        raise PreviewMissing()
    source = original_path(row)
    if source is None:
        if row["owner"] == "bank":
            raise PreviewMissing()
        raise PreviewExpired("off" if row.get("preview") == "off" else "expired")
    file_type, kind = row["type"], kind_of(row["type"])
    target = _cached(doc_id, index, kind, variant)
    width = height = None
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        if kind == "image":
            if file_type in IMAGE_TYPES:
                body, width, height = _render_image(source, variant)
            else:
                body, width, height = _render_pdf(source if file_type == "pdf" else _slides_pdf(source, doc_id), index, variant)
        else:
            payload = _table(source, page.get("name")) if kind == "table" else _text(source, file_type, index)
            body = json.dumps(payload, ensure_ascii=False).encode()
        target.write_bytes(body)
        _remember(store, doc_id, index, kind, variant, target, width, height, row)
    if target.stat().st_size > settings()["max_response_mb"] * MB:
        raise PreviewTooLarge()
    body = target.read_bytes()
    return ("image", body) if kind == "image" else (kind, json.loads(body))


@_quiet
def _remember(store, doc_id, index, kind, variant, target, width, height, row) -> None:
    preview_id = f"{doc_id}-p{index}"
    existing = store.one("obs_previews", {"preview_id": preview_id}) or {}
    files = {**existing.get("files", {}), variant: target.relative_to(root()).as_posix()}
    store.put("obs_previews", {"preview_id": preview_id}, {"preview_id": preview_id, "doc_id": doc_id, "index": index, "kind": kind, "path": files.get("page") or files[variant], "files": files,
                                                           "width": width or existing.get("width"), "height": height or existing.get("height"), "created_at": existing.get("created_at") or utcnow(), "expires_at": row.get("expires_at")})


def highlight_rects(row: dict, index: int, text: str) -> list[list[float]]:
    """Where a chunk's text sits on a rendered PDF page, as boxes normalised to 0..1; empty when it cannot be found."""
    cfg = settings()
    source = original_path(row)
    if source is None or row["type"] != "pdf":
        return []
    import pymupdf

    rects = []
    with pymupdf.open(source) as book:
        if index >= len(book):
            return []
        page = book[index]
        lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= cfg["highlight_min_chars"]][: cfg["highlight_lines"]]
        for line in lines:
            for rect in page.search_for(line[:120]):
                rects.append([round(rect.x0 / page.rect.width, 4), round(rect.y0 / page.rect.height, 4), round(rect.x1 / page.rect.width, 4), round(rect.y1 / page.rect.height, 4)])
    return rects


# ---------------------------------------------------------------- cleanup

def total_bytes() -> int:
    return sum(path.stat().st_size for path in root().rglob("*") if path.is_file()) if root().exists() else 0


def _remove_dir(*parts: str) -> int:
    folder = root().joinpath(*parts).resolve()
    if not folder.is_relative_to(root()) or folder == root() or not folder.exists():
        return 0
    count = sum(path.is_file() for path in folder.rglob("*"))
    shutil.rmtree(folder, ignore_errors=True)
    return count


def _drop_preview(store, row: dict) -> int:
    removed = 0
    for relative in row.get("files", {}).values():
        path = (root() / relative).resolve()
        if path.is_relative_to(root()) and path.is_file():
            path.unlink()
            removed += 1
    store.delete("obs_previews", {"preview_id": row["preview_id"]})
    return removed


def _drop_document(store, row: dict) -> int:
    """Delete a customer document's original and every cached preview; the row stays and reads "preview expired"."""
    doc_id = row["doc_id"]
    if not DOC_ID.fullmatch(doc_id):
        return 0
    removed = _remove_dir("originals", doc_id) + _remove_dir("previews", doc_id)
    store.delete("obs_previews", {"doc_id": doc_id})
    store.patch("obs_documents", {"doc_id": doc_id}, {"$set": {"preview": "expired"}})
    return removed


def cleanup(store, now=None) -> dict:
    """Delete expired customer originals and previews together with their rows, then evict oldest-first while over max_total_mb."""
    cfg, now = settings(), now or utcnow()
    counts = {"files": 0, "previews": 0, "documents": 0, "evicted": 0}
    for row in store.find("obs_documents", {"owner": "customer", "preview": {"$ne": "expired"}, "expires_at": {"$lte": now}}):
        counts["files"] += _drop_document(store, row)
        counts["documents"] += 1
    for row in store.find("obs_previews", {"expires_at": {"$lte": now}}):
        counts["files"] += _drop_preview(store, row)
        counts["previews"] += 1
    # The document row itself lives as long as the traces that link to it.
    old = now - timedelta(days=get_settings().observability.retention_days)
    counts["documents"] += store.delete("obs_documents", {"owner": "customer", "created_at": {"$lte": old}})
    limit = cfg["max_total_mb"] * MB
    while total_bytes() > limit:
        cached = store.find("obs_previews", {}, sort=[("created_at", 1)], limit=1)
        if cached:
            counts["files"] += _drop_preview(store, cached[0])
        else:
            oldest = store.find("obs_documents", {"owner": "customer", "preview": "original"}, sort=[("created_at", 1)], limit=1)
            if not oldest:
                break
            counts["files"] += _drop_document(store, oldest[0])
        counts["evicted"] += 1
    return counts
