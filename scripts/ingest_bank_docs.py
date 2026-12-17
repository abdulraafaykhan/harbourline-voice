"""Ingest once by hash; resume incomplete jobs and pending embeddings."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.progress import track

from app import obs, previews
from app.config import ROOT
from app.ingest.store import close_db
from app.ingest.chunking import chunk_elements
from app.ingest.facts import ingest_facts
from app.ingest.models import DocumentMeta, digest
from app.ingest.parsers import parse_file
from app.ingest.pipeline import Pipeline, image_elements
from app.ingest.store import Store
from app.log import log


def sync_tags(store, doc_id, entry):
    """Apply product/doc_type edits from the manifest to an already ingested document and its chunks and sections."""
    tags = {key: entry[key] for key in ("product", "doc_type")}
    for name, query in (("documents", {"doc_id": doc_id}), ("chunks", {"doc_id": doc_id}), ("sections", {"doc_id": doc_id})):
        for row in store.find(name, query):
            if any(row.get(key) != value for key, value in tags.items()):
                store.patch(name, {key: row[key] for key in (("doc_id",) if name == "documents" else ("chunk_id",) if name == "chunks" else ("section_id",))}, {"$set": tags})


def ingest_bank_docs(*, defer_embeddings=False):
    folder = ROOT / "data/bank_docs"
    entries = json.loads((folder / "manifest.json").read_text())
    pipeline = Pipeline()
    results, paused = [], False
    for entry in track(entries, description="Bank document ingestion"):
        path = folder / entry["filename"]
        result = pipeline.ingest(
            path, DocumentMeta.model_validate(entry), defer_embeddings=defer_embeddings
        )
        sync_tags(pipeline.store, result["doc_id"], entry)
        results.append(
            {
                "filename": path.name,
                "doc_id": result["doc_id"],
                "state": result["processing_state"],
                "skipped": result.get("skipped", False),
            }
        )
        log.step("INGEST", "document progress", **results[-1])
        if result.get("paused_quota"):
            paused = True
            break
    if not paused:
        # Generated once here from config/flows/*.yaml, never per chat session.
        facts = ingest_facts(pipeline, defer_embeddings=defer_embeddings)
        results.append({"filename": "facts (generated)", "doc_id": facts["doc_id"], "state": facts["processing_state"], "skipped": facts.get("skipped", False)})
        log.step("INGEST", "document progress", **results[-1])
    (ROOT / "data/bank_docs/ingest_report.json").write_text(
        json.dumps(results, indent=2)
    )
    return results


def relocate(store=None):
    """Give chunks and sections ingested before locations existed their location, and write the obs_documents rows. Nothing is re-embedded:
    each file is parsed again, its images are taken from the stored extractions, and the chunker (whose ids depend only on the text) says where
    every chunk came from. A document whose chunks cannot all be matched keeps the location derived from its page and section."""
    store = store or Store()
    folder = ROOT / "data/bank_docs"
    paths = [folder / entry["filename"] for entry in json.loads((folder / "manifest.json").read_text())]
    paths += [path for path in [ROOT / "data/generated/facts.md"] if path.exists()]
    report = []
    for path in paths:
        document = store.one("documents", {"file_hash": digest(path.read_bytes()), "owner_key": "bank"})
        if not document:
            report.append({"filename": path.name, "state": "not ingested"})
            continue
        elements, _, _ = parse_file(path)
        resolved = []
        for element in elements:
            if element.type != "image":
                resolved.append(element)
                continue
            read = store.one("extractions", {"doc_id": document["doc_id"], "owner_key": "bank", "page": element.page, "bbox": element.bbox})
            resolved.extend(image_elements(element, read["result"]) if read else [])
        sections, chunks = chunk_elements(resolved, document)
        matched = 0
        for name, key, rows in (("chunks", "chunk_id", chunks), ("sections", "section_id", sections)):
            for row in rows:
                done = store.patch(name, {key: row[key]}, {"$set": {"location": row["location"]}})
                matched += done.matched_count if name == "chunks" else 0
        # What could not be matched (a picture whose stored extraction is gone) gets the page or slide it is on.
        derived = 0
        for name, key, page_key in (("chunks", "chunk_id", "page"), ("sections", "section_id", "page_start")):
            for row in store.find(name, {"doc_id": document["doc_id"], "location": {"$exists": False}}, projection={key: 1, page_key: 1}):
                number = row.get(page_key) or 1
                place = {"kind": "slide", "slide": number} if document["mime"] == "pptx" else {"kind": "page", "page": number}
                store.patch(name, {key: row[key]}, {"$set": {"location": place}})
                derived += name == "chunks"
        previews.record_document(store, document, resolved)
        report.append({"filename": path.name, "chunks": store.count("chunks", {"doc_id": document["doc_id"]}), "located_exactly": matched, "located_by_page": derived})
        log.step("INGEST", "locations added", **report[-1])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--defer-embeddings", action="store_true")
    parser.add_argument("--relocate", action="store_true", help="add locations to already ingested chunks and write the dashboard document rows; re-embeds nothing")
    options = parser.parse_args()
    try:
        # One script trace per run (docs/08 section 1); the queue is drained before the Mongo client closes.
        with log.request("script:relocate_bank_docs" if options.relocate else "script:ingest_bank_docs"):
            if options.relocate:
                print(json.dumps(relocate(), indent=2))
            else:
                ingest_bank_docs(defer_embeddings=options.defer_embeddings)
    finally:
        obs.writer.flush()
        close_db()
