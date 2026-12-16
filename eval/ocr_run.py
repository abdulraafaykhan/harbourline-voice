"""python -m eval.ocr_run --ocr-only | --cascade  [--limit N] [--dry-run]

Scores the OCR gold set (eval/ocr/truth.json and images/, made by scripts/eval_make_slips.py) with the app's own field comparison. No judge model.
  --ocr-only  RapidOCR alone on every image (or the first N with --limit). Free and local.
  --cascade   the full pipeline (OCR, vision model, re-read) on a balanced N images (default ocr.default_limit), then OCR alone on the same
              images, so the two are compared like for like. It reads the remaining vision quota first and stops cleanly when it runs low:
              the rest are stored as skipped_quota.
Results go to eval_ocr_results in the shared database (stored as eval_ocr_results).
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol
from uuid import uuid4

from eval import ocr_eval
from eval.config import EVAL_PREFIX, ROOT, EvalConfig, load_eval_config
from eval.runner import EvalError, assert_eval_prefix


def load_truth(path: Path) -> dict:
    try:
        truth = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise EvalError(f"no gold set at {path}; run scripts/eval_make_slips.py first") from None
    return truth


def ordered_images(truth: dict) -> list[str]:
    """Every image, balanced: each round takes one image per degradation (a different slip for each), so any prefix covers all kinds evenly."""
    degradations, slips = truth["meta"]["degradations"], sorted(truth["slips"])
    by_pair = {(info["slip"], info["degradation"]): name for name, info in truth["images"].items()}
    ordered = []
    for round_ in range(len(slips)):
        for index, degradation in enumerate(degradations):
            name = by_pair.get((slips[(round_ + 3 * index) % len(slips)], degradation))
            if name and name not in ordered:
                ordered.append(name)
    return ordered + sorted(set(truth["images"]) - set(ordered))


def select_images(truth: dict, *, cascade: bool, limit: int | None, default_limit: int) -> list[str]:
    names = ordered_images(truth) if cascade else sorted(truth["images"])
    cap = limit if limit is not None else default_limit if cascade else None
    return names[:cap] if cap else names


def vlm_estimate(count: int, reread_asks: int) -> tuple[int, int]:
    """(expected, worst case) vision calls: one read per image, plus up to `reread_asks` single-field questions when a value disagrees."""
    return count, count * (1 + reread_asks)


# ---------------------------------------------------------------- storing

class OcrResults(Protocol):
    def save(self, doc: dict) -> None: ...


class MongoOcrResults:
    def __init__(self):
        from app.db import collection
        self.collection = collection("eval_ocr_results")
        self.collection.create_index([("run_id", 1), ("type", 1), ("mode", 1)])

    def save(self, doc: dict) -> None:
        self.collection.insert_one(doc)


def image_doc(run_id: str, mode: str, name: str, truth: dict, **fields) -> dict:
    info = truth["images"][name]
    return {"type": "image", "run_id": run_id, "mode": mode, "image": name, "slip": info["slip"], "degradation": info["degradation"], "created_at": datetime.now(timezone.utc), **fields}


# ---------------------------------------------------------------- running

class Extractor(Protocol):
    def extract(self, path: Path) -> tuple[dict, int]: ...


def run_extractor(extractor: Extractor, names: list[str], truth: dict, images_dir: Path, run_id: str, mode: str, store: OcrResults) -> list[dict]:
    docs = []
    for name in names:
        try:
            extraction, used = extractor.extract(images_dir / name)
            fields = ocr_eval.score_image(truth["slips"][truth["images"][name]["slip"]], extraction, truth["meta"]["types"])
            doc = image_doc(run_id, mode, name, truth, status="done", fields=fields, image_flags=extraction["image_flags"], method=extraction.get("method"), vlm_calls=used)
        except Exception as exc:
            # Only the class name is stored; an error message could carry request data.
            doc = image_doc(run_id, mode, name, truth, status="error", error=type(exc).__name__, fields={}, vlm_calls=0)
        store.save(doc)
        docs.append(doc)
    return docs


def run_cascade(extractor: Extractor, names: list[str], truth: dict, images_dir: Path, run_id: str, store: OcrResults, *,
                vlm_left: Callable[[], int], reserve: int, per_image: int, quota_error: str = "QuotaExceeded") -> list[dict]:
    """The cascade over `names`, one image at a time. Before each image the remaining quota (less the reserve) must cover a worst-case read;
    when it does not, or the provider reports the budget gone, this and every later image is stored as skipped_quota."""
    docs = []
    for position, name in enumerate(names):
        if vlm_left() - reserve < per_image:
            docs += skip(names[position:], truth, run_id, store)
            break
        doc = run_extractor(extractor, [name], truth, images_dir, run_id, "cascade", _Unsaved())[0]
        if doc["status"] == "error" and doc.get("error") == quota_error:
            docs += skip(names[position:], truth, run_id, store)
            break
        store.save(doc)
        docs.append(doc)
    return docs


class _Unsaved:
    """run_extractor saves what it makes; the cascade loop decides first whether an image counts, so it saves for itself."""

    def save(self, doc: dict) -> None:
        pass


def skip(names: list[str], truth: dict, run_id: str, store: OcrResults) -> list[dict]:
    docs = [image_doc(run_id, "cascade", name, truth, status="skipped_quota", fields={}, vlm_calls=0) for name in names]
    for doc in docs:
        store.save(doc)
    return docs


def new_run_id() -> str:
    return f"ocr_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"


# ---------------------------------------------------------------- command line

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.ocr_run", description=__doc__.splitlines()[0])
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument("--ocr-only", action="store_true", help="RapidOCR alone on all images (free, local)")
    pick.add_argument("--cascade", action="store_true", help="the full pipeline (uses vision quota)")
    parser.add_argument("--limit", type=int, help="images to run; the cascade defaults to ocr.default_limit")
    parser.add_argument("--dry-run", action="store_true", help="select and estimate; read nothing")
    return parser


def summary_lines(run_id: str, by_mode: dict[str, dict]) -> list[str]:
    lines = [f"OCR run {run_id}"] + ocr_eval.table_lines(by_mode)
    for mode, found in by_mode.items():
        overall = found["overall"]
        lines.append(f"{mode}: {found['images']} images, {overall['fields']} fields, accuracy {ocr_eval.percent(overall['accuracy']).strip()}%, "
                     f"silent wrong {overall['silent_wrong']}, caught {overall['buckets']['wrong_caught']}, missing {overall['buckets']['missing']}, "
                     f"flag precision {ocr_eval.percent(overall['flag_precision']).strip()}%, recall {ocr_eval.percent(overall['flag_recall']).strip()}%"
                     + (f", VLM calls used {found['vlm_calls']}, skipped for quota {found['skipped_quota']}" if mode == "Cascade" else ""))
    return lines


def execute(options, cfg: EvalConfig, truth: dict, names: list[str]) -> int:
    from app.config import get_settings
    from app.db import close_db, collection, normal_indexes
    from app.ingest.store import Store
    from app.llm import QuotaGuard
    from eval import live
    try:
        live.use_eval_db()
        for name in ("quota_usage", "extractions"):
            for keys, index_options in normal_indexes()[name]:
                collection(name).create_index(keys, **index_options)
        types, images_dir, run_id = truth["meta"]["types"], ROOT / cfg.ocr.images_dir, new_run_id()
        store = MongoOcrResults()
        quota = QuotaGuard()
        started, before = datetime.now(timezone.utc), quota.remaining()["vlm"]
        if options.cascade:
            asks = get_settings().knowledge["images"]["reread"]["vlm_single_max"]
            print(f"Remaining vision calls today in the eval counter: {before}; {cfg.ocr.vlm_reserve} are kept unused.")
            cascade = ocr_eval.Cascade(Store(), types, owner_key=cfg.ocr.owner_key, mode=cfg.ocr.mode, quota=quota)
            cascade_docs = run_cascade(cascade, names, truth, images_dir, run_id, store, vlm_left=cascade.vlm_left, reserve=cfg.ocr.vlm_reserve, per_image=1 + asks)
            # The same images read by OCR alone: the baseline the cascade is compared with, like for like.
            baseline = [doc["image"] for doc in cascade_docs if doc["status"] == "done"]
            ocr_docs = run_extractor(ocr_eval.OcrOnly(types), baseline, truth, images_dir, run_id, "ocr_only", store)
            by_mode = {"OCR-only": ocr_eval.metrics(ocr_docs), "Cascade": ocr_eval.metrics(cascade_docs)}
        else:
            by_mode = {"OCR-only": ocr_eval.metrics(run_extractor(ocr_eval.OcrOnly(types), names, truth, images_dir, run_id, "ocr_only", store))}
        store.save({"type": "run", "run_id": run_id, "started_at": started, "ended_at": datetime.now(timezone.utc), "selected": len(names), "mode": "cascade" if options.cascade else "ocr_only",
                    "quota_vlm_before": before, "quota_vlm_after": quota.remaining()["vlm"], "metrics": by_mode, "truth_seed": truth["meta"]["seed"]})
        print("\n".join(summary_lines(run_id, by_mode)))
        return 0
    finally:
        close_db()


def main(argv: list[str] | None = None, cfg: EvalConfig | None = None) -> int:
    options = build_parser().parse_args(argv)
    cfg = cfg or load_eval_config()
    try:
        assert_eval_prefix(EVAL_PREFIX)
        truth = load_truth(ROOT / cfg.ocr.truth_file)
        names = select_images(truth, cascade=options.cascade, limit=options.limit, default_limit=cfg.ocr.default_limit)
        if not names:
            raise EvalError("no images selected")
        if options.cascade:
            from app.config import get_settings
            asks = get_settings().knowledge["images"]["reread"]["vlm_single_max"]
            expected, worst = vlm_estimate(len(names), asks)
            print(f"{len(names)} image(s) for the cascade. Estimated vision calls: about {expected}, at most {worst} if every image needs its single-field questions "
                  f"(daily budget {get_settings().quotas.vlm_requests_per_day}, {cfg.ocr.vlm_reserve} kept in reserve). Cached images cost nothing. A matching OCR-only run on the same images is added.")
        else:
            print(f"{len(names)} image(s) for OCR alone: no model calls.")
        if options.dry_run:
            print("Dry run: " + ", ".join(names[:12]) + (" ..." if len(names) > 12 else ""))
            return 0
        return execute(options, cfg, truth, names)
    except EvalError as exc:
        print(f"ERROR {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
