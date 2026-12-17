"""OCR gold set: the generator, the buckets and metrics, OCR-only and the real cascade with a fake OCR and a fake vision model. No network."""
import random
from types import SimpleNamespace

import pytest
from PIL import Image

from app.config import get_settings
from app.ingest.fields import normalize
from eval import ocr_eval, ocr_run
from eval.config import ROOT, load_eval_config
from scripts import eval_make_slips as slips
from tests.memory_store import MemoryStore

TYPES = slips.TYPES
TRUTH = {"reference": "NXTXN-777842", "account": "XXXX XXXX 6386", "date": "10 May 2025", "name": "Riasom Paemkar", "amount": "INR 9,266.10",
         "transaction_type": "Bill Payment", "status": "PENDING", "branch_code": "NXBR-920"}


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    # The vision disk cache lives under ROOT/data/test_cache; keep it out of the real folder.
    monkeypatch.setattr("app.ingest.images.ROOT", tmp_path)


def blocks_for(values: dict, confidence=0.98, **overrides) -> list:
    """What OCR returns for a slip: one block per "Label: value" line. An override replaces a value or a confidence; None drops the line."""
    out = []
    for index, (field, label) in enumerate(slips.LABELS.items()):
        value, conf = overrides.get(field, values[field]), overrides.get(field + "_conf", confidence)
        if value is None:
            continue
        y = 128 + 52 * index
        out.append(([[72, y], [672, y], [672, y + 34], [72, y + 34]], f"{label}: {value}", conf))
    return out


def slip_file(tmp_path, name="slip_01_clean.png") -> object:
    path = tmp_path / name
    slips.draw_slip(TRUTH).save(path)
    return path


# ---------------------------------------------------------------- the generator

def test_the_generator_is_reproducible_and_the_committed_truth_matches_its_seed():
    first, second = random.Random(slips.SEED), random.Random(slips.SEED)
    assert [slips.make_truth(first) for _ in range(20)] == [slips.make_truth(second) for _ in range(20)]
    other = random.Random(slips.SEED + 1)
    assert slips.make_truth(random.Random(slips.SEED)) != slips.make_truth(other)
    committed = ocr_run.load_truth(ROOT / "eval/ocr/truth.json")
    rng = random.Random(committed["meta"]["seed"])
    assert [slips.make_truth(rng) for _ in range(20)] == list(committed["slips"].values())


def test_truth_values_are_varied_invented_and_readable_by_the_apps_own_normaliser():
    rng = random.Random(slips.SEED)
    truths = [slips.make_truth(rng) for _ in range(20)]
    assert len({item["name"] for item in truths}) >= 18 and all(" " in item["name"] and not any(char.isdigit() for char in item["name"]) for item in truths)
    paise = [int(normalize("amount", item["amount"]).split(":")[1]) for item in truths]
    assert min(paise) < 100_000 and max(paise) > 10_000_000                 # below INR 1,000 and above INR 100,000
    assert all(normalize("date", item["date"]) for item in truths) and all(set(item) == set(slips.LABELS) for item in truths)
    assert len({item["reference"] for item in truths}) == 20


def test_each_slip_gets_six_degraded_copies_named_by_slip_and_kind(tmp_path):
    truth = slips.generate(tmp_path, count=2, seed=5)
    files = sorted(path.name for path in (tmp_path / "images").glob("*.png"))
    assert files == sorted(f"slip_0{n}_{kind}.png" for n in (1, 2) for kind in slips.DEGRADATIONS) and set(truth["images"]) == set(files)
    assert truth["images"]["slip_02_blur.png"] == {"slip": "slip_02", "degradation": "blur"}
    sizes = {kind: Image.open(tmp_path / "images" / f"slip_01_{kind}.png").size for kind in slips.DEGRADATIONS}
    assert sizes["clean"] == slips.SIZE and sizes["rotate"][0] > slips.SIZE[0]       # a rotated slip is a little bigger
    again = tmp_path / "again"
    slips.generate(again, count=2, seed=5)
    assert (again / "images" / "slip_01_noise.png").read_bytes() == (tmp_path / "images" / "slip_01_noise.png").read_bytes()
    assert (again / "truth.json").read_text(encoding="utf-8") == (tmp_path / "truth.json").read_text(encoding="utf-8")


# ---------------------------------------------------------------- buckets and metrics

def test_character_error_rate():
    assert ocr_eval.levenshtein("kitten", "sitting") == 3
    assert ocr_eval.cer("Kavian", "Kavian") == 0 and ocr_eval.cer("Kavian", "Kavlan") == pytest.approx(1 / 6)
    assert ocr_eval.cer("Kavian", None) == 1.0 and ocr_eval.cer("Kavian", "  ") == 1.0 and ocr_eval.cer("Kavian", " Kavian  ") == 0


@pytest.mark.parametrize("field,value,flagged,bucket", [
    ("amount", "INR 9,266.10", False, "correct_accepted"), ("amount", "9266.1", False, "correct_accepted"), ("amount", "INR 9,266.10", True, "correct_flagged"),
    ("amount", "INR 9,268.10", False, "wrong_silent"), ("amount", "INR 9,268.10", True, "wrong_caught"), ("amount", None, True, "missing"), ("amount", "", False, "missing"),
    ("reference", "nxtxn 777842", False, "correct_accepted"), ("reference", "NXTXN-7778A2", False, "wrong_silent"),
    ("date", "10/05/2025", False, "correct_accepted"), ("name", "riasom paemkar", False, "correct_accepted"), ("name", "Riasom Paemkaz", True, "wrong_caught"),
    ("branch_code", "NXBR-92O", False, "correct_accepted"),        # a letter O for a zero is a confusable the app folds together
])
def test_each_field_lands_in_one_bucket_by_the_apps_own_comparison(field, value, flagged, bucket):
    assert ocr_eval.classify(ocr_eval.kind_of(field, TYPES), TRUTH[field], value, flagged) == bucket


def row(bucket, **extra):
    return {"bucket": bucket, **extra}


def test_metrics_on_hand_made_fields():
    rows = ([row("correct_accepted")] * 4 + [row("correct_flagged")] + [row("wrong_caught", cer=0.2, exact=False)] * 2 + [row("wrong_silent", cer=0.5)] * 2 + [row("missing", cer=1.0)])
    found = ocr_eval.summarize(rows)
    assert found["fields"] == 10 and found["accuracy"] == 0.5 and found["silent_wrong"] == 2
    assert found["flag_precision"] == pytest.approx(2 / 3)          # flagged with a value: 1 correct_flagged + 2 wrong_caught; 2 were really wrong
    assert found["flag_recall"] == 0.5                              # wrong: 2 caught + 2 silent; 2 were flagged
    assert found["name_cer"] == pytest.approx((0.2 * 2 + 0.5 * 2 + 1.0) / 5) and found["amount_exact"] == 0.0
    assert found["buckets"] == {"correct_accepted": 4, "correct_flagged": 1, "wrong_caught": 2, "wrong_silent": 2, "missing": 1}
    empty = ocr_eval.summarize([])
    assert empty["accuracy"] is None and empty["flag_precision"] is None and empty["flag_recall"] is None
    assert ocr_eval.summarize([row("correct_accepted")])["flag_recall"] is None


def doc(degradation, status="done", vlm=0, **buckets):
    fields = {f"f{n}": row(bucket) for n, bucket in enumerate(sum(([name] * count for name, count in buckets.items()), []))}
    return {"status": status, "degradation": degradation, "fields": fields, "vlm_calls": vlm}


def test_metrics_per_degradation_count_skipped_and_failed_images_without_scoring_them():
    docs = [doc("clean", correct_accepted=8), doc("clean", correct_accepted=7, wrong_silent=1, vlm=2), doc("blur", correct_accepted=2, wrong_caught=3, missing=3, vlm=3),
            doc("blur", status="skipped_quota"), doc("noise", status="error")]
    found = ocr_eval.metrics(docs)
    assert (found["images"], found["skipped_quota"], found["errors"], found["vlm_calls"]) == (3, 1, 1, 5)
    assert list(found["by_degradation"]) == ["clean", "blur"] and found["by_degradation"]["clean"]["images"] == 2
    assert found["by_degradation"]["clean"]["accuracy"] == pytest.approx(15 / 16) and found["by_degradation"]["clean"]["silent_wrong"] == 1
    assert found["by_degradation"]["blur"]["buckets"]["wrong_caught"] == 3 and found["overall"]["fields"] == 24


def test_the_side_by_side_table_has_one_row_per_degradation_and_equal_widths():
    both = {"OCR-only": ocr_eval.metrics([doc("clean", correct_accepted=7, wrong_silent=1), doc("blur", correct_accepted=3, wrong_silent=5)]),
            "Cascade": ocr_eval.metrics([doc("clean", correct_accepted=8), doc("blur", correct_accepted=5, wrong_caught=2, correct_flagged=1)])}
    lines = ocr_eval.table_lines(both)
    assert [line.split()[0] for line in lines[2:]] == ["clean", "blur", "ALL"] and "OCR-only" in lines[0] and "Cascade" in lines[0]
    assert len({len(line) for line in lines[2:]}) == 1
    assert "caught" in lines[1] and "silent" in lines[1] and "prec%" in lines[1]
    text = "\n".join(ocr_run.summary_lines("ocr_x", both))
    assert "OCR-only: 2 images, 16 fields" in text and "Cascade: 2 images, 16 fields" in text and "silent wrong 6" in text


# ---------------------------------------------------------------- OCR alone

def test_ocr_alone_reads_all_eight_fields_with_the_apps_label_rules_and_flags_low_confidence(tmp_path):
    path = slip_file(tmp_path)
    ocr = lambda image: blocks_for(TRUTH, amount="INR 9,268.10", name="Riasom Paemkaz", name_conf=0.7, status=None)
    extraction, used = ocr_eval.OcrOnly(TYPES, ocr=ocr).extract(path)
    assert used == 0 and extraction["image_flags"] == [] and set(extraction["fields"]) == set(TRUTH) - {"status"}
    scored = ocr_eval.score_image(TRUTH, extraction, TYPES)
    assert {name: item["bucket"] for name, item in scored.items()} == {
        "reference": "correct_accepted", "account": "correct_accepted", "date": "correct_accepted", "name": "wrong_caught", "amount": "wrong_silent",
        "transaction_type": "correct_accepted", "status": "missing", "branch_code": "correct_accepted"}
    assert scored["name"]["cer"] == pytest.approx(1 / 14) and scored["name"]["flags"] == ["low_ocr_confidence"] and scored["amount"]["exact"] is False
    # The two extra labels were added for the call only: the app's own configuration is as it was.
    assert set(get_settings().knowledge["images"]["fields"]) == {"amount", "date", "reference", "status", "account", "name"}


def test_an_image_the_app_calls_unreadable_has_every_field_flagged(tmp_path, monkeypatch):
    # The app calls an image unreadable when the edge variance is under images.blur_variance_min (its border pixels keep even a flat image above 8),
    # so this lifts the threshold to make an ordinary slip count as too flat.
    monkeypatch.setitem(get_settings().knowledge["images"], "blur_variance_min", 1e9)
    path = slip_file(tmp_path)
    extraction, _ = ocr_eval.OcrOnly(TYPES, ocr=lambda image: blocks_for(TRUTH, amount="INR 1.00")).extract(path)
    assert extraction["image_flags"] == ["unreadable_image"]
    scored = ocr_eval.score_image(TRUTH, extraction, TYPES)
    assert scored["amount"]["bucket"] == "wrong_caught" and scored["name"]["bucket"] == "correct_flagged"
    nothing, _ = ocr_eval.OcrOnly(TYPES, ocr=lambda image: []).extract(path)
    assert {item["bucket"] for item in ocr_eval.score_image(TRUTH, nothing, TYPES).values()} == {"missing"}


# ---------------------------------------------------------------- the real cascade, fake OCR and fake model

class FakeQuota:
    def __init__(self, left):
        self.left = left

    def remaining(self):
        return {"vlm": self.left, "llm": 0, "embed": 0}


class FakeVision:
    """The model: a full read returns `fields`; a single-field question returns `single`. Each call uses one unit of the fake quota."""

    def __init__(self, quota, fields, single=None):
        self.quota, self.fields, self.single, self.calls = quota, fields, single, 0

    def vision(self, image, mime, prompt, **kwargs):
        self.quota.left -= 1
        self.calls += 1
        if kwargs.get("local_ocr") == "":
            return {"structured": {"value": self.single}, "status": "readable"}
        return {"structured": {"kind": "payment_receipt", **{name: {"value": value} for name, value in self.fields.items()}}, "text": "x", "status": "readable", "model": "fake-vlm"}


def cascade(tmp_path, ocr_blocks, vlm_fields, single=None, left=50, owner="eval_ocr_a"):
    quota, store, scripted = FakeQuota(left), MemoryStore(), iter([ocr_blocks])
    # The first OCR call reads the slip; later calls are the zoomed re-reads of a disagreeing field, which find nothing here.
    ocr = lambda image: next(scripted, [])
    model = FakeVision(quota, vlm_fields, single)
    return ocr_eval.Cascade(store, TYPES, owner_key=owner, mode="online", llm=model, ocr=ocr, quota=quota), model, quota


def vlm_values(**overrides):
    return {**TRUTH, "amount": "9266.10", **overrides}


def test_cascade_accepts_what_the_model_and_ocr_agree_on_and_counts_the_quota_it_used(tmp_path):
    runner, model, quota = cascade(tmp_path, blocks_for(TRUTH), vlm_values())
    extraction, used = runner.extract(slip_file(tmp_path))
    scored = ocr_eval.score_image(TRUTH, extraction, TYPES)
    assert {item["bucket"] for item in scored.values()} == {"correct_accepted"}, {name: (item["value"], item["flags"]) for name, item in scored.items()}
    assert used == 1 and quota.left == 49 and extraction["method"] == "vlm" and extraction["image_flags"] == []


def test_cascade_catches_a_wrong_ocr_amount_that_ocr_alone_would_accept_silently(tmp_path):
    wrong = blocks_for(TRUTH, amount="INR 9,268.10")
    alone, _ = ocr_eval.OcrOnly(TYPES, ocr=lambda image: wrong).extract(slip_file(tmp_path))
    assert ocr_eval.score_image(TRUTH, alone, TYPES)["amount"]["bucket"] == "wrong_silent"
    # The model reads 9266.10 and OCR 9268.10: they disagree, the zoomed re-read finds nothing and the model repeats itself, so the field is flagged.
    # The app also withholds a number only the model saw, so the customer gets "[unreadable]" instead of either value: that is the missing bucket, flagged.
    runner, model, quota = cascade(tmp_path, wrong, vlm_values(), single="9266.10", owner="eval_ocr_b")
    extraction, used = runner.extract(slip_file(tmp_path))
    amount = ocr_eval.score_image(TRUTH, extraction, TYPES)["amount"]
    assert "field_mismatch:amount" in extraction["image_flags"] and amount["flagged"] is True and set(amount["flags"]) == {"field_mismatch:amount", "unreadable_field:amount"}
    assert amount["value"] is None and amount["bucket"] == "missing" and used == 2          # one read plus one single-field question


def test_cascade_flags_a_wrong_model_value_so_it_is_caught_not_silent(tmp_path):
    runner, model, quota = cascade(tmp_path, blocks_for(TRUTH), vlm_values(name="Riasom Paemkaz"), single="Riasom Paemkaz", owner="eval_ocr_c")
    extraction, _ = runner.extract(slip_file(tmp_path))
    name = ocr_eval.score_image(TRUTH, extraction, TYPES)["name"]
    assert name["bucket"] == "wrong_caught" and name["cer"] == pytest.approx(1 / 14)


def test_cascade_reads_the_two_fields_the_label_rules_do_not_know_from_the_models_keys(tmp_path):
    runner, _, _ = cascade(tmp_path, blocks_for(TRUTH), vlm_values(transaction_type="Bill Paymant"), owner="eval_ocr_d")
    extraction, _ = runner.extract(slip_file(tmp_path))
    scored = ocr_eval.score_image(TRUTH, extraction, TYPES)
    assert scored["transaction_type"]["value"] is not None and scored["branch_code"]["bucket"] == "correct_accepted"


# ---------------------------------------------------------------- running, quota and storage

class Memory:
    def __init__(self):
        self.docs = []

    def save(self, doc):
        self.docs.append(doc)


def fake_truth(slip_count=20):
    names = [f"slip_{n:02d}" for n in range(1, slip_count + 1)]
    return {"meta": {"seed": 1, "degradations": slips.DEGRADATIONS, "types": TYPES}, "slips": {name: dict(TRUTH) for name in names},
            "images": {f"{name}_{kind}.png": {"slip": name, "degradation": kind} for name in names for kind in slips.DEGRADATIONS}}


class Scripted:
    """An extractor that returns the truth (or an error) and reports a fixed use of quota; a shared counter plays the daily budget."""

    def __init__(self, counter, per_image=3, fail_on=None):
        self.counter, self.per_image, self.fail_on, self.seen = counter, per_image, fail_on, []

    def extract(self, path):
        self.seen.append(path.name)
        if path.name == self.fail_on:
            raise type("QuotaExceeded", (RuntimeError,), {})("vision budget exhausted")
        self.counter["left"] -= self.per_image
        return {"fields": {name: {"value": value, "flagged": False} for name, value in TRUTH.items()}, "image_flags": [], "method": "vlm"}, self.per_image


def test_the_cascade_stops_cleanly_when_the_quota_runs_low_and_marks_the_rest_skipped_quota(tmp_path):
    truth, counter, store = fake_truth(), {"left": 8}, Memory()
    names = ocr_run.ordered_images(truth)[:5]
    docs = ocr_run.run_cascade(Scripted(counter), names, truth, tmp_path, "run_x", store, vlm_left=lambda: counter["left"], reserve=2, per_image=3)
    assert [item["status"] for item in docs] == ["done", "done", "skipped_quota", "skipped_quota", "skipped_quota"]
    assert len(store.docs) == 5 and counter["left"] == 2 and all(item["fields"] == {} for item in docs[2:])
    found = ocr_eval.metrics(docs)
    assert (found["images"], found["skipped_quota"], found["vlm_calls"]) == (2, 3, 6)


def test_a_quota_error_from_the_provider_skips_that_image_and_the_rest_without_storing_an_error(tmp_path):
    truth, counter, store = fake_truth(), {"left": 100}, Memory()
    names = ocr_run.ordered_images(truth)[:4]
    docs = ocr_run.run_cascade(Scripted(counter, fail_on=names[2]), names, truth, tmp_path, "run_x", store, vlm_left=lambda: counter["left"], reserve=0, per_image=3)
    assert [item["status"] for item in docs] == ["done", "done", "skipped_quota", "skipped_quota"] and not any(item["status"] == "error" for item in store.docs)


def test_an_unexpected_failure_is_stored_as_an_error_by_class_only_and_the_run_goes_on(tmp_path):
    class Breaks:
        def extract(self, path):
            if path.name.endswith("blur.png"):
                raise ValueError("secret 4111 1111 1111 1111")
            return {"fields": {}, "image_flags": []}, 0
    truth, store = fake_truth(2), Memory()
    docs = ocr_run.run_extractor(Breaks(), ["slip_01_clean.png", "slip_01_blur.png"], truth, tmp_path, "run_x", "ocr_only", store)
    assert [item["status"] for item in docs] == ["done", "error"] and docs[1]["error"] == "ValueError" and "4111" not in str(store.docs)
    assert store.docs[0]["type"] == "image" and store.docs[0]["slip"] == "slip_01" and store.docs[0]["degradation"] == "clean"


def test_the_cascade_set_is_balanced_and_defaults_to_forty_images():
    truth = fake_truth()
    names = ocr_run.select_images(truth, cascade=True, limit=None, default_limit=40)
    assert len(names) == len(set(names)) == 40
    per_kind = {kind: sum(truth["images"][name]["degradation"] == kind for name in names) for kind in slips.DEGRADATIONS}
    assert set(per_kind.values()) <= {6, 7} and sum(per_kind.values()) == 40
    assert len(ocr_run.select_images(truth, cascade=False, limit=None, default_limit=40)) == 120
    assert len(ocr_run.select_images(truth, cascade=False, limit=5, default_limit=40)) == 5 and len(ocr_run.select_images(truth, cascade=True, limit=12, default_limit=40)) == 12
    assert set(ocr_run.ordered_images(truth)) == set(truth["images"])
    assert ocr_run.vlm_estimate(40, 2) == (40, 120)


def test_dry_run_estimates_the_vision_calls_and_reads_nothing(monkeypatch, capsys):
    monkeypatch.setattr(ocr_run, "execute", lambda *args: pytest.fail("a dry run must not execute anything"))
    assert ocr_run.main(["--cascade", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "40 image(s) for the cascade" in out and "about 40, at most 120" in out and "30 kept in reserve" in out
    assert ocr_run.main(["--ocr-only", "--dry-run", "--limit", "7"]) == 0
    assert "7 image(s) for OCR alone: no model calls" in capsys.readouterr().out


def test_the_runner_refuses_a_database_that_is_not_an_eval_one_and_a_missing_gold_set(monkeypatch, capsys):
    monkeypatch.setattr(ocr_run, "execute", lambda *args: pytest.fail("must not start"))
    cfg = load_eval_config()
    monkeypatch.setattr(ocr_run, "EVAL_PREFIX", "")
    assert ocr_run.main(["--ocr-only"], cfg=cfg) == 2 and "must be 'eval_'" in capsys.readouterr().out
    monkeypatch.setattr(ocr_run, "EVAL_PREFIX", "eval_")
    missing = cfg.model_copy(update={"ocr": cfg.ocr.model_copy(update={"truth_file": "eval/ocr/nope.json"})})
    assert ocr_run.main(["--ocr-only"], cfg=missing) == 2 and "run scripts/eval_make_slips.py first" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        ocr_run.main(["--ocr-only", "--cascade"])
