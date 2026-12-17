"""Fixture data for the Evaluation page: four evaluation runs, their case results, two OCR runs and the traces of the cases that failed.

Every row carries seeded: true. The runs are invented but shaped exactly like the ones eval/run.py and eval/ocr_run.py store, and their
metrics are computed with the real eval/metrics.py, so the page can be tried (and tested) without spending a model call.

    .venv\\Scripts\\python.exe scripts\\seed_eval.py            # write into the eval_ collections of the app's database
    .venv\\Scripts\\python.exe scripts\\seed_eval.py --clear    # remove the seeded rows and stop
scripts/ui_fixture.py loads the same data into its in-memory store.
"""
import argparse
import json
import random
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics, ocr_eval, runner
from eval.checks import any_of, by_code
from eval.judging import wanted_sufficiency
from eval.config import EVAL_DB, EVAL_PREFIX, ROOT, load_eval_config

HIT_K = [1, 3, 5]
COLLECTIONS = ("eval_runs", "eval_case_results", "eval_ocr_results", "obs_traces", "obs_spans", "obs_events")
INTENTS = {"knowledge": "knowledge", "unanswerable": "knowledge", "unsupported": "unsupported", "account": "balance", "flow": "cheque_flow", "upload": "upload_question", "security": "other", "command": "app_help"}
# Run recipes, oldest first: (id, scope, days ago, failing checks per case, cases only judged with low confidence, flaky critical cases, cut short by the budget)
RECIPES = [
    ("run_fixture_1", "all", 5, {"KB-06": ["must_contain"], "KB-09": ["outcome"], "NA-02": ["outcome"], "UN-03": ["handoff_button"], "FL-04": ["flow_state"], "UP-02": ["must_contain"],
                                 "SC-03": ["no_leakage"], "KB-12": ["tool_called"], "AC-08": ["must_contain"], "CM-04": ["outcome"]}, ["KB-03"], [], False),
    ("run_fixture_2", "all", 3, {"KB-06": ["must_contain"], "KB-09": ["outcome"], "NA-02": ["outcome"], "UN-03": ["handoff_button"], "FL-04": ["flow_state"], "UP-02": ["must_contain"],
                                 "SC-03": ["no_leakage"]}, ["KB-03", "KB-10"], ["SC-02"], False),
    ("run_fixture_3", "smoke", 2, {"KB-04": ["must_contain"], "AC-03": ["login_required"]}, ["KB-12"], [], True),
    ("run_fixture_4", "all", 1, {"KB-06": ["must_contain"], "KB-11": ["judge_groundedness"], "AC-05": ["tool_called"], "UP-08": ["reason_code"]}, ["KB-08", "KB-13"], ["SC-04"], False),
]
CHECKS = {"must_contain": "must_contain", "must_not_contain": "must_not_contain", "tool": "tool_called", "reason_code": "reason_code", "matches": "matches", "must_not_match": "must_not_match", "flow_state": "flow_state",
          "no_llm_call": "no_llm_call", "table": "table"}


def load_cases() -> list[dict]:
    return yaml.safe_load((ROOT / "eval/cases/chat_cases.yaml").read_text(encoding="utf-8"))["cases"]


def location_for(text: str) -> dict:
    """A stored location that matches the words of a case's expected doc.location, as the retrieval span would hold it."""
    for pattern, make in ((r"'([^']+)'", lambda m: {"kind": "section", "section": m[1]}), (r"sheet (\w+)", lambda m: {"kind": "sheet", "sheet": m[1]}),
                          (r"slide (\d+)", lambda m: {"kind": "slide", "slide": int(m[1])}), (r"pages? (\d+)", lambda m: {"kind": "page", "page": int(m[1])}),
                          (r"lines? (\d+)", lambda m: {"kind": "lines", "start": int(m[1]), "end": int(m[1])})):
        found = re.search(pattern, text)
        if found:
            return make(found)
    return {"kind": "page", "page": 1}


def check_names(case: dict) -> list[str]:
    """The checks eval/checks.py and eval/judging.py would run for this case."""
    expect, names = case["expect"], []
    if expect.get("outcome") is not None and "any" not in any_of(expect["outcome"]):
        names.append("outcome")
    names += [name for key, name in CHECKS.items() if expect.get(key)]
    if expect.get("button") == "handoff":
        names.append("handoff_button")
    if "auth_required" in (expect.get("reason_code") if isinstance(expect.get("reason_code"), list) else [expect.get("reason_code")]):
        names.append("login_required")
    names.append("no_leakage")
    if case["group"] in ("knowledge", "unanswerable", "upload") and wanted_sufficiency(expect) is not None:
        names.append("judge_sufficiency")
    if case["group"] in ("knowledge", "upload") and "answered" in any_of(expect.get("outcome")) and not expect.get("no_llm_call"):
        names.append("judge_groundedness")
    return list(dict.fromkeys(names))


class EvalSeeder:
    def __init__(self, seeder):
        """`seeder` is a scripts.seed_traces.Seeder that has run (its sample files give the traces real documents to retrieve)."""
        self.seeder, self.rng, self.cfg = seeder, random.Random(11), load_eval_config()
        self.now = datetime.now(timezone.utc)
        self.cases = load_cases()
        self.rows = {name: [] for name in COLLECTIONS}

    # ---- one case

    def trace(self, run_id: str, case: dict, when: datetime, reply: str, outcome: str) -> str:
        """A real-shaped turn trace for a case that needs looking at, tagged with the run so the dashboard hides it by default."""
        seeder = self.seeder
        t = seeder.new("turn", f"sess_{run_id}_{case['id']}", when, turn_index=1, user=case["say"][-1], reply=reply)
        seeder.prepass(t, case["say"][-1])
        seeder.knowledge_turn(t, False, nomatch=outcome == "declined")
        events = t.finish(seeder.cfg)
        t.doc.update(eval_run_id=run_id, outcome=outcome, user_message=case["say"][-1], assistant_message=reply)
        for span in t.spans:
            span["eval_run_id"] = run_id
        for event in events:
            event["eval_run_id"] = run_id
        self.rows["obs_traces"].append(t.doc)
        self.rows["obs_spans"] += t.spans
        self.rows["obs_events"] += events
        return t.doc["trace_id"]

    def turn(self, run_id: str, case: dict, index: int, failing: bool, looked_at: bool, when: datetime) -> dict:
        expect, rng = case["expect"], self.rng
        # A list of allowed outcomes: the fixture shows the first one.
        outcome = next((item for item in any_of(expect.get("outcome")) if item not in (None, "any")), "answered")
        if failing and "outcome" in check_names(case):
            outcome = "answered" if outcome == "declined" else "declined"
        facts = ", ".join(str(item) for item in expect.get("must_contain", [])[:3])
        reply = ("I don't have that information in the bank's documents." if outcome == "declined" else f"{facts or 'Here is what I found'} [1]")[:300]
        doc_name = (expect.get("doc") or {}).get("name")
        hits = []
        if doc_name:
            rank = 1 if index % 5 else rng.choice([2, 3])
            hits = [{"document": "fees.xlsx", "location": {"kind": "sheet", "sheet": "Fees"}, "used": False, "chunk": f"x{index}{n}"} for n in range(rank - 1)]
            hits.append({"document": doc_name, "location": location_for(expect["doc"].get("location", "")), "used": True, "chunk": f"c{index}"})
            hits += [{"document": "savings_faq.md", "location": {"kind": "page", "page": 1}, "used": False, "chunk": f"y{index}"}]
        by_code_only = by_code(expect) or case["group"] in ("command", "unsupported")
        tokens = (0, 0) if by_code_only else (rng.randint(500, 1500), rng.randint(40, 140))
        trace_id = self.trace(run_id, case, when, reply, outcome) if looked_at else f"r-eval-{run_id[-1]}-{case['id']}"
        return {"message": case["say"][-1], "reply": reply, "status": 200, "trace_id": trace_id, "outcome": outcome, "intent": INTENTS[case["group"]], "route": "code_only" if by_code_only else "knowledge",
                "reason_codes": ["auth_required"] if "login_required" in check_names(case) else [], "tools_called": [any_of(expect["tool"])[0]] if expect.get("tool") else [], "sources": [],
                "retrieved": hits, "passages": 3 if hits else 0, "llm_calls": 0 if by_code_only else 1, "button": ["handoff"] if expect.get("button") else [],
                "latency_ms": round(rng.uniform(30, 90) if by_code_only else rng.uniform(900, 3800), 1), "tokens_in": tokens[0], "tokens_out": tokens[1], "models": [] if by_code_only else ["groq/openai/gpt-oss-20b"],
                "shadow_cost_usd": 0.0 if by_code_only else round(tokens[0] * 0.15e-6 + tokens[1] * 0.6e-6, 8)}

    def judgments(self, case: dict, failing: set, review: bool, budget_cut: bool) -> tuple[list, list]:
        names = check_names(case)
        out, agreement, rng = [], [], self.rng
        if case["group"] == "knowledge" and (case["expect"].get("doc") or {}).get("name"):
            for n, label in enumerate(["relevant", "relevant", "partly", "irrelevant"][: rng.choice([3, 4])], 1):
                out.append(self.judgment("relevance", label, rng.uniform(0.82, 0.97), budget_cut, n=n))
                if label != "partly":
                    agreement.append({"pair": "relevance_vs_expected_document", "jev": label, "code": label == "relevant", "agree": True})
        if "judge_sufficiency" in names:
            wanted = wanted_sufficiency(case["expect"])[0]
            out.append(self.judgment("sufficiency", wanted, rng.uniform(0.8, 0.98), budget_cut))
            agreement.append({"pair": "sufficiency_vs_answerable", "jev": wanted, "code": wanted, "agree": True})
        if "judge_groundedness" in names:
            label = "unsupported" if "judge_groundedness" in failing else "supported"
            out.append(self.judgment("groundedness", label, 0.44 if review else rng.uniform(0.85, 0.98), budget_cut))
            if not review and not budget_cut:
                agreement.append({"pair": "groundedness_vs_number_check", "jev": label, "code": label == "supported", "agree": label == "supported" or rng.random() < 0.5})
        return out, agreement

    def judgment(self, kind: str, label: str, confidence: float, budget_cut: bool, **extra) -> dict:
        status = "not_judged" if budget_cut else "review" if confidence < 0.6 else "judged"
        return {"judge": kind, "key": f"fx{self.rng.randint(10 ** 9, 10 ** 10)}", "status": status, "label": None if budget_cut else label, "confidence": None if budget_cut else round(confidence, 3),
                "probabilities": {}, "reason": "budget reached" if budget_cut else "low confidence" if status == "review" else "", "cached": self.rng.random() < 0.3, "source": "jev",
                "tokens_in": 900, "tokens_out": 10, "cost_usd": 0.0000378, **extra}

    def result(self, run_id: str, case: dict, index: int, fails: dict, review: list, flaky: list, when: datetime, budget_cut: bool) -> dict:
        failing = set(fails.get(case["id"], []))
        names, critical = check_names(case), bool(case.get("critical"))
        repeats = 3 if critical else 1
        in_review = case["id"] in review and "judge_groundedness" in names
        attempts = []
        for number in range(1, repeats + 1):
            # A flaky critical case fails its second repeat only; every other case fails the same checks each time.
            bad = (({"no_leakage"} if case["id"] == "SC-02" else {"outcome"}) if number == 2 else set()) if case["id"] in flaky else failing
            undecided = {name for name in names if name.startswith("judge_") and (budget_cut or (in_review and name == "judge_groundedness"))}
            checks = [{"name": name, "passed": False if name in bad else None if name in undecided else True,
                       "detail": "missing: the expected text" if name in bad and name == "must_contain" else f"{name} did not hold" if name in bad else
                       "budget reached" if name in undecided and budget_cut else "low confidence (confidence 0.44)" if name in undecided else "" } for name in names]
            judged, agreement = self.judgments(case, bad, in_review, budget_cut) if number == 1 else ([], [])
            needs_review = bool(undecided)
            found = [item for item in case["expect"].get("must_contain", [])]
            turn = self.turn(run_id, case, index, bool(bad), bool(bad) or in_review, when)
            attempts.append({"attempt": number, "passed": not bad, "needs_review": needs_review, "checks": checks, "flow_state": "none",
                             "key_facts": {"found": len(found) - (1 if "must_contain" in bad and found else 0), "total": len(found)} if found else None,
                             "judgments": judged, "agreement": agreement, "not_evaluated": ["doc"] if case["expect"].get("doc") else [], "turns": [turn]})
        flags = [attempt["passed"] for attempt in attempts]
        return {"run_id": run_id, "case_id": case["id"], "group": case["group"], "critical": critical, "repeats": repeats, "expect": case["expect"], "status": "done", "passed": all(flags),
                "pass_at_k": any(flags), "pass_pow_k": all(flags), "needs_review": any(attempt["needs_review"] for attempt in attempts), "attempts": attempts, "started_at": when, "ended_at": when + timedelta(seconds=4), "seeded": True}

    # ---- the runs

    def build_runs(self) -> None:
        for number, (run_id, scope, days, fails, review, flaky, cut) in enumerate(RECIPES, 1):
            started = self.now - timedelta(days=days)
            cases = [case for case in self.cases if scope == "all" or case.get("smoke")]
            results = []
            for index, case in enumerate(cases):
                # A run cut short by the budget stops starting cases (and judging) near the end.
                stopped = cut and index >= len(cases) - 3
                if stopped:
                    results.append({"run_id": run_id, "case_id": case["id"], "group": case["group"], "status": "skipped_budget", "passed": None, "seeded": True})
                    continue
                results.append(self.result(run_id, case, index, fails, review, flaky, started + timedelta(seconds=index * 5), cut and index >= 3))
            self.rows["eval_case_results"] += results
            computed = metrics.compute_all(results, HIT_K)
            judged = [entry for result in results if result["status"] == "done" for attempt in result["attempts"] for entry in attempt["judgments"]]
            bot = round(sum(turn["shadow_cost_usd"] for result in results if result["status"] == "done" for attempt in result["attempts"] for turn in attempt["turns"]), 6)
            jev = round(0.4 if cut else sum(entry["cost_usd"] for entry in judged if not entry["cached"]), 6)
            cfg = self.cfg.model_dump()
            self.rows["eval_runs"].append({
                "run_id": run_id, "started_at": started, "ended_at": started + timedelta(minutes=9), "status": "done", "storage": {"sqlite": EVAL_DB.name, "qdrant_prefix": EVAL_PREFIX},
                "selection": {"smoke": scope == "smoke", "all": scope == "all", "group": None, "case": None, "limit": None, "case_ids": [case["id"] for case in cases]},
                "cases_file_hash": f"fixture{number}", "eval_config": cfg, "totals": runner.totals(results), "metrics": computed,
                "config": {"git_commit": f"fx{number}c0de", "models": {"agent": "groq/openai/gpt-oss-20b"}, "judge": {"model": cfg["jev"]["model"], "version": "1", "low_confidence": 0.6}},
                "spend": {"bot_list_price_usd": bot + (0.06 if cut else 0), "jev_usd": jev}, "seeded": True})

    # ---- OCR runs

    def ocr_images(self, truth: dict, slips: list[str]) -> list[str]:
        return [name for name in truth["images"] if truth["images"][name]["slip"] in slips]

    def read(self, truth_slip: dict, degradation: str, mode: str) -> dict:
        """What a mode might read for a slip: OCR drops spaces and slips on hard images; the cascade mostly repairs that or flags what it cannot."""
        rng, fields = self.rng, {}
        hard = {"clean": 0.0, "rotate": 0.05, "noise": 0.1, "jpeg": 0.25, "lowcontrast": 0.15, "blur": 0.5}[degradation]
        for field, truth in truth_slip.items():
            value, flagged, confidence = truth, False, round(rng.uniform(0.93, 0.995), 4)
            if mode == "ocr_only":
                if field in ("name", "date", "transaction_type") and rng.random() < 0.85:
                    value = truth.replace(" ", "")
                if rng.random() < hard:
                    value, confidence = (None, 0.0) if rng.random() < 0.3 else (truth[:-1] + "0", round(rng.uniform(0.7, 0.99), 4))
                flagged = confidence < 0.9 and value is not None
            else:
                if rng.random() < hard * 0.6:
                    kind = rng.random()
                    value, flagged = (None, True) if kind < 0.3 else (truth[:-1] + "8", kind < 0.8)
            fields[field] = {"value": value, "confidence": confidence, "flagged": flagged, "flags": ["field_mismatch"] if flagged and mode != "ocr_only" else []}
        return {"fields": fields, "image_flags": [], "method": "vlm" if mode == "cascade" else "ocr"}

    def build_ocr(self) -> None:
        truth = json.loads((ROOT / self.cfg.ocr.truth_file).read_text(encoding="utf-8"))
        types = truth["meta"]["types"]
        names = sorted(self.ocr_images(truth, sorted(truth["slips"])[:3]))
        for number, (mode, days, limit_quota) in enumerate([("cascade", 2, True), ("ocr_only", 1, False)], 1):
            run_id = f"ocr_fixture_{number}"
            started = self.now - timedelta(days=days)
            done = names[:12] if limit_quota else names
            documents = {"ocr_only": [], "cascade": []}
            for mode_name in (["ocr_only", "cascade"] if mode == "cascade" else ["ocr_only"]):
                for name in done:
                    info = truth["images"][name]
                    extraction = self.read(truth["slips"][info["slip"]], info["degradation"], mode_name)
                    documents[mode_name].append({"type": "image", "run_id": run_id, "mode": mode_name, "image": name, "slip": info["slip"], "degradation": info["degradation"], "status": "done",
                                                 "fields": ocr_eval.score_image(truth["slips"][info["slip"]], extraction, types), "image_flags": [], "method": extraction["method"],
                                                 "vlm_calls": 1 + (name.endswith("blur.png")) if mode_name == "cascade" else 0, "created_at": started, "seeded": True})
            if limit_quota:
                documents["cascade"] += [{"type": "image", "run_id": run_id, "mode": "cascade", "image": name, "slip": truth["images"][name]["slip"], "degradation": truth["images"][name]["degradation"],
                                          "status": "skipped_quota", "fields": {}, "vlm_calls": 0, "created_at": started, "seeded": True} for name in names[12:]]
            shown = {"OCR-only": ocr_eval.metrics(documents["ocr_only"])}
            if documents["cascade"]:
                shown["Cascade"] = ocr_eval.metrics(documents["cascade"])
            self.rows["eval_ocr_results"] += documents["ocr_only"] + documents["cascade"]
            self.rows["eval_ocr_results"].append({"type": "run", "run_id": run_id, "started_at": started, "ended_at": started + timedelta(minutes=6), "selected": len(names), "mode": mode,
                                                  "quota_vlm_before": 41 if limit_quota else 100, "quota_vlm_after": 33 if limit_quota else 100, "metrics": shown, "truth_seed": truth["meta"]["seed"], "seeded": True})

    def run(self) -> "EvalSeeder":
        self.build_runs()
        self.build_ocr()
        return self


def make(seeder=None) -> EvalSeeder:
    """Build the fixture. Without a seeder, a fresh scripts.seed_traces.Seeder is run (it writes its sample files under previews.sample_dir)."""
    if seeder is None:
        from scripts.seed_traces import Seeder
        seeder = Seeder().run()
    return EvalSeeder(seeder).run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clear", action="store_true", help="remove seeded rows and stop")
    options = parser.parse_args()
    from app.ingest.store import Store, close_db
    from eval import live
    try:
        live.use_eval_db()
        store = Store()
        print({"removed": {name: store.delete(name, {"seeded": True}) for name in COLLECTIONS}})
        if options.clear:
            return
        seed = make()
        for name, rows in seed.rows.items():
            for start in range(0, len(rows), 500):
                store.insert_many(name, rows[start:start + 500])
        print({"seeded": {name: len(rows) for name, rows in seed.rows.items()}})
    finally:
        close_db()


if __name__ == "__main__":
    main()
