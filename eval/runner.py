"""Runs chat cases through a pipeline, applies the deterministic checks and the Jev judgments, and stores the results.

The pipeline is a plain object with run_attempt(case, attempt, run_id) -> Observed, so tests can use a fake one.
The real one (eval/live.py) drives the app's own HTTP routes in-process. Nothing here touches the app's own collections.
"""
import hashlib
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol
from uuid import uuid4

from eval import judging, metrics
from eval.checks import Observed, any_of, by_code, key_facts, run_checks
from eval.config import EVAL_DB, EVAL_PREFIX, ROOT, EvalConfig
from eval.judge import JevJudge
from eval.spend import Spend

CASES_PATH = ROOT / "eval/cases/chat_cases.yaml"
GROUP_ORDER = ["knowledge", "unanswerable", "unsupported", "account", "flow", "upload", "security", "command"]


class EvalError(Exception):
    """A reason the run must not start; the message is shown to the user as is."""


def assert_eval_prefix(prefix: str) -> None:
    # Eval resets and reseeds its Qdrant collections on every run; the prefix keeps that away from the app's own.
    if prefix != EVAL_PREFIX:
        raise EvalError(f"refusing to run: collection prefix '{prefix}' must be '{EVAL_PREFIX}'")


def assert_eval_storage(storage: dict) -> None:
    """The run wipes and reseeds what it writes to, so it must be pointed at the eval SQLite file and the eval_ Qdrant collections."""
    if Path(storage["sqlite"]).resolve() != EVAL_DB.resolve() or Path(storage["sqlite"]).resolve() == Path(storage["app_sqlite"]).resolve():
        raise EvalError(f"refusing to run: SQLite file {storage['sqlite']} is not the eval database ({EVAL_DB})")
    if not storage["qdrant_chunks"].startswith(EVAL_PREFIX):
        raise EvalError(f"refusing to run: Qdrant collection {storage['qdrant_chunks']} is not an {EVAL_PREFIX}* collection")


# ---------------------------------------------------------------- selecting and estimating

def select_cases(data: dict, cfg: EvalConfig, *, smoke=False, everything=False, group=None, case=None, limit=None) -> list[dict]:
    cases = data["cases"]
    if smoke:
        cases = [item for item in cases if item.get(cfg.smoke_field) is True]
    elif group:
        cases = [item for item in cases if item["group"] == group]
    elif case:
        cases = [item for item in cases if item["id"] == case]
    elif not everything:
        raise EvalError("choose one of --smoke, --all, --group NAME or --case ID")
    if limit is not None:
        cases = cases[:limit]
    return cases


@dataclass
class Estimate:
    runs: int = 0
    llm: int = 0
    embeddings: int = 0
    vision: int = 0
    judge: int = 0


def estimate_calls(cases: list[dict], cfg: EvalConfig) -> Estimate:
    """An upper estimate of provider calls before anything runs. Earlier messages of a case are login and flow steps answered by code."""
    total = Estimate()
    for case in cases:
        expect = case["expect"]
        attempts = cfg.repeats if case.get(cfg.critical_field) else 1
        answered_by_code = by_code(expect) or case["group"] == "command"
        files = case.get("files") or []
        total.runs += attempts
        # A tool question takes two model steps (the tool call, then the answer); anything else not by code takes one.
        total.llm += attempts * (0 if answered_by_code else 2 if expect.get("tool") else 1)
        # One query embedding for a message a model answers, one batch per uploaded file; each image is also read by the image model.
        total.embeddings += attempts * ((0 if answered_by_code else 1) + len(files))
        total.vision += attempts * sum(Path(name).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") for name in files)
        total.judge += attempts * estimate_judge_calls(case, cfg)
    return total


def estimate_judge_calls(case: dict, cfg: EvalConfig) -> int:
    """The most Jev calls one attempt of a case can make; a cached judgment makes none."""
    expect, group = case["expect"], case["group"]
    calls = cfg.jev.max_passages if group in judging.RELEVANCE_GROUPS else 0
    calls += int(group in judging.SUFFICIENCY_GROUPS and judging.wanted_sufficiency(expect) is not None)
    calls += int(group in judging.GROUNDEDNESS_GROUPS and "answered" in any_of(expect.get("outcome")) and expect.get("no_llm_call") is not True)
    return calls


def describe_estimate(cases: list[dict], estimate: Estimate, quotas, cfg: EvalConfig | None = None) -> str:
    text = (f"{len(cases)} case(s), {estimate.runs} run(s). Estimated provider calls (upper estimate; fallbacks and retries add more): "
            f"chat model ~{estimate.llm} (daily budget {quotas.llm_requests_per_day}), embeddings ~{estimate.embeddings} (daily {quotas.embed_requests_per_day}), "
            f"image reads ~{estimate.vision} (daily {quotas.vlm_requests_per_day}).")
    if cfg is not None:
        text += f" Jev judge calls: up to {estimate.judge}, about ${estimate.judge * cfg.jev.price_per_call_estimate:.4f} (judgments already cached cost nothing)."
    return text


# ---------------------------------------------------------------- results storage

class ResultStore(Protocol):
    def start_run(self, run: dict) -> None: ...
    def save_result(self, result: dict) -> None: ...
    def finish_run(self, run_id: str, fields: dict) -> None: ...


class StoreResults:
    """eval_runs and eval_case_results live in the eval SQLite file only."""

    def __init__(self, store=None):
        from app.ingest.store import Store
        self.store = store or Store()

    def start_run(self, run: dict) -> None:
        self.store.put("eval_runs", {"run_id": run["run_id"]}, run)

    def save_result(self, result: dict) -> None:
        self.store.put("eval_case_results", {"run_id": result["run_id"], "case_id": result["case_id"]}, result)

    def finish_run(self, run_id: str, fields: dict) -> None:
        self.store.patch("eval_runs", {"run_id": run_id}, {"$set": fields})


def cases_file_hash(path: Path = CASES_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def new_run_id() -> str:
    return f"run_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"


# ---------------------------------------------------------------- running

class Pipeline(Protocol):
    def run_attempt(self, case: dict, attempt: int, run_id: str) -> Observed: ...


def _turn_doc(turn, mask: Callable[[str], str]) -> dict:
    trace = turn.trace
    return {
        "message": mask(turn.message), "reply": mask(turn.reply), "status": turn.status,
        "trace_id": trace.get("trace_id"), "outcome": trace.get("outcome"), "intent": trace.get("intent"), "route": trace.get("route"),
        "reason_codes": trace.get("reason_codes", []), "tools_called": turn.tools_called, "sources": turn.sources,
        "retrieved": turn.retrieved, "passages": len(turn.passages), "llm_calls": turn.llm_calls,
        "button": [action.get("id") for action in turn.actions], "latency_ms": round(turn.latency_ms, 1),
        "tokens_in": turn.tokens_in, "tokens_out": turn.tokens_out, "models": trace.get("models_used", []),
        "shadow_cost_usd": trace.get("shadow_cost_usd", 0.0),
    }


class Runner:
    def __init__(self, cfg: EvalConfig, pipeline: Pipeline, results: ResultStore, mask: Callable[[str], str] = lambda text: text,
                 judge: JevJudge | None = None, spend: Spend | None = None):
        self.cfg, self.pipeline, self.results, self.mask, self.judge = cfg, pipeline, results, mask, judge
        self.spend = spend or Spend(cfg.budget_usd)
        self._customer_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    def _attempt(self, case: dict, index: int, run_id: str) -> dict:
        try:
            observed = self.pipeline.run_attempt(case, index, run_id)
        except Exception as exc:
            # Only the class name is kept: the message of an unexpected error could carry request data.
            observed = Observed(turns=[], setup_error=f"{type(exc).__name__} while running the case")
        checks, unevaluated = run_checks(case["expect"], observed)
        judgments: list[dict] = []
        agreement: list[dict] = []
        if self.judge is not None:
            judgments, judge_checks, agreement = judging.judge_attempt(case, observed, self.judge)
            checks += judge_checks
        return {
            # A check with passed None (a doubtful or missing judgment) is neither a pass nor a fail.
            "attempt": index, "passed": not any(item.passed is False for item in checks), "needs_review": any(item.passed is None for item in checks),
            "checks": [{"name": item.name, "passed": item.passed, "detail": item.detail} for item in checks],
            "key_facts": key_facts(case["expect"], observed), "judgments": judgments, "agreement": agreement,
            "not_evaluated": unevaluated, "flow_state": observed.flow_state,
            "turns": [_turn_doc(turn, self.mask) for turn in observed.turns],
        }

    def run_case(self, case: dict, run_id: str) -> dict:
        critical = bool(case.get(self.cfg.critical_field))
        repeats = self.cfg.repeats if critical else 1
        # Cases for one customer never overlap: they share that customer's requests and login.
        login = case.get("login", "guest")
        lock = self._customer_locks[login] if login != "guest" else threading.Lock()
        started = datetime.now(timezone.utc)
        with lock:
            attempts = [self._attempt(case, index, run_id) for index in range(1, repeats + 1)]
        flags = [item["passed"] for item in attempts]
        result = {
            "run_id": run_id, "case_id": case["id"], "group": case["group"], "critical": critical, "repeats": repeats, "expect": case["expect"],
            "status": "done", "passed": all(flags), "pass_at_k": any(flags), "pass_pow_k": all(flags), "needs_review": any(item["needs_review"] for item in attempts),
            "attempts": attempts, "started_at": started, "ended_at": datetime.now(timezone.utc),
        }
        self.spend.add_bot(sum(turn["shadow_cost_usd"] or 0 for item in attempts for turn in item["turns"]))
        return result

    def _one(self, case: dict, run_id: str) -> dict:
        if self.spend.exhausted():
            result = {"run_id": run_id, "case_id": case["id"], "group": case["group"], "status": "skipped_budget", "passed": None}
        else:
            result = self.run_case(case, run_id)
        self.results.save_result(result)
        return result

    def run(self, cases: list[dict], run_id: str) -> list[dict]:
        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
            return list(pool.map(lambda case: self._one(case, run_id), cases))


# ---------------------------------------------------------------- summary

def totals(results: list[dict]) -> dict:
    done = [item for item in results if item["status"] == "done"]
    by_group: dict[str, dict] = {}
    for item in done:
        row = by_group.setdefault(item["group"], {"cases": 0, "passed": 0})
        row["cases"] += 1
        row["passed"] += int(item["passed"])
    turns = [turn for item in done for attempt in item["attempts"] for turn in attempt["turns"]]
    judgments = [entry for item in done for attempt in item["attempts"] for entry in attempt["judgments"]]
    return {
        "cases": len(done), "passed": sum(int(item["passed"]) for item in done), "skipped_budget": len(results) - len(done),
        "needs_review": sorted(item["case_id"] for item in done if item["needs_review"]),
        "by_group": by_group, "tokens_in": sum(turn["tokens_in"] for turn in turns), "tokens_out": sum(turn["tokens_out"] for turn in turns),
        "shadow_cost_usd": round(sum(turn["shadow_cost_usd"] or 0 for turn in turns), 6),
        "judgments": {"total": len(judgments), "cached": sum(entry["cached"] for entry in judgments), "review": sum(entry["status"] == "review" for entry in judgments),
                      "not_judged": sum(entry["status"] == "not_judged" for entry in judgments)},
        "unevaluated_cases": sorted({item["case_id"] for item in done for attempt in item["attempts"] if attempt["not_evaluated"]}),
    }


def rate(passed: int, cases: int) -> str:
    return f"{passed}/{cases} ({100 * passed / cases:.0f}%)" if cases else "0/0"


def show(item: dict, percent: bool = True) -> str:
    value = item["value"]
    if value is None:
        return "n/a"
    return f"{100 * value:.0f}%" if percent else f"{value:.0f}"


def metric_lines(overall: dict) -> list[str]:
    retrieval, answer, behaviour, performance = overall["retrieval"], overall["answer"], overall["behaviour"], overall["performance"]
    hits = ", ".join(f"{name} {show(item)}" for name, item in retrieval.items() if name.startswith("hit@"))
    return [
        f"Retrieval: {hits}, MRR {retrieval['mrr']['value'] if retrieval['mrr']['value'] is not None else 'n/a'}, context precision {show(retrieval['context_precision'])}",
        f"Answers: key facts {show(answer['key_fact_correctness'])}, groundedness {show(answer['groundedness_rate'])}",
        f"Behaviour: false answers {show(behaviour['false_answer_rate'])}, over-refusal {show(behaviour['over_refusal_rate'])}, route {show(behaviour['route_accuracy'])}, "
        f"tool {show(behaviour['tool_accuracy'])}, leakage {show(behaviour['leakage_rate'])}",
        f"Speed: p50 {show(performance['latency_p50_ms'], False)} ms, p95 {show(performance['latency_p95_ms'], False)} ms, {show(performance['tokens_per_turn'], False)} tokens and "
        f"{performance['model_calls_per_turn']['value'] if performance['model_calls_per_turn']['value'] is not None else 'n/a'} model calls per turn",
    ]


def summary_lines(run_id: str, results: list[dict], computed: dict | None = None, judge_line: str | None = None, kappa: str | None = None, cfg: EvalConfig | None = None) -> list[str]:
    summary = totals(results)
    lines = [f"Run {run_id}: passed {rate(summary['passed'], summary['cases'])}"]
    lines.append("By group: " + ", ".join(f"{name} {rate(row['passed'], row['cases'])}" for name, row in sorted(summary["by_group"].items(), key=lambda pair: GROUP_ORDER.index(pair[0]) if pair[0] in GROUP_ORDER else 99)))
    for item in [item for item in results if item["status"] == "done" and not item["passed"]]:
        failed = sorted({check["name"] for attempt in item["attempts"] for check in attempt["checks"] if check["passed"] is False})
        times = f" (passed {sum(a['passed'] for a in item['attempts'])} of {item['repeats']} runs)" if item["critical"] else ""
        lines.append(f"FAIL {item['case_id']}{times}: {', '.join(failed)}")
    if summary["needs_review"]:
        lines.append(f"Needs review (a judgment below the confidence threshold or not judged; counted as neither pass nor fail): {', '.join(summary['needs_review'])}")
    if summary["skipped_budget"]:
        lines.append(f"Stopped by the budget: {summary['skipped_budget']} case(s) not run.")
    judged = summary["judgments"]
    if judge_line or judged["not_judged"]:
        lines.append((judge_line or "Judge:") + (f" {judged['not_judged']} judgment(s) not judged (budget, no key or a failed call)." if judged["not_judged"] else ""))
    if computed:
        lines += metric_lines(computed["overall"])
    if kappa:
        lines.append(kappa)
    if summary["unevaluated_cases"]:
        lines.append(f"{len(summary['unevaluated_cases'])} case(s) carry fields only a person can settle (doc location, asks_for wording).")
    lines.append(f"Tokens {summary['tokens_in']} in / {summary['tokens_out']} out, bot cost at list price ${summary['shadow_cost_usd']:.4f}")
    return lines
