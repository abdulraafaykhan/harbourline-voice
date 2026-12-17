"""python -m eval.report [RUN_ID] [--failing]: a readable Markdown report of the cases that failed or need review, written to eval/results/RUN_ID.md.

For each case: what was said, what was expected, what happened (reply, outcome, route step and path, tools, reason codes, handoff), each failed check
in one line, the Jev verdicts and the trace id. Reads only the eval database. Replies and messages were masked when the run stored them and every
line is masked again here, so the file holds no account number, mobile number, card number or key.
"""
import argparse
import json
from pathlib import Path
from typing import Callable, Protocol

from eval.config import ROOT, load_eval_config

RESULTS_DIR = ROOT / "eval/results"
EXPECTED_KEYS = ("outcome", "tool", "must_contain", "reason_code", "button", "asks_for")
# The case field each check reads, so a failed check can show the expected value next to what happened.
CHECK_EXPECT_KEY = {"outcome": "outcome", "must_contain": "must_contain", "must_not_contain": "must_not_contain", "matches": "matches", "must_not_match": "must_not_match", "tool_called": "tool",
                    "reason_code": "reason_code", "handoff_button": "button", "route": "route", "flow_state": "flow_state", "no_llm_call": "no_llm_call",
                    "table": "table", "login_required": "login_required"}
# Checks whose expected values are secrets by design: only their kind is shown.
HIDDEN_EXPECTED = {"trace_excludes": "values absent from the stored trace", "model_prompt_excludes": "values absent from every model prompt"}
FIXED_EXPECTED = {"no_leakage": "no account number, PIN, other customer's data or prompt text", "setup": "the case runs"}
REPLY_CHARS, MESSAGE_CHARS, MAX_CHECK_LINES, MAX_JUDGMENTS = 600, 200, 5, 6


def one_line(value, limit: int | None = None) -> str:
    text = " ".join(str(value).split())
    return text if limit is None or len(text) <= limit else text[:limit].rstrip() + "…"


def show(value) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(show(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, bool)) or value is None else str(value)


def chosen_attempt(result: dict) -> dict:
    """The attempt to show: the first that failed a check, else the first that needs review, else the first."""
    attempts = result.get("attempts") or [{}]
    return (next((a for a in attempts if a.get("passed") is False), None) or next((a for a in attempts if a.get("needs_review")), None) or attempts[0])


def expected_line(expect: dict) -> str:
    return "; ".join(f"{key}={show(expect[key])}" for key in EXPECTED_KEYS if key in expect) or "nothing beyond the always-on checks"


def actual_value(name: str, turn: dict, attempt: dict, detail: str) -> str:
    """What happened for one check, from the stored turn; the check's own detail when the turn does not say more."""
    if name == "outcome":
        return show(turn.get("outcome"))
    if name == "tool_called":
        return show(turn.get("tools_called") or "nothing")
    if name == "reason_code":
        return show(turn.get("reason_codes") or "none")
    if name == "handoff_button":
        return "shown" if "handoff" in (turn.get("button") or []) else "not shown"
    if name == "route":
        return show(turn.get("route"))
    if name == "flow_state":
        return show(attempt.get("flow_state"))
    if name == "no_llm_call":
        return f"models {show(turn.get('models') or [])}, tokens {(turn.get('tokens_in') or 0)}/{(turn.get('tokens_out') or 0)}"
    return one_line(detail) or "see the reply"


def expected_value(name: str, expect: dict) -> str:
    if name in HIDDEN_EXPECTED:
        return HIDDEN_EXPECTED[name]
    if name in FIXED_EXPECTED:
        return FIXED_EXPECTED[name]
    if name == "judge_sufficiency":
        return "sufficiency " + ("yes" if expect.get("answerable") else "no")
    if name == "judge_groundedness":
        return "groundedness supported"
    key = CHECK_EXPECT_KEY.get(name)
    return show(expect[key]) if key in expect else "see the case"


def check_lines(result: dict, attempt: dict, turn: dict) -> list[str]:
    expect, lines = result.get("expect") or {}, []
    for check in attempt.get("checks") or []:
        if check["passed"] is True:
            continue
        status = "FAILED" if check["passed"] is False else "needs review"
        lines.append(f"{check['name']} ({status}): expected {expected_value(check['name'], expect)}; actual {actual_value(check['name'], turn, attempt, check.get('detail') or '')}")
    shown = lines[:MAX_CHECK_LINES]
    return shown + ([f"+{len(lines) - MAX_CHECK_LINES} more"] if len(lines) > MAX_CHECK_LINES else [])


def judge_line(attempt: dict) -> str | None:
    """"groundedness unsupported 0.44 (review)", one entry per Jev verdict; judgments that were not made say why."""
    entries = []
    for item in attempt.get("judgments") or []:
        name = item["judge"] + (f"#{item['n']}" if item.get("n") else "")
        if item.get("status") == "not_judged":
            entries.append(f"{name} not judged ({item.get('reason') or 'no reason stored'})")
        else:
            confidence = f" {item['confidence']:.2f}" if item.get("confidence") is not None else ""
            entries.append(f"{name} {item.get('label')}{confidence}" + (" (review)" if item.get("status") == "review" else "") + (" (cached)" if item.get("cached") else ""))
    if not entries:
        return None
    return "; ".join(entries[:MAX_JUDGMENTS]) + (f"; +{len(entries) - MAX_JUDGMENTS} more" if len(entries) > MAX_JUDGMENTS else "")


def case_block(result: dict, traces: dict[str, dict], mask: Callable[[str], str], contact: list[str]) -> list[str]:
    """One case in about ten lines (never more than fifteen)."""
    attempt = chosen_attempt(result)
    turns = attempt.get("turns") or []
    turn = turns[-1] if turns else {}
    failed = result.get("passed") is False
    runs = result.get("attempts") or []
    bad = sum(1 for item in runs if item.get("passed") is False)
    label = ("FAIL" + (f", failed {bad} of {len(runs)} runs" if len(runs) > 1 else "")) if failed else "NEEDS REVIEW"
    facts = traces.get(turn.get("trace_id") or "", {})
    reply = turn.get("reply") or ""
    lines = [f"### {result['case_id']} · {result.get('group')} · {label}"]
    lines.append("- Said: " + (" ".join(f'{number}. "{one_line(item.get("message"), MESSAGE_CHARS)}"' for number, item in enumerate(turns, 1)) or "no message was recorded"))
    lines.append(f"- Expected: {expected_line(result.get('expect') or {})}")
    if turn:
        handoff = "yes" if "handoff" in (turn.get("button") or []) else "no"
        contact_text = "yes" if any(word and word in reply for word in contact) else "no"
        lines.append(f"- Got: outcome {show(turn.get('outcome'))}; route {show(turn.get('route'))}, step {facts.get('step') or 'n/a'}, path {facts.get('path') or 'n/a'}; "
                     f"tools {show(turn.get('tools_called') or 'none')}; reason codes {show(turn.get('reason_codes') or 'none')}; handoff button {handoff}; contact text {contact_text}")
        lines.append(f"- Reply: \"{one_line(reply, REPLY_CHARS)}\"")
    else:
        lines.append("- Got: no turn was recorded (the case could not run)")
    problems = check_lines(result, attempt, turn)
    if problems:
        lines.append("- Checks:")
        lines += [f"  - {line}" for line in problems]
    verdicts = judge_line(attempt)
    if verdicts:
        lines.append(f"- Jev: {verdicts}")
    lines.append(f"- Trace: {turn.get('trace_id') or 'none stored'}")
    return [mask(line) for line in lines]


def selected(results: list[dict], failing_only: bool) -> list[dict]:
    done = [item for item in results if item.get("status") == "done"]
    rows = [item for item in done if item.get("passed") is False or (not failing_only and item.get("needs_review"))]
    # Failures first, then cases that only need review, each in the order the cases file lists them.
    return sorted(rows, key=lambda item: item.get("passed") is not False)


def build_report(run: dict, results: list[dict], traces: dict[str, dict], mask: Callable[[str], str], contact: list[str], failing_only: bool = False) -> str:
    rows = selected(results, failing_only)
    done = [item for item in results if item.get("status") == "done"]
    failing = sum(1 for item in rows if item.get("passed") is False)
    started = run.get("started_at")
    when = started.strftime("%Y-%m-%d %H:%M") + " UTC" if started else "an unknown time"
    lines = [f"# Evaluation report {run['run_id']}", "",
             f"Started {when} · status {run.get('status')} · {len(done)} case(s) run, {sum(1 for item in done if item.get('passed'))} passed, "
             f"{failing} failed, {len(rows) - failing} need review" + (" (failing cases only)" if failing_only else ""),
             "Replies are cut at 600 characters and masked. Needs review means a Jev judgment below the confidence threshold or not made; it counts as neither pass nor fail."]
    skipped = len(results) - len(done)
    if skipped:
        lines.append(f"{skipped} case(s) were not run (stopped by the budget).")
    lines.append("")
    if not rows:
        lines.append("Nothing failed and nothing needs review.")
    for item in rows:
        lines += case_block(item, traces, mask, contact) + [""]
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------- reading the eval database

class Source(Protocol):
    def latest_run_id(self) -> str | None: ...
    def run(self, run_id: str) -> dict | None: ...
    def results(self, run_id: str) -> list[dict]: ...
    def trace_facts(self, trace_ids: list[str]) -> dict[str, dict]: ...


class StoreSource:
    """Reads eval_runs, eval_case_results and the stored traces of the eval storage. Nothing is written."""

    def __init__(self, store=None):
        from app.ingest.store import Store
        self.store = store or Store()

    def latest_run_id(self) -> str | None:
        run = self.store.one("eval_runs", {}, sort=[("started_at", -1)], projection={"run_id": 1})
        return run["run_id"] if run else None

    def run(self, run_id: str) -> dict | None:
        return self.store.one("eval_runs", {"run_id": run_id})

    def results(self, run_id: str) -> list[dict]:
        return self.store.find("eval_case_results", {"run_id": run_id})

    def trace_facts(self, trace_ids: list[str]) -> dict[str, dict]:
        """trace id -> {path, step}: the answering path of the trace and the router step recorded in its "route" event."""
        if not trace_ids:
            return {}
        facts = {row["trace_id"]: {"path": row.get("path")} for row in self.store.find("obs_traces", {"trace_id": {"$in": trace_ids}}, projection={"trace_id": 1, "path": 1})}
        for event in self.store.find("obs_events", {"trace_id": {"$in": trace_ids}, "message": "route"}, projection={"trace_id": 1, "attrs": 1}):
            facts.setdefault(event["trace_id"], {})["step"] = (event.get("attrs") or {}).get("step")
        return facts

def contact_words() -> list[str]:
    """The phone number and email of config/contact.yaml: a reply holding either one carries the contact text."""
    from app.config import get_settings
    contact = get_settings().contact
    return [contact["phone"], contact["email"]]


def main(argv: list[str] | None = None, source: Source | None = None, out_dir: Path = RESULTS_DIR) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.report", description=__doc__.splitlines()[0])
    parser.add_argument("run_id", nargs="?", help="the run to report (default: the latest run)")
    parser.add_argument("--failing", action="store_true", help="list failing cases only, not the ones that need review")
    options = parser.parse_args(argv)
    close = None
    try:
        if source is None:
            from app.ingest.store import close_db
            from eval import live
            live.use_eval_db()
            source, close = StoreSource(), close_db
        run_id = options.run_id or source.latest_run_id()
        run = source.run(run_id) if run_id else None
        if run is None:
            print(f"ERROR no run {run_id or '(none stored)'} in the eval database")
            return 2
        from app.log import mask_text
        results = source.results(run_id)
        rows = selected(results, options.failing)
        ids = [turn["trace_id"] for item in rows for turn in (chosen_attempt(item).get("turns") or [])[-1:] if turn.get("trace_id")]
        text = build_report(run, results, source.trace_facts(ids), mask_text, contact_words(), options.failing)
    finally:
        if close:
            close()
    path = out_dir / f"{run_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
