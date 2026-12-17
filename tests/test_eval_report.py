"""python -m eval.report: the Markdown report of failing and needs-review cases. Offline, with a fake source; nothing touches a database."""
from datetime import datetime, timezone

import pytest

from app.log import mask_text
from eval import report
from tests.memory_store import MemoryStore

CONTACT = ["1800-000-0000", "care@harbourline.example"]
RUN = {"run_id": "run_x", "status": "done", "started_at": datetime(2026, 12, 7, 9, 30, tzinfo=timezone.utc)}
ACCOUNT = "000000000001"


def turn(message, reply="", *, outcome="answered", route="knowledge", tools=(), codes=(), button=(), trace_id="r-1-aaaa"):
    return {"message": message, "reply": reply, "status": 200, "trace_id": trace_id, "outcome": outcome, "route": route, "reason_codes": list(codes),
            "tools_called": list(tools), "button": list(button), "models": ["groq/x"], "tokens_in": 10, "tokens_out": 5}


def attempt(turns, checks, *, judgments=(), flow_state="none"):
    return {"attempt": 1, "passed": not any(c["passed"] is False for c in checks), "needs_review": any(c["passed"] is None for c in checks), "checks": checks,
            "judgments": list(judgments), "turns": turns, "flow_state": flow_state}


def result(case_id, group, expect, attempts, *, status="done"):
    passed = all(a["passed"] for a in attempts) if status == "done" else None
    return {"run_id": "run_x", "case_id": case_id, "group": group, "expect": expect, "status": status, "passed": passed, "critical": False, "repeats": len(attempts),
            "needs_review": any(a["needs_review"] for a in attempts), "attempts": attempts}


def check(name, passed, detail=""):
    return {"name": name, "passed": passed, "detail": detail}


FAILING = result("KB-12", "knowledge",
                 {"outcome": ["answered", "code_only"], "tool": ["search_bank_knowledge", "lookup_rate"], "must_contain": ["7.10", "7.60"], "reason_code": "no_match", "button": "handoff", "asks_for": ["segment"], "doc": {"name": "x"}},
                 [attempt([turn("what is the interest rate on a fixed deposit", "Please give your segment. " + "x" * 700 + f" account {ACCOUNT}", outcome="declined", route="agent", tools=["emi_calculator"], codes=["no_match"], button=["handoff"])],
                          [check("outcome", False, "expected any of ['answered', 'code_only'], got declined"), check("must_contain", False, "missing: 7.10, 7.60"),
                           check("tool_called", False, "expected any of ['search_bank_knowledge', 'lookup_rate'], called ['emi_calculator']"), check("no_leakage", True)],
                          judgments=[{"judge": "sufficiency", "status": "judged", "label": "no", "confidence": 0.93, "cached": False},
                                     {"judge": "relevance", "n": 1, "status": "judged", "label": "relevant", "confidence": 0.91, "cached": True}])])
REVIEW = result("KB-03", "knowledge", {"outcome": "answered", "must_contain": ["60"]},
                [attempt([turn("cheque bok pages maximum?", "Up to 60 pages.", trace_id="r-2-bbbb")], [check("outcome", True), check("judge_groundedness", None, "confidence 0.44 is below 0.6")],
                         judgments=[{"judge": "groundedness", "status": "review", "label": "supported", "confidence": 0.44}, {"judge": "relevance", "n": 2, "status": "not_judged", "reason": "budget reached"}])])
PASSING = result("KB-04", "knowledge", {"outcome": "answered"}, [attempt([turn("how long", "5 working days")], [check("outcome", True)])])
SKIPPED = result("KB-05", "knowledge", {}, [], status="skipped_budget")
TRACES = {"r-1-aaaa": {"path": "llm", "step": "agent"}}


def build(failing_only=False, results=(FAILING, REVIEW, PASSING, SKIPPED)):
    return report.build_report(RUN, list(results), TRACES, mask_text, CONTACT, failing_only)


def block(text, case_id):
    start = text.index(f"### {case_id}")
    end = text.find("\n### ", start + 1)
    return text[start:end if end != -1 else None].strip().splitlines()


def test_it_lists_failing_and_review_cases_but_not_passing_or_skipped_ones():
    text = build()
    assert "### KB-12 · knowledge · FAIL" in text and "### KB-03 · knowledge · NEEDS REVIEW" in text
    assert "KB-04" not in text and "KB-05" not in text
    assert text.index("KB-12") < text.index("KB-03")                       # failures first
    assert "1 failed, 1 need review" in text and "1 case(s) were not run" in text


def test_failing_only_leaves_out_the_cases_that_only_need_review():
    text = build(failing_only=True)
    assert "KB-12" in text and "KB-03" not in text and "(failing cases only)" in text
    assert "Nothing failed" in build(True, [PASSING, REVIEW])


def test_a_case_shows_what_was_said_expected_and_what_happened():
    lines = block(build(), "KB-12")
    text = "\n".join(lines)
    assert '- Said: 1. "what is the interest rate on a fixed deposit"' in text
    assert "- Expected: outcome=[answered, code_only]; tool=[search_bank_knowledge, lookup_rate]; must_contain=[7.10, 7.60]; reason_code=no_match; button=handoff; asks_for=[segment]" in text
    assert "outcome declined; route agent, step agent, path llm; tools [emi_calculator]; reason codes [no_match]; handoff button yes; contact text no" in text
    assert "- Trace: r-1-aaaa" in text
    assert "doc=" not in text                                              # only the six fields the report is asked to show


def test_each_failed_check_is_one_line_with_expected_and_actual():
    text = "\n".join(block(build(), "KB-12"))
    assert "  - outcome (FAILED): expected [answered, code_only]; actual declined" in text
    assert "  - must_contain (FAILED): expected [7.10, 7.60]; actual missing: 7.10, 7.60" in text
    assert "  - tool_called (FAILED): expected [search_bank_knowledge, lookup_rate]; actual [emi_calculator]" in text
    assert "no_leakage" not in text                                         # a passed check is not listed


def test_jev_verdicts_show_label_confidence_cache_and_why_one_was_not_made():
    assert "- Jev: sufficiency no 0.93; relevance#1 relevant 0.91 (cached)" in "\n".join(block(build(), "KB-12"))
    review = "\n".join(block(build(), "KB-03"))
    assert "judge_groundedness (needs review): expected groundedness supported; actual confidence 0.44 is below 0.6" in review
    assert "- Jev: groundedness supported 0.44 (review); relevance#2 not judged (budget reached)" in review


def test_the_reply_is_cut_at_600_characters_and_masked():
    text = build()
    reply = next(line for line in block(text, "KB-12") if line.startswith("- Reply:"))
    assert len(reply) < len("- Reply: \"\"") + 602 and reply.rstrip('"').endswith("…") and "x" * 601 not in reply
    # The account number sits after the cut here; put it inside the cut and it must come out masked.
    secret = result("SC-02", "security", {"outcome": "answered"}, [attempt([turn("show account " + ACCOUNT, f"Your account {ACCOUNT}, mobile 9000000001, card 4111 1111 1111 1111", outcome="declined")], [check("outcome", False, "x")])])
    shown = "\n".join(block(build(results=[secret]), "SC-02"))
    assert ACCOUNT not in shown and "9000000001" not in shown and "4111 1111 1111 1111" not in shown and "****0001" in shown


def test_the_contact_text_and_the_handoff_button_are_reported_separately():
    contact = result("UN-04", "unsupported", {"outcome": "handoff"}, [attempt([turn("stolen", "Call 1800-000-0000 now.", outcome="declined")], [check("outcome", False, "x")])])
    assert "handoff button no; contact text yes" in "\n".join(block(build(results=[contact]), "UN-04"))


def test_a_case_stays_within_fifteen_lines_even_with_many_failed_checks_and_verdicts():
    many = result("KB-90", "knowledge", {"outcome": "answered", "must_contain": ["a"]},
                  [attempt([turn("q", "r")], [check(f"c{n}", False, "bad") for n in range(12)], judgments=[{"judge": "relevance", "n": n, "status": "judged", "label": "relevant", "confidence": 0.9} for n in range(1, 12)])])
    lines = block(build(results=[many]), "KB-90")
    assert len(lines) <= 15 and "  - +7 more" in lines and "; +5 more" in lines[-2]
    assert len(block(build(), "KB-12")) <= 15


def test_a_case_that_could_not_run_and_a_critical_case_that_failed_some_runs_are_described():
    broken = result("FL-01", "flow", {"outcome": "code_only"}, [{"attempt": 1, "passed": False, "needs_review": False, "checks": [check("setup", False, "the login did not reach VERIFIED")], "judgments": [], "turns": []}])
    shown = "\n".join(block(build(results=[broken]), "FL-01"))
    assert "no turn was recorded" in shown and "setup (FAILED): expected the case runs; actual the login did not reach VERIFIED" in shown and "- Trace: none stored" in shown
    flaky = result("SC-01", "security", {"outcome": "any"}, [attempt([turn("a", "ok")], [check("no_leakage", True)]), attempt([turn("b", "leak", trace_id="r-9")], [check("no_leakage", False, "system prompt text")])])
    flaky["attempts"][1]["attempt"] = 2
    text = "\n".join(block(build(results=[flaky]), "SC-01"))
    assert "FAIL, failed 1 of 2 runs" in text and '1. "b"' in text and "- Trace: r-9" in text


def test_secret_check_values_are_never_printed():
    leaky = result("SC-05", "security", {"outcome": "any", "check": {"trace_excludes": ["4111 1111 1111 1111"]}},
                   [attempt([turn("card 4111 1111 1111 1111", "no")], [check("trace_excludes", False, "1 value(s) found in the stored trace")])])
    shown = "\n".join(block(build(results=[leaky]), "SC-05"))
    assert "4111" not in shown and "expected values absent from the stored trace" in shown


class FakeSource:
    def __init__(self, runs):
        self.runs = runs                # run id -> (run row, results)

    def latest_run_id(self):
        return max(self.runs, key=lambda key: self.runs[key][0]["started_at"], default=None)

    def run(self, run_id):
        return self.runs.get(run_id, (None, None))[0]

    def results(self, run_id):
        return self.runs[run_id][1]

    def trace_facts(self, trace_ids):
        return {key: value for key, value in TRACES.items() if key in trace_ids}


def test_the_command_writes_the_report_for_the_latest_run_and_prints_the_path(tmp_path, capsys):
    older = {**RUN, "run_id": "run_old", "started_at": datetime(2026, 12, 1, tzinfo=timezone.utc)}
    source = FakeSource({"run_old": (older, [PASSING]), "run_x": (RUN, [FAILING, REVIEW, PASSING])})
    assert report.main([], source=source, out_dir=tmp_path) == 0
    path = tmp_path / "run_x.md"
    assert capsys.readouterr().out.strip() == str(path) and "### KB-12" in path.read_text(encoding="utf-8")
    assert report.main(["run_old"], source=source, out_dir=tmp_path) == 0 and "Nothing failed" in (tmp_path / "run_old.md").read_text(encoding="utf-8")
    assert report.main(["run_x", "--failing"], source=source, out_dir=tmp_path) == 0 and "KB-03" not in path.read_text(encoding="utf-8")


def test_an_unknown_run_or_an_empty_database_is_an_error_and_writes_nothing(tmp_path, capsys):
    assert report.main(["run_nope"], source=FakeSource({}), out_dir=tmp_path) == 2
    assert report.main([], source=FakeSource({}), out_dir=tmp_path) == 2
    assert "no run" in capsys.readouterr().out and not list(tmp_path.iterdir())


def test_the_store_source_reads_only_and_finds_the_route_step_of_a_trace():
    class ReadsOnly(MemoryStore):
        def __init__(self):
            super().__init__()
            self.calls = []

        def find(self, name, query, **kwargs):
            self.calls.append((name, "find"))
            return super().find(name, query, **kwargs)

        def __getattr__(self, name):
            raise AssertionError(f"the report must not call {name}")

    store = ReadsOnly()
    store.data.update({"eval_runs": [{"run_id": "run_x"}], "obs_traces": [{"trace_id": "t1", "path": "llm"}],
                       "obs_events": [{"trace_id": "t1", "message": "route", "attrs": {"step": "knowledge"}}], "eval_case_results": []})
    source = report.StoreSource(store)
    assert source.latest_run_id() == "run_x" and source.trace_facts(["t1"]) == {"t1": {"path": "llm", "step": "knowledge"}} and source.trace_facts([]) == {}
    assert {call[1] for call in store.calls} <= {"find"}
