"""python -m eval.diff RUN_A RUN_B: which cases started failing or passing between two runs, and how the metrics moved."""
import argparse

from eval import metrics
from eval.config import load_eval_config


def verdicts(results: list[dict]) -> dict[str, bool | None]:
    """case id -> passed, or None when the case was not run (stopped by the budget)."""
    return {item["case_id"]: item["passed"] if item.get("status") == "done" else None for item in results}


def failed_checks(results: list[dict], case_id: str) -> list[str]:
    for item in results:
        if item["case_id"] == case_id and item.get("status") == "done":
            return sorted({check["name"] for attempt in item["attempts"] for check in attempt["checks"] if check["passed"] is False})
    return []


def diff_runs(a_results: list[dict], b_results: list[dict]) -> dict:
    a, b = verdicts(a_results), verdicts(b_results)
    both = sorted(set(a) & set(b))
    return {
        "newly_failing": [{"case": case, "failed": failed_checks(b_results, case)} for case in both if a[case] is True and b[case] is False],
        "newly_passing": [case for case in both if a[case] is False and b[case] is True],
        "only_in_a": sorted(set(a) - set(b)), "only_in_b": sorted(set(b) - set(a)),
    }


def metric_deltas(a: dict, b: dict) -> list[dict]:
    """Every overall metric whose value differs, as {metric, a, b, delta}; a metric missing on one side shows None."""
    first, second = metrics.flat(a["overall"]), metrics.flat(b["overall"])
    rows = []
    for name in sorted(set(first) | set(second)):
        x, y = first.get(name), second.get(name)
        if x != y:
            rows.append({"metric": name, "a": x, "b": y, "delta": None if x is None or y is None else round(y - x, 4)})
    return rows


def diff_lines(a_id: str, b_id: str, cases: dict, deltas: list[dict]) -> list[str]:
    lines = [f"Diff {a_id} -> {b_id}"]
    lines.append(f"Newly failing ({len(cases['newly_failing'])}): " + (", ".join(f"{item['case']} [{', '.join(item['failed']) or 'no failed check recorded'}]" for item in cases["newly_failing"]) or "none"))
    lines.append(f"Newly passing ({len(cases['newly_passing'])}): " + (", ".join(cases["newly_passing"]) or "none"))
    if cases["only_in_a"] or cases["only_in_b"]:
        lines.append(f"Only in {a_id}: {', '.join(cases['only_in_a']) or 'none'}; only in {b_id}: {', '.join(cases['only_in_b']) or 'none'}")
    lines.append("Metric changes: " + ("none" if not deltas else ""))
    lines += [f"  {row['metric']}: {row['a']} -> {row['b']}" + ("" if row["delta"] is None else f" ({row['delta']:+})") for row in deltas]
    return lines


def load_run(run_id: str, hit_k: list[int]) -> tuple[list[dict], dict]:
    from app.ingest.store import Store
    store = Store()
    run = store.one("eval_runs", {"run_id": run_id})
    if run is None:
        raise SystemExit(f"ERROR no run {run_id} in the eval database")
    results = store.find("eval_case_results", {"run_id": run_id})
    # A run stored before metrics existed gets them computed from its results.
    return results, run.get("metrics") or metrics.compute_all(results, hit_k)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.diff", description=__doc__.splitlines()[0])
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    options = parser.parse_args(argv)
    from app.ingest.store import close_db
    from eval import live
    cfg = load_eval_config()
    try:
        live.use_eval_db()
        a_results, a_metrics = load_run(options.run_a, cfg.metrics.hit_k)
        b_results, b_metrics = load_run(options.run_b, cfg.metrics.hit_k)
    finally:
        close_db()
    print("\n".join(diff_lines(options.run_a, options.run_b, diff_runs(a_results, b_results), metric_deltas(a_metrics, b_metrics))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
