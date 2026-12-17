"""python -m eval.run --smoke | --all | --group NAME | --case ID  [--limit N] [--dry-run] [--no-judge]

Runs the cases in eval/cases/chat_cases.yaml against the real chat pipeline on the eval storage (its own SQLite file and eval_ Qdrant collections; config/eval.yaml), applies the code checks,
asks Jev the three judge questions where code cannot decide, and prints metrics. Real model calls are made unless --dry-run is given;
the estimate (including the Jev calls) is printed before anything starts.
"""
import argparse
from datetime import datetime, timezone

from eval import calibration, metrics, runner
from eval.config import EVAL_DB, EVAL_PREFIX, ROOT, EvalConfig, load_eval_config, load_jev_key
from eval.knowledge import describe
from scripts.eval_validate_cases import validate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.run", description=__doc__.splitlines()[0])
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument("--smoke", action="store_true", help="the quick set (cases marked smoke)")
    pick.add_argument("--all", action="store_true", dest="everything", help="every case")
    pick.add_argument("--group", help="one group, for example knowledge")
    pick.add_argument("--case", help="one case id, for example KB-01")
    parser.add_argument("--limit", type=int, help="run only the first N selected cases")
    parser.add_argument("--dry-run", action="store_true", help="validate, select and estimate; call nothing")
    parser.add_argument("--no-judge", action="store_true", help="code checks only; no Jev calls")
    # Kept so an old command line still works; the bank's documents are read from the app's own collections now (config/eval.yaml knowledge_collections).
    parser.add_argument("--rebuild-bank", action="store_true", help="no longer needed: prints where the knowledge is read from and does nothing")
    return parser


def run_document(run_id: str, options, cfg: EvalConfig, cases: list[dict]) -> dict:
    """The run row: what was run and with which models and thresholds. No credentials are in settings, only names and numbers."""
    from app import obs
    from app.config import get_settings
    settings, snapshot = get_settings(), obs.current_snapshot()
    config = {"snapshot_id": snapshot["snapshot_id"], "git_commit": snapshot["git_commit"], "models": settings.models.model_dump(),
              "fallback_chain": snapshot["fallback_chain"], "retrieval": settings.retrieval, "verify": settings.verify,
              "knowledge_path": settings.router["knowledge_path"], "prompt_hashes": snapshot["prompt_hashes"],
              "judge": {"model": cfg.jev.model, "version": cfg.jev.judge_version, "low_confidence": cfg.jev.low_confidence}}
    return {"run_id": run_id, "started_at": datetime.now(timezone.utc), "ended_at": None, "status": "running", "storage": {"sqlite": EVAL_DB.name, "qdrant_prefix": EVAL_PREFIX},
            "selection": {"smoke": options.smoke, "all": options.everything, "group": options.group, "case": options.case, "limit": options.limit, "case_ids": [case["id"] for case in cases]},
            "cases_file_hash": runner.cases_file_hash(), "eval_config": cfg.model_dump(), "config": obs.sanitize(config)}


def build_judge(cfg: EvalConfig, options, spend):
    """A judge that uses cached judgments always, and Jev when a key is set. None with --no-judge."""
    from eval import judge as judge_module, live
    if options.no_judge:
        return None
    key = load_jev_key()
    if key is None:
        print("WARNING: TYPESAFE_API_KEY is not set, so new judgments are marked not_judged (cached ones still apply).")
    client = judge_module.make_client(cfg.jev, key) if key else None
    return judge_module.JevJudge(cfg.jev, judge_module.StoreJudgments(), spend, client, clean=live.make_cleaner())


def judge_line(judge, spend) -> str:
    return f"Judge: {judge.calls} Jev call(s), {judge.cached} cached, spend ${spend.jev:.4f}."


def execute(options, cfg: EvalConfig, data: dict, cases: list[dict]) -> int:
    from app import obs
    from app.config import get_settings
    from app.ingest.store import close_db
    from app.log import mask_text
    from eval import live
    from eval.spend import Spend
    try:
        live.use_eval_db()
        observability = get_settings().observability
        # The checks read the stored traces, including message text, so content storage and capture are on for the eval process.
        observability.enabled = observability.store_content = True
        live.reset_eval_db()
        pipeline = live.LivePipeline(cfg, data["seed_aliases"])
        if not pipeline.store.bank_ready():
            print(f"WARNING: no bank documents in the app's Qdrant collections, so knowledge questions will be declined. Ingest them there (scripts\\ingest_bank_docs.py).")
        run_id = runner.new_run_id()
        obs.eval_run_id = run_id
        results = runner.StoreResults()
        results.start_run(run_document(run_id, options, cfg, cases))
        spend = Spend(cfg.budget_usd)
        judge = build_judge(cfg, options, spend)
        done = runner.Runner(cfg, pipeline, results, mask_text, judge=judge, spend=spend).run(cases, run_id)
        obs.writer.flush()
        computed = metrics.compute_all(done, cfg.metrics.hit_k)
        path = ROOT / cfg.calibration.file
        note = None
        if judge is not None and judge.items:
            note = calibration.write_sample(path, calibration.sample_rows(judge.items, cfg.calibration.sample_size, run_id))
        results.finish_run(run_id, {"ended_at": datetime.now(timezone.utc), "status": "done", "totals": runner.totals(done), "metrics": computed,
                                    "spend": {"bot_list_price_usd": round(spend.bot, 6), "jev_usd": round(spend.jev, 6)}})
        lines = runner.summary_lines(run_id, done, computed, judge_line(judge, spend) if judge else "Judge: off (--no-judge).", calibration.kappa_line(path), cfg)
        print("\n".join(lines + ([f"Calibration sheet: {note}"] if note else [])))
        return 0 if all(item["passed"] for item in done if item["status"] == "done") else 1
    finally:
        obs.eval_run_id = None
        close_db()


def main(argv: list[str] | None = None, cfg: EvalConfig | None = None) -> int:
    options = build_parser().parse_args(argv)
    cfg = cfg or load_eval_config()
    try:
        runner.assert_eval_prefix(EVAL_PREFIX)
        data, errors, _ = validate()
        if errors:
            print("\n".join(f"ERROR {error}" for error in errors))
            return 2
        cases = runner.select_cases(data, cfg, smoke=options.smoke, everything=options.everything, group=options.group, case=options.case, limit=options.limit)
        if not cases:
            raise runner.EvalError("no case matches that selection")
        from app.config import get_settings
        print(runner.describe_estimate(cases, runner.estimate_calls(cases, cfg), get_settings().quotas, None if options.no_judge else cfg))
        print(describe(cfg))
        if options.rebuild_bank:
            print("--rebuild-bank is no longer needed: the knowledge is shared, so nothing is ingested.")
        if options.dry_run:
            print(f"Jev key: {'found' if load_jev_key() else 'missing'}. Dry run: " + ", ".join(case["id"] for case in cases))
            return 0
        return execute(options, cfg, data, cases)
    except runner.EvalError as exc:
        print(f"ERROR {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
