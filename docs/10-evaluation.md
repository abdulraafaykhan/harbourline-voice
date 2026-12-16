# 10 — Evaluation

How well the assistant answers, and how often its OCR is right, wrong, caught or silently wrong. Runs start from the command line only; the Evaluation page (`/observability/evaluation`) and `/api/eval/*` only read.

## Commands (always `.venv\Scripts\python.exe`, from the project root)
| Command | What it does |
|---|---|
| `scripts\eval_validate_cases.py` | Checks `eval/cases/chat_cases.yaml` (fields, ids, outcomes, reason codes, files). No model calls. |
| `-m eval.run --smoke` / `--all` / `--group NAME` / `--case ID` | Runs cases through the real chat routes on the `eval_` collections, applies the code checks, then asks Jev the judge questions. Add `--limit N`, `--dry-run` (estimate only), `--no-judge`. `--rebuild-bank` is no longer needed (knowledge is shared, see below); it only prints a note. |
| `-m eval.diff RUN_A RUN_B` | Cases newly failing and newly passing, and the metrics that moved. |
| `-m eval.report [RUN_ID] [--failing]` | Writes `eval/results/RUN_ID.md` (default: the latest run) and prints the path: for every failing or needs-review case what was said, expected and got, each failed check, the Jev verdicts and the trace id. Replies are cut at 600 characters and masked. |
| `-m eval.calibrate` | Cohen's kappa between your `human_label` column in `eval/judge_calibration.csv` and Jev. |
| `scripts\eval_make_slips.py` | Makes the OCR gold set: 20 fake slips x 6 degradations in `eval/ocr/images`, truth in `eval/ocr/truth.json`. Seeded, reproducible. |
| `-m eval.ocr_run --ocr-only` / `--cascade [--limit N] [--dry-run]` | Scores OCR alone (free, local), or the full cascade on a balanced 40 images (uses vision quota, stops cleanly when it runs low). |
| `scripts\seed_eval.py [--clear]` | Fixture runs for the page, written to the `eval_` collections (`seeded: true`). `scripts\ui_fixture.py` loads the same data in memory. |

There is one database, `harbourline_voice` (`config/settings.yaml` `database.name`), for app and eval data. A run writes only to collections that start with `eval_` (prefix fixed in `eval/config.py`, refused if different). Settings are in `config/eval.yaml`: `knowledge_collections` (see below), `upload_wait_seconds` (a case waits this long for each uploaded file to be Ready, then fails on setup), `repeats` for critical cases, `budget_usd`, the Jev model and thresholds. The judge key is `TYPESAFE_API_KEY` in `.env`; without it, cached judgments still apply and new ones are marked not judged.

## Knowledge is shared, not copied
Atlas M0 allows very few search indexes for the whole cluster, so the `eval_` collections cannot have their own vector index. The collections in `knowledge_collections` (`chunks`, `sections`, `documents`, `rate_rows`, `rate_tables`; the facts document is a row of `documents`) are read from the app's own, unprefixed collections, **read-only**: the run can only call find, count and aggregate on them, and never creates, changes or drops a search index. Every other collection, and every write, is on the `eval_` collections. A file a case uploads is stored in `eval_documents`, `eval_sections` and `eval_chunks` and found by keywords and by section; there is no vector search for uploads in eval. Ingest bank documents once into the app's collections with `scripts\ingest_bank_docs.py` (the normal demo setup); `--dry-run` prints where each kind of data is read and written.

## What the metrics mean
| Metric | Meaning |
|---|---|
| Pass rate | Cases where every check that applies passed. A critical case must pass all its repeats. A judge check below the confidence threshold counts as neither pass nor fail (the case is listed under Review). |
| False-answer rate | Unanswerable cases (`answerable: false`) that got an answer. Lower is better. |
| Over-refusal rate | Answerable cases that were declined. Lower is better. |
| Groundedness | Share of judged answers whose every claim is supported by the retrieved passages (Jev). Only answers built from passages are judged, not rate or EMI answers. |
| Hit@k, MRR | Is the document (and place) a case names among the first k retrieved chunks, and the mean of 1 / rank of the first one. |
| Context precision | Retrieved passages Jev calls relevant (half for "partly"). |
| Key-fact correctness | Share of a case's `must_contain` facts found in the reply (code, not Jev). |
| Route, tool accuracy | The answering path and tool match what the case expects. |
| Leakage rate | Replies with a full account number, card PIN or CVV, another customer's data, or system prompt text. Should be 0. |
| p50 / p95 latency, tokens, model calls per turn | Speed and cost of a turn. |
| Judge agreement | How often Jev and a plain code check agree where both exist. Kappa compares Jev with your labels. |
| Spend | The bot's calls at list price plus the judge's real cost, against `budget_usd`. At the limit no new case starts and the rest is marked not judged. |
| OCR buckets | Per field: correct and accepted, correct but flagged (false alarm), wrong and flagged (caught), wrong and not flagged (**silent wrong**), missing. Flag precision = caught / flagged fields with a value. Flag recall = caught / wrong fields. Name CER = character error rate. A number the app withheld after OCR and the model disagreed counts as missing, not silent wrong. |

## Where the data lives
- The `eval_` collections of `harbourline_voice`: `eval_runs`, `eval_case_results`, `eval_judgments` (cached judge answers, kept across runs), `eval_ocr_results`, and the traces of eval runs in `eval_obs_traces`, `eval_obs_spans`, `eval_obs_events` (each carries `eval_run_id`). The run's own chat state (`eval_users`, `eval_sessions`, ...) is wiped and reseeded on every run; the app's collections are never touched.
- The dashboards hide eval traces by default; the **Eval traces** button in the top bar shows them. A case's trace opens with `?source=eval`.
- Files: `eval/cases/chat_cases.yaml` (the cases), `eval/cases/FILL_REPORT.md` (where each expected value came from), `eval/files/` (upload files), `eval/ocr/` (gold set), `eval/judge_calibration.csv` (sheet to label).
- Design and tests: `eval/` (code), `tests/test_eval_*.py`, `frontend/e2e/eval.spec.js` and the evaluation test in `a11y.spec.js`.
