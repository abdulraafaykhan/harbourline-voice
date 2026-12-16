"""Read-only evaluation routes under /api/eval (CLAUDE.md rule 14 applies as for /api/obs).

Every route is GET and needs the ADMIN_TOKEN in `X-Admin-Token`; a missing or wrong token answers 401 before anything is read. There is no
route that starts, changes or deletes a run: runs start from the command line only (python -m eval.run). The data is read from the
eval_ collections of the app's database (eval_runs, eval_case_results, eval_obs_traces, ...). Response shapes are documented on the functions in app/eval_queries.py.
"""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from app import eval_queries
from app.config import ROOT
from app.eval_store import EvalStore, get_eval_store
from app.obs_api import require_admin

router = APIRouter(prefix='/api/eval', dependencies=[Depends(require_admin)])
StoreDep = Annotated[EvalStore, Depends(get_eval_store)]


def _found(value):
    if value is None:
        raise HTTPException(status_code=404, detail='not found')
    return value


def calibration_file():
    from eval.config import load_eval_config
    return ROOT / load_eval_config().calibration.file


@router.get('/runs')
def runs(store: StoreDep, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    """Evaluation runs, newest first, each with its pass rate and the change against the previous run of the same scope. See eval_queries.runs."""
    return eval_queries.runs(store, limit)


@router.get('/runs/{run_id}')
def run_detail(run_id: str, store: StoreDep):
    """One run: scorecard, previous run's scorecard, per-group and per-intent rows, and whether it was cut short. See eval_queries.run_detail."""
    return _found(eval_queries.run_detail(store, run_id))


@router.get('/runs/{run_id}/cases')
def run_cases(run_id: str, store: StoreDep, only: Annotated[str | None, Query(pattern='^(failing|review)$')] = None):
    """The case results of a run with failed check names and trace ids. only=failing or only=review narrows the list. See eval_queries.cases."""
    return _found(eval_queries.cases(store, run_id, only))


@router.get('/runs/{run_id}/judge')
def run_judge(run_id: str, store: StoreDep):
    """Judge agreement with code, low-confidence and not-judged counts, spend against the budget, and kappa when the calibration sheet is labelled. See eval_queries.judge."""
    return _found(eval_queries.judge(store, run_id, calibration_file()))


@router.get('/diff')
def diff(store: StoreDep, a: str, b: str):
    """Cases newly failing and newly passing from run a to run b, and the metrics that moved. See eval_queries.diff."""
    return _found(eval_queries.diff(store, a, b))


@router.get('/ocr')
def ocr(store: StoreDep, limit: Annotated[int, Query(ge=1, le=100)] = 20):
    """OCR gold-set runs, newest first. See eval_queries.ocr_runs."""
    return eval_queries.ocr_runs(store, limit)


@router.get('/ocr/{run_id}')
def ocr_run(run_id: str, store: StoreDep):
    """One OCR run: metrics per mode (OCR-only, cascade) and per degradation, the silent-wrong examples, and whether the quota cut it short. See eval_queries.ocr_detail."""
    return _found(eval_queries.ocr_detail(store, run_id))
