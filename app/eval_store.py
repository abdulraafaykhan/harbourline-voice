"""Read-only access to the evaluation results from the running app.

The evaluation runner writes its results (and the traces of its runs) to its own SQLite file (eval/config.py EVAL_DB):
eval_runs, eval_case_results, obs_traces, ... The app reads them from there to show the Evaluation page.
This class has no write method, and the file is opened read only, so no route can change what a run stored.
"""
import sqlite3

from app.ingest.store import Store, reading


def eval_file():
    from eval.config import EVAL_DB
    return EVAL_DB


class EvalStore:
    def __init__(self, store=None):
        self.store = store or Store()

    def _read(self, call):
        path = eval_file()
        # No run yet: the file or its tables do not exist, which reads as "no results".
        if not path.exists():
            return None
        try:
            with reading(path):
                return call()
        except sqlite3.OperationalError:
            return None

    def one(self, name: str, query: dict, **kwargs):
        return self._read(lambda: self.store.one(name, query, **kwargs))

    def find(self, name: str, query: dict, *, sort=None, limit: int = 0, projection=None):
        return self._read(lambda: self.store.find(name, query, sort=sort, limit=limit, projection=projection)) or []


def get_eval_store() -> EvalStore:
    return EvalStore()
