"""Read-only access to the evaluation collections from the running app.

The evaluation runner writes its results (and the traces of its runs) to the eval_ collections of the app's own database
(eval_runs, eval_case_results, eval_obs_traces, ...). The app reads them from there to show the Evaluation page.
This class has no write method, so no route can change what a run stored.
"""
from app.db import get_db, physical_name


def eval_prefix() -> str:
    from eval.config import EVAL_PREFIX
    return EVAL_PREFIX


class EvalStore:
    def __init__(self, db=None):
        self._db = db

    @property
    def db(self):
        if self._db is None:
            self._db = get_db()
        return self._db

    def _collection(self, name: str):
        # Always the eval_ collection, whatever prefix this process has: the app itself runs with none.
        return self.db[physical_name(name, eval_prefix())]

    def one(self, name: str, query: dict, **kwargs):
        return self._collection(name).find_one(query, **kwargs)

    def find(self, name: str, query: dict, *, sort=None, limit: int = 0, projection=None):
        cursor = self._collection(name).find(query, projection)
        if sort:
            cursor = cursor.sort(sort)
        if limit:
            cursor = cursor.limit(limit)
        return list(cursor)


def get_eval_store() -> EvalStore:
    return EvalStore()
