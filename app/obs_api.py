"""Read-only observability routes (docs/08 section 6, CLAUDE.md rule 14).

Every route is GET and needs the ADMIN_TOKEN from .env in the `X-Admin-Token` header; a missing or wrong token
(or no ADMIN_TOKEN configured at all) answers 401 before any query runs. Response shapes are documented on the
functions in app/obs_queries.py.
"""

import hmac
from datetime import datetime, timezone
from typing import Annotated, Callable

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import JSONResponse, Response

from app import obs_files, obs_queries, previews
from app.config import get_settings
from app.eval_store import EvalStore, get_eval_store
from app.ingest.store import Store
from app.obs_queries import Filters


def require_admin(x_admin_token: Annotated[str | None, Header()] = None) -> None:
    expected = get_settings().secrets.admin_token
    # compare_digest keeps the check constant-time; an unset token means nobody is let in.
    if not expected or not x_admin_token or not hmac.compare_digest(x_admin_token.encode(), expected.get_secret_value().encode()):
        raise HTTPException(status_code=401, detail='unauthorized')


def get_store() -> Store:
    return Store()


def _utc(value: datetime | None) -> datetime | None:
    return value if value is None or value.tzinfo else value.replace(tzinfo=timezone.utc)


def common_filters(
    from_: Annotated[datetime | None, Query(alias='from')] = None,
    to: datetime | None = None,
    session_id: str | None = None,
    model: str | None = None,
    tool: str | None = None,
    status: Annotated[str | None, Query(pattern='^(ok|error|partial)$')] = None,
    outcome: str | None = None,
    intent: str | None = None,
    reason: str | None = None,
    limit: Annotated[int | None, Query(ge=1)] = None,
    cursor: str | None = None,
    include_eval: bool = False,
) -> Filters:
    """The shared filters: from/to (ISO 8601, default = last observability.default_time_range), session_id, model, tool, status, outcome, intent, reason (a reason code), limit, cursor,
    include_eval (true also shows the traces and spans written by evaluation runs, which are hidden by default)."""
    try:
        return obs_queries.default_filters(start=_utc(from_), end=_utc(to), session_id=session_id, model=model, tool=tool, status=status, outcome=outcome, intent=intent, reason=reason, limit=limit, cursor=cursor, include_eval=include_eval)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


def _run(function: Callable, store: Store, *args):
    try:
        return function(store, *args)
    except ValueError as exc:  # a malformed cursor
        raise HTTPException(status_code=422, detail=str(exc)) from None


router = APIRouter(prefix='/api/obs', dependencies=[Depends(require_admin)])
Common = Annotated[Filters, Depends(common_filters)]
StoreDep = Annotated[Store, Depends(get_store)]


def _list_route(path: str, function: Callable) -> None:
    def endpoint(f: Common, store: StoreDep):
        return _run(function, store, f)
    endpoint.__doc__ = function.__doc__
    router.add_api_route(path, endpoint, methods=['GET'], name=function.__name__)


for _path, _function in (
    ('/overview', obs_queries.overview), ('/sessions', obs_queries.sessions), ('/traces', obs_queries.traces), ('/llm', obs_queries.llm),
    ('/tools', obs_queries.tools), ('/rag', obs_queries.rag), ('/ingestion', obs_queries.ingestion), ('/ocr', obs_queries.ocr),
    ('/funnels', obs_queries.funnels), ('/errors', obs_queries.errors), ('/security', obs_queries.security), ('/system', obs_queries.system),
):
    _list_route(_path, _function)


@router.get('/documents')
def documents(f: Common, store: StoreDep, owner: Annotated[str | None, Query(pattern='^(customer|bank)$')] = None, type: str | None = None):
    """The files the system worked on: customer uploads in the time range and every bank document. Filters: owner, type (file extension). See obs_files.documents."""
    return _run(lambda s, filters: obs_files.documents(s, filters, owner, type), store, f)


@router.get('/documents/{doc_id}')
def document_detail(doc_id: str, store: StoreDep):
    """One document with its pages and, for images, the OCR blocks and field comparison. See obs_files.document_detail."""
    found = obs_files.document_detail(store, doc_id)
    if found is None:
        raise HTTPException(status_code=404, detail='not found')
    return found


@router.get('/previews/{preview_id}')
def preview(preview_id: str, store: StoreDep, variant: str = 'page'):
    """A preview rendered from the stored original: JPEG bytes for pages, slides and images (variant thumb|page|full), JSON for tables and text.
    The id is looked up in the database; 404 when unknown, 410 when the original is gone ('expired') or was never kept ('off')."""
    try:
        kind, body = previews.get_preview(store, preview_id, variant)
    except previews.PreviewError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc) or 'not found') from None
    except Exception:
        raise HTTPException(status_code=422, detail='unreadable') from None
    headers = {'Cache-Control': 'private, max-age=300', 'X-Content-Type-Options': 'nosniff'}
    return Response(body, media_type='image/jpeg', headers=headers) if kind == 'image' else JSONResponse(body, headers=headers)


@router.get('/retrievals')
def retrievals(f: Common, store: StoreDep, document: str | None = None, location: str | None = None, cited: bool | None = None):
    """Every retrieved chunk: document, exact location, scores, used and cited, plus top documents, top pages and never-retrieved documents. See obs_files.retrievals."""
    return _run(lambda s, filters: obs_files.retrievals(s, filters, document, location, cited), store, f)


@router.get('/retrievals/{trace_id}')
def retrieval_detail(trace_id: str, store: StoreDep):
    """The searches of one trace with each hit's chunk text, location, preview and highlight, and the answer sentences that cite it. See obs_files.retrieval_detail."""
    found = obs_files.retrieval_detail(store, trace_id)
    if found is None:
        raise HTTPException(status_code=404, detail='not found')
    return found


@router.get('/sessions/{session_id}')
def session_detail(session_id: str, store: StoreDep):
    found = obs_queries.session_detail(store, session_id)
    if found is None:
        raise HTTPException(status_code=404, detail='not found')
    return found


@router.get('/traces/{trace_id}')
def trace_detail(trace_id: str, store: StoreDep, eval_store: Annotated[EvalStore, Depends(get_eval_store)], source: Annotated[str | None, Query(pattern='^eval$')] = None):
    """One trace. source=eval reads it from the eval_ collections (eval_obs_traces, ...), where the traces of evaluation runs are kept."""
    found = obs_queries.trace_detail(eval_store if source == 'eval' else store, trace_id)
    if found is None:
        raise HTTPException(status_code=404, detail='not found')
    return found
