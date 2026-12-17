"""Application factory, startup checks and production UI serving."""

from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app import obs
from app.config import ROOT, get_settings
from app.ingest.models import utcnow
from app.ingest.store import Store, close_db, ping
from app.llm import QuotaGuard
from app.log import log
from app.eval_api import router as eval_router
from app.obs_api import router as obs_router
from app.usage import shutdown_tokens


class SPAStaticFiles(StaticFiles):
    """React Router owns /observability/* and any other client route: unknown paths get index.html, not 404."""

    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404 or "." in path.rsplit("/", 1)[-1]:
                raise
            return await super().get_response("index.html", scope)


def health_checks() -> dict:
    settings = get_settings()
    ping()
    indexes = Store().health()
    return {
        "status": "ok" if indexes["ready"] else "degraded",
        "db": "ok",
        "indexes": indexes,
        "quota_remaining": QuotaGuard().remaining(),
        "keys_present": True,
        "models_configured": settings.models.model_dump(),
    }


def expire_tab_claims(store) -> int:
    stale = utcnow() - timedelta(seconds=get_settings().ui["tab_idle_seconds"])
    rows = store.find("sessions", {"client_id": {"$exists": True}})
    for row in rows:
        store.patch("sessions", {"session_id": row["session_id"]}, {"$set": {"last_seen": stale}})
    return len(rows)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        try:
            state = await run_in_threadpool(health_checks)
        except Exception as exc:
            log.step(
                "API", "startup checks failed", error=type(exc).__name__, level="ERROR"
            )
            raise RuntimeError(
                f"Startup dependency check failed ({type(exc).__name__})"
            ) from None
        log.step("API", "startup checks", **state)
        if state["status"] != "ok":
            raise RuntimeError(
                "Tables, collections or indexes are missing; run scripts/create_indexes.py (and scripts/rebuild_chunks.py)"
            )
        # No tab survives a restart. Expiring (not clearing) each claim frees it for a new tab,
        # while a tab that is still open keeps it on its next heartbeat.
        freed = await run_in_threadpool(expire_tab_claims, app.state.api.store)
        log.step("SESSION", "tab claims expired at startup", count=freed)
        # What MongoDB's TTL indexes did on their own; afterwards the upload worker repeats it every worker.cleanup_seconds (60).
        removed = await run_in_threadpool(app.state.api.store.expire)
        log.step("CLEANUP", "expired rows deleted at startup", **removed)
        snapshot = await run_in_threadpool(obs.write_config_snapshot)
        log.step("API", "config snapshot", snapshot=snapshot)
        from app.uploads import UploadWorker

        worker = UploadWorker()
        worker.start()
        try:
            yield
        finally:
            worker.stop()
    finally:
        shutdown_tokens()
        # Drain queued observability writes before the database connections close.
        await run_in_threadpool(obs.writer.flush)
        close_db()


async def request_logging(request, call_next):
    if request.method == 'POST' and request.url.path in {'/api/chat', '/api/upload'}:
        # A mutable context value carries timing from threadpool endpoints to middleware.
        with log.request(request.url.path):
            response = await call_next(request)
            log.trace(http_status=response.status_code)
            return response
    response = await call_next(request)
    log.step('API', 'heartbeat' if request.url.path == '/api/session' and request.method == 'GET' else 'request',
             route=request.url.path, status=response.status_code, level='DEBUG')
    return response


def health():
    try:
        state = health_checks()
        return JSONResponse(state, status_code=200 if state["status"] == "ok" else 503)
    except Exception as exc:
        log.step("API", "health unavailable", error=type(exc).__name__, level="ERROR")
        return JSONResponse(
            {
                "error": "dependency_unavailable",
                "message": get_settings().messages["answers"]["retry_later"],
            },
            status_code=503,
        )


def create_app(*, chat=None, uploads=None, checks=True):
    """Dependency injection keeps API contract tests entirely off the network."""
    from app.api import API, APIError, error_response
    from app.chat import Chat
    from app.uploads import UploadService

    @asynccontextmanager
    async def offline_lifespan(app):
        try:
            yield
        finally:
            shutdown_tokens()
    instance = FastAPI(title=get_settings().bank["name"], lifespan=lifespan if checks else offline_lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    service = chat or Chat()
    instance.state.api = API(service, uploads or UploadService(service.store))
    instance.middleware("http")(request_logging)

    @instance.exception_handler(APIError)
    async def api_error(request, exc):
        return error_response(exc)

    @instance.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return error_response(APIError("invalid_request", "bad_request", 422))

    @instance.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error_response(APIError("not_found" if exc.status_code == 404 else "invalid_request", "not_found" if exc.status_code == 404 else "bad_request", exc.status_code))

    @instance.exception_handler(Exception)
    async def unexpected_error(request, exc):
        log.step("API", "request failed", error=type(exc).__name__)
        key = "busy" if str(exc) == "SESSION_BUSY" else "unavailable"
        return error_response(APIError("request_failed", key, 409 if key == "busy" else 503))

    instance.include_router(instance.state.api.router)
    instance.add_api_route("/api/health", health, methods=["GET"])
    # Registered before the /api catch-all below so the obs routes are reachable.
    instance.include_router(obs_router)
    instance.include_router(eval_router)
    @instance.get("/api/{path:path}")
    def missing_api(path: str):
        return error_response(APIError("not_found", "not_found", 404))

    dist = ROOT / "frontend/dist"
    if dist.exists():
        instance.mount("/", SPAStaticFiles(directory=dist, html=True), name="frontend")
    return instance


app = create_app()
