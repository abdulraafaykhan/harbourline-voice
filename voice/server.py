"""The voice server (python -m voice.server): one WebSocket route that refuses foreign pages and floods and runs one call per connection."""

import sys
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket
from loguru import logger
from starlette.concurrency import run_in_threadpool

from app import obs
from app.chat import Chat
from app.ingest.store import close_db, ping
from app.log import log
from app.usage import shutdown_tokens
from voice.config import load_voice
from voice.pipeline import run_call

cfg = load_voice()['server'] 
recent = defaultdict(deque)   # client address -> when its latest calls began
live = set()                  # calls in progress


@asynccontextmanager
async def lifespan(server):
    # Pipecat logs transcripts at DEBUG: keep only warnings, so call text never reaches the terminal (rule 6).
    logger.remove()
    logger.add(sys.stderr, level='WARNING')
    await run_in_threadpool(ping)
    server.state.chat = Chat()
    # Expired rows are normally removed by the web app's worker every minute; this covers a voice server running on its own.
    await run_in_threadpool(server.state.chat.store.expire)
    log.step('API', 'voice server ready', port=cfg['port'])
    try:
        yield
    finally:
        shutdown_tokens()
        await run_in_threadpool(obs.writer.flush)
        close_db()


server = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@server.websocket('/ws')
async def call(websocket: WebSocket):
    now, calls = time.monotonic(), recent[websocket.client.host]
    while calls and now - calls[0] > 60:
        calls.popleft()
    # The origin check stops other websites in a browser; it is not a login, so the server listens on 127.0.0.1 only.
    if websocket.headers.get('origin') not in cfg['allowed_origins'] or len(calls) >= cfg['calls_per_minute'] or len(live) >= cfg['max_calls']:
        log.step('API', 'voice call refused', origin=websocket.headers.get('origin'), calls=len(calls), live=len(live))
        await websocket.close(code=1008)
        return
    calls.append(now)
    live.add(websocket)
    await websocket.accept()
    try:
        await run_call(websocket, websocket.app.state.chat)
    finally:
        live.discard(websocket)


if __name__ == '__main__':
    uvicorn.run(server, host=cfg['host'], port=cfg['port'], log_level='warning')
