"""Observability storage: queued non-blocking writes, price lookup and trace/session summaries.

Only app/log.py calls into this module. Nothing here may raise into a chat turn or call app.log.span
(the writer's own database calls are deliberately uninstrumented to avoid recursion).
"""

import hashlib
import json
import math
import re
import subprocess
import tomllib
from datetime import datetime, timezone
from queue import Empty, Full, Queue
from threading import Lock, Thread
from time import monotonic, sleep

from app.config import ROOT, get_settings

INSERT, UPDATE = 'insert', 'update'
# Span types follow docs/08 section 3; areas without an entry use their lower-case name.
AREA_TYPES = {'PREPASS': 'prepass', 'LLM': 'llm', 'TOOL': 'tool', 'EMBED': 'embed', 'OCR': 'ocr', 'VLM': 'vlm',
              'VERIFY': 'verify', 'DB': 'db', 'AUTH': 'auth', 'FLOW': 'flow'}
PATH_TYPES = {'greeting': 'greeting', 'fast-otp': 'otp', 'fast-confirm': 'button'}
COUNTERS = {'in', 'out', 'total', 'session_total'}


def utc(value) -> datetime:
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    return stamp.astimezone(timezone.utc)


def estimate_tokens(text: str) -> int:
    # Providers that report no usage get a chars-per-token estimate, always flagged estimated.
    return math.ceil(len(text or '') / get_settings().chunking['chars_per_token'])


def bare_model(model: str) -> str:
    for prefix in ('groq/', 'gemini/'):
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


def price(model: str):
    table = {bare_model(name): value for name, value in get_settings().observability.price_table.items()}
    return table.get(bare_model(model or ''))


def cost(model: str, tokens_in: int, tokens_out: int) -> tuple[float, float]:
    """(cost paid, shadow cost at list price) in USD; unknown models cost nothing."""
    entry = price(model)
    if entry is None:
        return 0.0, 0.0
    paid = (tokens_in * entry.input_usd + tokens_out * entry.output_usd) / 1_000_000
    shadow = (tokens_in * entry.list_input_usd + tokens_out * entry.list_output_usd) / 1_000_000
    return round(paid, 8), round(shadow, 8)


def _keys(value):
    # Stored keys never start with $ or contain dots (kept from the MongoDB days so the stored shape did not change); query filters such as {"$gt": ...} do.
    if isinstance(value, dict):
        return {re.sub(r'^\$', '_', str(key)).replace('.', '_'): _keys(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_keys(child) for child in value]
    return value


def _round(value):
    # Provider scores carry 16 digits; the card-number mask would turn them into "0.[CARD]".
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: _round(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_round(child) for child in value]
    return value


def sanitize(value):
    """JSON-plain, masked exactly like terminal logs, with plain keys (no leading $, no dots)."""
    from app.log import mask_payload
    return _keys(mask_payload(_round(json.loads(json.dumps(value, default=str, ensure_ascii=False)))))


def _cap(value, limit: int):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return (value, False) if len(text) <= limit else (text[:limit], True)


def sqlite_sink(batch: list[tuple]) -> None:
    """The whole batch in one transaction: one commit for many spans and events, and a failure keeps none of it half-written."""
    from app import db
    pending: dict[str, list] = {}

    def flush_inserts() -> None:
        for name, rows in pending.items():
            try:
                db.insert_many(name, rows)
            except db.DuplicateKey:
                # One repeated id must not cost the rest of the batch.
                for row in rows:
                    try:
                        db.insert_many(name, [row])
                    except db.DuplicateKey:
                        pass
        pending.clear()

    with db.transaction():
        for op in batch:
            if op[0] == INSERT:
                pending.setdefault(op[1], []).append(op[2])
            else:
                flush_inserts()
                db.patch(op[1], op[2], op[3], upsert=op[4])
        flush_inserts()


class Writer:
    """Bounded queue plus one daemon thread; put() never blocks and never raises."""

    def __init__(self, sink=None):
        self.sink = sink or sqlite_sink
        self.queue: Queue | None = None
        self.dropped = self.failed = 0
        self._lock = Lock()
        self._warned = False

    def _start(self, cfg) -> None:
        with self._lock:
            if self.queue is None:
                self.queue = Queue(cfg.queue_size)
                Thread(target=self._run, name='obs-writer', daemon=True).start()

    def put(self, op: tuple) -> None:
        cfg = get_settings().observability
        if not cfg.enabled:
            return
        try:
            self._start(cfg)
            self.queue.put_nowait(op)
        except Full:
            self.dropped += 1
        except Exception as exc:
            self._warn(exc)

    def _run(self) -> None:
        while True:
            cfg = get_settings().observability
            batch = [self.queue.get()]
            deadline = monotonic() + cfg.flush_seconds
            while len(batch) < cfg.batch_size and monotonic() < deadline:
                try:
                    batch.append(self.queue.get(timeout=max(0.01, deadline - monotonic())))
                except Empty:
                    break
            try:
                self.sink(batch)
                self._warned = False
            except Exception as exc:
                # A dropped batch is the documented outcome; the chat never sees it.
                self.failed += len(batch)
                self._warn(exc)
            finally:
                for _ in batch:
                    self.queue.task_done()

    def _warn(self, exc: Exception) -> None:
        if self._warned:
            return
        self._warned = True
        try:
            from rich.text import Text
            from app.log import log
            log.console.print(Text(f'OBS  observability write failed ({type(exc).__name__}); data dropped, chat unaffected', style='red'))
        except Exception:
            pass

    def flush(self, timeout: float = 10.0) -> bool:
        deadline = monotonic() + timeout
        while self.queue is not None and self.queue.unfinished_tasks and monotonic() < deadline:
            sleep(0.02)
        return self.queue is None or not self.queue.unfinished_tasks

    def stats(self) -> dict:
        return {'depth': self.queue.qsize() if self.queue else 0, 'dropped': self.dropped, 'failed': self.failed}


writer = Writer()
# Set once per process by eval/run.py so every trace of an evaluation run carries its id; None for real traffic.
eval_run_id: str | None = None


def config_snapshot() -> dict:
    """Everything that explains a model's behaviour; hashed so identical config reuses one snapshot."""
    cfg = get_settings()
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    try:
        version = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']['version']
    except Exception:
        version = None
    body = {
        'models': cfg.models.model_dump(),
        'fallback_chain': [cfg.models.agent, *cfg.models.agent_fallbacks],
        'prompt_hashes': {name: hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:12] for name, value in cfg.prompts.items()},
        'retrieval': {**cfg.retrieval, 'top_k': cfg.knowledge['retrieval']['top_k'], 'max_top_k': cfg.knowledge['retrieval']['max_top_k']},
        'limits': {'agent': cfg.agent, 'uploads': cfg.uploads, 'quotas': cfg.quotas.model_dump(), 'session': cfg.session, 'auth': cfg.auth},
        'observability': cfg.observability.model_dump(exclude={'enabled'}),
        'git_commit': commit,
        'app_version': version,
    }
    body['snapshot_id'] = 'cfg_' + hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return body


_snapshot: dict = {}


def current_snapshot() -> dict:
    cfg = get_settings()
    if _snapshot.get('settings') is not cfg:
        _snapshot.update(settings=cfg, value=config_snapshot())
    return _snapshot['value']


def write_config_snapshot() -> str | None:
    """Idempotent: the upsert only inserts when this exact config has no snapshot yet."""
    try:
        value = current_snapshot()
        writer.put((UPDATE, 'obs_config_snapshots', {'snapshot_id': value['snapshot_id']}, {'$setOnInsert': {**sanitize(value), 'created_at': datetime.now(timezone.utc)}}, True))
        return value['snapshot_id']
    except Exception as exc:
        writer._warn(exc)
        return None


def end_session(session_id: str, reason: str) -> None:
    try:
        writer.put((UPDATE, 'obs_sessions', {'session_id': session_id, 'ended_at': None}, {'$set': {'ended_at': datetime.now(timezone.utc), 'end_reason': reason}}, False))
    except Exception as exc:
        writer._warn(exc)


def record_span(entry: dict) -> None:
    cfg = get_settings().observability
    if not cfg.enabled or not entry.get('trace_id'):
        return
    try:
        writer.put((INSERT, 'obs_spans', span_doc(entry, cfg)))
    except Exception as exc:
        writer._warn(exc)


def span_doc(entry: dict, cfg) -> dict:
    attrs = {key: value for key, value in entry['attributes'].items() if key not in COUNTERS}
    attrs.update(entry['obs'])
    content = {key: attrs.pop(key, None) for key in ('input', 'output')}
    error = attrs.pop('error', None)
    if entry['error']:
        error = entry['error']
    elif isinstance(error, str):
        error = {'type': error, 'message': attrs.pop('reason', '')}
    usage = entry['usage']
    if usage:
        paid, shadow = cost(usage['model'], usage['in'], usage['out'])
        attrs.update(model=usage['model'], tokens_in=usage['in'], tokens_out=usage['out'], estimated=usage['estimated'], cached=usage['cached'], cost_usd=paid, shadow_cost_usd=shadow)
        window = price(usage['model'])
        if window and window.context_window and entry['area'] == 'LLM':
            attrs.update(context_used=usage['in'], context_window=window.context_window)
    if entry['area'] == 'DB':
        attrs.update(op=entry['name'], ms=entry['duration_ms'])
    if entry['area'] == 'TOOL':
        attrs['tool_name'] = entry['name']
    if 'envelope_code' in attrs and entry['area'] in {'AUTH', 'FLOW'}:
        attrs['outcome'] = attrs.pop('envelope_code')
    if not cfg.store_content:
        content = {key: None for key in content}
        attrs = {key: value for key, value in attrs.items() if key not in cfg.content_keys}
    truncated = False
    for key, value in list(attrs.items()):
        # OCR and VLM texts live in attrs; cap them like input and output.
        if isinstance(value, str) and len(value) > cfg.max_payload_chars:
            attrs[key], truncated = value[:cfg.max_payload_chars], True
    for key, value in content.items():
        if value is not None:
            content[key], cut = _cap(sanitize(value), cfg.max_payload_chars)
            truncated = truncated or cut
    if error:
        error = sanitize({'type': error.get('type'), 'message': str(error.get('message', ''))[:cfg.max_payload_chars]})
    return {
        'span_id': entry['span_id'], 'trace_id': entry['trace_id'], 'parent_id': entry['parent_span_id'],
        'type': entry['type'] or AREA_TYPES.get(entry['area'], entry['area'].lower()), 'area': entry['area'],
        'name': entry['name'], 'function': f"{entry['module']}.{entry['function']}",
        'started_at': utc(entry['start_time']), 'duration_ms': entry['duration_ms'], 'status': entry['status'],
        'error': error, **content, 'truncated': truncated, 'attrs': sanitize(attrs), 'eval_run_id': eval_run_id,
    }


def record_event(level: str, area: str, action: str, fields: dict, stamp: datetime) -> None:
    """Called only for lines the terminal prints, so the stored log equals what the developer saw."""
    cfg = get_settings().observability
    if not cfg.enabled:
        return
    try:
        from app.log import request_context, span_stack
        state = request_context.get()
        if state is None:
            return
        stack = span_stack.get()
        attrs = {key: value for key, value in fields.items() if cfg.store_content or key not in cfg.content_keys}
        attrs, truncated = _cap(attrs, cfg.max_payload_chars)
        writer.put((INSERT, 'obs_events', {'trace_id': state['trace_id'], 'span_id': stack[-1]['span_id'] if stack else None, 'at': utc(stamp), 'level': level, 'area': area, 'message': action, 'attrs': _keys(attrs), 'truncated': truncated}))
    except Exception as exc:
        writer._warn(exc)


def finish_trace(state: dict, kind: str, duration_ms: float) -> None:
    cfg = get_settings().observability
    if not cfg.enabled:
        return
    try:
        built = trace_docs(state, kind, duration_ms, cfg)
        if built:
            writer.put((INSERT, 'obs_traces', built[0]))
            if built[1]:
                writer.put(built[1])
    except Exception as exc:
        writer._warn(exc)


def trace_docs(state: dict, kind: str, duration_ms: float, cfg):
    from app.log import mask_text
    extra, spans = state['obs'], state['spans']
    trace_kind = 'turn' if kind.endswith('chat') else 'script' if kind.startswith('script') else 'ingest'
    http = extra.get('http_status', 200)
    if trace_kind == 'turn' and not extra.get('session_id') and http < 500:
        return None
    paid = shadow = 0.0
    estimated = False
    for span in spans:
        if span['usage']:
            one, listed = cost(span['usage']['model'], span['usage']['in'], span['usage']['out'])
            # The trace token totals exclude embeddings, so only model calls decide the estimated flag.
            paid, shadow, estimated = paid + one, shadow + listed, estimated or (span['usage']['estimated'] and span['area'] in {'LLM', 'VLM'})
    models = list(dict.fromkeys(model for span in spans if span['area'] in {'LLM', 'VLM'} for model in [span['attributes'].get('model')] if model))
    failed = [span for span in spans if span['status'] == 'error']
    limits = list(dict.fromkeys(extra.get('limits_hit', [])))
    if extra.get('reasoning_steps', 0) >= get_settings().agent['max_steps']:
        limits.append('agent.max_steps')
    summary = extra.get('error_summary') or (f"{failed[0]['attributes'].get('error', 'error')} in {failed[0]['area']} {failed[0]['name']}" if failed else None)
    ingest = extra.get('ingest_status')
    if extra.get('error_summary') or http >= 500 or ingest == 'Failed':
        status = 'error'
    elif failed or extra.get('fallback_used') or limits or ingest == 'Partial' or extra.get('outcome') in {'declined', 'unsupported'}:
        # A decline is never hidden behind "ok".
        status = 'partial'
    else:
        status = 'ok'
    llm_calls = any(span['area'] == 'LLM' for span in spans)
    raw_path = state['path']
    path = None if trace_kind != 'turn' else PATH_TYPES.get(raw_path) or ('llm' if llm_calls else 'code_only')
    store = cfg.store_content
    started = state['started_at']
    status_reason = sanitize(extra.get('status_reason', []))
    reason_codes = list(dict.fromkeys([*extra.get('reason_codes', []), *(entry['code'] for entry in status_reason)]))
    tokens = state['tokens']
    session_id = extra.get('session_id')
    trace = {
        'trace_id': state['trace_id'], 'kind': trace_kind, 'request_id': state['id'], 'session_id': session_id,
        'turn_index': extra.get('turn_index'), 'started_at': started, 'duration_ms': round(duration_ms, 3), 'status': status,
        'user_message': mask_text(extra['user_message']) if store and extra.get('user_message') is not None else None,
        'assistant_message': mask_text(extra['assistant_message']) if store and extra.get('assistant_message') is not None else None,
        'path': path, 'auth_state': extra.get('auth_state'), 'models_used': models,
        'fallback_used': bool(extra.get('fallback_used')), 'tokens_in': tokens['in'], 'tokens_out': tokens['out'],
        'tokens_estimated': estimated, 'cost_usd_est': round(paid, 8), 'shadow_cost_usd': round(shadow, 8),
        'tool_calls': sum(span['area'] == 'TOOL' for span in spans), 'reasoning_steps': extra.get('reasoning_steps', 0),
        'limits_hit': limits, 'tools_visible': extra.get('tools_visible', []), 'tools_visible_reason': extra.get('tools_visible_reason'),
        'citations': extra.get('citations'), 'number_check': extra.get('number_check'), 'flow': extra.get('flow'),
        'feedback': None, 'error_summary': summary, 'http_status': http, 'span_count': len(spans),
        'docs': extra.get('docs', []), 'filenames': extra.get('filenames', []) if store else [],
        'config_snapshot_id': current_snapshot()['snapshot_id'],
        'outcome': extra.get('outcome') or ('error' if trace_kind == 'turn' and status == 'error' else None), 'intent': extra.get('intent'), 'route': extra.get('route'),
        'reason_codes': reason_codes, 'reasons': sanitize(extra.get('reasons', [])), 'status_reason': status_reason, 'ingest_status': ingest, 'cited_chunks': extra.get('cited_chunks', []),
        'eval_run_id': eval_run_id,
    }
    return trace, session_update(trace, extra, spans) if session_id else None


def session_update(trace: dict, extra: dict, spans: list) -> tuple:
    snapshot = current_snapshot()
    increments = {'tokens_in': trace['tokens_in'], 'tokens_out': trace['tokens_out'], 'cost_usd_est': trace['cost_usd_est'],
                  'shadow_cost_usd': trace['shadow_cost_usd'], 'error_count': int(trace['status'] == 'error'),
                  'turn_count': int(trace['kind'] == 'turn'), 'files_uploaded': extra.get('files_uploaded', 0)}
    escalated = any(span['area'] == 'TOOL' and span['name'] == 'escalate_to_human' and span['obs'].get('envelope_code') == 'OK' for span in spans)
    update: dict = {
        '$setOnInsert': {'session_id': trace['session_id'], 'started_at': trace['started_at'], 'ended_at': None, 'end_reason': None,
                         'app_version': snapshot['app_version'], 'config_snapshot_id': snapshot['snapshot_id']},
        '$inc': increments, '$max': {'escalated': escalated},
        '$set': {'last_activity_at': trace['started_at'], **({'customer_ref': extra['customer_ref']} if extra.get('customer_ref') else {})},
    }
    before, after = extra.get('auth_before'), trace['auth_state']
    pushes = {}
    if before and after and before != after:
        pushes['auth_state_history'] = {'$each': [{'state': after, 'at': trace['started_at']}]}
    if extra.get('flow_outcome'):
        pushes['flows'] = {'$each': [extra['flow_outcome']]}
    if pushes:
        update['$push'] = pushes
    return (UPDATE, 'obs_sessions', {'session_id': trace['session_id']}, update, True)
