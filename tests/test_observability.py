"""Capture-side observability tests from docs/08 section 8: writer, masking, store_content, cost, estimated flag."""

import json
import threading
import time
from types import SimpleNamespace

import pytest

from app import obs
from app.config import get_settings
from app.llm import record_usage
from app.log import log
from app.usage import meter

MARKER = 'zebra-marker-text'


@pytest.fixture
def sink(monkeypatch):
    cfg = get_settings().observability
    cfg.enabled, cfg.flush_seconds = True, 0.01
    ops: list = []
    writer = obs.Writer(sink=ops.extend)
    monkeypatch.setattr(obs, 'writer', writer)
    return SimpleNamespace(ops=ops, writer=writer)


def docs(sink, name):
    sink.writer.flush()
    return [op[2] for op in sink.ops if op[0] == obs.INSERT and op[1] == name]


def test_turn_records_trace_spans_events_and_session(sink):
    with log.request('/api/chat'):
        log.trace(session_id='s1', turn_index=1, auth_state='ANONYMOUS', auth_before='ANONYMOUS', user_message='hello', assistant_message='hi')
        with log.span('TOOL', 'lookup_rate'):
            log.attrs(envelope_code='OK', status='ok')
        log.step('API', 'chat response', tools=['lookup_rate'])
    trace, = docs(sink, 'obs_traces')
    spans = docs(sink, 'obs_spans')
    assert trace['kind'] == 'turn' and trace['session_id'] == 's1' and trace['status'] == 'ok'
    assert trace['tool_calls'] == 1 and trace['path'] == 'code_only'
    assert [span['type'] for span in spans] == ['tool'] and spans[0]['trace_id'] == trace['trace_id']
    assert any(event['message'] == 'chat response' for event in docs(sink, 'obs_events'))
    session_op = next(op for op in sink.ops if op[1] == 'obs_sessions')
    assert session_op[3]['$inc']['turn_count'] == 1 and session_op[4] is True


def test_stored_content_is_masked_like_logs(sink):
    secret = 'mobile 9876543221 account 123456789012'
    with log.request('/api/chat'):
        log.trace(session_id='s1', user_message=secret, assistant_message=secret)
        with log.span('LLM', 'provider call', model='scripted'):
            log.io(input=[{'role': 'user', 'content': secret}], output=secret)
            log.attrs(note=secret)
        log.step('API', 'seen', message=secret)
    sink.writer.flush()
    stored = json.dumps([op[2] for op in sink.ops if op[0] == obs.INSERT], default=str)
    assert '9876543221' not in stored and '123456789012' not in stored
    assert '98****21' in stored and '****9012' in stored


def test_store_content_false_stores_no_text(sink):
    get_settings().observability.store_content = False
    with log.request('/api/chat'):
        log.trace(session_id='s1', user_message=MARKER, assistant_message=MARKER, filenames=[MARKER])
        with log.span('RAG', 'search', type='retrieval'):
            log.attrs(query_original=MARKER, query_used=MARKER, hits=[], top_k=5)
            log.io(input=MARKER, output=MARKER)
        log.step('PREPASS', 'input extracted', message=MARKER, hits=['mobile'])
    sink.writer.flush()
    stored = json.dumps([op[2] for op in sink.ops if op[0] == obs.INSERT], default=str)
    assert MARKER not in stored
    trace, = docs(sink, 'obs_traces')
    span, = docs(sink, 'obs_spans')
    assert trace['user_message'] is None and span['attrs']['top_k'] == 5
    assert any(event['attrs'].get('hits') == ['mobile'] for event in docs(sink, 'obs_events'))


def test_long_float_scores_survive_masking(sink):
    with log.request('/api/chat'):
        log.trace(session_id='s1')
        with log.span('RAG', 'search', type='retrieval'):
            log.attrs(hits=[{'vector_score': 0.8657123456789012, 'keyword_score': 1.0587301587301587}])
    span, = docs(sink, 'obs_spans')
    assert span['attrs']['hits'] == [{'vector_score': 0.865712, 'keyword_score': 1.05873}]


def test_embedding_estimates_do_not_flag_token_totals(sink):
    with log.request('/api/chat'):
        log.trace(session_id='s1')
        with log.span('EMBED', 'provider call'):
            log.usage('gemini-embedding-001', 12, 0, estimated=True)
    trace, = docs(sink, 'obs_traces')
    assert trace['tokens_estimated'] is False and trace['shadow_cost_usd'] > 0


def test_cost_comes_from_price_table():
    cfg = get_settings().observability
    # Free tier pays nothing but shows the list price as shadow cost.
    assert obs.cost('groq/qwen/qwen3.8-27b', 1_000_000, 500_000) == (0.0, 2.8)
    assert obs.cost('qwen/qwen3.8-27b', 1_000_000, 500_000) == (0.0, 2.8)
    cfg.price_table['groq/qwen/qwen3.8-27b'].input_usd = 2
    cfg.price_table['groq/qwen/qwen3.8-27b'].output_usd = 6
    assert obs.cost('groq/qwen/qwen3.8-27b', 1_000_000, 500_000) == (5.0, 2.8)
    assert obs.cost('no/such-model', 1000, 1000) == (0.0, 0.0)


def test_estimated_flag_only_when_provider_reports_no_usage(sink):
    with log.request('/api/chat'):
        log.trace(session_id='s1')
        with log.span('LLM', 'reported'):
            meter.add('s1', 'groq/qwen/qwen3.8-27b', 'llm', 100, 50)
        with log.span('LLM', 'unreported'):
            # No usage object on the result: 80 prompt chars and 40 reply chars at 4 chars per token.
            record_usage(SimpleNamespace(text='y' * 40), 'groq/qwen/qwen3.8-27b', prompt='x' * 80)
        with log.span('LLM', 'cached'):
            record_usage(cached=True)
    reported, unreported, cached = docs(sink, 'obs_spans')
    assert reported['attrs']['estimated'] is False and reported['attrs']['tokens_in'] == 100
    assert unreported['attrs']['estimated'] is True
    assert (unreported['attrs']['tokens_in'], unreported['attrs']['tokens_out']) == (20, 10)
    assert cached['attrs']['cached'] is True and cached['attrs']['tokens_in'] == 0
    trace, = docs(sink, 'obs_traces')
    assert trace['tokens_estimated'] is True and trace['shadow_cost_usd'] > 0 and trace['cost_usd_est'] == 0


def test_full_queue_drops_without_blocking(monkeypatch):
    cfg = get_settings().observability
    cfg.enabled, cfg.queue_size = True, 1
    release = threading.Event()
    writer = obs.Writer(sink=lambda batch: release.wait(5))
    started = time.perf_counter()
    for number in range(5):
        writer.put((obs.INSERT, 'obs_events', {'number': number}))
    assert time.perf_counter() - started < 1
    assert writer.dropped >= 1
    release.set()
    assert writer.flush(5)


def test_database_down_never_breaks_a_turn(monkeypatch):
    cfg = get_settings().observability
    cfg.enabled, cfg.flush_seconds = True, 0.01
    monkeypatch.setattr(obs, 'writer', obs.Writer())
    monkeypatch.setattr('app.db.transaction', lambda: (_ for _ in ()).throw(ConnectionError('database is down')))
    lines: list[str] = []
    monkeypatch.setattr(log.console, 'print', lambda value, *args, **kwargs: lines.append(str(value)))
    for _ in range(2):
        with log.request('/api/chat'):
            log.trace(session_id='s1', user_message='hello')
            with log.span('TOOL', 'get_balance'):
                pass
        obs.writer.flush(5)
    assert obs.writer.failed > 0
    # One warning per outage, not one per dropped batch.
    assert sum('observability write failed' in line for line in lines) == 1


def test_config_snapshot_id_changes_with_config():
    first = obs.current_snapshot()['snapshot_id']
    assert obs.current_snapshot()['snapshot_id'] == first
    get_settings().models.agent = 'groq/other-model'
    obs._snapshot.clear()
    assert obs.current_snapshot()['snapshot_id'] != first
    assert 'api_key' not in json.dumps(obs.current_snapshot()).lower()
