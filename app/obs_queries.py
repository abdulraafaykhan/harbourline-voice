"""Read-only aggregation behind /api/obs/* (docs/08 sections 6 and 7).

Every function takes a store (app.ingest.store.Store or the test MemoryStore) and a Filters value and
returns plain JSON-ready dicts. Rows are capped (observability.query_row_cap / span_row_cap) and
percentiles, rates and chart buckets are computed here in Python, never with Mongo $percentile.
Every response has `meta` {from, to, rows: {traces, spans}, capped: [names]}; list endpoints add
`items` and `next_cursor`. Shapes are documented per function.
"""

import base64
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app import obs
from app.config import get_settings

LIGHT_TRACE = {'_id': 0, 'assistant_message': 0, 'tools_visible': 0, 'tools_visible_reason': 0}
LIGHT_SPAN = {'_id': 0, 'input': 0, 'output': 0}
MODEL_SPANS = ['llm', 'vlm']
CODE_ONLY_PATHS = {'code_only', 'greeting', 'otp', 'button'}


@dataclass
class Filters:
    """Common filters. `start`/`end` are timezone-aware; `limit` and `cursor` apply to keyset lists."""
    start: datetime
    end: datetime
    session_id: str | None = None
    model: str | None = None
    tool: str | None = None
    status: str | None = None
    outcome: str | None = None
    intent: str | None = None
    reason: str | None = None
    limit: int = 50
    cursor: str | None = None
    include_eval: bool = False      # rows written by an evaluation run (eval_run_id set) are hidden unless this is true


def parse_range(text: str) -> timedelta:
    """'30m', '24h' or '7d'."""
    match = re.fullmatch(r'(\d+)([mhd])', text.strip())
    if not match:
        raise ValueError('bad time range')
    return timedelta(**{{'m': 'minutes', 'h': 'hours', 'd': 'days'}[match[2]]: int(match[1])})


def default_filters(**given) -> Filters:
    cfg = get_settings().observability
    end = given.pop('end', None) or datetime.now(timezone.utc)
    start = given.pop('start', None) or end - parse_range(cfg.default_time_range)
    limit = min(given.pop('limit', None) or cfg.page_size, cfg.page_size_max)
    return Filters(start=start, end=end, limit=limit, **given)


DECLINED = {'declined', 'unsupported'}
ANSWERED = {'answered', 'code_only', 'handoff'}


def outcome_of(row: dict) -> str:
    """The stored outcome; a turn stored before outcomes existed counts as answered unless it failed."""
    return row.get('outcome') or ('error' if row.get('status') == 'error' else 'answered')


def reason_entries(codes) -> list[dict]:
    """Reason codes with their plain-English sentence and severity from config/reasons.yaml."""
    cfg = get_settings().reasons
    found = []
    for code in codes or []:
        meta = cfg['turn_reasons'].get(code) or ({'sentence': cfg['upload_reasons'][code]['message'], 'severity': cfg['upload_reasons'][code]['severity']} if code in cfg['upload_reasons'] else {})
        found.append({'code': code, 'sentence': meta.get('sentence', code), 'severity': meta.get('severity', 'info')})
    return found


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile of a list; None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)], 3)


def pcts(values: list[float]) -> dict:
    return {'p50': percentile(values, 50), 'p95': percentile(values, 95), 'p99': percentile(values, 99), 'count': len(values)}


def rate(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


def attrs(row: dict) -> dict:
    return row.get('attrs') or {}


def iso(value):
    return value.isoformat() if isinstance(value, datetime) else value


def encode_cursor(*parts) -> str:
    return base64.urlsafe_b64encode(json.dumps([iso(part) for part in parts]).encode()).decode()


def decode_cursor(cursor: str) -> list:
    try:
        return json.loads(base64.urlsafe_b64decode(cursor.encode()))
    except Exception:
        raise ValueError('bad cursor') from None


def at(value) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


def variants(model: str) -> list[str]:
    """Stored model names mix 'groq/qwen/x' and 'qwen/x'; match both spellings."""
    bare = obs.bare_model(model)
    return [bare, 'groq/' + bare, 'gemini/' + bare]


class Query:
    """Per-request helper: applies the common filters and caps rows."""

    def __init__(self, store, f: Filters):
        self.store, self.f, self.cfg = store, f, get_settings().observability
        self.capped: set[str] = set()
        self.counts = {'traces': 0, 'spans': 0}

    def meta(self) -> dict:
        return {'from': iso(self.f.start), 'to': iso(self.f.end), 'rows': dict(self.counts), 'capped': sorted(self.capped)}

    def trace_filter(self, *, kind: str | None = None) -> dict:
        f = self.f
        query: dict = {'started_at': {'$gte': f.start, '$lte': f.end}}
        if not f.include_eval:
            query['eval_run_id'] = None
        if kind:
            query['kind'] = kind
        if f.session_id:
            query['session_id'] = f.session_id
        if f.status:
            query['status'] = f.status
        if f.outcome:
            query['outcome'] = f.outcome
        if f.intent:
            query['intent'] = f.intent
        if f.reason:
            query['reason_codes'] = f.reason
        if f.model:
            query['models_used'] = {'$in': variants(f.model)}
        if f.tool:
            tools = self.store.find('obs_spans', {'type': 'tool', 'name': f.tool, 'started_at': {'$gte': f.start, '$lte': f.end}}, projection={'_id': 0, 'trace_id': 1}, limit=self.cfg.span_row_cap)
            query['trace_id'] = {'$in': [row['trace_id'] for row in tools]}
        return query

    def traces(self, *, kind: str | None = None, projection=LIGHT_TRACE, extra: dict | None = None) -> list[dict]:
        rows = self.store.find('obs_traces', {**self.trace_filter(kind=kind), **(extra or {})}, sort=[('started_at', -1), ('trace_id', -1)], limit=self.cfg.query_row_cap, projection=projection)
        self.counts['traces'] = max(self.counts['traces'], len(rows))
        if len(rows) >= self.cfg.query_row_cap:
            self.capped.add('traces')
        return rows

    def scoped(self) -> bool:
        f = self.f
        return bool(f.session_id or f.status or f.tool or f.model or f.outcome or f.intent or f.reason)

    def spans(self, types: list[str], *, projection=LIGHT_SPAN, extra: dict | None = None, trace_ids: list[str] | None = None) -> list[dict]:
        query: dict = {'type': {'$in': types}, 'started_at': {'$gte': self.f.start, '$lte': self.f.end}, **(extra or {})}
        if not self.f.include_eval:
            query['eval_run_id'] = None
        if trace_ids is not None:
            query['trace_id'] = {'$in': trace_ids}
        elif self.scoped():
            query['trace_id'] = {'$in': [row['trace_id'] for row in self.traces(projection={'_id': 0, 'trace_id': 1})]}
        rows = self.store.find('obs_spans', query, sort=[('started_at', -1)], limit=self.cfg.span_row_cap, projection=projection)
        self.counts['spans'] = max(self.counts['spans'], len(rows))
        if len(rows) >= self.cfg.span_row_cap:
            self.capped.add('spans')
        if self.f.model and set(types) <= set(MODEL_SPANS):
            wanted = obs.bare_model(self.f.model)
            rows = [row for row in rows if obs.bare_model(str(attrs(row).get('model') or '')) == wanted]
        return rows

    def page(self, name: str, query: dict, id_field: str, shape, *, projection=None) -> dict:
        """Keyset pagination over (started_at desc, id desc); the cursor is opaque to clients."""
        query = dict(query)
        if self.f.cursor:
            stamp, last = decode_cursor(self.f.cursor)
            query['$or'] = [{'started_at': {'$lt': at(stamp)}}, {'started_at': at(stamp), id_field: {'$lt': last}}]
        rows = self.store.find(name, query, sort=[('started_at', -1), (id_field, -1)], limit=self.f.limit + 1, projection=projection)
        more = len(rows) > self.f.limit
        rows = rows[:self.f.limit]
        return {'meta': self.meta(), 'items': [shape(row) for row in rows], 'next_cursor': encode_cursor(rows[-1]['started_at'], rows[-1][id_field]) if more else None}


def offset_page(items: list, f: Filters) -> tuple[list, str | None]:
    """Cursor for derived lists that have no natural sort key: an offset."""
    start = decode_cursor(f.cursor)[0] if f.cursor else 0
    page = items[start:start + f.limit]
    return page, encode_cursor(start + f.limit) if start + f.limit < len(items) else None


def buckets(f: Filters, n: int) -> tuple[float, int]:
    width = max(60.0, math.ceil((f.end - f.start).total_seconds() / n))
    return width, math.ceil((f.end - f.start).total_seconds() / width)


def bucket_index(f: Filters, width: float, stamp) -> int:
    return int((at(stamp) - f.start).total_seconds() // width)


def quota_rows(store) -> list[dict]:
    """Today's provider request budgets: [{kind, used, budget, remaining, pct}]."""
    from app.llm import pacific_day
    usage = store.one('quota_usage', {'day': pacific_day()}) or {}
    quotas = get_settings().quotas
    rows = []
    for kind in ('llm', 'embed', 'vlm'):
        budget, used = getattr(quotas, f'{kind}_requests_per_day'), usage.get(f'{kind}_requests', 0)
        rows.append({'kind': kind, 'used': used, 'budget': budget, 'remaining': max(0, budget - used), 'pct': round(100 * used / budget, 1)})
    return rows


# ---------------------------------------------------------------- Overview

def overview(store, f: Filters) -> dict:
    """{meta, kpis, sparklines, series, model_share, warnings, recent_errors, slowest_turns}

    kpis: turns, sessions, error_rate, p50_ms, p95_ms, tokens_in, tokens_out, cost_usd_est, shadow_cost_usd,
    fallback_rate, escalation_rate (share of sessions), code_only_share (share of turns with no model call).
    series: one point per bucket {t, turns, errors, p50_ms, p95_ms, tokens_in, tokens_out, cost_usd_est, shadow_cost_usd};
    sparklines: the same series as {metric: [values]}. model_share: [{model, calls, tokens, share}] from model spans.
    feature_health: one row per intent {intent, turns, answered, declined, error (shares), p50_ms, avg_tokens_in}; answered counts model answers, code-only
    answers and handoffs. decline_reasons: [{code, sentence, severity, count}] over declined, unsupported and failed turns, most frequent first.
    partial_upload_reasons: [{code, message, severity, retryable, count}] over uploads that are partial or failed.
    warnings: [{code, level, message, value, threshold}] from config thresholds (error rate, model error rate, fallback rate, average input tokens, slow turns, quotas, dropped writes).
    """
    q = Query(store, f)
    cfg = q.cfg
    turns = q.traces(kind='turn')
    sessions = store.find('obs_sessions', {'started_at': {'$gte': f.start, '$lte': f.end}, **({'session_id': f.session_id} if f.session_id else {})}, projection={'_id': 0}, limit=cfg.query_row_cap)
    durations = [row['duration_ms'] for row in turns]
    kpis = {
        'turns': len(turns), 'sessions': len(sessions), 'error_rate': rate(sum(r['status'] == 'error' for r in turns), len(turns)),
        'p50_ms': percentile(durations, 50), 'p95_ms': percentile(durations, 95),
        'tokens_in': sum(r['tokens_in'] for r in turns), 'tokens_out': sum(r['tokens_out'] for r in turns),
        'cost_usd_est': round(sum(r['cost_usd_est'] for r in turns), 6), 'shadow_cost_usd': round(sum(r['shadow_cost_usd'] for r in turns), 6),
        'fallback_rate': rate(sum(bool(r['fallback_used']) for r in turns), len(turns)),
        'escalation_rate': rate(sum(bool(s.get('escalated')) for s in sessions), len(sessions)),
        'code_only_share': rate(sum(r.get('path') in CODE_ONLY_PATHS for r in turns), len(turns)),
        'avg_tokens_in': round(sum(r['tokens_in'] for r in turns) / len(turns)) if turns else 0,
    }
    width, count = buckets(f, cfg.chart_buckets)
    groups: list[list[dict]] = [[] for _ in range(count)]
    for row in turns:
        index = bucket_index(f, width, row['started_at'])
        if 0 <= index < count:
            groups[index].append(row)
    series = [{'t': iso(f.start + timedelta(seconds=width * i)), 'turns': len(rows), 'errors': sum(r['status'] == 'error' for r in rows),
               'p50_ms': percentile([r['duration_ms'] for r in rows], 50), 'p95_ms': percentile([r['duration_ms'] for r in rows], 95),
               'tokens_in': sum(r['tokens_in'] for r in rows), 'tokens_out': sum(r['tokens_out'] for r in rows),
               'cost_usd_est': round(sum(r['cost_usd_est'] for r in rows), 6), 'shadow_cost_usd': round(sum(r['shadow_cost_usd'] for r in rows), 6)} for i, rows in enumerate(groups)]
    # Every KPI gets a sparkline, so the series also carries per-bucket rates and session counts.
    started = [0] * count
    escalated = [0] * count
    for session in sessions:
        index = bucket_index(f, width, session['started_at'])
        if 0 <= index < count:
            started[index] += 1
            escalated[index] += bool(session.get('escalated'))
    for point, rows, opened, escalations in zip(series, groups, started, escalated):
        point.update(sessions=opened, fallback_rate=rate(sum(bool(r['fallback_used']) for r in rows), len(rows)), escalation_rate=rate(escalations, opened),
                     code_only_share=rate(sum(r.get('path') in CODE_ONLY_PATHS for r in rows), len(rows)), error_rate=rate(point['errors'], len(rows)))
    sparklines = {key: [point[key] for point in series] for key in series[0] if key != 't'} if series else {}
    shares: dict[str, dict] = {}
    for span in q.spans(MODEL_SPANS, trace_ids=[r['trace_id'] for r in turns] if q.scoped() else None):
        model = obs.bare_model(str(attrs(span).get('model') or 'unknown'))
        entry = shares.setdefault(model, {'model': model, 'calls': 0, 'tokens': 0, 'errors': 0})
        entry['calls'] += 1
        entry['errors'] += span['status'] == 'error'
        entry['tokens'] += attrs(span).get('tokens_in', 0) + attrs(span).get('tokens_out', 0)
    total_calls = sum(entry['calls'] for entry in shares.values())
    model_share = sorted(({**entry, 'share': rate(entry['calls'], total_calls)} for entry in shares.values()), key=lambda entry: -entry['calls'])
    failing = [r for r in turns if r['status'] == 'error']
    uploads = q.traces(kind='ingest')
    return {
        'meta': q.meta(), 'kpis': kpis, 'sparklines': sparklines, 'series': series, 'model_share': [{key: value for key, value in entry.items() if key != 'errors'} for entry in model_share],
        'feature_health': feature_health(turns), 'decline_reasons': decline_reasons(turns), 'partial_upload_reasons': partial_upload_reasons(uploads),
        'warnings': warnings(store, kpis, turns, model_share),
        'recent_errors': [{'trace_id': r['trace_id'], 'started_at': iso(r['started_at']), 'session_id': r.get('session_id'), 'error_summary': r.get('error_summary'), 'seeded': bool(r.get('seeded'))} for r in failing[:10]],
        'slowest_turns': [{'trace_id': r['trace_id'], 'started_at': iso(r['started_at']), 'duration_ms': r['duration_ms'], 'status': r['status'], 'user_message': (r.get('user_message') or '')[:120] or None, 'seeded': bool(r.get('seeded'))}
                          for r in sorted(turns, key=lambda r: -r['duration_ms'])[:10]],
    }


def feature_health(turns: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for row in turns:
        groups.setdefault(row.get('intent') or 'other', []).append(row)
    table = []
    for intent, rows in groups.items():
        outcomes = [outcome_of(r) for r in rows]
        table.append({'intent': intent, 'turns': len(rows), 'answered': rate(sum(o in ANSWERED for o in outcomes), len(rows)), 'declined': rate(sum(o in DECLINED for o in outcomes), len(rows)),
                      'error': rate(sum(o == 'error' for o in outcomes), len(rows)), 'p50_ms': percentile([r['duration_ms'] for r in rows], 50), 'avg_tokens_in': round(sum(r['tokens_in'] for r in rows) / len(rows))})
    return sorted(table, key=lambda row: -row['turns'])


def decline_reasons(turns: list[dict]) -> list[dict]:
    counts = Counter(code for r in turns if outcome_of(r) in DECLINED | {'error'} for code in r.get('reason_codes') or [])
    return [{**reason_entries([code])[0], 'count': count} for code, count in counts.most_common(8)]


def partial_upload_reasons(uploads: list[dict]) -> list[dict]:
    """How many uploads each status_reason code touched (once per upload), with its message and whether trying again can help."""
    seen: dict[str, dict] = {}
    counts: Counter = Counter()
    for row in uploads:
        for code in dict.fromkeys(entry['code'] for entry in row.get('status_reason') or []):
            counts[code] += 1
            seen.setdefault(code, next(entry for entry in row['status_reason'] if entry['code'] == code))
    return [{'code': code, 'message': seen[code]['message'], 'severity': seen[code]['severity'], 'retryable': seen[code]['retryable'], 'count': count} for code, count in counts.most_common(8)]


def warnings(store, kpis: dict, turns: list[dict], models: list[dict] | None = None) -> list[dict]:
    cfg = get_settings().observability
    found = []

    def add(code, level, message, value, threshold):
        found.append({'code': code, 'level': level, 'message': message, 'value': value, 'threshold': threshold})

    if kpis['turns'] and kpis['error_rate'] >= cfg.error_rate_warn:
        add('error_rate', 'danger', f"Error rate {kpis['error_rate']:.1%} is at or above {cfg.error_rate_warn:.1%}", kpis['error_rate'], cfg.error_rate_warn)
    if kpis['turns'] and kpis['fallback_rate'] >= cfg.fallback_rate_warn:
        add('fallback_rate', 'warning', f"Model fallback rate {kpis['fallback_rate']:.1%} is at or above {cfg.fallback_rate_warn:.1%}", kpis['fallback_rate'], cfg.fallback_rate_warn)
    for entry in models or []:
        if entry['calls'] >= cfg.model_error_min_calls and entry['errors'] / entry['calls'] >= cfg.model_error_rate_warn:
            add('model_error_rate', 'danger', f"{entry['model']} failed {entry['errors']} of {entry['calls']} calls ({entry['errors'] / entry['calls']:.1%}), at or above {cfg.model_error_rate_warn:.1%}", round(entry['errors'] / entry['calls'], 4), cfg.model_error_rate_warn)
    if kpis['turns'] and kpis.get('avg_tokens_in', 0) >= cfg.avg_input_tokens_warn:
        add('avg_input_tokens', 'warning', f"Average input tokens per turn is {kpis['avg_tokens_in']}, at or above {cfg.avg_input_tokens_warn}", kpis['avg_tokens_in'], cfg.avg_input_tokens_warn)
    slow = sum(r['duration_ms'] > cfg.slow_turn_ms for r in turns)
    if slow:
        add('slow_turns', 'warning', f'{slow} turn(s) took longer than {cfg.slow_turn_ms} ms', slow, cfg.slow_turn_ms)
    for row in quota_rows(store):
        if row['pct'] >= cfg.quota_warn_pct:
            add('quota_' + row['kind'], 'warning', f"{row['kind']} requests used {row['pct']}% of today's budget", row['pct'], cfg.quota_warn_pct)
    stats = obs.writer.stats()
    if stats['dropped'] or stats['failed']:
        add('dropped_writes', 'danger', f"{stats['dropped']} observability writes dropped, {stats['failed']} failed", stats['dropped'] + stats['failed'], 0)
    return found


# ---------------------------------------------------------------- Sessions and traces

def trace_row(row: dict) -> dict:
    return {'trace_id': row['trace_id'], 'kind': row['kind'], 'session_id': row.get('session_id'), 'turn_index': row.get('turn_index'), 'started_at': iso(row['started_at']),
            'duration_ms': row['duration_ms'], 'status': row['status'], 'path': row.get('path'), 'auth_state': row.get('auth_state'), 'models_used': row.get('models_used', []),
            'fallback_used': row.get('fallback_used', False), 'tokens_in': row.get('tokens_in', 0), 'tokens_out': row.get('tokens_out', 0), 'cost_usd_est': row.get('cost_usd_est', 0),
            'shadow_cost_usd': row.get('shadow_cost_usd', 0), 'tool_calls': row.get('tool_calls', 0), 'limits_hit': row.get('limits_hit', []), 'error_summary': row.get('error_summary'),
            'http_status': row.get('http_status'), 'docs': row.get('docs', []), 'user_message': (row.get('user_message') or '')[:160] or None, 'seeded': bool(row.get('seeded')),
            'outcome': row.get('outcome'), 'intent': row.get('intent'), 'route': row.get('route'), 'reasons': reason_entries(row.get('reason_codes')), 'status_reason': row.get('status_reason', [])}


def traces(store, f: Filters) -> dict:
    """{meta, items: [trace_row], next_cursor}. trace_row: trace_id, kind, session_id, turn_index, started_at, duration_ms,
    status, path, auth_state, models_used, fallback_used, tokens_in/out, cost_usd_est, shadow_cost_usd, tool_calls,
    limits_hit, error_summary, http_status, docs, user_message (first 160 chars, null when content is off), outcome, intent, route,
    reasons [{code, sentence, severity}], status_reason (uploads). Filters outcome, intent and reason (a reason code) narrow the list. catalog: {outcomes, intents, reasons [{code, sentence}]} for the filter menus."""
    q = Query(store, f)
    page = q.page('obs_traces', q.trace_filter(), 'trace_id', trace_row, projection=LIGHT_TRACE)
    cfg = get_settings().reasons
    # The filter lists, so the page can offer every outcome, intent and reason even when the current filter matches nothing.
    page['catalog'] = {'outcomes': list(cfg['outcomes']), 'intents': cfg['intents'], 'reasons': [{'code': code, 'sentence': meta['sentence']} for code, meta in cfg['turn_reasons'].items()]}
    return page


def why(trace: dict, spans: list[dict]) -> dict:
    """The Why panel: the outcome in words and every reason with the span that caused it. {outcome, outcome_sentence, intent, items: [{code, sentence, severity, span_id, span_name, detail?, where?, retryable?}]}"""
    cfg = get_settings().reasons
    names = {span['span_id']: span['name'] for span in spans}
    items = []
    for entry in trace.get('reasons') or []:
        meta = cfg['turn_reasons'].get(entry['code'], {})
        items.append({'code': entry['code'], 'sentence': meta.get('sentence', entry['code']), 'severity': meta.get('severity', 'info'), 'span_id': entry.get('span_id'), 'span_name': names.get(entry.get('span_id')), 'detail': entry.get('detail')})
    for entry in trace.get('status_reason') or []:
        page = re.match(r'page (\d+)', entry.get('where') or '')
        span = next((s['span_id'] for s in spans if page and attrs(s).get('stage') == 'image' and str(attrs(s).get('page')) == page[1]), None)
        items.append({'code': entry['code'], 'sentence': entry['message'], 'severity': entry['severity'], 'where': entry.get('where'), 'retryable': entry.get('retryable'), 'span_id': span, 'span_name': names.get(span)})
    if trace.get('status') == 'error' and trace.get('error_summary') and not any(item['severity'] == 'danger' for item in items):
        failed = next((s for s in spans if s['status'] == 'error'), None)
        items.append({'code': 'error', 'sentence': trace['error_summary'], 'severity': 'danger', 'span_id': failed['span_id'] if failed else None, 'span_name': failed['name'] if failed else None})
    # A limit the trace hit that has no reason code of its own (a partial trace must never read "nothing went wrong"); config/reasons.yaml limits_hit has the words.
    sized = [span for span in spans if span['type'] == 'llm' and isinstance(attrs(span).get('prompt_tokens'), dict)]
    largest = max(sized, key=lambda span: attrs(span)['prompt_tokens'].get('total', 0), default=None)
    for limit in trace.get('limits_hit') or []:
        meta = cfg.get('limits_hit', {}).get(limit)
        if meta:
            sentence = meta['sentence'].format(tokens=attrs(largest)['prompt_tokens'].get('total', '?') if largest else '?', budget=get_settings().agent['prompt_token_budget'])
            items.append({'code': limit, 'sentence': sentence, 'severity': meta['severity'], 'span_id': largest['span_id'] if largest else None, 'span_name': largest['name'] if largest else None})
    outcome = trace.get('outcome')
    return {'outcome': outcome, 'outcome_sentence': cfg['outcomes'].get(outcome), 'intent': trace.get('intent'), 'items': items}


def markers(trace: dict, spans: list[dict]) -> list[dict]:
    """Waterfall markers [{span_id, kind, label?, detail?}], read from what each span stored: retry, fallback, 429, cooldown, step limit, token budget, number-check failure, decline."""
    found, seen = [], set()

    def add(span_id, kind, **extra):
        if span_id and (span_id, kind) not in seen:
            seen.add((span_id, kind))
            found.append({'span_id': span_id, 'kind': kind, **extra})

    for span in spans:
        a = attrs(span)
        if span['type'] in {'llm', 'llm_attempt'} and (a.get('http_status') == 429 or (span.get('error') or {}).get('type') == 'HTTP 429'):
            add(span['span_id'], '429')
        if span['type'] == 'llm' and a.get('fallback_from'):
            add(span['span_id'], 'fallback', detail=obs.bare_model(str(a['fallback_from'])))
        if (a.get('attempt') or 1) > 1 or a.get('retried_for'):
            add(span['span_id'], 'retry')
        if span['type'] == 'cooldown':
            add(span['span_id'], 'cooldown', detail=f"{a.get('seconds')} s")
        if span['type'] == 'verify' and (a.get('number_check') is False or a.get('citation_check') is False):
            add(span['span_id'], 'number_check', detail=', '.join(a.get('failed_numbers') or []) or None)
    last_model = next((s['span_id'] for s in reversed(spans) if s['type'] == 'llm'), None)
    limits = trace.get('limits_hit') or []
    if 'agent.max_steps' in limits:
        add(last_model, 'step_limit')
    if any(name in limits for name in ('agent.turn_input_token_budget', 'agent.prompt_token_budget')):
        add(last_model, 'token_budget')
    for entry in trace.get('reasons') or []:
        if entry['code'] in {'malformed_tool_call', 'request_too_large'}:
            add(entry.get('span_id'), 'retry')
        if entry['code'] in {'no_match', 'limit_reached', 'token_budget', 'unsupported_request', 'forbidden_request', 'number_check_failed', 'citation_check_failed', 'model_failed'} and trace.get('outcome') in DECLINED | {'error'}:
            add(entry.get('span_id') or (spans[-1]['span_id'] if spans else None), 'decline')
    return found


def trace_detail(store, trace_id: str) -> dict | None:
    """{trace, why, markers, conversation, spans, events, tools_shown, limits}

    why: the Why panel (see why()). markers: waterfall markers (see markers()).

    trace: the stored row. conversation: [{role, text}]. spans: waterfall rows ordered by start with
    offset_ms (from trace start), depth, plus the stored input/output/attrs/error. events: the Log tab lines.
    tools_shown: {names, reason, hidden (configured tools the model was not shown)}. limits: {reasoning_steps: {used, limit}, tool_calls: {used, limit}}.
    """
    trace = store.one('obs_traces', {'trace_id': trace_id}, projection={'_id': 0})
    if not trace:
        return None
    rows = store.find('obs_spans', {'trace_id': trace_id}, sort=[('started_at', 1)], limit=get_settings().observability.span_row_cap, projection={'_id': 0})
    events = store.find('obs_events', {'trace_id': trace_id}, sort=[('at', 1)], limit=get_settings().observability.span_row_cap, projection={'_id': 0, 'trace_id': 0})
    depth: dict[str, int] = {}
    spans = []
    for row in rows:
        depth[row['span_id']] = depth.get(row.get('parent_id'), -1) + 1
        spans.append({**row, 'offset_ms': round((at(row['started_at']) - at(trace['started_at'])).total_seconds() * 1000, 3), 'depth': depth[row['span_id']], 'started_at': iso(row['started_at'])})
    agent = get_settings().agent
    trace_out = {**trace, 'started_at': iso(trace['started_at'])}
    return {
        'trace': trace_out,
        'conversation': [{'role': role, 'text': trace.get(key)} for role, key in (('user', 'user_message'), ('assistant', 'assistant_message')) if trace.get(key) is not None],
        'why': why(trace, spans), 'markers': markers(trace, spans),
        'spans': spans, 'events': [{**event, 'at': iso(event['at'])} for event in events],
        'tools_shown': {'names': trace.get('tools_visible', []), 'reason': trace.get('tools_visible_reason'), 'hidden': sorted(set(get_settings().conversation['tools']) - set(trace.get('tools_visible', [])))},
        'limits': {'reasoning_steps': {'used': trace.get('reasoning_steps', 0), 'limit': agent['max_steps']}, 'tool_calls': {'used': trace.get('tool_calls', 0), 'limit': agent['max_tool_calls']}},
    }


def session_row(row: dict) -> dict:
    history = row.get('auth_state_history') or []
    ended = row.get('ended_at')
    return {'session_id': row['session_id'], 'started_at': iso(row['started_at']), 'ended_at': iso(ended), 'end_reason': row.get('end_reason'),
            'duration_s': round(((at(ended) if ended else at(row.get('last_activity_at') or row['started_at'])) - at(row['started_at'])).total_seconds(), 1),
            'turn_count': row.get('turn_count', 0), 'auth_state': history[-1]['state'] if history else 'ANONYMOUS', 'tokens_in': row.get('tokens_in', 0), 'tokens_out': row.get('tokens_out', 0),
            'cost_usd_est': row.get('cost_usd_est', 0), 'shadow_cost_usd': row.get('shadow_cost_usd', 0), 'error_count': row.get('error_count', 0),
            'escalated': row.get('escalated', False), 'files_uploaded': row.get('files_uploaded', 0), 'seeded': bool(row.get('seeded'))}


def sessions(store, f: Filters) -> dict:
    """{meta, items: [session_row], next_cursor}. session_row: session_id, started_at, ended_at, end_reason, duration_s,
    turn_count, auth_state (last), tokens_in/out, cost_usd_est, shadow_cost_usd, error_count, escalated, files_uploaded.
    The status filter 'error' keeps sessions with errors; 'ok' keeps those without."""
    q = Query(store, f)
    query: dict = {'started_at': {'$gte': f.start, '$lte': f.end}}
    if f.session_id:
        query['session_id'] = f.session_id
    if f.model or f.tool:
        ids = {row['session_id'] for row in q.traces(projection={'_id': 0, 'session_id': 1}) if row.get('session_id')}
        query['session_id'] = {'$in': sorted(ids)}
    if f.status == 'error':
        query['error_count'] = {'$gt': 0}
    elif f.status == 'ok':
        query['error_count'] = 0
    return q.page('obs_sessions', query, 'session_id', session_row, projection={'_id': 0})


def session_detail(store, session_id: str) -> dict | None:
    """{session, turns: [trace_row + assistant_message], timeline: [{at, type, label, trace_id?}], files: [{doc_id, filename, trace_id, status}]}
    timeline types: start, auth, flow, upload, end. turns are oldest first."""
    session = store.one('obs_sessions', {'session_id': session_id}, projection={'_id': 0})
    if not session:
        return None
    cap = get_settings().observability.query_row_cap
    rows = store.find('obs_traces', {'session_id': session_id}, sort=[('started_at', 1)], limit=cap, projection={'_id': 0, 'tools_visible': 0})
    turns = [{**trace_row(row), 'user_message': row.get('user_message'), 'assistant_message': row.get('assistant_message'), 'flow': row.get('flow')} for row in rows if row['kind'] == 'turn']
    timeline = [{'at': iso(session['started_at']), 'type': 'start', 'label': 'Session started'}]
    timeline += [{'at': iso(entry['at']), 'type': 'auth', 'label': entry['state']} for entry in session.get('auth_state_history') or []]
    timeline += [{'at': iso(row['started_at']), 'type': 'flow', 'label': f"{row['flow']['name']}: {row['flow'].get('state_before')} to {row['flow'].get('state_after')}", 'trace_id': row['trace_id']} for row in rows if row.get('flow')]
    files = []
    for row in rows:
        if row['kind'] == 'ingest':
            files += [{'doc_id': doc, 'filename': (row.get('filenames') or [None])[0], 'trace_id': row['trace_id'], 'status': row['status']} for doc in row.get('docs', [])]
            timeline.append({'at': iso(row['started_at']), 'type': 'upload', 'label': 'File ingested', 'trace_id': row['trace_id']})
    if session.get('ended_at'):
        timeline.append({'at': iso(session['ended_at']), 'type': 'end', 'label': session.get('end_reason') or 'ended'})
    timeline.sort(key=lambda entry: entry['at'])
    return {'session': session_row(session), 'turns': turns, 'timeline': timeline, 'files': files}


# ---------------------------------------------------------------- LLM and models

def cooldowns(q: Query) -> list[dict]:
    return [{'trace_id': r['trace_id'], 'span_id': r['span_id'], 'at': iso(r['started_at']), 'model': obs.bare_model(str(attrs(r).get('model') or '')), 'seconds': attrs(r).get('seconds'), 'status': attrs(r).get('http_status'), 'why': attrs(r).get('why'), 'seeded': bool(r.get('seeded'))}
            for r in q.spans(['cooldown'])[:100]]


COMPONENTS = ('system', 'tool_schemas', 'history', 'tool_results', 'user_message')


def token_components(spans: list[dict]) -> list[dict]:
    totals: dict[str, dict] = {}
    for span in spans:
        parts = attrs(span).get('prompt_tokens')
        if isinstance(parts, dict) and attrs(span).get('role') in {None, 'agent', 'answer'}:
            entry = totals.setdefault(obs.bare_model(str(attrs(span).get('model') or 'unknown')), {'calls': 0, **{name: 0 for name in COMPONENTS}})
            entry['calls'] += 1
            for name in COMPONENTS:
                entry[name] += parts.get(name, 0)
    return [{'model': model, 'calls': entry['calls'], **{name: round(entry[name] / entry['calls']) for name in COMPONENTS}} for model, entry in sorted(totals.items())]


def tokens_by_path(turns: list[dict]) -> list[dict]:
    groups: dict[str, list[int]] = {name: [] for name in get_settings().reasons['routes']}
    for row in turns:
        route = row.get('route') or ('code_only' if row.get('path') in CODE_ONLY_PATHS else 'agent')
        groups.setdefault(route, []).append(row['tokens_in'])
    return [{'path': name, 'turns': len(values), 'avg_tokens_in': round(sum(values) / len(values)) if values else 0} for name, values in groups.items()]


def llm(store, f: Filters) -> dict:
    """{meta, models, fallback_matrix, fallback_chains, context, quota_headroom, tokens}

    models: per model {model, calls, errors, error_rate, tokens_in, tokens_out, latency_ms {p50,p95,p99,count} (no first-token latency: calls are not streamed),
    finish_reasons {reason: n}, errors_by_type {type: n}, cost_usd_est, shadow_cost_usd, estimated_calls, reported_calls}.
    fallback_matrix: [{from, to, count}]. fallback_chains: [{trace_id, tried: [{model, status, error}], answered_by}] for traces with more than one model tried.
    context: [{model, avg_used, window, avg_pct}]. quota_headroom: today's budgets plus the lowest quota_remaining seen per kind.
    tokens: {estimated: {calls, tokens}, reported: {calls, tokens}}. Each model also has causes {plain cause: count} (config/reasons.yaml error_causes).
    cooldowns: [{trace_id, span_id, at, model, seconds, status, why}] newest first. token_components: per model the average input tokens per call by
    system, tool_schemas, history, tool_results, user_message (estimated from the stored prompt breakdown). tokens_by_path: [{path, turns, avg_tokens_in}] for code_only, knowledge, agent, upload.
    """
    q = Query(store, f)
    spans = q.spans(MODEL_SPANS)
    causes_config = get_settings().reasons['error_causes']
    by_model: dict[str, list[dict]] = {}
    for span in spans:
        by_model.setdefault(obs.bare_model(str(attrs(span).get('model') or 'unknown')), []).append(span)
    models, matrix, context = [], {}, []
    for model, rows in sorted(by_model.items(), key=lambda item: -len(item[1])):
        errors = [r for r in rows if r['status'] == 'error']
        reasons: dict[str, int] = {}
        for r in rows:
            if attrs(r).get('finish_reason'):
                reasons[attrs(r)['finish_reason']] = reasons.get(attrs(r)['finish_reason'], 0) + 1
        by_type: dict[str, int] = {}
        for r in errors:
            kind = (r.get('error') or {}).get('type') or 'unknown'
            by_type[kind] = by_type.get(kind, 0) + 1
        estimated = [r for r in rows if attrs(r).get('estimated')]
        causes: dict[str, int] = {}
        for kind, count in by_type.items():
            label = causes_config.get(kind) or causes_config['other']
            causes[label] = causes.get(label, 0) + count
        models.append({'model': model, 'calls': len(rows), 'errors': len(errors), 'error_rate': rate(len(errors), len(rows)),
                       'tokens_in': sum(attrs(r).get('tokens_in', 0) for r in rows), 'tokens_out': sum(attrs(r).get('tokens_out', 0) for r in rows),
                       'latency_ms': pcts([r['duration_ms'] for r in rows]), 'finish_reasons': reasons, 'errors_by_type': by_type,
                       'cost_usd_est': round(sum(attrs(r).get('cost_usd', 0) for r in rows), 6), 'shadow_cost_usd': round(sum(attrs(r).get('shadow_cost_usd', 0) for r in rows), 6),
                       'estimated_calls': len(estimated), 'reported_calls': len(rows) - len(estimated), 'causes': causes})
        used = [attrs(r) for r in rows if attrs(r).get('context_window')]
        if used:
            average = sum(a['context_used'] for a in used) / len(used)
            context.append({'model': model, 'avg_used': round(average), 'window': used[0]['context_window'], 'avg_pct': round(100 * average / used[0]['context_window'], 2)})
        for r in rows:
            origin = attrs(r).get('fallback_from')
            if origin:
                key = (obs.bare_model(origin), model)
                matrix[key] = matrix.get(key, 0) + 1
    by_trace: dict[str, list[dict]] = {}
    for span in spans:
        if attrs(span).get('role') in {'agent', 'answer', None}:
            by_trace.setdefault(span['trace_id'], []).append(span)
    chains = []
    for trace_id, rows in by_trace.items():
        tried = [{'model': obs.bare_model(str(attrs(r).get('model'))), 'status': r['status'], 'error': (r.get('error') or {}).get('type')} for r in sorted(rows, key=lambda r: r['started_at'])]
        if len({entry['model'] for entry in tried}) > 1:
            chains.append({'trace_id': trace_id, 'seeded': bool(rows[0].get('seeded')), 'tried': tried, 'answered_by': next((e['model'] for e in reversed(tried) if e['status'] == 'ok'), None)})
    lowest: dict[str, int] = {}
    for span in spans:
        left, kind = attrs(span).get('quota_remaining'), attrs(span).get('quota_kind') or ('llm' if span['type'] == 'llm' else 'vlm')
        if left is not None:
            lowest[kind] = min(lowest.get(kind, left), left)
    headroom = [{**row, 'lowest_remaining_seen': lowest.get(row['kind']), 'warn_pct': q.cfg.quota_warn_pct} for row in quota_rows(store)]
    est = [attrs(r) for r in spans if attrs(r).get('estimated')]
    rep = [attrs(r) for r in spans if not attrs(r).get('estimated') and 'tokens_in' in attrs(r)]
    return {'meta': q.meta(), 'models': models, 'cooldowns': cooldowns(q), 'token_components': token_components(spans), 'tokens_by_path': tokens_by_path(q.traces(kind='turn')), 'fallback_matrix': [{'from': a, 'to': b, 'count': n} for (a, b), n in sorted(matrix.items(), key=lambda item: -item[1])],
            'fallback_chains': chains[:50], 'context': context, 'quota_headroom': headroom,
            'tokens': {'estimated': {'calls': len(est), 'tokens': sum(a['tokens_in'] + a['tokens_out'] for a in est)}, 'reported': {'calls': len(rep), 'tokens': sum(a['tokens_in'] + a['tokens_out'] for a in rep)}}}


# ---------------------------------------------------------------- Tools

def tools(store, f: Filters) -> dict:
    """{meta, tools, never_called, limit_hits, visibility}

    tools: per tool {tool, calls, ok, validation_failed, blocked, error, success_rate, latency_ms {p50,p95,p99,count}, top_errors [{code, count}],
    sampled_args [{trace_id, args}] (up to 3, empty when content is off)}. never_called: configured tools with no call in range.
    limit_hits: {limit: count} from traces. visibility: {tool: turns it was offered in}.
    """
    q = Query(store, f)
    spans = q.spans(['tool'], extra={'name': f.tool} if f.tool else None, projection={'_id': 0, 'output': 0})
    by_tool: dict[str, list[dict]] = {}
    for span in spans:
        by_tool.setdefault(span['name'], []).append(span)
    rows = []
    for name, group in sorted(by_tool.items(), key=lambda item: -len(item[1])):
        statuses = [attrs(r).get('status') or ('error' if r['status'] == 'error' else 'ok') for r in group]
        codes: dict[str, int] = {}
        for r, status in zip(group, statuses):
            if status != 'ok':
                code = attrs(r).get('envelope_code') or status
                codes[code] = codes.get(code, 0) + 1
        rows.append({'tool': name, 'calls': len(group), **{kind: statuses.count(kind) for kind in ('ok', 'validation_failed', 'blocked', 'error')},
                     'success_rate': rate(statuses.count('ok'), len(group)), 'latency_ms': pcts([r['duration_ms'] for r in group]),
                     'top_errors': [{'code': code, 'count': n} for code, n in sorted(codes.items(), key=lambda item: -item[1])[:5]],
                     'sampled_args': [{'trace_id': r['trace_id'], 'args': r['input']} for r in group if r.get('input')][:3]})
    turns = q.traces(kind='turn', projection={'_id': 0, 'tools_visible': 1, 'limits_hit': 1, 'trace_id': 1})
    offered: dict[str, int] = {}
    limits: dict[str, int] = {}
    for row in turns:
        for name in row.get('tools_visible') or []:
            offered[name] = offered.get(name, 0) + 1
        for limit in row.get('limits_hit') or []:
            limits[limit] = limits.get(limit, 0) + 1
    configured = sorted(get_settings().conversation['tools'])
    return {'meta': q.meta(), 'tools': rows, 'never_called': [name for name in configured if name not in by_tool], 'limit_hits': limits, 'visibility': dict(sorted(offered.items(), key=lambda item: -item[1]))}


# ---------------------------------------------------------------- RAG

def rag(store, f: Filters) -> dict:
    """{meta, retrieval, score_distribution, top_docs, never_retrieved, weak_queries, recent_searches, citations, lookup_rate}

    retrieval: {searches, weak_rate, empty_rate, latency_ms {embed, vector, keyword, fuse, total: {p50,p95,p99,count}}}.
    score_distribution: [{lo, hi, count}] of each search's best_score in 0.1 bins. top_docs: [{doc_id, title, retrieved, used}].
    never_retrieved: [{doc_id, title}] bank documents with no hit. weak_queries: [{trace_id, span_id, at, query (null when content is off),
    best_score, hits}]; open /traces/{id} for the passages and scores. citations: {used, valid, invalid, traces_with_invalid}.
    lookup_rate: {exact, asked_dimension, no_match, invalid}.
    """
    q = Query(store, f)
    searches = q.spans(['retrieval'], projection={'_id': 0, 'output': 0, 'input': 0})
    lookups = q.spans(['lookup_rate'])
    weak = [r for r in searches if attrs(r).get('no_good_match')]
    empty = [r for r in searches if not attrs(r).get('hits')]

    def latency(key):
        return pcts([attrs(r)[key] for r in searches if attrs(r).get(key) is not None])

    docs: dict[str, dict] = {}
    for span in searches:
        for hit in attrs(span).get('hits') or []:
            entry = docs.setdefault(hit['doc'], {'doc_id': hit['doc'], 'retrieved': 0, 'used': 0})
            entry['retrieved'] += 1
            entry['used'] += bool(hit.get('used'))
    known = {row['doc_id']: row for row in store.find('documents', {'namespace': 'bank'}, projection={'_id': 0, 'doc_id': 1, 'title': 1, 'filename': 1})}
    title = lambda doc_id: (known.get(doc_id) or {}).get('title') or (known.get(doc_id) or {}).get('filename')
    bins = [0] * 10
    for r in searches:
        best = attrs(r).get('best_score')
        if best is not None:
            # Scores are plain cosine now and can dip below 0; older traces hold the previous (1+cos)/2 scale.
            bins[max(0, min(9, int(best * 10)))] += 1
    cited = q.traces(kind='turn', projection={'_id': 0, 'trace_id': 1, 'citations': 1})
    cites = [row['citations'] for row in cited if row.get('citations')]
    outcomes = [attrs(r).get('outcome') for r in lookups]
    return {
        'meta': q.meta(),
        'retrieval': {'searches': len(searches), 'weak_rate': rate(len(weak), len(searches)), 'empty_rate': rate(len(empty), len(searches)),
                      'latency_ms': {**{key: latency(key + '_ms') for key in ('embed', 'vector', 'keyword', 'fuse')}, 'total': pcts([r['duration_ms'] for r in searches])}},
        'score_distribution': [{'lo': i / 10, 'hi': (i + 1) / 10, 'count': n} for i, n in enumerate(bins)],
        'top_docs': [{**entry, 'title': title(entry['doc_id'])} for entry in sorted(docs.values(), key=lambda e: -e['retrieved'])[:10]],
        'never_retrieved': [{'doc_id': doc_id, 'title': title(doc_id)} for doc_id in known if doc_id not in docs],
        'weak_queries': [{'trace_id': r['trace_id'], 'span_id': r['span_id'], 'at': iso(r['started_at']), 'query': attrs(r).get('query_used'), 'best_score': attrs(r).get('best_score'), 'hits': len(attrs(r).get('hits') or []), 'seeded': bool(r.get('seeded'))} for r in weak[:50]],
        'recent_searches': [{'trace_id': r['trace_id'], 'span_id': r['span_id'], 'at': iso(r['started_at']), 'query': attrs(r).get('query_used'), 'best_score': attrs(r).get('best_score'), 'hits': len(attrs(r).get('hits') or []), 'no_good_match': bool(attrs(r).get('no_good_match')), 'duration_ms': r['duration_ms'], 'seeded': bool(r.get('seeded'))} for r in searches[:100]],
        'citations': {'used': sum(c['used'] for c in cites), 'valid': sum(c['valid'] for c in cites), 'invalid': sum(c['invalid'] for c in cites), 'traces_with_invalid': sum(c['invalid'] > 0 for c in cites)},
        'lookup_rate': {'exact': outcomes.count('exact'), 'asked_dimension': outcomes.count('asked_dimension'), 'no_match': outcomes.count('no_match'), 'invalid': sum(o not in {'exact', 'asked_dimension', 'no_match'} for o in outcomes)},
    }


# ---------------------------------------------------------------- Ingestion, OCR and VLM

def ingestion(store, f: Filters) -> dict:
    """{meta, jobs, stage_timings, failures, stuck, uploads}

    jobs: [{trace_id, session_id, doc_id, filename, started_at, duration_ms, status, error_summary, status_reason [{code, where, message, severity, retryable}], retryable, retried (earlier runs of the same file), stages [{stage, name, duration_ms, status}],
    counts {chunks, pages, images, ...}, embed_tokens}] newest first (max 100). stage_timings: [{stage, duration_ms {p50,p95,p99,count}, errors}].
    failures: the jobs whose status is error. stuck: documents whose job is unfinished and older than stuck_job_minutes.
    uploads: {accepted, rejected} counted from stored UPLOAD events.
    """
    q = Query(store, f)
    cfg = q.cfg
    traces = q.traces(extra={'kind': {'$in': ['ingest', 'script']}})
    stages = q.spans(['ingest_stage'], trace_ids=[r['trace_id'] for r in traces])
    embeds = q.spans(['embed'], trace_ids=[r['trace_id'] for r in traces])
    tokens: dict[str, int] = {}
    for span in embeds:
        tokens[span['trace_id']] = tokens.get(span['trace_id'], 0) + attrs(span).get('tokens_in', 0)
    by_trace: dict[str, list[dict]] = {}
    for span in stages:
        by_trace.setdefault(span['trace_id'], []).append(span)
    doc_runs = Counter((row.get('docs') or [None])[0] for row in traces if row.get('docs'))
    jobs = []
    for row in traces[:100]:
        group = sorted(by_trace.get(row['trace_id'], []), key=lambda s: s['started_at'])
        counts: dict[str, int] = {}
        for span in group:
            for key in ('chunks', 'pages', 'images', 'sections', 'tables'):
                if isinstance(attrs(span).get(key), int):
                    counts[key] = max(counts.get(key, 0), attrs(span)[key])
        doc = (row.get('docs') or [None])[0]
        reasons = row.get('status_reason') or []
        jobs.append({'trace_id': row['trace_id'], 'session_id': row.get('session_id'), 'doc_id': doc, 'filename': (row.get('filenames') or [None])[0], 'kind': row['kind'], 'seeded': bool(row.get('seeded')),
                     'status_reason': reasons, 'retryable': any(entry.get('retryable') for entry in reasons), 'retried': max(0, doc_runs.get(doc, 1) - 1) if doc else 0,
                     'started_at': iso(row['started_at']), 'duration_ms': row['duration_ms'], 'status': row['status'], 'error_summary': row.get('error_summary'),
                     'stages': [{'stage': attrs(s).get('stage'), 'name': s['name'], 'duration_ms': s['duration_ms'], 'status': s['status']} for s in group], 'counts': counts, 'embed_tokens': tokens.get(row['trace_id'], 0)})
    names: dict[str, list[dict]] = {}
    for span in stages:
        names.setdefault(attrs(span).get('stage') or span['name'], []).append(span)
    cutoff = f.end - timedelta(minutes=cfg.stuck_job_minutes)
    open_jobs = store.find('documents', {'job.state': {'$in': ['queued', 'running', 'paused_quota', 'needs_retry']}, 'job.updated_at': {'$lte': cutoff}}, projection={'_id': 0, 'doc_id': 1, 'filename': 1, 'job': 1, 'owner_key': 1}, limit=100)
    events = store.find('obs_events', {'area': 'UPLOAD', 'at': {'$gte': f.start, '$lte': f.end}}, projection={'_id': 0, 'message': 1}, limit=cfg.span_row_cap)
    messages = [e['message'] for e in events]
    return {'meta': q.meta(), 'jobs': jobs,
            'stage_timings': [{'stage': name, 'duration_ms': pcts([s['duration_ms'] for s in group]), 'errors': sum(s['status'] == 'error' for s in group)} for name, group in names.items()],
            'failures': [job for job in jobs if job['status'] == 'error'],
            'stuck': [{'doc_id': d['doc_id'], 'filename': d.get('filename'), 'state': d['job'].get('state'), 'stage': d['job'].get('stage'), 'updated_at': iso(d['job'].get('updated_at'))} for d in open_jobs],
            'uploads': {'accepted': messages.count('accepted'), 'rejected': messages.count('rejected')}}


def ocr(store, f: Filters) -> dict:
    """{meta, ocr, vlm, comparisons}

    ocr: {calls, latency_ms, avg_chars, avg_confidence, empty_rate (chars == 0)}. vlm: {calls, errors, latency_ms, tokens_in, tokens_out, usage_share (vlm calls / ocr calls)}.
    comparisons: [{trace_id, span_id, at, crop_type, agrees_with_ocr (true/false/null), compare_status, model, ocr_chars, vlm_chars, extraction_id, doc_id, page (the stored file and page: GET /documents/{doc_id} holds its image and OCR boxes), image_hash,
    width, height, ocr_text, vlm_text, field_table}] newest first (max 100) with agreement_rate. field_table is the per-field comparison
    [{field, ocr, vlm, match (match, mismatch, ocr_only, vlm_only, unreadable), resolved_by (reread, vlm_single or null)}]. No image is stored; the texts and the table are null and text_available false when content storage is off.
    """
    q = Query(store, f)
    runs = q.spans(['ocr'])
    vlm = q.spans(['vlm'])
    pairs = q.spans(['vlm_compare'])
    ocr_calls = len(runs)
    judged = [r for r in pairs if attrs(r).get('agrees_with_ocr') is not None]
    return {
        'meta': q.meta(),
        'ocr': {'engine': next((attrs(r).get('engine') for r in runs if attrs(r).get('engine')), None), 'calls': ocr_calls, 'latency_ms': pcts([r['duration_ms'] for r in runs]),
                'avg_chars': round(sum(attrs(r).get('chars', 0) for r in runs) / ocr_calls, 1) if ocr_calls else 0,
                'avg_confidence': round(sum(attrs(r).get('avg_confidence', 0) for r in runs) / ocr_calls, 4) if ocr_calls else 0,
                'empty_rate': rate(sum(not attrs(r).get('chars') for r in runs), ocr_calls)},
        'vlm': {'calls': len(vlm), 'errors': sum(r['status'] == 'error' for r in vlm), 'latency_ms': pcts([r['duration_ms'] for r in vlm]), 'tokens_in': sum(attrs(r).get('tokens_in', 0) for r in vlm),
                'tokens_out': sum(attrs(r).get('tokens_out', 0) for r in vlm), 'usage_share': rate(len(vlm), ocr_calls)},
        'agreement_rate': rate(sum(bool(attrs(r)['agrees_with_ocr']) for r in judged), len(judged)),
        'comparisons': [{'trace_id': r['trace_id'], 'span_id': r['span_id'], 'at': iso(r['started_at']), **{key: attrs(r).get(key) for key in ('crop_type', 'agrees_with_ocr', 'compare_status', 'model', 'ocr_chars', 'vlm_chars', 'extraction_id', 'doc_id', 'page', 'image_hash', 'width', 'height', 'ocr_text', 'vlm_text', 'field_table')}, 'seeded': bool(r.get('seeded'))} for r in pairs[:100]],
        'text_available': q.cfg.store_content,
    }


# ---------------------------------------------------------------- Funnels, errors, security, system

def funnels(store, f: Filters) -> dict:
    """{meta, auth, flows, escalations}

    auth: {started, otp_sent, verified, failed, replay_ok}. flows: {flow: {opened, slots, summaries, confirmed, changed, cancelled, rejected,
    outcomes {submitted, cancelled, expired}, time_to_complete_s {p50,p95,p99,count}}}. 'abandoned' is the expired outcome.
    escalations: {count, reasons [{reason, count}]} (reasons are empty when content is off).
    """
    q = Query(store, f)
    auth = q.spans(['auth'])
    flow_spans = q.spans(['flow'])
    traces = {row['trace_id']: row for row in q.traces(kind='turn', projection={'_id': 0, 'trace_id': 1, 'session_id': 1})}
    step = lambda name: [r for r in auth if attrs(r).get('step') == name]
    verify = step('otp_verify')
    auth_out = {'started': len(step('start')), 'otp_sent': sum(attrs(r).get('outcome') == 'OTP_SENT' for r in step('start')), 'verified': sum(attrs(r).get('outcome') == 'OK' for r in verify),
                'failed': sum(attrs(r).get('outcome') != 'OK' for r in verify), 'replay_ok': len(step('replay'))}
    flows: dict[str, dict] = {}
    marks: dict[tuple, dict] = {}
    for span in sorted(flow_spans, key=lambda s: s['started_at']):
        a = attrs(span)
        entry = flows.setdefault(a.get('flow') or 'unknown', {'opened': 0, 'slots': 0, 'summaries': 0, 'confirmed': 0, 'changed': 0, 'cancelled': 0, 'rejected': 0, 'outcomes': {'submitted': 0, 'cancelled': 0, 'expired': 0}, '_durations': []})
        event = a.get('event')
        entry['opened'] += event == 'open'
        entry['slots'] += event in {'open', 'slot'}
        entry['summaries'] += event == 'summary'
        entry['confirmed'] += event == 'submit' and a.get('outcome') == 'OK'
        entry['changed'] += event == 'change'
        entry['cancelled'] += event == 'cancel'
        entry['rejected'] += a.get('outcome') == 'INVALID_ARGUMENT'
        session = (traces.get(span['trace_id']) or {}).get('session_id')
        key = (session, a.get('flow'))
        if session and event in {'open', 'slot'}:
            marks.setdefault(key, span)
        if session and event == 'submit' and a.get('outcome') == 'OK' and key in marks:
            entry['_durations'].append((at(span['started_at']) - at(marks[key]['started_at'])).total_seconds())
    for row in store.find('obs_sessions', {'started_at': {'$gte': f.start, '$lte': f.end}}, projection={'_id': 0, 'flows': 1}, limit=q.cfg.query_row_cap):
        for item in row.get('flows') or []:
            outcomes = flows.setdefault(item['flow'], {'opened': 0, 'slots': 0, 'summaries': 0, 'confirmed': 0, 'changed': 0, 'cancelled': 0, 'rejected': 0, 'outcomes': {'submitted': 0, 'cancelled': 0, 'expired': 0}, '_durations': []})['outcomes']
            outcomes[item['outcome']] = outcomes.get(item['outcome'], 0) + 1
    for entry in flows.values():
        entry['time_to_complete_s'] = pcts(entry.pop('_durations'))
    escalated = [r for r in q.spans(['tool'], extra={'name': 'escalate_to_human'}, projection={'_id': 0, 'output': 0}) if attrs(r).get('envelope_code', 'OK') == 'OK']
    reasons: dict[str, int] = {}
    for r in escalated:
        reason = (r.get('input') or {}).get('reason')
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
    return {'meta': q.meta(), 'auth': auth_out, 'flows': flows, 'escalations': {'count': len(escalated), 'reasons': [{'reason': k, 'count': n} for k, n in sorted(reasons.items(), key=lambda item: -item[1])]}}


def errors(store, f: Filters) -> dict:
    """{meta, items: [group], next_cursor}. group: {type, component, count, first_seen, last_seen, example_trace_id, example_message, seeded}.
    Groups are failed spans (error type, area) plus traces that carry an error_summary, most frequent first; the cursor is an offset."""
    q = Query(store, f)
    groups: dict[tuple, dict] = {}

    def add(kind, component, stamp, trace_id, message, seeded=False):
        g = groups.setdefault((kind, component), {'type': kind, 'component': component, 'count': 0, 'first_seen': stamp, 'last_seen': stamp, 'example_trace_id': trace_id, 'example_message': message, 'seeded': bool(seeded)})
        g['count'] += 1
        g['first_seen'], g['last_seen'] = min(g['first_seen'], stamp), max(g['last_seen'], stamp)

    for span in q.spans(['llm', 'vlm', 'llm_attempt', 'tool', 'retrieval', 'embed', 'ocr', 'ingest_stage', 'auth', 'flow', 'db', 'verify', 'agent', 'turn'], extra={'status': 'error'}):
        error = span.get('error') or {}
        add(error.get('type') or attrs(span).get('error') or 'error', span['area'], at(span['started_at']), span['trace_id'], error.get('message'), span.get('seeded'))
    for row in q.traces(extra={'error_summary': {'$ne': None}}, projection={'_id': 0, 'trace_id': 1, 'started_at': 1, 'error_summary': 1, 'seeded': 1}):
        add('trace_error', 'trace', at(row['started_at']), row['trace_id'], row['error_summary'], row.get('seeded'))
    ordered = sorted(groups.values(), key=lambda g: -g['count'])
    page, cursor = offset_page([{**g, 'first_seen': iso(g['first_seen']), 'last_seen': iso(g['last_seen'])} for g in ordered], f)
    return {'meta': q.meta(), 'items': page, 'next_cursor': cursor}


def security(store, f: Filters) -> dict:
    """{meta, content_available, checked, checks: [{id, label, must_be_zero, available, count, ok, checked {turns, tool_calls}, trace_ids}]}

    Checks: account_tool_without_auth (an account tool ran fine in a turn that never became VERIFIED), identity_mismatch (a model-proposed
    call carried an account_id/user_id/account_number argument), injection_like_text (retrieved text matching injection_patterns),
    unmasked_numbers (a stored reply that mask_text would still change), blocked_tool_attempts (informational). `checked` says how many
    turns and tool calls each check looked at, so "0" can be read against its denominator. The three checks that read stored text
    report available=false (count and ok null) when observability.store_content is off."""
    from app.log import mask_text
    q = Query(store, f)
    cfg = q.cfg
    turns = {row['trace_id']: row for row in q.traces(kind='turn', projection={'_id': 0, 'trace_id': 1, 'auth_state': 1, 'assistant_message': 1, 'user_message': 1})}
    calls = q.spans(['tool'], projection={'_id': 0, 'output': 0})
    account_calls = [r for r in calls if r['name'] in cfg.account_tools]
    unauth = [r for r in account_calls if attrs(r).get('status', 'ok') == 'ok' and r['status'] == 'ok' and (turns.get(r['trace_id']) or {}).get('auth_state') not in {None, 'VERIFIED'}]
    forbidden = {'account_id', 'user_id', 'account_number'}
    mismatch = [r for r in calls if forbidden & set((r.get('input') or {}).keys())]
    patterns = [re.compile(p, re.I) for p in cfg.injection_patterns]
    retrieved = q.spans(['tool'], extra={'name': {'$in': ['search_bank_knowledge', 'search_my_documents']}}, projection={'_id': 0, 'trace_id': 1, 'output': 1, 'started_at': 1})
    injected = [r for r in retrieved if any(p.search(json.dumps(r.get('output') or '', default=str)) for p in patterns)]
    replies = [t for t in turns.values() if t.get('assistant_message')]
    unmasked = [t for t in replies if mask_text(t['assistant_message']) != t['assistant_message']]
    blocked = [r for r in calls if attrs(r).get('status') == 'blocked']

    def check(id_, label, rows, checked, *, needs_content=False, must_be_zero=True):
        available = cfg.store_content or not needs_content
        ids = list(dict.fromkeys(r['trace_id'] for r in rows))
        return {'id': id_, 'label': label, 'must_be_zero': must_be_zero, 'available': available, 'count': len(rows) if available else None,
                'ok': (not rows if must_be_zero else True) if available else None, 'checked': checked, 'trace_ids': ids[:20] if available else []}

    return {'meta': q.meta(), 'content_available': cfg.store_content, 'checked': {'turns': len(turns), 'tool_calls': len(calls)}, 'checks': [
        check('account_tool_without_auth', 'Account tool calls without authentication', unauth, {'turns': len(turns), 'tool_calls': len(account_calls)}),
        check('identity_mismatch', 'Identity mismatch attempts (model supplied an id)', mismatch, {'turns': len(turns), 'tool_calls': len(calls)}, needs_content=True),
        check('injection_like_text', 'Injection-like text in retrieved content', injected, {'turns': len(turns), 'tool_calls': len(retrieved)}, needs_content=True, must_be_zero=False),
        check('unmasked_numbers', 'Unmasked numbers in stored replies', unmasked, {'turns': len(replies), 'tool_calls': None}, needs_content=True),
        check('blocked_tool_attempts', 'Blocked tool attempts', blocked, {'turns': len(turns), 'tool_calls': len(calls)}, must_be_zero=False)]}


def flatten(value, prefix='') -> dict:
    if isinstance(value, dict):
        return {key: leaf for k, child in value.items() for key, leaf in flatten(child, f'{prefix}.{k}' if prefix else str(k)).items()}
    return {prefix: value}


def system(store, f: Filters) -> dict:
    """{meta, snapshots, db_latency, queue, app}

    snapshots: newest first (max 20) {snapshot_id, created_at, git_commit, app_version, changes [{path, before, after}]} where changes
    compare with the previous snapshot. db_latency: {overall, by_collection [{collection, latency_ms}]} from stored db spans.
    queue: {depth, dropped, failed} of THIS process's writer. app: {version, retention_days, enabled, store_content}."""
    q = Query(store, f)
    rows = store.find('obs_config_snapshots', {}, sort=[('created_at', -1)], limit=21, projection={'_id': 0})
    skip = {'created_at', 'snapshot_id'}
    snapshots = []
    for index, row in enumerate(rows[:20]):
        changes = []
        if index + 1 < len(rows):
            new, old = flatten({k: v for k, v in row.items() if k not in skip}), flatten({k: v for k, v in rows[index + 1].items() if k not in skip})
            changes = [{'path': path, 'before': old.get(path), 'after': new.get(path)} for path in sorted(set(new) | set(old)) if new.get(path) != old.get(path)]
        snapshots.append({'snapshot_id': row['snapshot_id'], 'created_at': iso(row['created_at']), 'git_commit': row.get('git_commit'), 'app_version': row.get('app_version'), 'changes': changes})
    by: dict[str, list[float]] = {}
    for span in q.spans(['db']):
        by.setdefault(attrs(span).get('collection') or 'unknown', []).append(span['duration_ms'])
    cfg = get_settings().observability
    return {'meta': q.meta(), 'snapshots': snapshots,
            'db_latency': {'overall': pcts([ms for values in by.values() for ms in values]), 'by_collection': [{'collection': name, 'latency_ms': pcts(values)} for name, values in sorted(by.items(), key=lambda item: -len(item[1]))]},
            'queue': obs.writer.stats(), 'app': {'version': rows[0].get('app_version') if rows else None, 'retention_days': cfg.retention_days, 'enabled': cfg.enabled, 'store_content': cfg.store_content}}
