"""Seed demo observability data (docs/08 section 9) so the pages have rows without chatting.

Every row carries seeded: true. Running again replaces the previous seed; --clear only removes it.
"""

import argparse
import random
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import obs
from app.config import get_settings
from app.ingest.store import Store, close_db
from app.reasons import upload_reason
from scripts.seed_files import SampleFiles, TABLES, remove_files

NAMES = ('obs_traces', 'obs_spans', 'obs_events', 'obs_sessions', 'obs_config_snapshots', 'obs_documents', 'obs_previews')
# (question, answer, a phrase of the sample file chunk the answer comes from; see scripts/seed_files.py)
FAQ = [
    ('What are the NEFT charges for online transfers?', 'Online NEFT transfers are free up to ₹2,00,000 per transaction [1].', 'NEFT online'),
    ('What is the minimum balance for a savings account?', 'The monthly average balance for a savings account is ₹5,000 [1].', 'average balance'),
    ('How do I report a fraudulent transaction?', 'Call the fraud desk or block the card in the app, then file a complaint within 3 days [1].', 'fraud desk'),
    ('What are the age limits for a home loan applicant?', 'Applicants must be between 21 and 65 years old [1].', '21 and 65'),
]
RATES = [('What is the fixed deposit rate for 12 months for a general customer?', 'The 12-month fixed deposit rate for general customers is 7.10%, effective 2026-10-01 [1].', 'fixed_deposit', 12)]
ANON = ['greeting', 'faq', 'rate', 'upload_question', 'upload_show', 'faq', 'emi', 'faq']
AUTHED = ['greeting', 'faq', 'auth_start', 'otp', 'balance', 'statement', 'chequebook_pages', 'chequebook_delivery', 'chequebook_address', 'chequebook_confirm']
SPECIAL = ['fallback', 'fallback', 'fallback', 'error', 'slow', 'slow', 'repair', 'limit', 'escalate', 'nomatch', 'numfail', 'unsupported']
# Sessions that always get these, so every decline reason has rows however the random picks fall.
FORCED = {1: ['nomatch', 'unsupported', 'fallback'], 2: ['numfail', 'nomatch', 'fallback', 'error'], 4: ['limit', 'nomatch', 'fallback', 'error'], 11: ['error']}
# Upload problems the demo cycles through; the first entry is a clean upload.
UPLOAD_CASES = [[], ['vlm_bad_json'], ['numeric_disagreement', 'truncated_table'], ['vlm_rate_limited'], ['page_unreadable'], ['vlm_page_limit'], ['vlm_timeout', 'ocr_low_confidence']]
START_AT = datetime.now(timezone.utc) - timedelta(days=7)


class Trace:
    """One trace plus its spans and events, laid out sequentially in time."""

    def __init__(self, rng, kind, session_id, started, snapshot, *, turn_index=None, user=None, reply=None):
        self.rng, self.t, self.stack, self.spans = rng, 0.0, [], []
        self.started = started
        self.doc = {'trace_id': f'r-{uuid4().hex[:4]}-{uuid4().hex[:8]}', 'kind': kind, 'session_id': session_id, 'turn_index': turn_index, 'started_at': started,
                    'user_message': user, 'assistant_message': reply, 'path': None, 'auth_state': 'ANONYMOUS', 'fallback_used': False, 'reasoning_steps': 0,
                    'limits_hit': [], 'tools_visible': [], 'tools_visible_reason': None, 'citations': None, 'number_check': None, 'flow': None, 'feedback': None,
                    'error_summary': None, 'http_status': 200, 'docs': [], 'filenames': [], 'config_snapshot_id': snapshot, 'seeded': True,
                    'outcome': None, 'intent': None, 'route': None, 'reason_codes': [], 'reasons': [], 'status_reason': [], 'cited_chunks': []}
        self.doc['request_id'] = self.doc['trace_id'][:6]

    def add(self, type, name, area, ms=0.0, *, status='ok', error=None, input=None, output=None, **attrs):
        span = {'span_id': uuid4().hex[:12], 'trace_id': self.doc['trace_id'], 'parent_id': self.stack[-1] if self.stack else None, 'type': type, 'area': area, 'name': name,
                'function': f'app.{area.lower()}.{name.replace(" ", "_")}', 'started_at': self.started + timedelta(milliseconds=self.t), 'duration_ms': round(ms, 3),
                'status': status, 'error': error, 'input': input, 'output': output, 'truncated': False, 'attrs': attrs, 'seeded': True}
        self.spans.append(span)
        self.t += ms
        return span

    def decide(self, outcome, intent, route, *reasons):
        """What the router sets at the decision point: outcome, intent, route and (code, span) reasons."""
        self.doc.update(outcome=outcome, intent=intent, route=route)
        for code, span in reasons:
            self.doc['reasons'].append({'code': code, 'span_id': span['span_id'] if span else None})
            if code not in self.doc['reason_codes']:
                self.doc['reason_codes'].append(code)

    @contextmanager
    def group(self, type, name, area, **attrs):
        span = self.add(type, name, area, 0, **attrs)
        self.stack.append(span['span_id'])
        start = self.t
        try:
            yield span
        finally:
            self.stack.pop()
            span['duration_ms'] = round(self.t - start, 3)

    def db(self, collection_name, op, ms=None):
        self.add('db', op, 'DB', ms or self.rng.uniform(8, 60), collection=collection_name, op=op)

    def llm(self, model, tin, tout, ms, *, role='agent', status='ok', error=None, fallback_from=None, estimated=False, finish='stop', attempt=1):
        paid, shadow = obs.cost(model, tin, tout)
        # Prompt breakdown (estimated): the agent carries tool schemas, a toolless answer call carries the passages in its user message.
        agent = role == 'agent'
        tools = round(tin * 0.38) if agent else 0
        system = round(tin * (0.27 if agent else 0.2))
        history = round(tin * 0.06)
        results = round(tin * (0.2 if finish == 'stop' else 0.0)) if agent else 0
        parts = {'system': system, 'tool_schemas': tools, 'history': history, 'tool_results': results, 'user_message': max(0, tin - system - tools - history - results), 'estimated': True}
        parts['total'] = tin
        entry = obs.price(model)
        attrs = {'provider': 'gemini' if 'gemini' in model else 'groq', 'model': model, 'role': role, 'tokens_in': tin, 'tokens_out': tout, 'estimated': estimated, 'cached': False,
                 'cost_usd': paid, 'shadow_cost_usd': shadow, 'finish_reason': finish, 'attempt': attempt, 'context_used': tin, 'context_window': entry.context_window if entry else 0,
                 'quota_remaining': self.rng.randint(300, 950), 'prompt_tokens': parts}
        if fallback_from:
            attrs['fallback_from'] = fallback_from
        with self.group('llm', 'provider request', 'LLM', **attrs) as span:
            self.add('llm_attempt', 'native request', 'LLM', ms * 0.97, status=status, error=error, model=model, attempt=attempt, http_status=200 if status == 'ok' else 429)
            span['status'], span['error'] = status, error
            self.t += ms * 0.03
        return span

    def finish(self, cfg):
        spans = self.spans
        used = [span for span in spans if span['type'] in {'llm', 'vlm', 'embed'} and 'tokens_in' in span['attrs']]
        agent = [span for span in used if span['type'] == 'llm']
        errors = [span for span in spans if span['status'] == 'error']
        total_ms = max((span['started_at'] - self.started).total_seconds() * 1000 + span['duration_ms'] for span in spans) if spans else 0
        self.doc.update(duration_ms=round(total_ms, 3), span_count=len(spans), tokens_in=sum(span['attrs']['tokens_in'] for span in agent + [s for s in used if s['type'] == 'vlm']),
                        tokens_out=sum(span['attrs']['tokens_out'] for span in agent + [s for s in used if s['type'] == 'vlm']),
                        tokens_estimated=any(span['attrs']['estimated'] for span in used), cost_usd_est=round(sum(span['attrs']['cost_usd'] for span in used), 8),
                        shadow_cost_usd=round(sum(span['attrs']['shadow_cost_usd'] for span in used), 8), tool_calls=sum(span['type'] == 'tool' for span in spans),
                        models_used=list(dict.fromkeys(span['attrs']['model'] for span in used if span['type'] in {'llm', 'vlm'})))
        if self.doc['error_summary'] or self.doc['http_status'] >= 500:
            self.doc['status'] = 'error'
        elif errors or self.doc['fallback_used'] or self.doc['limits_hit'] or self.doc['status_reason'] or self.doc['outcome'] in {'declined', 'unsupported'}:
            self.doc['status'] = 'partial'
        else:
            self.doc['status'] = 'ok'
        if self.doc['kind'] == 'turn' and not self.doc['path']:
            self.doc['path'] = 'llm' if agent else 'code_only'
        if self.doc['kind'] == 'turn' and self.doc['outcome'] is None:
            self.doc['outcome'] = 'error' if self.doc['status'] == 'error' else 'answered'
        if self.doc['kind'] == 'turn' and self.doc['route'] is None:
            self.doc['route'] = 'agent' if agent else 'code_only'
        events = []
        for span in spans:
            events.append({'trace_id': self.doc['trace_id'], 'span_id': span['span_id'], 'at': span['started_at'] + timedelta(milliseconds=span['duration_ms']), 'level': 'ERROR' if span['status'] == 'error' else 'INFO',
                           'area': span['area'], 'message': span['function'], 'attrs': {'name': span['name'], 'status': span['status'], 'ms': span['duration_ms']}, 'truncated': False, 'seeded': True})
        return events


class Seeder:
    def __init__(self, seed=7):
        self.rng, self.cfg = random.Random(seed), get_settings()
        self.chain = [self.cfg.models.agent, *self.cfg.models.agent_fallbacks]
        self.traces, self.spans, self.events, self.sessions = [], [], [], []
        self.uploads = 0
        self.files = None
        self.kinds = {}
        self.snapshots = ['cfg_seed_old', 'cfg_seed_new']

    def snapshot_for(self, when):
        return self.snapshots[0] if when < START_AT + timedelta(days=3.5) else self.snapshots[1]

    def tools(self, authed, flow=False):
        base = ['search_bank_knowledge', 'lookup_rate', 'emi_calculator', 'start_authentication', 'escalate_to_human']
        if authed:
            base = [name for name in base if name != 'start_authentication'] + ['get_balance', 'get_statement', 'get_card_info'] + (['chequebook_set_slots'] if flow else [])
        return base

    def new(self, kind, session_id, when, **kw):
        return Trace(self.rng, kind, session_id, when, self.snapshot_for(when), **kw)

    def prepass(self, t, text):
        t.add('prepass', 'extract', 'PREPASS', self.rng.uniform(0.2, 1.5), extracted={'mobile': False, 'account': False, 'code': False, 'command': True}, masked_text=text)

    def agent_turn(self, t, authed, tool_names, *, models=None, fail_first=False, flow=False, limit=False):
        """Root turn span with one or two model calls around the tool spans."""
        rng, chain = self.rng, models or self.chain
        t.doc.update(tools_visible=self.tools(authed, flow), tools_visible_reason=f"auth={'VERIFIED' if authed else 'ANONYMOUS'}; flow=none; uploads=no", auth_state='VERIFIED' if authed else 'ANONYMOUS')
        with t.group('turn', 'chat turn', 'API'):
            with t.group('agent', 'agent turn', 'AGENT'):
                if fail_first:
                    t.llm(chain[0], 0, 0, rng.uniform(300, 900), status='error', error={'type': 'HTTP 429', 'message': 'rate limit reached; try again in 41s'})
                    t.doc.update(fallback_used=True)
                model = chain[1] if fail_first else chain[0]
                fallback = chain[0] if fail_first else None
                t.llm(model, rng.randint(1400, 2400), rng.randint(40, 120), rng.uniform(500, 1500), finish='tool_calls', fallback_from=fallback)
                for name in tool_names:
                    self.tool(t, name)
                t.llm(model, rng.randint(1800, 3200), rng.randint(60, 220), rng.uniform(600, 1800), fallback_from=fallback)
                t.doc['reasoning_steps'] = 2 + (1 if fail_first else 0)
            with t.group('verify', 'number check', 'VERIFY', number_check=True, citation_check=True, repaired=False):
                t.t += 0.4
        if limit:
            t.doc['limits_hit'] = ['agent.max_tool_calls']
        t.doc['number_check'] = {'passed': True, 'repaired': False}

    def hits(self, source=None):
        """Five hits on real sample chunks (document, location, snippet); the one holding `source` comes first with the best score."""
        rng = self.rng
        by_doc: dict[str, list] = {}
        for place in self.files.places:
            by_doc.setdefault(place['doc_id'], []).append(place)
        places = [rng.choice(by_doc[doc]) for doc in rng.sample(sorted(by_doc), 5)]
        first = self.files.find(source) if source else None
        if first:
            places = [first, *[place for place in places if place['chunk_id'] != first['chunk_id']][:4]]
        scores = sorted((round(rng.uniform(0.55, 0.88), 3) for _ in places), reverse=True)
        return [{'doc': place['doc_id'], 'chunk': place['chunk_id'], 'vector_score': scores[i], 'keyword_score': round(rng.uniform(0.5, 3.0), 3), 'rrf_rank': i + 1, 'used': i < 3,
                 'document': place['document'], 'location': place['location'], 'snippet': place['snippet']} for i, place in enumerate(places)]

    def tool(self, t, name, source=None, query=None):
        rng = self.rng
        with t.group('tool', name, 'TOOL', tool_name=name, result_summary={'code': 'OK'}, status='ok', envelope_code='OK', attempt=1,
                     input={'reason': 'lost card'} if name == 'escalate_to_human' else {'query': 'sample'}, output={'ok': True, 'code': 'OK'}) as tool_span:
            if name == 'search_bank_knowledge':
                with t.group('retrieval', 'search knowledge', 'RAG', query_original=query or 'NEFT charges', query_used=query or 'NEFT charges', top_k=5, filters={'namespace': 'bank', 'lifecycle': 'active'}) as span:
                    hits = self.hits(source)
                    # The [n] a passage had in the model's prompt, as the search tool records it.
                    tool_span['attrs']['source_numbers'] = {hit['chunk']: number for number, hit in enumerate([hit for hit in hits if hit['used']], 1)}
                    with t.group('embed_batch', 'embed texts', 'EMBED', model=self.cfg.models.embed, input_count=1, cache_hits=rng.choice([0, 1])):
                        t.add('embed', 'provider call', 'EMBED', rng.uniform(120, 340), model=self.cfg.models.embed, tokens_in=rng.randint(6, 20), tokens_out=0, estimated=True, cached=False, cost_usd=0.0, shadow_cost_usd=0.0)
                    t.db('chunks', 'count', 20)
                    t.add('db', 'aggregate', 'DB', rng.uniform(60, 220), collection='chunks', op='aggregate')
                    t.add('db', 'aggregate', 'DB', rng.uniform(40, 150), collection='chunks', op='aggregate')
                    t.t += 2
                    best = max(hit['vector_score'] for hit in hits)
                    span['attrs'].update(hits=hits, embed_ms=round(rng.uniform(120, 340), 1), vector_ms=round(rng.uniform(60, 220), 1), keyword_ms=round(rng.uniform(40, 150), 1), fuse_ms=2.0, no_good_match=best < 0.6, best_score=best, min_score=0.55)
            elif name == 'lookup_rate':
                with t.group('lookup_rate', 'lookup rate', 'RAG', product='fixed_deposit', dims_given={'tenure_months': 12, 'segment': 'general'}, outcome='exact', row_id=f'row_{uuid4().hex[:6]}'):
                    t.db('rate_rows', 'find', 25)
            elif name in {'get_balance', 'get_statement'}:
                t.db('accounts' if name == 'get_balance' else 'transactions', 'find one', 30)
            else:
                t.t += rng.uniform(1, 8)
            t.db('audit_log', 'upsert', 22)

    def tool_span(self, t, name, source=None, query=None):
        """Run tool() and return its span, so a reason can point at it."""
        first = len(t.spans)
        self.tool(t, name, source, query)
        return t.spans[first]

    def knowledge_turn(self, t, authed, *, fail_first=False, nomatch=False, numfail=False, error=False, slow=False):
        """Retrieval in code, then one model call with no tools; the shape of the rag_first path."""
        rng = self.rng
        t.doc.update(tools_visible=self.tools(authed), tools_visible_reason=f"auth={'VERIFIED' if authed else 'ANONYMOUS'}; flow=none; uploads=no", auth_state='VERIFIED' if authed else 'ANONYMOUS')
        question, answer, source = rng.choice(FAQ)
        reasons, outcome = [], 'answered'
        with t.group('turn', 'chat turn', 'API'):
            search = self.tool_span(t, 'search_bank_knowledge', source, question)
            if nomatch:
                retrieval = next(span for span in t.spans if span['type'] == 'retrieval' and span['parent_id'] == search['span_id'])
                retrieval['attrs'].update(no_good_match=True, best_score=0.41, min_score=0.83)
                reasons, outcome = [('no_match', retrieval)], 'declined'
            else:
                with t.group('agent', 'answer call', 'AGENT'):
                    model, fallback = self.chain[0], None
                    if error:
                        for name in self.chain:
                            t.llm(name, 0, 0, rng.uniform(25000, 26000), status='error', error={'type': 'ReadTimeout', 'message': 'provider timed out'}, role='answer')
                        cooling = t.add('cooldown', 'model cooldown', 'LLM', 0.4, model=self.chain[0], http_status=429, seconds=60.0, why='rate limited')
                        reasons, outcome = [('rate_limited', cooling), ('model_failed', None)], 'error'
                        t.doc.update(fallback_used=True, error_summary='every configured agent model failed')
                    else:
                        if fail_first:
                            failed = t.llm(self.chain[0], 0, 0, rng.uniform(300, 900), status='error', error={'type': 'HTTP 429', 'message': 'rate limit reached; try again in 41s'}, role='answer')
                            cooling = t.add('cooldown', 'model cooldown', 'LLM', 0.4, model=self.chain[0], http_status=429, seconds=41.0, why='rate limited')
                            model, fallback = self.chain[1], self.chain[0]
                            t.doc.update(fallback_used=True)
                            reasons = [('rate_limited', cooling), ('model_fallback', failed)]
                        t.llm(model, rng.randint(550, 1300), rng.randint(40, 140), rng.uniform(500, 1400) + (rng.uniform(9000, 14000) if slow else 0), role='answer', fallback_from=fallback)
                        t.doc['reasoning_steps'] = 1
                verdict = t.add('verify', 'number check', 'VERIFY', 0.4, number_check=not numfail, citation_check=True, repaired=numfail, **({'failed_numbers': ['99.9 percent']} if numfail else {}))
                if numfail:
                    reasons, outcome = [('number_check_failed', verdict)], 'declined'
        reply = self.cfg.messages['answers']['not_found'] if nomatch else self.cfg.messages['answers']['retry_later'] if error else self.cfg.messages['answers']['unverified_number'] if numfail else answer
        t.doc.update(user_message=question, assistant_message=reply, path='code_only' if nomatch else 'llm',
                     citations=None if nomatch or error else {'used': 1, 'valid': 1, 'invalid': 0}, number_check=None if nomatch or error else {'passed': not numfail, 'repaired': numfail})
        t.spans[0]['attrs']['masked_text'] = question
        if outcome == 'answered':
            # The answer cites [1]: the first passage, the one that holds the source phrase.
            retrieval = next(span for span in t.spans if span['type'] == 'retrieval' and span['parent_id'] == search['span_id'])
            t.doc['cited_chunks'] = [retrieval['attrs']['hits'][0]['chunk']]
        t.decide(outcome, 'knowledge', 'knowledge', *reasons)

    def turn(self, kind, session, when, authed, index):
        rng = self.rng
        sid = session['session_id']
        t = self.new('turn', sid, when, turn_index=index)
        t.doc['auth_state'] = 'VERIFIED' if authed else 'ANONYMOUS'
        if kind == 'greeting':
            t.doc.update(user_message='hello', assistant_message='Hello! How can I help with Harbourline Bank?', path='greeting')
            self.prepass(t, 'hello')
            with t.group('turn', 'chat turn', 'API'):
                t.add('code_only', 'code only reply', 'API', 0.5, handler='greeting')
            t.decide('code_only', 'greeting', 'code_only')
        elif kind == 'escalate':
            t.doc.update(user_message='I lost my card', assistant_message="I've passed this to our team. Your reference is 7F3A.", path='llm')
            self.prepass(t, t.doc['user_message'])
            self.agent_turn(t, authed, ['escalate_to_human'])
            tool = next(span for span in t.spans if span['name'] == 'escalate_to_human')
            t.decide('handoff', 'other', 'agent', ('handoff_requested', tool))
            session['escalated'] = True
        elif kind in {'faq', 'fallback', 'repair', 'slow', 'error', 'nomatch', 'numfail'}:
            self.prepass(t, 'question')
            self.knowledge_turn(t, authed, fail_first=kind == 'fallback', nomatch=kind == 'nomatch', numfail=kind == 'numfail', error=kind == 'error', slow=kind == 'slow')
        elif kind == 'limit':
            question = rng.choice(FAQ)[0]
            t.doc.update(user_message=question, assistant_message=self.cfg.messages['answers']['limit_reached'], path='llm')
            self.prepass(t, question)
            self.agent_turn(t, authed, ['search_bank_knowledge'], limit=True)
            last = [span for span in t.spans if span['type'] == 'llm'][-1]
            t.doc['reasoning_steps'] = self.cfg.agent['max_steps']
            t.doc['limits_hit'] = ['agent.max_tool_calls', 'agent.max_steps']
            t.decide('declined', 'other', 'agent', ('limit_reached', last))
        elif kind == 'unsupported':
            t.doc.update(user_message='Please increase my card limit', assistant_message="I can't handle card limit changes in chat. Our team can help you with that.", path='code_only')
            self.prepass(t, t.doc['user_message'])
            with t.group('turn', 'chat turn', 'API'):
                reply = t.add('code_only', 'code only reply', 'API', 0.5, handler='unsupported')
            t.decide('unsupported', 'unsupported', 'code_only', ('unsupported_request', reply))
        elif kind in {'rate', 'emi'}:
            question, answer, *_ = RATES[0] if kind == 'rate' else ('What is the EMI for ₹5,00,000 at 9.5% for 60 months?', 'The EMI is ₹10,501.00 for 60 months.')
            t.doc.update(user_message=question, assistant_message=answer, path='llm')
            self.prepass(t, question)
            self.agent_turn(t, authed, ['lookup_rate' if kind == 'rate' else 'emi_calculator'])
            t.doc['citations'] = {'used': 1, 'valid': 1, 'invalid': 0} if kind == 'rate' else {'used': 0, 'valid': 0, 'invalid': 0}
            t.decide('answered', kind, 'agent')
        elif kind == 'upload_question':
            t.doc.update(user_message='From my attached image, what are the general and senior rates for 12 months?', assistant_message='Your file shows 6.50% general and 7.00% senior for 12 months.', path='llm')
            self.prepass(t, t.doc['user_message'])
            self.agent_turn(t, authed, ['search_my_documents'])
            t.doc['citations'] = {'used': 0, 'valid': 0, 'invalid': 0}
            t.decide('answered', 'upload_question', 'upload')
        elif kind == 'upload_show':
            t.doc.update(user_message='show me the info in this image in a table', assistant_message='Here is what I read in rates.png: | Field | Value |', path='code_only')
            self.prepass(t, t.doc['user_message'])
            with t.group('turn', 'chat turn', 'API'):
                t.add('code_only', 'code only reply', 'API', 1.2, handler='upload_render')
            t.decide('code_only', 'upload_show', 'code_only')
        elif kind in {'auth_start', 'otp'}:
            code = kind == 'otp'
            t.doc.update(user_message='[private code]' if code else 'Show my balance. Mobile 90****01, account ****0001.', path='otp',
                         assistant_message='Here is your balance: ₹57,600.00.' if code else "I've sent a 6-digit code to your registered mobile number. Enter it to continue. (Demo: any 6 digits work.)")
            self.prepass(t, None if code else t.doc['user_message'])
            with t.group('turn', 'chat turn', 'API'):
                step = t.add('auth', 'verify otp' if code else 'start verification', 'AUTH', 18, step='otp_verify' if code else 'start', outcome='OK' if code else 'OTP_SENT')
                if code:
                    t.add('auth', 'replay held messages', 'AUTH', 0, step='replay', count=1)
                t.add('code_only', 'code only reply', 'API', 0.5, handler='otp')
            t.decide('code_only', 'other' if code else 'balance', 'code_only', *([] if code else [('auth_required', step)]))
            if code:
                session['authed'] = True
                t.doc['auth_state'] = 'VERIFIED'
            t.db('audit_log', 'upsert', 25)
        elif kind in {'balance', 'statement'}:
            question = 'Show my balance' if kind == 'balance' else 'Show my last 5 transactions'
            t.doc.update(user_message=question, assistant_message='Balance: ₹57,600.00; account ****0001; status active.' if kind == 'balance' else 'Here are your last 5 transactions.', path='llm' if kind == 'statement' else 'code_only')
            self.prepass(t, question)
            if kind == 'balance':
                t.doc.update(tools_visible=self.tools(True), tools_visible_reason='auth=VERIFIED; flow=none; uploads=no', auth_state='VERIFIED')
                with t.group('turn', 'chat turn', 'API'):
                    self.tool(t, 'get_balance')
                t.decide('code_only', 'balance', 'code_only')
            else:
                self.agent_turn(t, True, ['get_statement'])
                t.decide('answered', 'statement', 'agent')
        else:
            step = kind.split('_')[1]
            t.doc.update(user_message={'pages': 'I need a new chequebook', 'delivery': '40 pages', 'address': 'Emergency (within 1 week)', 'confirm': 'Confirm'}[step], path='button' if step != 'pages' else 'llm',
                         assistant_message='Done. Your cheque book request is CB-2612-0042.' if step == 'confirm' else 'Please choose the next option.', auth_state='VERIFIED')
            self.prepass(t, t.doc['user_message'])
            flow_span = ('flow', 'set slots' if step != 'confirm' else 'submit request', 'FLOW', 20)
            flow_attrs = {'flow': 'chequebook', 'event': 'open' if step == 'pages' else 'slot' if step != 'confirm' else 'submit', 'slots_filled': ['pages', 'delivery', 'address', 'confirm'].index(step) + 1, 'outcome': 'OK'}
            if step == 'pages':
                self.agent_turn(t, True, ['chequebook_set_slots'], flow=True)
                t.add(*flow_span, **flow_attrs)
                t.decide('answered', 'cheque_flow', 'agent')
            else:
                with t.group('turn', 'chat turn', 'API'):
                    t.add(*flow_span, **flow_attrs)
                    if step == 'address':
                        t.add('flow', 'flow summary', 'FLOW', 5, flow='chequebook', event='summary', outcome='OK')
                    t.add('code_only', 'code only reply', 'API', 0.5, handler='buttons')
                t.decide('code_only', 'cheque_flow', 'code_only')
            t.doc['flow'] = {'name': 'chequebook', 'state_before': None if step == 'pages' else 'COLLECTING', 'state_after': None if step == 'confirm' else 'AWAITING_CONFIRM' if step == 'address' else 'COLLECTING'}
            if step == 'confirm':
                session['flows'].append({'flow': 'chequebook', 'outcome': 'submitted'})
        events = t.finish(self.cfg)
        self.traces.append(t.doc)
        self.spans += t.spans
        self.events += events
        session['traces'].append(t.doc)

    def ingest(self, session, when, *, case=None, doc_id=None, filename=None):
        rng = self.rng
        t = self.new('ingest', session['session_id'], when)
        retry = doc_id is not None
        if retry:
            self.files.rows[:] = [row for row in self.files.rows if row['doc_id'] != doc_id]
        else:
            doc_id = 'doc_' + uuid4().hex[:24]
            self.kinds[doc_id] = ('png', 'pdf')[len(self.kinds) % 2]
        kind = self.kinds[doc_id]
        if case is None:
            case = UPLOAD_CASES[self.uploads % len(UPLOAD_CASES)]
            self.uploads += 1
        failed = rng.random() < 0.15
        entries = [upload_reason(code, 'page 1' if code not in {'page_unreadable', 'vlm_page_limit'} else 'page 2') for code in case]
        # The upload's stored original, its OCR blocks and its field comparisons: what the Preview tab shows.
        row = self.files.customer(kind, session['session_id'], doc_id, when, entries, filename)
        filename = row['name']
        t.doc.update(docs=[doc_id], filenames=[filename], auth_state='ANONYMOUS')
        with t.group('ingest_stage', 'validate', 'INGEST', stage='validate', bytes=row['size']):
            t.t += 12
        with t.group('ingest_stage', 'parse', 'INGEST', stage='parse', pages=len(row['pages']), pages_processed=len(row['pages']), elements=len(row['pages']), images=len(row['pages'])):
            t.add('parse', 'parse file', 'PARSE', rng.uniform(80, 400), extension='.' + kind)
        for page in row['pages']:
            item = page['ocr'][0]
            with t.group('ingest_stage', 'image', 'INGEST', stage='image', page=page['index'] + 1):
                ocr_ms = rng.uniform(500, 1400)
                image_hash = item['extraction_id'][-8:]
                t.add('ocr', 'RapidOCR', 'OCR', ocr_ms, engine='rapidocr', image_hash=image_hash, width=item['size'][0], height=item['size'][1], chars=sum(len(block['text']) for block in item['blocks']),
                      avg_confidence=page['ocr_summary']['avg_confidence'], blocks=len(item['blocks']))
                agrees = item['compare_status'] == 'agree'
                model = self.cfg.models.vlm_online
                table = TABLES[kind][page['index']]
                t.llm(model, rng.randint(900, 1600), rng.randint(200, 700), rng.uniform(2500, 7000), role='vision', estimated=False)
                t.spans[-2]['type'] = 'vlm'
                ocr_text = '\n'.join(block['text'] for block in item['blocks'])
                vlm_text = '\n'.join(' | '.join(line) for line in table)
                t.add('vlm_compare', 'compare with VLM', 'OCR', 0.5, crop_type='table', agrees_with_ocr=agrees, model=model, ocr_chars=len(ocr_text), vlm_chars=len(vlm_text), compare_status=item['compare_status'], image_hash=image_hash,
                      width=item['size'][0], height=item['size'][1], ocr_text=ocr_text, vlm_text=vlm_text, doc_id=doc_id, page=page['index'] + 1,
                      field_table=[{key: field[key] for key in ('field', 'ocr', 'vlm', 'match', 'resolved_by')} for field in item['fields']], extraction_id=item['extraction_id'])
        with t.group('ingest_stage', 'chunk', 'CHUNK', stage='chunk', chunks=rng.randint(6, 30), sections=4):
            t.t += rng.uniform(5, 40)
        with t.group('ingest_stage', 'embed', 'EMBED', stage='embed', count=12):
            t.add('embed', 'provider call', 'EMBED', rng.uniform(400, 1200), model=self.cfg.models.embed, tokens_in=rng.randint(800, 4000), tokens_out=0, estimated=True, cached=False, cost_usd=0.0, shadow_cost_usd=0.0, input_count=12)
        with t.group('ingest_stage', 'store', 'INGEST', stage='store', chunks=12, partial_reasons=[entry['message'] for entry in entries]):
            t.db('chunks', 'upsert', 300)
        if entries:
            t.doc.update(status_reason=entries, reason_codes=list(case), ingest_status='Partial')
            session['uploads'].append((doc_id, filename, entries))
        if failed:
            t.doc['error_summary'] = 'Embedding quota exhausted; job paused'
            t.doc['limits_hit'] = ['quotas.embed_requests_per_day']
        events = t.finish(self.cfg)
        self.traces.append(t.doc)
        self.spans += t.spans
        self.events += events
        session['traces'].append(t.doc)

    def script(self, when):
        t = self.new('script', None, when)
        t.doc['request_id'] = 'script'
        for name in ('manifest.json', 'fees.xlsx', 'rates_image.pdf', 'loan_eligibility.pdf'):
            with t.group('ingest_stage', 'parse', 'INGEST', stage='parse', doc=name):
                t.add('parse', 'parse file', 'PARSE', self.rng.uniform(100, 900), extension='.' + name.split('.')[-1])
            with t.group('ingest_stage', 'embed', 'EMBED', stage='embed', doc=name):
                t.add('embed', 'provider call', 'EMBED', self.rng.uniform(400, 1500), model=self.cfg.models.embed, tokens_in=self.rng.randint(2000, 9000), tokens_out=0, estimated=True, cached=False, cost_usd=0.0, shadow_cost_usd=0.0, input_count=16)
        events = t.finish(self.cfg)
        self.traces.append(t.doc)
        self.spans += t.spans
        self.events += events

    def session(self, number):
        rng = self.rng
        started = START_AT + timedelta(hours=rng.uniform(0, 160))
        if number == 11:
            started = datetime.now(timezone.utc) - timedelta(minutes=20)  # the one session still open
        session = {'session_id': uuid4().hex, 'started_at': started, 'traces': [], 'flows': [], 'authed': False, 'escalated': False, 'uploads': []}
        authed_plan = number % 3 != 0
        plan = list(AUTHED if authed_plan else ANON)
        for kind in [*rng.sample(SPECIAL, 2 if number % 4 else 3), *FORCED.get(number, [])]:
            plan.insert(rng.randrange(2, len(plan)), kind)
        when = started
        for index, kind in enumerate(plan, 1):
            when += timedelta(seconds=rng.uniform(15, 120))
            self.turn(kind, session, when, session['authed'], index)
            if kind == 'upload_question':
                self.ingest(session, when - timedelta(seconds=20))
                # A retryable upload that was retried and then read fully: the same file appears twice, the second time clean.
                if session['uploads'] and session['uploads'][-1][2][0]['retryable'] and not session.get('retried'):
                    doc, name, _ = session['uploads'][-1]
                    session['retried'] = True
                    self.ingest(session, when + timedelta(seconds=90), case=[], doc_id=doc, filename=name)
        if number % 2 == 0:
            self.ingest(session, started + timedelta(seconds=40))
        self.sessions.append(self.session_doc(session, authed_plan, when))

    def session_doc(self, session, authed_plan, last):
        traces = session['traces']
        turns = [trace for trace in traces if trace['kind'] == 'turn']
        ended = last + timedelta(minutes=get_settings().session['idle_minutes']) < datetime.now(timezone.utc)
        history = [{'state': 'AWAITING_OTP', 'at': next((t['started_at'] for t in turns if t['path'] == 'otp'), session['started_at'])}, {'state': 'VERIFIED', 'at': next((t['started_at'] for t in reversed(turns) if t['path'] == 'otp'), session['started_at'])}] if authed_plan else []
        return {'session_id': session['session_id'], 'started_at': session['started_at'], 'ended_at': last + timedelta(minutes=get_settings().session['idle_minutes']) if ended else None, 'end_reason': ('idle_timeout' if self.rng.random() < 0.8 else 'closed') if ended else None,
                'auth_state_history': history, 'customer_ref': 'usr_%03d' % (self.rng.randint(1, 10)) if authed_plan else None, 'turn_count': len(turns), 'files_uploaded': sum(trace['kind'] == 'ingest' for trace in traces),
                'tokens_in': sum(trace['tokens_in'] for trace in traces), 'tokens_out': sum(trace['tokens_out'] for trace in traces), 'cost_usd_est': round(sum(trace['cost_usd_est'] for trace in traces), 8),
                'shadow_cost_usd': round(sum(trace['shadow_cost_usd'] for trace in traces), 8), 'error_count': sum(trace['status'] == 'error' for trace in traces), 'escalated': session['escalated'], 'flows': session['flows'],
                'last_activity_at': last, 'app_version': '0.1.0', 'config_snapshot_id': traces[0]['config_snapshot_id'], 'seeded': True}

    def snapshot_docs(self):
        base = obs.current_snapshot()
        old = {**base, 'snapshot_id': self.snapshots[0], 'retrieval': {**base['retrieval'], 'min_score': 0.5}, 'git_commit': 'seed0001'}
        new = {**base, 'snapshot_id': self.snapshots[1], 'git_commit': 'seed0002'}
        # sanitize makes the price-table keys (they contain dots) legal Mongo field names, as the live writer does.
        return [{**obs.sanitize(old), 'created_at': START_AT, 'seeded': True}, {**obs.sanitize(new), 'created_at': START_AT + timedelta(days=3.5), 'seeded': True}]

    @property
    def documents(self):
        """The obs_documents rows: bank samples of every previewable type, customer uploads and one whose original has expired."""
        return self.files.rows

    def run(self):
        self.files = SampleFiles(self.rng, START_AT)
        for number in range(12):
            self.session(number)
        self.script(START_AT + timedelta(hours=1))
        self.script(START_AT + timedelta(days=3.6))
        self.files.expired(self.sessions[0]['session_id'], START_AT + timedelta(days=1))
        return self


def clear() -> dict:
    remove_files(Store().find('obs_documents', {'seeded': True}, projection={'doc_id': 1, 'owner': 1}))
    return {name: Store().delete(name, {'seeded': True}) for name in NAMES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clear', action='store_true', help='remove seeded rows and stop')
    options = parser.parse_args()
    try:
        removed = clear()
        print({'removed': removed})
        if options.clear:
            return
        seed = Seeder().run()
        batches = {'obs_traces': seed.traces, 'obs_spans': seed.spans, 'obs_events': seed.events, 'obs_sessions': seed.sessions, 'obs_config_snapshots': seed.snapshot_docs(), 'obs_documents': seed.documents}
        for name, rows in batches.items():
            for start in range(0, len(rows), 500):
                Store().insert_many(name, rows[start:start + 500])
        print({'seeded': {name: len(rows) for name, rows in batches.items()}})
    finally:
        close_db()


if __name__ == '__main__':
    main()
