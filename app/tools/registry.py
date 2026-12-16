"""Typed, audited tools with code-enforced visibility and call budgets."""

import json
import re
from datetime import date, timedelta
from typing import Any, Callable, Literal
from uuid import uuid4

from crewai.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from app.config import get_settings
from app.flows import Flows
from app.handoff import create_handoff
from app.ingest.models import digest, utcnow
from app.log import log, mask_text, mask_payload
from app.money import calculate_emi, format_money, rupees_to_paise
from app.reasons import note
from app.rag import envelope, lookup_rate, named_dims, search_knowledge
from app.session import Sessions, is_verified
from app.uploads import UploadService

Product = Literal[tuple(get_settings().products['products'])]
Segment = Literal[tuple(get_settings().products['segments'])]
_limits = get_settings().conversation['validation']
# Envelope code to the stored tool status (docs/08 section 3); everything else counts as ok.
TOOL_STATUS = {'INVALID_ARGUMENT': 'validation_failed', 'NOT_VERIFIED': 'blocked', 'RATE_LIMITED': 'blocked', 'LOCKED': 'blocked', 'FLOW_ACTIVE': 'blocked', 'UPSTREAM_ERROR': 'error'}


class Args(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Empty(Args):
    pass


class Search(Args):
    query: str = Field(min_length=_limits['query_min'], max_length=_limits['query_max'])
    doc_type: Literal['faq', 'policy', 'rate_card', 'offer'] | None = None
    product: Product | None = None
    top_k: int = Field(default=get_settings().knowledge['retrieval']['top_k'], ge=1, le=_limits['top_k_max'])


class MySearch(Args):
    query: str = Field(min_length=_limits['query_min'], max_length=_limits['query_max'])
    doc_id: str | None = None
    top_k: int = Field(default=get_settings().knowledge['retrieval']['top_k'], ge=1, le=_limits['top_k_max'])


class Delete(Args):
    doc_id: str | None = None
    all: bool = False


class Rate(Args):
    product: Product
    tenure_months: int | None = Field(default=None, ge=1, le=_limits['tenure_max'])
    amount_rupees: int | None = Field(default=None, ge=0)
    segment: Segment | None = None
    as_of: date | None = None


class EMI(Args):
    principal_rupees: int = Field(ge=_limits['principal_min'], le=_limits['principal_max'])
    annual_rate_percent: float = Field(ge=_limits['rate_min'], le=_limits['rate_max'])
    tenure_months: int = Field(ge=1, le=_limits['tenure_max'])


class Auth(Args):
    reason: Literal['balance', 'statement', 'cheque_book', 'debit_card', 'card_info', 'other']


class Reason(Args):
    reason: str = Field(default='', max_length=_limits['reason_max'])


class Statement(Args):
    period: Literal['last_5', 'last_10', 'last_30_days', 'custom']
    from_date: date | None = None
    to_date: date | None = None
    direction: Literal['all', 'credit', 'debit'] = 'all'
    page: int = Field(default=1, ge=1)


class Card(Args):
    card_id: str | None = None


class Address(Args):
    mode: Literal['on_file', 'new']
    line1: str | None = None
    line2: str | None = None
    city: str | None = None
    state: str | None = None
    pin: str | None = None


class Cheque(Args):
    pages: int | None = None
    delivery: str | None = None
    address: Address | None = None


class Debit(Args):
    card_type: str | None = None
    address: Address | None = None


class BoundTool(BaseTool):
    _callback: Callable = PrivateAttr()
    _registry: Any = PrivateAttr()
    _structured: Any = PrivateAttr(default=None)

    def __init__(self, name, schema, callback, registry):
        super().__init__(name=name, description=get_settings().conversation['tools'][name], args_schema=schema)
        self._callback, self._registry = callback, registry

    def invoke(self, arguments=None):
        # One span per proposed call, including blocked and invalid ones, so a trace shows every attempt the model made.
        with log.span('TOOL', self.name):
            result = self._dispatch(arguments)
            items = result.get('data', {}).get('items')
            log.attrs(envelope_code=result['code'], status=TOOL_STATUS.get(result['code'], 'ok'), attempt=self._registry.calls,
                      result_summary={'code': result['code'], 'items': len(items) if items is not None else None, 'display_chars': len(result.get('display', ''))})
            log.io(input=arguments or {}, output=result)
            return result

    def _dispatch(self, arguments=None):
        registry = self._registry
        # Visibility is not authorisation: every account tool re-checks the verified session here, at execution time.
        if self.name in get_settings().observability.account_tools and not registry.verified():
            return registry.login_required(self.name)
        if self.name not in registry.visible():
            return envelope('NOT_VERIFIED')
        # Some models send {"": ""} for argument-free tools; a blank key carries no information.
        arguments = {key: value for key, value in (arguments or {}).items() if key or value not in ('', None)}
        key = self.name + json.dumps(arguments, sort_keys=True, default=str)
        if key in registry.replay:
            # A fallback model asking for what the failed model already got receives it again; the tool does not run twice.
            log.step('TOOL', 'result reused', tool=self.name, why='obtained earlier in this turn')
            return registry.replay[key]
        if registry.calls >= get_settings().agent['max_tool_calls']:
            log.trace(limits_hit=['agent.max_tool_calls'])
            return envelope('RATE_LIMITED', display=get_settings().conversation['safe']['tool_limit'])
        registry.calls += 1
        if registry.invalid.get(self.name, 0) > get_settings().agent['tool_retry']:
            log.trace(limits_hit=['agent.tool_retry'])
            return envelope('INVALID_ARGUMENT', display=get_settings().conversation['safe']['tool_limit'])
        try:
            parsed = self.args_schema.model_validate(arguments or {})
            blocked = registry.search_blocked(parsed.query) if self.name.startswith('search_') else None
            if blocked:
                result = envelope('RATE_LIMITED', display=get_settings().messages['tools'][blocked])
            else:
                if self.name.startswith('search_'):
                    registry.count_search(parsed.query)
                result = self._callback(**parsed.model_dump(exclude_none=True))
        except ValidationError as exc:
            result = envelope('INVALID_ARGUMENT', {'fields': [str(error['loc']) for error in exc.errors()]})
        except Exception as exc:
            log.step('TOOL', 'failed', tool=self.name, error=type(exc).__name__)
            result = envelope('UPSTREAM_ERROR', display=get_settings().messages['answers']['retry_later'])
        registry.results.append((self.name, result))
        log.step('TOOL', 'result', tool=self.name, args=arguments or {}, code=result['code'])
        if result['code'] in get_settings().messages['errors']:
            note('tool_error', tool=self.name, code=result['code'])
        if result['code'] == 'INVALID_ARGUMENT':
            registry.invalid[self.name] = registry.invalid.get(self.name, 0) + 1
        if self.name.startswith('search_') and result['code'] != 'RATE_LIMITED':
            log.path('rag', reason='search tool selected')
            found = result.get('data', {}).get('items', [])
            if found:
                result['data']['items'] = registry.fit(found)
                if not result['data']['items']:
                    result['display'] = get_settings().messages['tools']['search_seen']
            for item in result.get('data', {}).get('items', []):
                registry.source_count += 1
                item['n'] = registry.source_count
                # The bare passage stays in code so a failed check can show it to the customer; only the wrapped text goes to a model.
                item['body'] = item['text']
                item['text'] = get_settings().conversation['agent']['source_wrapper'].format(**item)
            # Which chunk got which [n], so the dashboard can tell which retrieved chunks the answer cited.
            log.attrs(source_numbers={item['chunk_id']: item['n'] for item in result.get('data', {}).get('items', [])})
        event_id = uuid4().hex
        registry.store.put('audit_log', {'event_id': event_id}, {'event_id': event_id, 'session_id': registry.session['session_id'], 'tool': self.name, 'args': mask_text(json.dumps(arguments or {}, default=str)), 'code': result['code'], 'created_at': utcnow(), 'expires_at': utcnow() + timedelta(days=get_settings().retention['audit_log_days'])})
        # Address PINs are valid stored delivery data, but never leave the code boundary.
        masked = mask_payload(result)
        if result['code'] == 'OK':
            registry.executed[key] = masked
        return masked

    def to_structured_tool(self):
        self._structured = super().to_structured_tool()
        return self._structured

    def _run(self, **kwargs):
        result = self.invoke(kwargs)
        step = self._registry.display_step
        # CrewAI stops only on the last successful display in an all-display batch.
        outputs = self._registry.results[self._registry.display_start:] if step else []
        display = self._registry.direct_display(outputs) if len(outputs) == len(step) and [name for name, _ in outputs] == step else None
        self.result_as_answer = bool(display)
        if self._structured is not None:
            self._structured.result_as_answer = bool(display)
        return display or self._registry.flows.hide_pin(self._registry.session, json.dumps(self._model_view(result), ensure_ascii=False, default=str))

    @staticmethod
    def _model_view(result):
        # Metadata the model never uses only costs tokens; code keeps the full items for citations and checks.
        items = result.get('data', {}).get('items')
        if not items:
            return result
        keep = get_settings().conversation['agent']['model_item_fields']
        return {**result, 'data': {**result['data'], 'items': [{key: item[key] for key in keep if key in item} for item in items]}}


class Registry:
    def __init__(self, session, store, *, embeddings=None, message=''):
        self.session, self.store, self.embeddings, self.message = session, store, embeddings, message
        self._has_uploads = None
        self.flows, self.sessions = Flows(store), Sessions(store)
        self.calls, self.results = 0, []
        self.cite = True
        # Per-turn counters of successful model responses and provider attempts, and tool results a fallback model can reuse.
        self.steps, self.attempts, self.refused, self.history_tokens = 0, 0, None, 0
        self.executed, self.replay = {}, {}
        self.invalid, self.source_count = {}, 0
        self.display_step, self.display_start = [], 0
        # Search state spans the whole turn: a fallback model is handed the passages already found (and their numbers), not new copies.
        self.searches, self.queries, self.sent, self.context_tokens = 0, [], set(), 0
        self.tools = self._build()

    def count_search(self, query):
        self.searches += 1
        self.queries.append(set(re.findall(r'\w+', query.lower())))

    def search_blocked(self, query):
        """The tools-message key when this turn already searched enough or this query repeats an earlier one."""
        rules, words = get_settings().retrieval, set(re.findall(r'\w+', query.lower()))
        if self.searches >= rules['max_searches_per_turn']:
            log.trace(limits_hit=['retrieval.max_searches_per_turn'])
            return 'search_limit'
        if any(len(words & earlier) / max(1, len(words | earlier)) >= rules['repeat_query_similarity'] for earlier in self.queries):
            return 'search_repeat'
        return None

    def fit(self, items):
        """Dedupe passages across this turn's searches, then keep what fits the passage and token limits (trimming the last one)."""
        rules, per_token = get_settings().retrieval, get_settings().chunking['chars_per_token']
        kept = []
        for item in items:
            key = digest(item['text'])
            room = rules['turn_context_tokens'] - self.context_tokens
            if key in self.sent:
                continue
            if len(self.sent) >= rules['max_passages_per_turn'] or room < rules['min_passage_tokens']:
                log.trace(limits_hit=['retrieval.turn_context_tokens'])
                break
            item['text'] = item['text'][: room * per_token]
            self.sent.add(key)
            self.context_tokens += len(item['text']) // per_token
            kept.append(item)
        return kept

    def direct_display(self, outputs):
        allowed = get_settings().conversation['display_tools']
        if outputs and all(name in allowed and result.get('display') for name, result in outputs):
            log.path('flow-display', reason='all tools returned exact displays')
            return '\n'.join(result['display'] for _, result in outputs)
        return None

    def uploads(self):
        # Checked once per turn: visible() runs on every tool call and must not re-query.
        if self._has_uploads is None:
            self._has_uploads = bool(self.files()['data']['files'])
        return self._has_uploads

    def flow_starts(self):
        # A flow tool is offered only when this or the previous customer message names the flow, so a finished
        # flow's history cannot pull the model back into it. The customer's reply to an offer still counts.
        previous = [item['content'] for item in self.session.get('history', []) if item['role'] == 'user'][-1:]
        text = ' '.join([self.message, *previous]).lower()
        return [name + '_set_slots' for name, aliases in get_settings().conversation['flow_words'].items() if any(alias in text for alias in aliases)]

    def verified(self):
        return is_verified(self.session)

    def login_required(self, tool):
        """An account tool reached a session that is not verified: refuse in code, hold the request and start login."""
        if self.session['auth']['state'] == 'VERIFIED':
            # A login that failed the in-code check (idle expiry) is dropped before asking again.
            self.sessions.clear(self.session)
        self.sessions.hold(self.session, self.message)
        result = envelope('NOT_VERIFIED', display=self.sessions.start(self.session)['display'])
        self.results.append((tool, result))
        log.step('TOOL', 'login required', tool=tool, why='account data needs a verified session at execution time')
        note('auth_required', tool=tool)
        return result

    def visible(self):
        mine = ['search_my_documents', 'list_my_documents', 'delete_my_documents'] if self.uploads() else []
        public = ['search_bank_knowledge', *mine, 'lookup_rate', 'emi_calculator', 'start_authentication', 'escalate_to_human']
        if not self.verified():
            return public
        active = self.session.get('active_flow')
        if not active:
            return [name for name in public if name != 'start_authentication'] + ['get_balance', 'get_statement', 'get_card_info', *self.flow_starts()]
        names = ['search_bank_knowledge', *mine[:1], 'flow_status', 'flow_cancel', active['flow'] + '_set_slots', 'escalate_to_human']
        if active['status'] == 'COLLECTING':
            names += ['emi_calculator', 'lookup_rate', 'flow_summary']
        return names

    def _build(self):
        definitions = {
            'search_bank_knowledge': (Search, lambda **args: search_knowledge(**args, store=self.store, embeddings=self.embeddings)),
            'search_my_documents': (MySearch, lambda **args: search_knowledge(**args, namespace='user', owner_key=self.session['session_id'], store=self.store, embeddings=self.embeddings)),
            'list_my_documents': (Empty, self.files),
            'delete_my_documents': (Delete, self.delete),
            'lookup_rate': (Rate, self.rate),
            'emi_calculator': (EMI, self.emi),
            'start_authentication': (Auth, lambda reason: self.sessions.start(self.session)),
            'escalate_to_human': (Reason, self.handoff),
            'get_balance': (Empty, self.balance),
            'get_statement': (Statement, self.statement),
            'get_card_info': (Card, self.card),
            'chequebook_set_slots': (Cheque, lambda **args: self.set_slots('chequebook', **args)),
            'debit_card_set_slots': (Debit, lambda **args: self.set_slots('debit_card', **args)),
            'flow_status': (Empty, lambda: self.flows.status(self.session)),
            'flow_summary': (Empty, lambda: self.flows.summary(self.session)),
            'flow_cancel': (Reason, lambda reason='': self.flows.cancel(self.session)),
        }
        return {name: BoundTool(name, schema, callback, self) for name, (schema, callback) in definitions.items()}

    def rate(self, **args):
        """The tenure and segment the customer named in this message win over the model's arguments: a lookup never ignores them."""
        for field, value in named_dims(self.message).items():
            if args.get(field) != value:
                log.step('TOOL', 'rate argument taken from the customer message', field=field, model=args.get(field), customer=value, why='a rate lookup must not ignore a tenure or segment the customer named')
                args[field] = value
        return lookup_rate(**args, store=self.store)

    def set_slots(self, name, **args):
        address = args.get('address')
        if address and address.get('mode') == 'new':
            # Postal PIN is captured locally, never supplied or inferred by a model.
            address['pin'] = self.session.get('postal_pin')
        result = self.flows.set_slots(self.session, name, **args)
        if result['ok']:
            self.session.pop('postal_pin', None)
        return result

    def list(self):
        return [self.tools[name] for name in self.visible()]

    def balance(self):
        account = self.store.one('accounts', {'account_id': self.session['auth']['account_id'], 'user_id': self.session['auth']['user_id']})
        data = {'balance': format_money(account['balance_paise']), 'account': '****' + account['account_number'][-4:], 'status': account['status'], 'as_of': utcnow().date().isoformat()}
        text = get_settings().messages['account']
        return envelope('OK', data, text['balance'].format(**data) + (text['balance_not_active'].format(**data) if data['status'] != 'active' else ''))

    def statement(self, period, from_date=None, to_date=None, direction='all', page=1):
        cfg, today = get_settings(), utcnow().date()
        if period == 'custom' and (not from_date or not to_date or from_date > to_date or to_date > today or (to_date - from_date).days > cfg.statement['max_range_days']):
            return envelope('INVALID_ARGUMENT', display=cfg.conversation['safe']['statement_limit'].format(days=cfg.statement['max_range_days']))
        rows = self.store.find('transactions', {'account_id': self.session['auth']['account_id']}, sort=[('posted_at', -1)])
        if direction != 'all':
            rows = [row for row in rows if row['direction'] == direction]
        if period in {'custom', 'last_30_days'}:
            start = from_date if period == 'custom' else today - timedelta(days=30)
            end = to_date if period == 'custom' else today
            rows = [row for row in rows if start.isoformat() <= str(row['posted_at'])[:10] <= end.isoformat()]
        elif period in {'last_5', 'last_10'}:
            rows = rows[:int(period.split('_')[1])]
        start = (page - 1) * cfg.statement['page_size']
        more, rows = len(rows) > start + cfg.statement['page_size'], rows[start:start + cfg.statement['page_size']]
        safe = [{'date': str(row['posted_at'])[:10], 'description': mask_text(row['description']), 'direction': row['direction'], 'amount': format_money(row['amount_paise'])} for row in rows]
        totals = {name: format_money(sum(row['amount_paise'] for row in rows if row['direction'] == name)) for name in ['credit', 'debit']}
        display = cfg.conversation['safe']['statement_header'].replace('\\n', '\n') + '\n' + '\n'.join('| ' + ' | '.join(row.values()) + ' |' for row in safe) + '\n' + cfg.conversation['safe']['statement_totals'].format(**totals)
        if more:
            display += '\n' + cfg.conversation['safe']['more']
        return envelope('OK', {'transactions': safe, 'totals': totals, 'more': more}, display)

    def card(self, card_id=None):
        query = {'account_id': self.session['auth']['account_id'], 'user_id': self.session['auth']['user_id']}
        if card_id:
            query['card_id'] = card_id
        row = self.store.one('cards', query)
        if not row:
            return envelope('NOT_FOUND')
        text = get_settings().messages['account']
        data = {'type': row['card_type'], 'network': text['networks'].get(row['network'], row['network']), 'number': '****' + row['last4'], 'status': row['status'], 'expiry': f"{row['expiry_month']:02d}/{row['expiry_year']}", 'limit': format_money(row['daily_limit_paise'])}
        return envelope('OK', data, text['card'].format(**data))

    def files(self):
        rows = self.store.find('documents', {'owner_key': self.session['session_id']}, limit=get_settings().uploads['max_files_per_session'])
        return envelope('OK', {'files': [{key: row.get(key) for key in ['doc_id', 'filename', 'processing_state', 'pages_processed', 'pages_total', 'warnings']} for row in rows]})

    def delete(self, doc_id=None, all=False):
        if bool(doc_id) == all:
            return envelope('INVALID_ARGUMENT')
        rows = self.files()['data']['files'] if all else [{'doc_id': doc_id}]
        count = 0
        service = UploadService(self.store)
        for row in rows:
            document = self.store.one('documents', {'doc_id': row['doc_id'], 'owner_key': self.session['session_id']})
            if document:
                service._delete_document(document)
                count += 1
        return envelope('OK', {'deleted': count}, get_settings().messages['upload']['deleted'].format(n=count))

    def emi(self, principal_rupees, annual_rate_percent, tenure_months):
        principal = rupees_to_paise(principal_rupees)
        emi = calculate_emi(principal, str(annual_rate_percent), tenure_months)
        data = {'emi': format_money(emi), 'interest': format_money(emi * tenure_months - principal), 'total': format_money(emi * tenure_months)}
        return envelope('OK', data, get_settings().conversation['safe']['emi'].format(**data))

    def handoff(self, reason=''):
        return create_handoff(self.store, self.session['session_id'], reason)
