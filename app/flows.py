"""YAML-guided slots and code-only, idempotent request submission."""

import json
import re
import secrets
from datetime import timedelta
from uuid import uuid4
from app.config import get_settings
from app.ingest.models import digest, utcnow
from app.log import log, mask_text, traced
from app.rag import envelope
from app.session import is_verified
from app.unsupported import decline


class Flows:
    def __init__(self, store):
        self.store = store

    def definition(self, name):
        return get_settings().flows[name]

    @staticmethod
    def hide_pin(session, text):
        """The delivery PIN lives only in the local session: any text a model may see gets the configured placeholder instead."""
        active, last = session.get('active_flow') or {}, session.get('last_submission') or {}
        addresses = [active.get('slots', {}).get('address'), active.get('address_draft'), last.get('slots', {}).get('address')]
        for pin in {address.get('pin') for address in addresses if isinstance(address, dict)} | {session.get('postal_pin')}:
            if pin:
                text = text.replace(str(pin), get_settings().conversation['safe']['postal_pin'])
        return text

    def next_step(self, session):
        active = session.get('active_flow')
        if not active:
            return None
        return next((step for step in self.definition(active['flow'])['steps'] if step['slot'] not in active['slots']), None)

    def status(self, session):
        active = session.get('active_flow')
        if not active:
            return envelope('NOT_FOUND')
        if active.get('change_requested'):
            return envelope('NEEDS_MORE_INFO', {'options': self.definition(active['flow'])['change_buttons']}, display=get_settings().conversation['safe']['change'])
        step = self.next_step(session)
        # An address step whose customer already chose "different address" asks for the details, not the choice again.
        question = step.get('details_prompt', step['question']) if step and step['type'] == 'address' and active.get('address_draft') else step['question'] if step else active.get('summary', '')
        return envelope('OK', {'flow': active['flow'], 'status': active['status'], 'slots': active['slots'], 'options': step.get('options', []) if step else self.definition(active['flow'])['confirm_buttons']}, display=question)

    @traced('FLOW', 'cancel flow', type='flow', event='cancel')
    def cancel(self, session):
        active = session.get('active_flow')
        if active and active.get('pending_token'):
            self.store.patch('pending_actions', {'token': active['pending_token']}, {'$set': {'status': 'cancelled'}})
        session['active_flow'] = None
        session.pop('postal_pin', None)
        if active:
            log.trace(flow_outcome={'flow': active['flow'], 'outcome': 'cancelled'})
        log.step('FLOW', 'cancel', flow=active['flow'] if active else None)
        return envelope('OK', display=get_settings().messages['flow']['cancelled'])

    @traced('FLOW', 'set slots', type='flow', event='slot')
    def set_slots(self, session, name, **values):
        cfg, active = get_settings(), session.get('active_flow')
        log.attrs(flow=name, **({'event': 'open'} if not active else {}))
        if not is_verified(session):
            return envelope('NOT_VERIFIED', display=cfg.conversation['safe']['not_verified'])
        if active and active['flow'] != name:
            return envelope('FLOW_ACTIVE', display=cfg.messages['flow']['busy'].format(flow=active['flow']))
        account = self.store.one('accounts', {'account_id': session['auth']['account_id']})
        if account['status'] == 'frozen':
            return envelope('INVALID_ARGUMENT', display=cfg.conversation['safe']['frozen'])
        active = active or {'flow': name, 'slots': {}, 'status': 'COLLECTING', 'updated_at': utcnow()}
        if active.get('change_requested') and not values:
            return self.status(session)
        definition = self.definition(name)
        slots = dict(active['slots'])
        for step in definition['steps']:
            value = values.get(step['slot'])
            if value is None:
                continue
            valid = True
            if step['type'] == 'choice':
                option = next((option for option in step['options'] if str(value).lower() in [str(option['value']).lower(), option['label'].lower(), *[str(v).lower() for v in option['synonyms']]]), None)
                valid = option is not None
                value = option['value'] if option else value
            elif step['type'] == 'address':
                valid = isinstance(value, dict) and value.get('mode') in {option['value'] for option in step['options']}
                if valid and value['mode'] == 'new':
                    for key, rules in step['new_address_fields'].items():
                        text = str(value.get(key) or '')
                        if rules.get('optional') and not text:
                            continue
                        valid &= bool(text) and len(text) >= rules.get('min', 0) and len(text) <= rules.get('max', len(text))
                        if 'digits' in rules:
                            valid &= bool(re.fullmatch(r'\d{' + str(rules['digits']) + '}', text))
            if not valid:
                if step['type'] == 'address' and isinstance(value, dict) and value.get('mode') == 'new':
                    active['address_draft'] = value
                session['active_flow'] = active
                return envelope('INVALID_ARGUMENT', {'field': step['slot'], 'allowed': step.get('options', [])}, display=step['on_invalid'], hint=step['question'])
            slots[step['slot']] = value
            log.step('FLOW', 'slot set', flow=name, slot=step['slot'])
        if name == 'debit_card' and slots.get('card_type') and self.store.one('requests', {'user_id': session['auth']['user_id'], 'type': name, 'slots.card_type': slots['card_type'], 'status': 'pending'}):
            return envelope('INVALID_ARGUMENT', display=cfg.conversation['safe']['duplicate'])
        if active.get('pending_token'):
            self.store.patch('pending_actions', {'token': active['pending_token']}, {'$set': {'status': 'superseded'}})
        active.update(slots=slots, status='COLLECTING', updated_at=utcnow(), pending_token=None)
        active.pop('change_requested', None)
        if 'address' in slots:
            active.pop('address_draft', None)
        session['active_flow'] = active
        next_step = self.next_step(session)
        log.attrs(slots_filled=len(slots))
        log.step('FLOW', 'step', flow=name, slot=next_step['slot'] if next_step else None)
        return self.status(session) if self.next_step(session) else self.summary(session)

    @traced('FLOW', 'flow summary', type='flow', event='summary')
    def summary(self, session):
        active, cfg = session.get('active_flow'), get_settings()
        if not is_verified(session):
            return envelope('NOT_VERIFIED', display=cfg.conversation['safe']['not_verified'])
        if not active:
            return envelope('NOT_FOUND')
        if active.get('change_requested'):
            return self.status(session)
        if self.next_step(session):
            return self.status(session)
        if active['status'] == 'AWAITING_CONFIRM':
            return envelope('OK', display=active['summary'])
        definition, slots = self.definition(active['flow']), active['slots']
        values = dict(slots)
        for step in definition['steps']:
            if step['type'] == 'choice':
                values[step['slot'] + '_label'] = next(option['label'] for option in step['options'] if option['value'] == slots[step['slot']])
        address = slots['address']
        if address['mode'] == 'on_file':
            user = self.store.one('users', {'user_id': session['auth']['user_id']})
            values['address_text'] = cfg.conversation['safe']['address_on_file'].format(**user['address'])
        else:
            values['address_text'] = mask_text(', '.join(str(value) for key, value in address.items() if key != 'mode'))
        token = uuid4().hex
        summary = definition['summary_template'].format(**values)
        self.store.put('pending_actions', {'token': token}, {'token': token, 'user_id': session['auth']['user_id'], 'account_id': session['auth']['account_id'], 'session_id': session['session_id'], 'flow': active['flow'], 'slots': slots, 'status': 'pending', 'expires_at': utcnow() + timedelta(minutes=cfg.flow['pending_action_minutes'])})
        active.update(status='AWAITING_CONFIRM', pending_token=token, summary=summary, updated_at=utcnow())
        log.step('FLOW', 'summary created', flow=active['flow'])
        return envelope('OK', {'options': definition['confirm_buttons']}, display=summary)

    @traced('FLOW', 'submit request', type='flow', event='submit')
    def submit(self, session):
        active, cfg = session.get('active_flow'), get_settings()
        if not is_verified(session):
            return envelope('NOT_VERIFIED', display=cfg.conversation['safe']['not_verified'])
        if not active or active['status'] != 'AWAITING_CONFIRM':
            return envelope('INVALID_ARGUMENT', display=cfg.conversation['safe']['no_submit'])
        pending = self.store.one('pending_actions', {'token': active['pending_token'], 'session_id': session['session_id'], 'user_id': session['auth']['user_id'], 'account_id': session['auth']['account_id'], 'status': 'pending'})
        if not pending or pending['expires_at'] <= utcnow():
            session['active_flow'] = None
            return envelope('EXPIRED', display=cfg.messages['flow']['expired'])
        if pending['slots'] != active['slots']:
            return envelope('INVALID_ARGUMENT', display=cfg.messages['flow']['confirm_unclear'])
        account = self.store.one('accounts', {'account_id': session['auth']['account_id']})
        if account['status'] == 'frozen':
            return envelope('INVALID_ARGUMENT', display=cfg.conversation['safe']['frozen'])
        definition, now = self.definition(active['flow']), utcnow()
        key = digest(json.dumps([session['auth']['user_id'], active['flow'], active['slots'], active['pending_token']], sort_keys=True))
        selector = active['slots'].get('delivery', active['slots'].get('card_type'))
        ref = f"{definition['reference_prefix']}-{now:%y%m}-{secrets.randbelow(10 ** cfg.conversation['agent']['reference_digits']):0{cfg.conversation['agent']['reference_digits']}d}"
        request = {'idempotency_key': key, 'request_id': uuid4().hex, 'source_token': active['pending_token'], 'user_id': session['auth']['user_id'], 'account_id': session['auth']['account_id'], 'type': active['flow'], 'slots': active['slots'], 'details': active['slots'], 'ref_no': ref, 'status': 'pending', 'created_at': now, 'submitted_at': now, 'expected_by': (now + timedelta(days=definition['expected_days'][selector])).date().isoformat()}
        try:
            # One atomic set-on-insert plus the unique key makes retries safe after ambiguous timeouts.
            # The request and the confirmation of its pending action are saved together: never one without the other.
            with self.store.transaction():
                self.store.patch('requests', {'idempotency_key': key}, {'$setOnInsert': request}, upsert=True)
                request = self.store.one('requests', {'idempotency_key': key})
                self.store.patch('pending_actions', {'token': pending['token']}, {'$set': {'status': 'confirmed', 'idempotency_key': key}})
        except Exception as exc:
            log.step('FLOW', 'submit failed', error=type(exc).__name__)
            try:
                request = self.store.one('requests', {'idempotency_key': key})
            except Exception:
                return envelope('UPSTREAM_ERROR', display=cfg.conversation['safe']['submit_unknown'])
            if not request:
                return envelope('UPSTREAM_ERROR', display=cfg.messages['flow']['submitted_error'])
        session['last_submission'] = request
        session['active_flow'] = None
        log.trace(flow_outcome={'flow': request['type'], 'outcome': 'submitted'})
        log.step('FLOW', 'submitted', flow=request['type'], reference=request['ref_no'])
        try:
            audit_id = uuid4().hex
            self.store.put('audit_log', {'event_id': audit_id}, {'event_id': audit_id, 'event_type': 'submit', 'session_id': session['session_id'], 'user_id': session['auth']['user_id'], 'ref_no': request['ref_no'], 'created_at': now, 'expires_at': now + timedelta(days=cfg.retention['audit_log_days'])})
        except Exception as exc:
            # The request is already durably created; an audit outage must not falsely report failure.
            log.step('FLOW', 'post-submit audit delayed', error=type(exc).__name__)
        return envelope('OK', {'ref_no': request['ref_no'], 'expected_by': request['expected_by']}, display=definition['success_template'].format(**request))

    def fast(self, session, text):
        active, cfg = session.get('active_flow'), get_settings()
        if not active:
            return None
        lower = text.strip().lower()
        if utcnow() - active['updated_at'] >= timedelta(minutes=cfg.flow['idle_minutes']):
            session['active_flow'] = None
            log.trace(flow_outcome={'flow': active['flow'], 'outcome': 'expired'})
            return envelope('EXPIRED', display=cfg.messages['flow']['expired'])
        if lower in cfg.conversation['commands']['cancel']:
            return self.cancel(session)
        if active.get('change_requested'):
            for step in self.definition(active['flow'])['steps']:
                if lower.replace(' ', '_') == step['slot']:
                    active['slots'].pop(step['slot'], None)
                    active.pop('change_requested')
                    return self.status(session)
            if any(word.lower() in lower for word in cfg.conversation['public']):
                return None
            return self.status(session)
        if active['status'] == 'AWAITING_CONFIRM':
            if lower in cfg.conversation['commands']['confirm']:
                log.step('FLOW', 'confirm', flow=active['flow'])
                with log.span('FLOW', 'confirm request', type='flow', event='confirm', flow=active['flow']):
                    result = self.submit(session)
                    log.attrs(envelope_code=result['code'])
                    return result
            if any(lower.startswith(word) for word in cfg.conversation['commands']['change']):
                with log.span('FLOW', 'change request', type='flow', event='change', flow=active['flow']):
                    pass
                for step in self.definition(active['flow'])['steps']:
                    if step['slot'] in lower or step['slot'] == 'pages' and re.search(r'\d+', lower):
                        match = re.search(r'\d+', lower)
                        if match and step['slot'] == 'pages':
                            return self.set_slots(session, active['flow'], pages=int(match[0]))
                        active['slots'].pop(step['slot'], None)
                        if active.get('pending_token'):
                            self.store.patch('pending_actions', {'token': active['pending_token']}, {'$set': {'status': 'superseded'}})
                            active['pending_token'] = None
                        active['status'] = 'COLLECTING'
                        return self.status(session)
                if active.get('pending_token'):
                    self.store.patch('pending_actions', {'token': active['pending_token']}, {'$set': {'status': 'superseded'}})
                active.update(status='COLLECTING', pending_token=None, change_requested=True)
                return self.status(session)
            if not any(word.lower() in lower for word in cfg.conversation['public']):
                return envelope('NEEDS_MORE_INFO', display=cfg.messages['flow']['confirm_unclear'])
            return None
        step = self.next_step(session)
        if step and step['type'] in {'choice', 'address'}:
            for option in step.get('options', []):
                aliases = [str(option['value']).lower(), option['label'].lower(), *[str(value).lower() for value in option['synonyms']]]
                if lower in aliases or step['slot'] == 'pages' and any(re.fullmatch(r'the ' + re.escape(alias) + r' one', lower) for alias in aliases):
                    value = {'mode': option['value']} if step['type'] == 'address' else option['value']
                    return self.set_slots(session, active['flow'], **{step['slot']: value})
            if step['slot'] == 'pages' and lower.isdigit():
                return self.set_slots(session, active['flow'], pages=int(lower))
        if not step or self._leaves_to_router(active['flow'], lower, address=step['type'] == 'address'):
            return None
        # From here the flow consumes the message: a valid answer moves on, anything else is answered by the step itself and the step stays.
        if step['type'] == 'choice':
            values = self._read_choices(active['flow'], step, lower)
            if values:
                return self.set_slots(session, active['flow'], **values)
            log.step('FLOW', 'answer not valid for the step', flow=active['flow'], slot=step['slot'])
            return envelope('INVALID_ARGUMENT', {'field': step['slot'], 'allowed': step['options']}, display=step['on_invalid'], hint=step['question'])
        # "a different address" or "use the address on file" is the choice, said in a sentence; a bare "new" or "home" must match exactly (above) because an address line may hold them.
        for option in step['options']:
            phrases = [str(option['label']).lower(), *(str(word).lower() for word in option['synonyms'] if ' ' in str(word))]
            if not re.search(r'\d', lower) and any(re.search(rf'(?<!\w){re.escape(phrase)}(?!\w)', lower) for phrase in phrases):
                return self.set_slots(session, active['flow'], address={'mode': option['value']})
        return self.address_turn(session, step, text)

    def _leaves_to_router(self, flow, lower, *, address=False):
        """True for a message the open request does not consume: a question, a change command, an urgent or personal matter, another service or an app-help request."""
        cfg = get_settings()
        words, normalized = lower.split(), ' '.join(re.sub(r'[^\w\s]|_', '', lower).split())
        # An address may start with a word that opens a question ("Do Bigha Colony, 12"): there a question mark, or a first word with no comma or number, makes it a question.
        asks = words and words[0] in cfg.conversation['flow_answer']['question_starts'] and not (address and (',' in lower or re.search(r'\d', lower)))
        if not words or '?' in lower or asks:
            return True
        urgent = [*cfg.router['agent']['escalation'], *cfg.unsupported['defer_words']]
        others = [alias for name, aliases in cfg.conversation['flow_words'].items() if name != flow for alias in aliases]
        return (any(lower.startswith(word) for word in cfg.conversation['commands']['change'])
                or any(re.search(rf'\b{re.escape(word)}\b', lower) for word in urgent)
                or any(word in lower for word in cfg.conversation['personal'])
                or any(alias in lower for alias in others)
                or any(re.search(pattern, normalized) for entry in cfg.router['app_help'] for pattern in entry['patterns'])
                or bool(decline(lower)))

    def _read_choices(self, flow, current, lower):
        """The options the message names for this step and the steps after it, as whole words; a step with two different options named is not answered."""
        steps = self.definition(flow)['steps']
        values = {}
        for step in steps[steps.index(current):]:
            if step['type'] != 'choice':
                continue
            hits = [option for option in step['options'] if any(re.search(rf'(?<!\w){re.escape(str(alias).lower())}(?!\w)', lower) for alias in (option['value'], option['label'], *option['synonyms']))]
            if len(hits) == 1:
                values[step['slot']] = hits[0]['value']
        return values

    def address_turn(self, session, step, text):
        """The address details, read by code: the line and the PIN from the text, the city and state only when labelled. What is understood is kept; only what is missing is asked for."""
        messages, active = get_settings().messages['flow'], session['active_flow']
        rules = step['new_address_fields']
        required = [field for field, rule in rules.items() if not rule.get('optional')]
        digits = rules['pin']['digits']
        draft, found, problems, rest = {**(active.get('address_draft') or {}), 'mode': 'new'}, {}, [], text
        for field, words in step.get('labels', {}).items():
            match = re.search(rf"(?i)\b(?:{'|'.join(re.escape(word) for word in words)})\b\s*[:=\-]?\s*([^,;\n]+)", rest)
            if match:
                found[field], rest = match[1].strip(), rest[:match.start()] + ' ' + rest[match.end():]
        number = re.search(r'(?i)\bpin(?:\s*code)?\s*[:=]?\s*(\d+)', rest) or next(iter(reversed(list(re.finditer(r'(?<![\d-])(\d{5,8})(?!\d)', rest)))), None)
        if number:
            rest = rest[:number.start()] + ' ' + rest[number.end():]
            if len(number[1]) == digits:
                found['pin'] = number[1]
            else:
                problems.append(messages['address_pin_digits'].format(digits=digits))
        draft.update(found)
        left = re.sub(r'(?i)\bpin(?:\s*code)?\b', ' ', rest)
        left = re.sub(r'\s+', ' ', left).strip(' ,;:-')
        absent = [field for field in ('city', 'state') if not draft.get(field)]
        if left and not draft.get('line1'):
            draft['line1'] = left
        elif left and len(absent) == 1:
            # One thing is missing and the customer answered the question about it.
            draft[absent[0]] = left
        line = draft.get('line1')
        if line and not rules['line1']['min'] <= len(line) <= rules['line1']['max']:
            problems.append(messages['address_line_length'].format(min=rules['line1']['min'], max=rules['line1']['max']))
            draft.pop('line1')
        missing = [field for field in required if not draft.get(field)]
        if not missing and not problems:
            return self.set_slots(session, active['flow'], address=draft)
        active['address_draft'] = draft
        named = lambda fields: self._join([messages['address_labels'][field].format(digits=digits) for field in fields])
        have = [field for field in required if draft.get(field)]
        parts = [*problems, *([messages['address_have'].format(parts=named(have))] if have else []), messages['address_need'].format(parts=named(missing))]
        if 'city' in missing and 'state' in missing:
            parts.append(messages['address_labelled'])
        log.step('FLOW', 'address incomplete', flow=active['flow'], missing=missing)
        return envelope('INVALID_ARGUMENT', {'field': 'address', 'missing': missing}, display=' '.join(parts), hint=step['details_prompt'])

    @staticmethod
    def _join(words):
        return words[0] if len(words) == 1 else ', '.join(words[:-1]) + get_settings().messages['flow']['address_join'] + words[-1]
