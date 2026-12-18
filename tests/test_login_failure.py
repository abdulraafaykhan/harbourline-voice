"""A failed login must not stick: the wrong pair is forgotten, so the next message is answered on its own and a corrected number is not paired with the old one."""
import json

import pytest

from app.chat import Chat
from app.config import ROOT, get_settings
from app.llm import FakeLLM
from tests.memory_store import MemoryStore
from tests.test_chat_fixes import FakeEmbeddings

MESSAGES = get_settings().messages['auth']
RIGHT_MOBILE, RIGHT_ACCOUNT = '9876543211', '123456789123'     # demo customer 3 in seed/
WRONG_MOBILE = '9000000099'


@pytest.fixture
def chat():
    store = MemoryStore()
    for name in ['users', 'accounts', 'cards', 'transactions']:
        store.data[name] = json.loads((ROOT / 'seed' / f'{name}.json').read_text())
    return Chat(store, llm=FakeLLM(['the model must not be asked'] * 4), embeddings=FakeEmbeddings())


def say(chat, session_id, text):
    return chat.turn(text, session_id=session_id)['reply']


def test_a_failed_pair_is_forgotten_and_the_next_request_is_answered_on_its_own(chat):
    sid = chat.sessions.load()['session_id']
    assert say(chat, sid, 'I want to know my account balance') == MESSAGES['need_both']
    assert say(chat, sid, f'my mobile number is {WRONG_MOBILE}') == MESSAGES['need_account']
    assert say(chat, sid, f'and my account number is {RIGHT_ACCOUNT}') == MESSAGES['generic_fail']
    # Before: the stored wrong pair was checked again here and the reply was the old failure.
    assert say(chat, sid, 'I want a new cheque book') == MESSAGES['need_both']
    assert chat.store.one('sessions', {'session_id': sid})['auth']['candidates'] == {}


def test_after_a_failure_both_numbers_are_asked_for_again_and_the_right_pair_then_works(chat):
    sid = chat.sessions.load()['session_id']
    say(chat, sid, 'I want to know my account balance')
    say(chat, sid, f'my mobile number is {WRONG_MOBILE}')
    assert say(chat, sid, f'and my account number is {RIGHT_ACCOUNT}') == MESSAGES['generic_fail']
    # Correcting only the mobile used to leave the stale account stored; now the account is asked for again.
    assert say(chat, sid, f'my mobile number is {RIGHT_MOBILE}') == MESSAGES['need_account']
    reply = say(chat, sid, f'my account number is {RIGHT_ACCOUNT}')
    assert 'code' in reply.lower()
    assert chat.store.one('sessions', {'session_id': sid})['auth']['state'] == 'AWAITING_OTP'


def test_each_failed_pair_still_counts_toward_the_lock(chat):
    sid = chat.sessions.load()['session_id']
    for _ in range(get_settings().auth['otp_max_attempts'] - 1):
        say(chat, sid, f'my mobile number is {WRONG_MOBILE} and my account number is {RIGHT_ACCOUNT}')
    assert say(chat, sid, f'my mobile number is {WRONG_MOBILE} and my account number is {RIGHT_ACCOUNT}').startswith('Too many attempts')
