"""The parts of the voice feature that can go wrong without anyone noticing. Offline: no audio, no Deepgram, no Groq."""

from app.chat import Chat
from app.llm import FakeLLM
from tests.test_gate2 import store, verified  # noqa: F401  (shared fixtures)
from voice.brain import clean_transcript, confirm_allowed, join_digits, number_done, outcome_line, state_of
from voice.config import load_voice
from voice.pipeline import end_call
from voice.speak import check_spoken, clean_for_speech, make_spoken


def test_transcripts_are_cleaned_before_chat_sees_them():
    assert clean_transcript('Confirm.') == 'confirm'
    assert clean_transcript('Cancel!') == 'cancel'
    assert clean_transcript('nine eight seven six five four three two one zero') == '9876543210'
    assert clean_transcript('double nine eight seven six five four three two one') == '9987654321'
    assert clean_transcript('My account is 1234, 5678.') == 'My account is 1234 5678'
    # One digit word alone is ordinary speech, not a number.
    assert clean_transcript('I need one cheque book.') == 'I need one cheque book'
    # Spellings and phrasings the speech recognizer chooses are mapped to the bank's wording, plurals kept, other sentences untouched.
    assert clean_transcript('Request checkbook.') == 'Request cheque book'
    assert clean_transcript('I want a Check-Book') == 'I want a cheque Book'
    assert clean_transcript('Checkbooks please') == 'cheque books please'
    assert clean_transcript('How much money do I have?') == 'my account balance?'
    assert clean_transcript('Hi there.') == 'hello'
    assert clean_transcript('What all can you do?') == 'what can you do?'
    for untouched in ('Check my balance.', 'Please check the book store', 'I would like a chequebook'):
        assert clean_transcript(untouched) == untouched.rstrip('.')


def test_a_number_read_out_in_pieces_is_not_sent_half_finished():
    # The demo numbers are mostly zeros, which callers shorten ("nine zeros one") and speech-to-text splits into pieces.
    assert clean_transcript('Account number is 9 times 0 1') == 'Account number is 0000000001'
    assert clean_transcript('nine zeros one') == '0000000001'
    assert clean_transcript('my mobile is nine zero zero zero zero zero zero zero zero one') == 'my mobile is 9000000001'
    assert not number_done('Account number is 0 0 0 0 0 0 0 0 0 0 0', 'both') and number_done('0 0 0 0 0 0 0 0 0 0 0 1', 'both')
    assert number_done('9000000001', 'both') and not number_done('0000000001', 'both')
    assert number_done('9000000001', 'mobile') and not number_done('98765', 'mobile')
    assert number_done('123456', 'otp') and not number_done('12345', 'otp')
    # Deepgram writes a code it heard digit by digit as "1 2 3 4 5 6"; Chat only accepts 123456, so it is joined (the 3 failed tries in the log).
    assert join_digits('1 2 3 4 5 6', 'otp') == '123456' and join_digits('my code is 123 456', 'otp') == '123456'
    assert join_digits('My mobile number is 9 8 7 6 5 4 3 2 1 1', 'mobile') == 'My mobile number is 9876543211' and join_digits('98765-43210', 'mobile') == '9876543210'
    # Saying "account" settles which number is meant, even when Chat asked for both.
    assert not number_done('my account number is 9000000001', 'both')


def test_a_changed_number_fails_and_a_reworded_sentence_passes():
    original = 'Fixed deposit rate for 12 months is 7.10% [1]. Senior citizens get 7.60%.'
    assert check_spoken('For twelve months the rate is 7.1 percent, and senior citizens get 7.6 percent.', original)
    assert not check_spoken('For twelve months the rate is 7.2 percent, and senior citizens get 7.6 percent.', original)
    assert not check_spoken('For 24 months the rate is 7.1 percent.', original)
    assert check_spoken('Your balance is 1,25,000 rupees.', 'Your balance is ₹1,25,000.00.')
    assert not check_spoken('Your balance is 1,52,000 rupees.', 'Your balance is ₹1,25,000.00.')
    # Digits read one by one still count as the same reference number.
    assert check_spoken('Your reference is C B 2 6 1 2, then 0 0 4 2.', 'Reference: CB-2612-0042.')


def test_dates_match_however_they_are_written():
    original = 'Posted on 2026-03-12.'
    for spoken in ('It was posted on 12 March 2026.', 'March 12, 2026.', 'The 12th of March 2026.', '12 March.'):
        assert check_spoken(spoken, original)
    assert not check_spoken('It was posted on 13 March 2026.', original)
    assert not check_spoken('It was posted on 12 April 2026.', original)
    assert check_spoken('12 March 2026.', 'Dated 12/03/2026.')


def test_the_code_cleaner_removes_markdown_citations_and_symbols_and_cuts_a_statement():
    rows = '\n'.join(f'| 2026-03-0{n} | Shop {n} | debit | ₹{n}00.00 |' for n in range(1, 8))
    reply = f'**Your balance** is ₹1,25,000.00 [1].\n- Account ****4321 is active.\n| Date | Description | Direction | Amount |\n|---|---|---|---|\n{rows}\nCredits: ₹0.00; debits: ₹2,800.00.'
    spoken, rest = clean_for_speech(reply, 5, load_voice()['lines'])
    assert not any(mark in spoken for mark in ('*', '|', '[1]', '₹', '---'))
    assert '1,25,000 rupees' in spoken and 'ending 4321' in spoken and '1 March 2026' in spoken
    assert 'Shop 5' in spoken and 'Shop 6' not in spoken and 'I have 2 more' in spoken and len(rest) == 2


def test_the_panel_gets_the_reply_as_written_with_the_table_kept_and_the_voice_gets_the_reworded_text(monkeypatch):
    monkeypatch.setattr('voice.speak.ask_groq', lambda system, user, health: 'Your request is submitted, reference C B dash.')
    reply = 'Your request is submitted. Reference: CB-2612-7101.\n| Date | Amount |\n|---|---|\n| 2026-10-26 | ₹5,000.00 |\nCredits: ₹0.00; debits: ₹5,000.00.'
    spoken, rest, shown = make_spoken({'reply': reply, 'options': ['yes', 'no']}, health=None)
    assert 'C B dash' in spoken and 'CB-2612-7101' in shown and 'C B dash' not in shown
    # A blank line ends the table, so the totals line is not drawn as one more table row.
    assert '₹5,000.00 |\n\nCredits' in shown and shown.endswith(load_voice()['lines']['options'].format(options='yes or no'))


def test_a_confirm_before_the_summary_has_finished_is_not_passed_to_chat():
    assert not confirm_allowed('Confirm.', awaiting_confirm=True, summary_heard=False)
    assert not confirm_allowed('yes', awaiting_confirm=True, summary_heard=False)
    assert confirm_allowed('Confirm.', awaiting_confirm=True, summary_heard=True)
    assert confirm_allowed('What are the NEFT charges?', awaiting_confirm=True, summary_heard=False)
    assert confirm_allowed('confirm', awaiting_confirm=False, summary_heard=False)


def test_the_outcome_line_is_only_for_turns_that_change_state():
    lines = load_voice()['lines']['outcome']
    guest = {'auth': 'ANONYMOUS', 'flow': None, 'ref': None}
    member = {'auth': 'VERIFIED', 'flow': None, 'ref': None}
    open_request = {'auth': 'VERIFIED', 'flow': 'chequebook', 'ref': None}
    assert outcome_line(guest, guest) is None and outcome_line(member, member) is None and outcome_line(member, open_request) is None
    assert outcome_line(guest, member) == lines['verified'] and outcome_line(member, guest) == lines['logged_out']
    assert outcome_line(open_request, member) == lines['cancelled']
    assert outcome_line(open_request, {**member, 'ref': 'CB-2612-0042'}) == lines['submitted'].format(ref='CB-2612-0042')


def test_a_real_chat_turn_that_logs_out_has_an_outcome_line_and_a_greeting_has_none(store, verified):
    chat, sid = Chat(store, llm=FakeLLM(['the model must not be asked'])), verified['session_id']
    start = state_of(store, sid)
    chat.turn('hello', session_id=sid)
    after_greeting = state_of(store, sid)
    assert outcome_line(start, after_greeting) is None
    chat.turn('log out', session_id=sid)
    assert outcome_line(after_greeting, state_of(store, sid)) == load_voice()['lines']['outcome']['logged_out']


def test_hanging_up_clears_the_login_and_deletes_the_session(store, verified):
    chat, sid = Chat(store, llm=FakeLLM(['the model must not be asked'])), verified['session_id']
    chat.turn('I want to request a chequebook', session_id=sid)
    assert store.one('sessions', {'session_id': sid})['active_flow']
    end_call(chat, sid)
    assert store.one('sessions', {'session_id': sid}) is None
