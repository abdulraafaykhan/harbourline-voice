"""Stage 2: code router, upload rendering, knowledge path, number normalisation, history and prompt size (offline, FakeLLM)."""
import json
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest

import app.agent as agent_module
from app.agent import LoggedTransport, Runner, prompt_breakdown
from app.chat import Chat
from app.config import get_settings
from app.ingest.models import utcnow
from app.llm import FakeLLM
from app.session import Sessions
from app.tools.registry import Registry
from app.verify import check
from tests.test_chat_fixes import FakeEmbeddings
from tests.test_gate2 import call, store, verified  # noqa: F401  (shared fixtures)

MESSAGES = get_settings().messages


def no_llm():
    return FakeLLM(['the model must not be asked'])


# ---------------------------------------------------------------- 1. router

def test_router_steps_run_in_the_configured_order_and_unmatched_reaches_knowledge(store, monkeypatch):
    seen = []
    for name in get_settings().router['order']:
        original = getattr(Chat, '_step_' + name)
        monkeypatch.setattr(Chat, '_step_' + name, lambda self, ctx, original=original, name=name: (seen.append(name), original(self, ctx))[1])
    result = Chat(store, llm=FakeLLM(['Please ask about the bank.'])).turn('tell me something odd')
    assert seen == get_settings().router['order'] and result['reply'] == 'Please ask about the bank.'
    assert get_settings().router['order'][:2] == ['greeting', 'command'] and get_settings().router['order'][-1] == 'knowledge'


@pytest.mark.parametrize('message,expected', [
    ('hello', get_settings().conversation['smalltalk']['greeting']['reply']),
    ('how do I upload a file?', 'attach button'),
    ('what file types can I upload', 'file types'),
    ('what is the maximum file size', 'MB'),
    ('what can you do', 'balance'),
])
def test_deterministic_paths_make_no_model_call(store, message, expected):
    llm = no_llm()
    result = Chat(store, llm=llm).turn(message)
    assert expected.lower() in result['reply'].lower() and not llm.calls and not result['tools_called']


@pytest.mark.parametrize('message', ['what can you help me with', 'what can you do', 'help', 'how can you help me'])
def test_capabilities_questions_get_the_configured_text_from_code(store, message):
    llm = no_llm()
    result = Chat(store, llm=llm).turn(message)
    assert result['reply'] == MESSAGES['help']['capabilities'] and not llm.calls and not result['tools_called']
def test_app_help_numbers_come_from_config(store):
    cfg = get_settings()
    reply = Chat(store, llm=no_llm()).turn('what is the maximum file size')['reply']
    assert str(cfg.uploads['max_mb']) in reply and str(cfg.uploads['max_files_per_message']) in reply


def test_balance_and_card_status_run_the_tool_in_code(store, verified):
    llm = no_llm()
    chat = Chat(store, llm=llm)
    balance = chat.turn('what is my balance', session_id=verified['session_id'])
    assert '₹57,600.00' in balance['reply'] and balance['tools_called'] == ['get_balance']
    card = chat.turn('is my card status ok', session_id=verified['session_id'])
    assert card['tools_called'] == ['get_card_info'] and 'card' in card['reply'].lower()
    assert not llm.calls


def test_balance_for_a_guest_or_a_stale_login_is_the_login_prompt_and_never_the_balance(store, verified):
    llm = no_llm()
    guest = Chat(store, llm=llm).turn('what is my balance')
    assert 'mobile' in guest['reply'] and '57,600' not in guest['reply']
    verified['last_active_at'] = utcnow() - timedelta(minutes=get_settings().session['idle_minutes'] + 1)
    Sessions(store).save(verified)
    stale = Chat(store, llm=llm).turn_locked('what is my balance', session_id=verified['session_id'])
    assert 'mobile' in stale['reply'] and '57,600' not in stale['reply'] and not llm.calls


def test_balance_with_another_request_goes_to_the_agent(store, verified):
    llm = FakeLLM([call('get_balance'), call('get_card_info'), 'Done.'])
    result = Chat(store, llm=llm).turn('balance and card details', session_id=verified['session_id'])
    assert llm.calls and 'get_balance' in result['tools_called']


def test_unsupported_request_is_declined_before_account_status(store, verified):
    result = Chat(store, llm=no_llm()).turn('increase my card limit', session_id=verified['session_id'])
    assert result['actions'] and result['tools_called'] == []


def test_service_option_question_is_answered_from_flow_config(store):
    llm = no_llm()
    result = Chat(store, llm=llm).turn('how many pages can a cheque book have?')
    assert '20 pages, 40 pages or 60 pages' in result['reply'] and not llm.calls
    # An order for the same service is not a question about options.
    order = Chat(store, llm=FakeLLM(['Noted.'])).turn('I want a cheque book with 40 pages and explain NEFT charges')
    assert order['reply'] != result['reply']


# ---------------------------------------------------------------- 2. uploads

EXTRACTION = ('Screenshot.png > Screenshot.png > Page 1\nReference: NXTXN-784219\nAccount: XXXX XXXX 4832\nDate: 14 October 2026\n'
              'Amount: INR 25,750.00 (unverified)\nFields / transaction type: NEFT Transfer\nStatus: [unreadable]\nNote: Branch code is partly hidden')
TABLE = 'Rates.png > Rates.png > Page 1\nTenure | Rate\n12 | 7.10%\n24 | 7.35%'


def upload(store, session, name='Screenshot.png', text=EXTRACTION, *, number=1, status='Ready'):
    doc_id = f'doc_{number}'
    store.data['documents'].append({'doc_id': doc_id, 'owner_key': session['session_id'], 'namespace': 'user', 'filename': name, 'processing_state': 'ready',
                                    'attachment': {'id': f'att_{number}', 'status': status}, 'warnings': ['On page 1, an image looks cut off.'] if number == 1 else [],
                                    'created_at': utcnow() + timedelta(seconds=number), 'expires_at': utcnow() + timedelta(hours=1)})
    store.data['sections'].append({'section_id': f'sec_{number}', 'doc_id': doc_id, 'owner_key': session['session_id'], 'namespace': 'user', 'page_start': 1, 'text': text})
    store.data['chunks'].append({'chunk_id': f'chk_{number}', 'doc_id': doc_id, 'owner_key': session['session_id'], 'namespace': 'user', 'needs_review': number == 1, 'text': text})


def test_show_the_upload_in_code_from_the_stored_extraction(store, verified):
    upload(store, verified)
    upload(store, verified, 'Rates.png', TABLE, number=2)
    llm = no_llm()
    chat = Chat(store, llm=llm)
    result = chat.turn('show me the latest image in a tabular format', session_id=verified['session_id'])
    assert '| Tenure | Rate |' in result['reply'] and '| 12 | 7.10% |' in result['reply'] and not llm.calls
    first = chat.turn('please extract the info from Screenshot.png', session_id=verified['session_id'])['reply']
    assert '| Field | Value |' in first and '| Reference | NXTXN-784219 |' in first
    # "Fields / " is dropped from the label; a value only the image model read is starred and explained; flagged content gets notes.
    assert '| Transaction type | NEFT Transfer |' in first and '| Amount | INR 25,750.00* |' in first and '| Status | (unreadable) |' in first
    for note in (MESSAGES['file_view']['unverified'], MESSAGES['file_view']['review'], 'Branch code is partly hidden', 'image looks cut off'):
        assert note in first
    assert not llm.calls and chat.turn('hello', session_id=verified['session_id'])
    # The model's next prompt gets a stub, not the table.
    stored = store.one('sessions', {'session_id': verified['session_id']})['history']
    assert '|' not in json.dumps(stored) and 'Showed the contents of Screenshot.png' in json.dumps(stored)


def test_several_uploads_ask_which_one_and_the_name_answers_the_original_question(store, verified):
    upload(store, verified)
    upload(store, verified, 'Rates.png', TABLE, number=2)
    chat = Chat(store, llm=no_llm())
    ask = chat.turn('show me this image', session_id=verified['session_id'])
    assert 'Screenshot.png' in ask['reply'] and 'Rates.png' in ask['reply'] and 'Which file' in ask['reply']
    answer = chat.turn('Rates.png', session_id=verified['session_id'])
    assert '| Tenure | Rate |' in answer['reply']


def test_a_file_still_processing_is_not_read(store, verified):
    upload(store, verified, status='Processing')
    result = Chat(store, llm=no_llm()).turn('show me this file', session_id=verified['session_id'])
    assert result['reply'] == MESSAGES['file_view']['processing']


def test_question_about_an_upload_is_one_model_call_and_its_numbers_are_valid_sources(store, verified):
    upload(store, verified)
    llm = FakeLLM(['The amount is INR 25,750.00 on 14 October 2026, reference NXTXN-784219.'])
    result = Chat(store, llm=llm, embeddings=FakeEmbeddings()).turn('what is the amount in this screenshot?', session_id=verified['session_id'])
    assert 'INR 25,750.00' in result['reply'] and len(llm.calls) == 1
    system = llm.calls[0]['messages'][0]['content']
    assert 'NXTXN-784219' in system and 'your file' in system and 'our documents' not in result['reply']
    assert result['tools_called'] == ['search_my_documents']


def test_wrong_number_about_an_upload_shows_the_extraction_not_our_documents(store, verified):
    upload(store, verified)
    llm = FakeLLM(['The amount is INR 99,999.00.'])
    result = Chat(store, llm=llm, embeddings=FakeEmbeddings()).turn('what is the amount in this screenshot?', session_id=verified['session_id'])
    assert result['reply'].startswith(MESSAGES['answers']['show_sources']['number_own'])
    assert '| Reference | NXTXN-784219 |' in result['reply'] and 'our documents' not in result['reply'] and result['actions']


# ---------------------------------------------------------------- 3. knowledge path

def chunk(n, text, product='cheque_book'):
    return {'chunk_id': f'c{n}', 'section_id': f's{n}', 'doc_id': 'd1', 'text': text, 'page': 1, 'version': '1', 'effective_date': '2026-10-01', 'confidence': 1.0,
            'namespace': 'bank', 'owner_key': 'bank', 'lifecycle': 'active', 'product': product, 'doc_type': 'policy'}


@pytest.fixture
def knowledge(store):
    get_settings().router['knowledge_path'] = 'rag_first'
    rows = [chunk(1, 'Cheque books are valid for three months from the date of issue.'), chunk(2, 'NEFT charges are zero for online transfers.')]
    for row in rows:
        store.put('chunks', {'chunk_id': row['chunk_id']}, row)
    store.rows = rows
    store.vector_search = lambda name, vec, filters, limit: [{**row, 'vector_score': 0.9} for row in rows]; store.keyword_search = lambda name, text, filters, limit: [{**row, 'keyword_score': 3.0} for row in rows]
    return store


def ask(store, replies, text='how long are cheque books valid', **kwargs):
    llm = FakeLLM(replies)
    return llm, Chat(store, llm=llm, embeddings=FakeEmbeddings()).turn(text, **kwargs)


def test_knowledge_path_is_one_model_call_with_the_passages_and_no_tools(knowledge):
    llm, result = ask(knowledge, ['Cheque books are valid for three months [1].'])
    assert len(llm.calls) == 1 and result['reply'] == 'Cheque books are valid for three months [1].'
    prompt = json.dumps(llm.calls[0]['messages'])
    assert 'valid for three months' in prompt and 'search_bank_knowledge' not in prompt and 'emi_calculator' not in prompt
    assert [item['n'] for item in result['citations']] == [1] and result['tools_called'] == ['search_bank_knowledge']
    # History keeps the words, never the [n] marks or passages.
    history = knowledge.one('sessions', {'session_id': result['session_id']})['history']
    assert '[1]' not in json.dumps(history) and 'valid for three months' in history[-1]['content']


def test_no_relevant_passage_declines_without_a_model_call_and_offers_a_person(knowledge):
    knowledge.vector_search = lambda name, vec, filters, limit: [{**row, 'vector_score': 0.1} for row in knowledge.rows]; knowledge.keyword_search = lambda name, text, filters, limit: []
    llm, result = ask(knowledge, ['never'])
    assert result['reply'] == MESSAGES['answers']['not_found'] and result['actions'] and not llm.calls


def test_decline_token_from_the_model_is_a_decline(knowledge):
    llm, result = ask(knowledge, [get_settings().conversation['agent']['repair_decline_token']])
    assert result['reply'] == MESSAGES['answers']['not_found'] and result['actions']


def test_failed_check_shows_the_cited_passage_instead_of_a_bare_decline(knowledge):
    llm, result = ask(knowledge, ['Cheque books are valid for 99 months [1].', 'NO_ANSWER'])
    assert result['reply'].startswith(MESSAGES['answers']['show_sources']['number_bank'])
    assert 'valid for three months' in result['reply'] and 'Source:' in result['reply'] and result['citations'] == [] and result['actions']
    missing = ask(knowledge, ['Cheque books are valid for three months.'], text='how long are cheque books valid for')[1]
    assert missing['reply'].startswith(MESSAGES['answers']['show_sources']['citation_bank'])


def test_the_agent_flag_keeps_the_old_tool_loop(knowledge):
    get_settings().router['knowledge_path'] = 'agent'
    llm = FakeLLM([call('search_bank_knowledge', query='cheque books validity'), 'Cheque books are valid for three months [1].'])
    result = Chat(knowledge, llm=llm, embeddings=FakeEmbeddings()).turn('how long are cheque books valid')
    assert len(llm.calls) == 2 and 'three months' in result['reply']


# ---------------------------------------------------------------- 4. number check

EVIDENCE = [('search_my_documents', {'data': {'items': [{'n': 2, 'label': 'your file', 'text': 'Reference: NXTXN-784219\nAccount: XXXX XXXX 4832\nDate: 14 October 2026\nName: Aarav Mehta\nAmount: INR 25,750.00\nStatus: SUCCESSFUL\nBranch code: NXBR-071'}]}})]
# The reply of trace r-162b-2302d123, including its narrow no-break spaces and the "[SOURCE 2]" citation form.
TRACE_REPLY = 'Here is the information:\n\n| Reference | Account | Date | Amount | Branch |\n|---|---|---|---|---|\n| NXTXN-784219 | XXXX XXXX 4832 | 14\u202fOctober\u202f2026 | INR\u202f25,750.00 | NXBR-071 |\n\n[SOURCE\u202f2]'


def test_the_traced_upload_reply_passes_for_a_stated_reason():
    # Both traces failed on the citation rule, never on a number: every number is in the file's own extraction.
    own_ok, own_errors = check(TRACE_REPLY, EVIDENCE)
    assert own_ok and not own_errors['numbers'] and not own_errors['missing_citation']
    bank = [('search_bank_knowledge', {'data': {'items': [{**EVIDENCE[0][1]['data']['items'][0], 'label': 'bank'}]}})]
    bank_ok, bank_errors = check('Here is the information: NXTXN-784219, INR 25,750.00.', bank)
    assert not bank_ok and bank_errors['missing_citation'] and not bank_errors['numbers']


@pytest.mark.parametrize('reply,evidence', [
    ('The fee is ₹1,500.', 'Fee Rs. 1500.00'),
    ('The fee is INR 1500', 'Fee 1,500.00'),
    ('Rate is 8.5%', 'Rate 8.50 percent'),
    ('Rate is 8.50', 'Rate 8.5%'),
    ('The amount is ₹25,750', 'Amount: 25750'),
    ('Effective 1 October 2026, the rate is 7.1%.', 'Rate 7.10%'),
    ('On 14/10/2026 you paid 500.', 'paid 500'),
    ('1st, 2nd and 3rd prize is 100.', 'prize 100'),
    ('1. First fee is 50\n2. Second fee is 75', 'fees 50 and 75'),
    ('| 1 | Savings | 3.5% |\n| 2 | Current | 0.0% |', 'Savings 3.5%, Current 0.0%'),
    ('Valid in 2027.', 'valid'),
])
def test_number_formats_are_normalised_and_dates_ordinals_counters_ignored(reply, evidence):
    assert check(reply, [('t', {'data': {'text': evidence}})])[0]


@pytest.mark.parametrize('reply,evidence', [('The fee is ₹150.', 'Fee Rs. 1500'), ('Fee 1500%', 'Fee ₹1500'), ('Rate is 8.6%', 'Rate 8.50%')])
def test_real_mismatches_still_fail(reply, evidence):
    ok, errors = check(reply, [('t', {'data': {'text': evidence}})])
    assert not ok and errors['numbers']


def test_the_verify_span_records_the_failing_numbers(store, verified, monkeypatch):
    recorded = []
    monkeypatch.setattr(agent_module.log, 'attrs', lambda **kwargs: recorded.append(kwargs))
    runner, registry = Runner(FakeLLM(['Rate 99.9%', 'NO_ANSWER'])), Registry(verified, store, message='rate?')
    runner.run(verified, 'rate?', registry)
    assert any(item.get('failed_numbers') == ['99.9 percent'] for item in recorded)


# ---------------------------------------------------------------- 5. prompt size and history

def test_prompt_breakdown_splits_system_tools_history_results_and_user_message():
    messages = [{'role': 'system', 'content': 'x' * 400}, {'role': 'user', 'content': 'h' * 80 + 'q' * 40}, {'role': 'assistant', 'content': None, 'tool_calls': [{'a': 'b' * 40}]}, {'role': 'tool', 'content': 'r' * 200}]
    parts = prompt_breakdown(messages, [{'name': 't' * 100}], history_tokens=20)
    assert parts['system'] == 100 and parts['history'] == 20 and parts['user_message'] == 10 and parts['tool_schemas'] > 25 and parts['tool_results'] >= 50
    assert parts['total'] == parts['system'] + parts['tool_schemas'] + parts['history'] + parts['tool_results'] + parts['user_message']


def test_each_llm_request_stores_its_prompt_breakdown_and_warns_over_budget(monkeypatch, tmp_path):
    attrs, steps = [], []
    monkeypatch.setattr(agent_module.log, 'attrs', lambda **kwargs: attrs.append(kwargs))
    monkeypatch.setattr(agent_module.log, 'step', lambda area, action, **kwargs: steps.append((action, kwargs)))
    monkeypatch.setattr(agent_module, 'ROOT', tmp_path)
    get_settings().agent['prompt_token_budget'] = 10
    quota = SimpleNamespace(reserve=lambda kind: None)
    transport = LoggedTransport(quota, [], history_tokens=lambda: 3)
    transport.inner = httpx.MockTransport(lambda request: httpx.Response(200, json={'choices': [{'message': {'content': 'ok'}}], 'usage': {'prompt_tokens': 5, 'completion_tokens': 1}}))
    body = {'model': 'm', 'messages': [{'role': 'system', 'content': 'You are a bank. ' * 20}, {'role': 'user', 'content': 'Conversation: hi'}], 'tools': [{'function': {'name': 'lookup_rate', 'parameters': {}}}]}
    transport.handle_request(httpx.Request('POST', 'https://api.groq.com/openai/v1/chat/completions', json=body))
    parts = next(item['prompt_tokens'] for item in attrs if 'prompt_tokens' in item)
    assert set(parts) >= {'system', 'tool_schemas', 'history', 'tool_results', 'user_message', 'total'} and parts['history'] == 3 and parts['tool_schemas'] > 0
    assert any(action == 'prompt over budget' and kwargs['level'] == 'WARNING' for action, kwargs in steps)


def test_output_tokens_are_capped_per_call_role():
    caps = get_settings().llm.max_output_tokens
    assert set(caps) >= {'agent', 'answer', 'repair'} and caps['answer'] < caps['agent']


def test_history_keeps_only_the_last_turns_and_never_passages_or_tables(store):
    get_settings().session['history_turns'] = 2
    chat = Chat(store, llm=no_llm())
    session_id = chat.turn('hello')['session_id']
    for text in ['hey', 'good morning', 'thanks', 'bye']:
        chat.turn(text, session_id=session_id)
    history = store.one('sessions', {'session_id': session_id})['history']
    assert len(history) == 4 and [item['content'] for item in history if item['role'] == 'user'] == ['thanks', 'bye']
    get_settings().session['history_reply_chars'] = 40
    text = Chat._history_text(chat, {'reply': 'Your fee is low [1]. ' * 10 + '\n| a | b |\n|---|---|\n| 1 | 2 |\n> quoted passage'})
    assert len(text) <= 40 and '[1]' not in text and '|' not in text and 'quoted' not in text
    assert Chat._history_text(chat, {'reply': '| a | b |\n| 1 | 2 |'}) == MESSAGES['answers']['history_table']


def test_the_agent_prompt_and_tool_descriptions_stay_short(store, verified):
    registry = Registry(verified, store, message='emi')
    messages = Runner(FakeLLM())._messages(verified, registry, 'emi')
    from app.obs import estimate_tokens
    assert estimate_tokens(messages[0]['content']) < 450
    assert all(len(get_settings().conversation['tools'][name]) < 160 for name in registry.tools)


# ---------------------------------------------------------------- 6. no internal wording

def test_failed_tool_call_is_told_in_customer_words(store, verified):
    bad = call('emi_calculator', principal_rupees=1, annual_rate_percent=9, tenure_months=12)
    llm = FakeLLM([bad, 'INVALID_ARGUMENT: the emi_calculator tool call failed. Error code.'])
    result = Chat(store, llm=llm).turn('calculate the emi for me', session_id=verified['session_id'])
    assert result['reply'] == MESSAGES['errors']['INVALID_ARGUMENT']
    for internal in ('INVALID_ARGUMENT', 'emi_calculator', 'tool', 'Error code'):
        assert internal not in result['reply']


def test_search_limit_wording_never_reaches_the_customer():
    cleaned = Runner._guard('Cheque books are valid for three months. The search limit for this question is reached.')
    assert cleaned == 'Cheque books are valid for three months.'
