"""Per-turn search cap, passage limits, token budget, minimal repair and the internal-wording guard (offline, FakeLLM)."""
import json

import pytest

from app.agent import Runner
from app.chat import Chat
from app.config import get_settings
from app.llm import FakeLLM
from app.session import Sessions
from app.tools.registry import Registry
from tests.memory_store import MemoryStore
from tests.test_chat_fixes import FakeEmbeddings


def chunk(n, text):
    return {'chunk_id': f'c{n}', 'section_id': f's{n}', 'doc_id': 'd1', 'text': text, 'page': 1, 'version': '1', 'effective_date': '2026-10-01', 'confidence': 1.0,
            'namespace': 'bank', 'owner_key': 'bank', 'lifecycle': 'active', 'product': 'cheque_book', 'doc_type': 'policy'}


@pytest.fixture
def store():
    result = MemoryStore()
    rows = [chunk(1, 'Cheque books are available with 20, 40 or 60 leaves.'), chunk(2, 'Delivery of a normal cheque book takes 30 working days.')]
    for row in rows:
        result.put('chunks', {'chunk_id': row['chunk_id']}, row)
    result.vector_search = lambda name, vec, filters, limit: [{**row, 'vector_score': 0.9} for row in rows]
    result.keyword_search = lambda name, text, filters, limit: [{**row, 'keyword_score': 3.0} for row in rows]
    return result


def search(registry, query):
    return registry.tools['search_bank_knowledge'].invoke({'query': query})


def test_search_cap_repeat_block_and_cross_call_dedupe(store):
    registry = Registry(Sessions(store).load(), store, embeddings=FakeEmbeddings(), message='cheque book')
    messages = get_settings().messages['tools']
    first = search(registry, 'cheque book leaves')
    assert first['code'] == 'OK' and [item['n'] for item in first['data']['items']] == [1, 2]
    repeat = search(registry, 'cheque book leaves please')
    assert repeat['code'] == 'RATE_LIMITED' and repeat['display'] == messages['search_repeat']
    # A different query returning the same passages sends nothing new.
    again = search(registry, 'how long is delivery')
    assert again['code'] == 'OK' and again['data']['items'] == [] and again['display'] == messages['search_seen']
    capped = search(registry, 'something else entirely')
    assert capped['code'] == 'RATE_LIMITED' and capped['display'] == messages['search_limit']
    # A refused search is not "nothing found": it must not trigger the no-match decline.
    assert not Runner._nothing_found(registry)


def test_passage_and_token_limits_trim_then_drop(store):
    rules = get_settings().retrieval
    rules.update(max_passages_per_turn=3, turn_context_tokens=150, min_passage_tokens=50)
    per_token = get_settings().chunking['chars_per_token']
    registry = Registry(Sessions(store).load(), store)
    kept = registry.fit([{'text': text * (400 // len(text))} for text in ('a', 'b', 'c')])
    # 100 tokens fit whole, the next is trimmed to the 50 left, the third has no room.
    assert [len(item['text']) // per_token for item in kept] == [100, 50]
    rules.update(max_passages_per_turn=1, turn_context_tokens=5000)
    assert len(Registry(Sessions(store).load(), store).fit([{'text': 'x'}, {'text': 'y'}])) == 1


def call(name, **arguments):
    return {'tool_calls': [{'name': name, 'arguments': arguments}]}


def test_turn_token_budget_stops_the_next_step_with_the_decline_and_button(store):
    cfg = get_settings()
    script = [call('lookup_rate', product='fixed_deposit'), 'Done.']
    probe = Chat(store, llm=FakeLLM(script))
    assert probe.turn('what is the rate')['reply'] == 'Done.'
    full = probe.runner.budget.spent
    cfg.agent['turn_input_token_budget'] = full - 1
    llm = FakeLLM(script)
    stopped = Chat(store, llm=llm).turn('what is the rate')
    assert stopped['reply'] == cfg.messages['answers']['limit_reached']
    assert len(llm.calls) == 1 and stopped['actions'] == [{'id': 'handoff', 'label': cfg.contact['handoff_button']}]
    cfg.agent['turn_input_token_budget'] = 1
    first_step = FakeLLM(['never sent'])
    assert Chat(store, llm=first_step).turn('what is the rate')['reply'] == cfg.messages['answers']['limit_reached'] and not first_step.calls


def test_repair_sends_only_the_failed_sentence_and_its_passages(store):
    llm = FakeLLM([call('search_bank_knowledge', query='cheque book leaves'), 'Cheque books come in 99 leaves [1].', 'Cheque books come in 60 leaves [1].'])
    result = Chat(store, llm=llm, embeddings=FakeEmbeddings()).turn('how long are cheque books valid')
    assert result['reply'] == 'Cheque books come in 60 leaves [1].'
    prompt = json.dumps(llm.calls[-1]['messages'])
    assert 'Cheque books come in 99 leaves' in prompt and 'available with 20, 40 or 60 leaves' in prompt
    assert 'Delivery of a normal cheque book' not in prompt
    # Sources lists only what the reply cites (two passages were retrieved).
    assert [item['n'] for item in result['citations']] == [1]


def test_unrepairable_answer_declines_without_a_second_call_and_lists_no_sources(store):
    llm = FakeLLM([call('search_bank_knowledge', query='cheque book leaves'), 'Cheque books come in 99 leaves.'])
    result = Chat(store, llm=llm, embeddings=FakeEmbeddings()).turn('how long are cheque books valid')
    # Not a bare decline any more: the passages are shown under the reason-specific preface, and no Sources line is listed.
    assert result['reply'].startswith(get_settings().messages['answers']['show_sources']['number_bank'])
    assert 'available with 20, 40 or 60 leaves' in result['reply'] and result['citations'] == [] and result['actions']
    assert len(llm.calls) == 2


def test_guard_removes_internal_tool_wording_from_the_final_reply(store):
    assert Runner._guard('No processed documents are available.') is None
    assert Runner._guard('Cheques come in 20 pages [1]. NO_DOCUMENTS here.\n| a | b |') == 'Cheques come in 20 pages [1].\n| a | b |'
    result = Chat(store, llm=FakeLLM(['Sorry about that. No processed documents are available.'])).turn('tell me something')
    assert result['reply'] == 'Sorry about that.' and result['citations'] == []
    only = Chat(store, llm=FakeLLM(['No processed documents are available.'])).turn('tell me something else')
    assert only['reply'] == get_settings().messages['answers']['not_found'] and only['actions']
