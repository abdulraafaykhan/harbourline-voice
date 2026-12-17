"""Offline checks for the retrieval gate, the unsupported pre-check, the handoff button and the facts document."""
import json

import pytest

from app.chat import Chat
from app.config import ROOT, get_settings
from app.flows import Flows
from app.ingest.facts import build_facts, ingest_facts
from app.ingest.pipeline import Pipeline
from app.llm import FakeLLM
from app.rag import search_knowledge
from app.session import Sessions
from tests.memory_store import MemoryStore


class FakeEmbeddings:
    def __init__(self):
        self.calls = 0

    def embed(self, texts, **kwargs):
        self.calls += 1
        return [[1.0] + [0.0] * (get_settings().models.embed_dims - 1) for _ in texts]


@pytest.fixture
def store():
    result = MemoryStore()
    for name in ['users', 'accounts', 'cards', 'transactions']:
        result.data[name] = json.loads((ROOT / 'seed' / f'{name}.json').read_text())
    return result


def scored(store, vector, keyword):
    """A store whose searches return the scores seen in the real traces (plain cosine and BM25; the old Atlas numbers converted with 2*x-1)."""
    base = {'chunk_id': 'c1', 'section_id': 's1', 'doc_id': 'd1', 'text': 'Cheque books are available with 20, 40 or 60 leaves.', 'page': 1, 'version': '1',
            'effective_date': '2026-10-01', 'confidence': 1.0, 'namespace': 'bank', 'owner_key': 'bank', 'lifecycle': 'active', 'product': 'debit_card', 'doc_type': 'policy'}
    store.put('chunks', {'chunk_id': 'c1'}, base)
    store.vector_search = lambda name, vec, filters, limit: [{**base, 'vector_score': vector}]
    store.keyword_search = lambda name, text, filters, limit: [{**base, 'keyword_score': keyword}]
    return store


def test_relevance_gate_uses_absolute_scores_on_the_two_failing_questions(store):
    # "how many pages does the chequebook have at maximum": the model guessed product=cheque_book, which matches no chunk.
    found = search_knowledge('maximum pages chequebook', product='cheque_book', store=scored(store, 0.738, 0.55), embeddings=FakeEmbeddings())
    assert found['code'] == 'OK' and not found['data']['no_good_match'] and found['data']['items']
    # "i want to increase the daily limit of my card": the best hit is unrelated, yet it still ranked first.
    for query, vector, keyword in [('increase daily limit', 0.556, 0.54), ('daily limit increase policy', 0.574, 0.83)]:
        missed = search_knowledge(query, product='debit_card', store=scored(store, vector, keyword), embeddings=FakeEmbeddings())
        assert missed['data']['no_good_match'] and missed['data']['items'] == []


def test_empty_library_message_is_user_safe(store):
    result = search_knowledge('anything at all', store=store, embeddings=FakeEmbeddings())
    assert result['code'] == 'NO_DOCUMENTS' and result['display'] == get_settings().messages['tools']['no_documents_bank']
    assert 'processed' not in result['display']


def test_unsupported_precheck_then_handoff_button_without_a_model(store):
    cfg = get_settings()
    llm = FakeLLM()
    chat = Chat(store, llm=llm)
    declined = chat.turn('i want to increase the daily limit of my card')
    assert not llm.calls and declined['tools_called'] == []
    assert declined['reply'] == cfg.unsupported['reply'].format(topic='card limit changes')
    assert declined['actions'] == [{'id': 'handoff', 'label': cfg.contact['handoff_button']}]
    clicked = chat.turn(cfg.contact['handoff_button'], session_id=declined['session_id'], action='handoff')
    request = store.one('requests', {'type': 'handoff'})
    assert not llm.calls and clicked['tools_called'] == ['escalate_to_human']
    assert request['ref_no'] in clicked['reply'] and cfg.contact['phone'] in clicked['reply'] and cfg.contact['email'] in clicked['reply']
    assert any(row['tool'] == 'escalate_to_human' and row['code'] == 'OK' for row in store.data['audit_log'])


def test_precheck_leaves_questions_fraud_and_open_flows_to_the_agent(store):
    llm = FakeLLM(['One.', 'Two.', 'Three.'])
    chat = Chat(store, llm=llm)
    chat.turn('How do I reset my password?')
    assert len(llm.calls) == 1
    chat.turn('my card was stolen, please block it')
    assert len(llm.calls) == 2
    session = Sessions(store).load()
    session['auth'].update(state='VERIFIED', user_id='usr_001', account_id='acc_001')
    Flows(store).set_slots(session, 'chequebook', pages=40)
    Sessions(store).save(session)
    result = chat.turn('change the address', session_id=session['session_id'])
    assert len(llm.calls) == 3 and result['actions'] == []


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    for module in ('pipeline', 'images', 'embeddings', 'facts'):
        monkeypatch.setattr(f'app.ingest.{module}.ROOT', tmp_path)
    return tmp_path


def test_facts_document_is_skipped_when_unchanged_and_replaced_when_changed(store, sandbox):
    embeddings = FakeEmbeddings()
    pipeline = Pipeline(store, embeddings=embeddings)
    first = ingest_facts(pipeline)
    chunks = store.find('chunks', {'doc_id': first['doc_id']})
    assert first['doc_type'] == 'facts' and chunks and any('60' in chunk['text'] and 'leaves' in chunk['text'] for chunk in chunks)
    assert 'delivery' not in build_facts().lower()
    calls = embeddings.calls
    again = ingest_facts(pipeline)
    assert again['skipped'] and again['doc_id'] == first['doc_id'] and embeddings.calls == calls
    get_settings().flows['chequebook']['steps'][0]['options'].append({'value': 80, 'label': '80 pages', 'synonyms': []})
    changed = ingest_facts(pipeline)
    assert not changed.get('skipped') and changed['doc_id'] != first['doc_id']
    assert [row['doc_id'] for row in store.find('documents', {'doc_type': 'facts'})] == [changed['doc_id']]
    assert {chunk['doc_id'] for chunk in store.find('chunks', {})} == {changed['doc_id']}
    assert any('80 pages' in chunk['text'] for chunk in store.find('chunks', {'doc_id': changed['doc_id']}))
