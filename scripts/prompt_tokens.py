"""Estimated model input tokens (chars per token, like the observability breakdown) for five sample questions. Offline: no provider, no database.

Run: .venv\\Scripts\\python.exe scripts\\prompt_tokens.py
Each question goes through the real router; a path that makes no model call costs 0. The agent path adds its tool schemas and a second request that carries the tool result.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from app.agent import LoggedTransport, prompt_breakdown
from app.chat import Chat
from app.config import ROOT, get_settings
from app.llm import FakeLLM
from app.obs import estimate_tokens
from app.session import Sessions
from app.tools.registry import Registry
from tests.memory_store import MemoryStore

PASSAGE = 'Savings account FAQ > NEFT > Page 2\nNEFT transfers are free for online banking customers. Branch NEFT up to Rs 10,000 costs Rs 2.50, above that Rs 5. NEFT runs 24x7 on all days. '
EXTRACTION = 'Screenshot.png > Screenshot.png > Page 1\nReference: NXTXN-784219\nAccount: XXXX XXXX 4832\nDate: 14 October 2026\nName: Aarav Mehta\nAmount: INR 25,750.00\nStatus: SUCCESSFUL'
# (label, question, verified, has upload, scripted tool call for the agent path, its result text)
SAMPLES = [
    ('public question (NEFT charges)', 'what are the NEFT charges?', False, False, None, ''),
    ('my balance', 'show my balance', True, False, None, ''),
    ('FD rate for 12 months', 'what is the FD interest rate for 12 months', False, False, {'name': 'lookup_rate', 'arguments': {'product': 'fixed_deposit', 'tenure_months': 12}}, '{"rate_percent": "7.10", "effective_date": "2026-10-01"}'),
    ('EMI calculation', 'EMI for 5 lakh at 9% for 3 years', False, False, {'name': 'emi_calculator', 'arguments': {'principal_rupees': 500000, 'annual_rate_percent': 9, 'tenure_months': 36}}, 'EMI: 15,900; interest: 72,400; total: 572,400'),
    ('upload as a table', 'please give me the info in this image in a tabular format', True, True, None, ''),
]


class Recorder(FakeLLM):
    def __init__(self, replies):
        super().__init__(replies)
        self.sizes = []

    def chat(self, messages, purpose='answer'):
        self.sizes.append(estimate_tokens(json.dumps(messages, ensure_ascii=False, default=str)))
        return super().chat(messages, purpose)


def tool_tokens(registry) -> int:
    schemas = {tool.name: tool.args_schema.model_json_schema() for tool in registry.list()}
    transport = LoggedTransport(None, [], schemas=schemas)
    transport.inner.close()
    tools = [{'type': 'function', 'function': {'name': tool.name, 'description': tool.description, 'parameters': tool.args_schema.model_json_schema()}} for tool in registry.list()]
    body, _ = transport.prepare(httpx.Request('POST', 'https://x', json={'model': 'm', 'messages': [{'role': 'user', 'content': 'x'}], 'tools': tools}))
    return prompt_breakdown([], body['tools'])['tool_schemas']


def measure(label, question, verified, upload, call, result):
    store = MemoryStore()
    for name in ['users', 'accounts', 'cards', 'transactions']:
        for row in json.loads((ROOT / 'seed' / f'{name}.json').read_text()):
            store.data[name].append(row)
    session = Sessions(store).load()
    if verified:
        session['auth'].update(state='VERIFIED', user_id='usr_001', account_id='acc_001')
        Sessions(store).save(session)
    if upload:
        store.data['documents'].append({'doc_id': 'doc_x', 'owner_key': session['session_id'], 'namespace': 'user', 'filename': 'Screenshot.png', 'attachment': {'id': 'a', 'status': 'Ready'},
                                        'created_at': session['expires_at'], 'expires_at': session['expires_at']})
        store.data['sections'].append({'section_id': 's', 'doc_id': 'doc_x', 'owner_key': session['session_id'], 'page_start': 1, 'text': EXTRACTION})
    chunks = [{'chunk_id': f'c{n}', 'section_id': f's{n}', 'doc_id': 'd', 'text': PASSAGE + f'Part {n}.', 'page': 2, 'version': '1', 'effective_date': '2026-10-01', 'confidence': 1.0, 'namespace': 'bank', 'owner_key': 'bank', 'lifecycle': 'active'} for n in range(3)]
    store.vector_search = lambda name, vector, filters, limit: [{**row, 'vector_score': 0.9} for row in chunks]; store.keyword_search = lambda name, text, filters, limit: [{**row, 'keyword_score': 3.0} for row in chunks]
    for row in chunks:
        store.put('chunks', {'chunk_id': row['chunk_id']}, row)
    replies = [{'tool_calls': [call]}, 'Done.'] if call else ['Done [1].']
    llm = Recorder(replies)

    class Embeddings:
        def embed(self, texts, **kwargs):
            return [[1.0] for _ in texts]
    Chat(store, llm=llm, embeddings=Embeddings()).turn(question, session_id=session['session_id'])
    if not llm.sizes:
        return 0, 'code only'
    if not call:
        return sum(llm.sizes), 'knowledge: 1 call, no tools'
    registry = Registry(session, store, message=question)
    schemas = tool_tokens(registry)
    return sum(size + schemas for size in llm.sizes) + estimate_tokens(result), f'agent: {len(llm.sizes)} calls with tool schemas'


if __name__ == '__main__':
    get_settings().router['knowledge_path'] = 'rag_first'
    print(f"{'question':36} {'path':38} {'tokens':>7}")
    for sample in SAMPLES:
        tokens, path = measure(*sample)
        print(f'{sample[0]:36} {path:38} {tokens:>7}')
