"""Provider-free browser fixture: HTTP, sessions, files, flows and logs."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.chat import Chat
from app.config import ROOT, get_settings
from app.llm import FakeLLM
from app.main import create_app
from tests.memory_store import MemoryStore
from fastapi.routing import APIRoute
from pydantic import SecretStr
from app import eval_api, obs_api
from app.reasons import upload_reason
from scripts.seed_eval import make as make_eval
from scripts.seed_traces import Seeder


class BrowserLLM(FakeLLM):
    def chat(self, messages, **kwargs):
        super().chat(messages)
        if messages[-1]['role'] == 'tool':
            if json.loads(messages[-1]['content']).get('data', {}).get('items'):
                return 'The fixture rate is 7.10% [1].\n\n| Tenure | General | Senior | Effective | Product | Segment | Notes |\n|---|---|---|---|---|---|---|\n| 12 months | 7.10% | 7.60% | 2026-10-01 | Fixed deposit | General | Fixture only |'
            return ''
        text = messages[-1]['content'].rsplit('Customer: ', 1)[-1].lower()
        if 'fixture source' in text:
            return {'tool_calls': [{'name': 'search_bank_knowledge', 'arguments': {'query': 'fixture rate'}}]}
        if 'balance' in text:
            return {'tool_calls': [{'name': 'get_balance', 'arguments': {}}]}
        if 'chequebook' in text:
            return {'tool_calls': [{'name': 'chequebook_set_slots', 'arguments': {}}]}
        return 'Hello. How can I help with Harbourline Bank?'


store = MemoryStore()
for name in ('users', 'accounts', 'cards', 'transactions'):
    store.data[name] = json.loads((ROOT / 'seed' / f'{name}.json').read_text())
store.data['documents'].append({'doc_id': 'browser-fixture', 'title': 'Browser fixture rate table'})
store.data['chunks'].append({'chunk_id': 'browser-fixture', 'section_id': 'browser-fixture', 'doc_id': 'browser-fixture', 'namespace': 'bank', 'owner_key': 'bank', 'lifecycle': 'active', 'doc_type': 'rate_card', 'product': 'fixed_deposit', 'text': 'Fixture rate: 12 months, general 7.10%, senior 7.60%, effective 2026-10-01. Fixture only.', 'page': 1, 'version': '1', 'effective_date': '2026-10-01', 'confidence': 1.0, 'embedding': [1.0] + [0.0] * (get_settings().models.embed_dims - 1)})
app = create_app(chat=Chat(store, llm=BrowserLLM(), embeddings=FakeLLM()), checks=False)
# Observability pages read the seed_traces data from the same in-memory store; the token is fixture-only.
get_settings().secrets.admin_token = SecretStr('fixture-token')
seed = Seeder().run()
for name, rows in (('obs_traces', seed.traces), ('obs_spans', seed.spans), ('obs_events', seed.events), ('obs_sessions', seed.sessions), ('obs_config_snapshots', seed.snapshot_docs()), ('obs_documents', seed.documents)):
    store.data[name] = rows
app.dependency_overrides[obs_api.get_store] = lambda: store
# The Evaluation page reads runs, case results, OCR runs and their traces from the same store (scripts/seed_eval.py; the real ones live in the eval database).
for name, rows in make_eval(seed).rows.items():
    store.data[name] = store.data[name] + rows
app.dependency_overrides[eval_api.get_eval_store] = lambda: store


def ready(attachment_id: str):
    store.patch('documents', {'attachment.id': attachment_id}, {'$set': {'attachment.status': 'Ready'}})
    return {'ok': True}


def partial(attachment_id: str):
    """A file read only in part: one failed image read that trying again can fix, one that it cannot."""
    reasons = [upload_reason('vlm_bad_json', 'page 1'), upload_reason('numeric_disagreement', 'page 1, row 2, column 3')]
    store.patch('documents', {'attachment.id': attachment_id}, {'$set': {'attachment.status': 'Partial', 'attachment.status_reason': reasons, 'status_reason': reasons}})
    return {'ok': True}


# Test-only routes precede the static mount; never exported by app.main.
app.router.routes.insert(0, APIRoute('/fixture/ready/{attachment_id}', ready, methods=['POST']))
app.router.routes.insert(0, APIRoute('/fixture/partial/{attachment_id}', partial, methods=['POST']))

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8101, access_log=False)
