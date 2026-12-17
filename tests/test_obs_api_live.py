"""Live smoke of the obs API against Atlas. Run scripts/seed_traces.py first, then:
HARBOURLINE_VOICE_LIVE_OBS=1 with ADMIN_TOKEN set (in .env or the shell): pytest tests/test_obs_api_live.py -q
"""

import os
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import obs_api
from app.config import get_settings
from app.ingest.store import close_db
from app.ingest.store import Store
from tests.test_obs_api import PAGES

pytestmark = [pytest.mark.live, pytest.mark.skipif(os.environ.get('HARBOURLINE_VOICE_LIVE_OBS') != '1', reason='Run explicitly with HARBOURLINE_VOICE_LIVE_OBS=1')]


@pytest.fixture
def client():
    token = get_settings().secrets.admin_token
    if not token:
        pytest.skip('ADMIN_TOKEN is not set')
    app = FastAPI()
    app.include_router(obs_api.router)
    yield TestClient(app, headers={'X-Admin-Token': token.get_secret_value()})
    close_db()


def window():
    now = datetime.now(timezone.utc)
    return {'from': (now - timedelta(days=8)).isoformat(), 'to': (now + timedelta(hours=1)).isoformat()}


def test_atlas_answers_every_page_and_paginates(client):
    assert client.get('/api/obs/overview', headers={'X-Admin-Token': 'wrong'}, params=window()).status_code == 401
    for path, keys in PAGES.items():
        response = client.get(path, params=window())
        assert response.status_code == 200, (path, response.text[:200])
        assert set(response.json()) == keys
    store = Store()
    start = datetime.now(timezone.utc) - timedelta(days=8)
    turns = store.count('obs_traces', {'kind': 'turn', 'started_at': {'$gte': start}})
    assert client.get('/api/obs/overview', params=window()).json()['kpis']['turns'] == turns > 0
    seen, cursor = [], None
    while True:
        body = client.get('/api/obs/traces', params={**window(), 'limit': 60, **({'cursor': cursor} if cursor else {})}).json()
        seen += [item['trace_id'] for item in body['items']]
        cursor = body['next_cursor']
        if not cursor:
            break
    assert len(seen) == len(set(seen)) == store.count('obs_traces', {'started_at': {'$gte': start}})
    detail = client.get('/api/obs/traces/' + seen[0]).json()
    assert detail['trace']['trace_id'] == seen[0] and detail['spans']
