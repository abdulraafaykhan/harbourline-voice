"""Customer uploads: the section fallback, their own relevance thresholds, and the Ready/Partial status rules (offline)."""
import io
from datetime import timedelta

import pymupdf
import pytest
from PIL import Image

from app.config import get_settings
from app.ingest.models import utcnow
from app.ingest.parsers import parse_file
from app.ingest.pipeline import Pipeline, image_notes
from app.rag import search_knowledge
from app.uploads import UploadService
from tests.memory_store import MemoryStore
from tests.test_gate1 import FakeEmbeddings

QUESTION = 'What does this document say about customer rights? Specifically, the Right to Privacy'
OWNER, DOC = 'session_a', 'doc_policy'


def section(page, heading, body):
    return {'section_id': f'sec_{page}', 'doc_id': DOC, 'namespace': 'user', 'owner_key': OWNER, 'lifecycle': 'active', 'page_start': page, 'page_end': page,
            'text': f'policy.pdf > policy.pdf > Page {page}\nPage {page} of 7\n\n{heading}\n\n{body}', 'token_count': 0}


def policy_store(scores):
    """A 7-page rights policy as sections; the Right to Privacy is on page 5, and searches return the given (vector, keyword) scores."""
    store = MemoryStore()
    filler = 'The bank explains the customer service terms and the complaint process in plain language. ' * 30
    pages = [(1, 'Customer rights', filler), (2, '2. Right to Transparency, Fair and Honest Dealing', filler), (3, 'Closing an account', filler),
             (4, '3. Right to Suitability', filler), (5, '4. Right to Privacy', 'The bank shall treat all personal information as private and confidential and shall not share it. ' + filler),
             (6, '5. Right to Grievance Redress', filler), (7, 'Raising a complaint', filler)]
    for page, heading, body in pages:
        store.put('sections', {'section_id': f'sec_{page}'}, section(page, heading, body))
    store.put('documents', {'doc_id': DOC}, {'doc_id': DOC, 'title': 'policy.pdf'})
    row = {'chunk_id': 'c5', 'section_id': 'sec_5', 'doc_id': DOC, 'text': 'x', 'page': 5, 'version': '1', 'effective_date': '', 'confidence': 1.0,
           'namespace': 'user', 'owner_key': OWNER, 'lifecycle': 'active', 'expires_at': utcnow() + timedelta(hours=1)}
    store.put('chunks', {'chunk_id': 'c5'}, row)
    vector, keyword = scores
    store.vector_search = lambda name, vec, filters, limit: [{**row, 'vector_score': vector}]
    store.keyword_search = lambda name, text, filters, limit: [{**row, 'keyword_score': keyword}] if keyword else []
    return store


def ask(store, query):
    return search_knowledge(query, namespace='user', owner_key=OWNER, doc_id=DOC, store=store, embeddings=FakeEmbeddings())


@pytest.mark.parametrize('query', [QUESTION, 'Right to Privacy'])
def test_weak_match_falls_back_to_the_best_sections_within_the_token_budget(query):
    found = ask(policy_store((0.40, 0.0)), query)
    items = found['data']['items']
    assert items and items[0]['page'] == 5 and items[0]['label'] == 'your file'
    # Never the whole file, and never more than the retrieved-text budget the bank search uses.
    assert len(items) < 7 and sum(len(item['text']) // 4 for item in items) <= get_settings().retrieval['context_token_budget']
    assert not found['data']['no_good_match']


def test_a_question_that_matches_no_section_gets_nothing_not_the_file():
    found = ask(policy_store((0.40, 0.0)), 'what is the weather in london today')
    assert found['data']['no_good_match'] and found['data']['items'] == []


def test_uploads_have_their_own_thresholds():
    rules = get_settings().retrieval
    between = (rules['upload_min_score'] + rules['min_score']) / 2
    assert rules['upload_min_score'] < between < rules['min_score']
    # The same score is a good match inside the customer's own file and a weak one against the bank documents.
    assert not ask(policy_store((between, 0.0)), QUESTION)['data']['no_good_match']
    bank = policy_store((between, 0.0))
    for table, key in (('chunks', 'chunk_id'), ('sections', 'section_id')):
        for row in bank.data[table]:
            row.update(namespace='bank', owner_key='bank')
    weak = search_knowledge(QUESTION, store=bank, embeddings=FakeEmbeddings())
    assert weak['data']['no_good_match']


# ------------------------------------------------------------------ status rules

def png(width, height):
    buffer = io.BytesIO()
    Image.effect_noise((width, height), 60).convert('RGB').save(buffer, format='PNG')
    return buffer.getvalue()


def make_pdf(path, pages, image=None, icon=None, image_pages=()):
    document = pymupdf.open()
    for number, text in enumerate(pages, 1):
        page = document.new_page()
        if text:
            page.insert_text((40, 60), text)
        if image and number in image_pages:
            page.insert_image(pymupdf.Rect(40, 100, 340, 250), stream=image)
        if icon and text:
            page.insert_image(pymupdf.Rect(400, 20, 420, 40), stream=icon)
    document.save(path)
    document.close()


class Images:
    """Stands in for the image cascade: calls are recorded and results are scripted by page."""

    def __init__(self, flags_by_page=None):
        self.flags_by_page, self.calls = flags_by_page or {}, []

    def extract(self, blob, owner_key, *, mode, budget=None, doc_id=None, filename='', page=1, bbox=None, namespace=None, embedded=False):
        flags = self.flags_by_page.get(page, [])
        self.calls.append({'page': page, 'embedded': embedded})
        unreadable = 'unreadable_image' in flags
        return {'text': get_settings().knowledge['messages']['unreadable'] if unreadable else 'Amount: 1500', 'structured': None, 'method': 'ocr' if unreadable else 'vlm',
                'classification': 'form', 'confidence': 0.5, 'flags': flags, 'needs_review': bool(flags), 'validated': not flags, 'extraction_id': f'ext_{page}', 'cache_hit': False}


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    for module in ('pipeline', 'images', 'embeddings'):
        monkeypatch.setattr(f'app.ingest.{module}.ROOT', tmp_path)
    monkeypatch.setattr('app.uploads.ROOT', tmp_path)
    return tmp_path


def upload(tmp_path, images, pages, **pdf):
    path = tmp_path / 'policy.pdf'
    make_pdf(path, pages, **pdf)
    service = UploadService(MemoryStore(), Pipeline(MemoryStore(), images=images, embeddings=FakeEmbeddings()))
    service.pipeline.store = service.store
    saved = service.save(OWNER, 'policy.pdf', path.read_bytes())
    return service.process(OWNER, saved['id'], defer_embeddings=True), service


TEXT = 'Customer rights policy. The bank shall respect the privacy of every customer.'


def test_born_digital_pages_with_logos_and_icons_never_reach_ocr_or_the_model(sandbox):
    logo, icon = png(400, 300), png(20, 20)
    path = sandbox / 'policy.pdf'
    make_pdf(path, [TEXT] * 3, image=logo, icon=icon, image_pages=(1, 2, 3))
    elements, total, processed = parse_file(path, customer=True)
    assert [element.type for element in elements] == ['text'] * 3 and total == processed == 3   # the repeated letterhead and the tiny icon are dropped
    images = Images()
    card, service = upload(sandbox, images, [TEXT] * 3, image=logo, icon=icon, image_pages=(1, 2, 3))
    assert card['status'] == 'Ready' and card['warnings'] == [] and not images.calls


def test_an_image_problem_never_makes_a_fully_read_document_partial_and_names_the_field(sandbox):
    images = Images({2: ['field_mismatch:amount']})
    card, service = upload(sandbox, images, [TEXT] * 3, image=png(400, 300), image_pages=(2,))
    assert images.calls == [{'page': 2, 'embedded': True}]
    assert card['status'] == 'Ready'
    assert card['warnings'] == ['On page 2, two readings of the amount in an image disagree. Please confirm the value before using it.']
    document = service.store.one('documents', {'owner_key': OWNER})
    assert document['pages_processed'] == document['pages_total'] == 3 and service.store.count('chunks', {'doc_id': document['doc_id']}) >= 3


def test_partial_says_which_pages_could_not_be_read_in_plain_words(sandbox):
    images = Images({3: ['unreadable_image'], 4: ['unreadable_image']})
    card, service = upload(sandbox, images, [TEXT, TEXT, '', ''])
    assert card['status'] == 'Partial' and card['warnings'] == ['2 of 4 pages could not be read.']
    # The "I cannot read this image" placeholder is not document content.
    texts = [chunk['text'] for chunk in service.store.find('chunks', {})]
    assert texts and not any('cannot read this image' in text for text in texts)


def test_notes_name_the_field_or_table_cell_and_never_say_readings_disagree_generically():
    notes = image_notes([{'page': 2, 'reason': 'numeric_disagreement:0:1'}, {'page': 3, 'reason': 'field_mismatch:reference'}, {'page': 3, 'reason': 'truncated'}, {'page': 4, 'reason': 'vlm_page_limit'}])
    assert notes[0] == 'On page 2, the table value in row 1, column 2 could not be confirmed.'
    assert 'reference' in notes[1] and 'cut off' in notes[2]
    # At most max_notes are listed; the rest are counted.
    assert len(notes) == get_settings().knowledge['retrieval']['max_notes'] + 1 and notes[-1] == '1 more image note(s) were not shown.'
    assert 'upload limit' in image_notes([{'page': 4, 'reason': 'vlm_page_limit'}])[0]
    assert not any(note == 'The image readings disagree. Please confirm the value before using it.' for note in notes)
