"""Answers about the customer's own file are grounded like answers from the bank's documents, and a question about a topic the file never mentions is
declined in code. Uses the real text of eval/files/customer-rights-policy.pdf; no model call except where an answer is expected."""
import pytest

from app import obs_queries, upload_view
from app.agent import Runner
from app.chat import Chat
from app.config import ROOT, get_settings
from app.llm import FakeLLM
from app.log import log
from app.names import missing_terms, question_terms
from app.rag import _best_sections
from app.verify import check
from tests.test_gate1 import FakeEmbeddings
from tests.test_gate2 import store, verified  # noqa: F401  (shared fixtures)
from tests.test_rate_and_upload_fixes import own_file

NAME = "customer-rights-policy.pdf"
MORTGAGE = "what does this document say about mortgage rates"
PRIVACY = "What does this document say about customer rights? Specifically, the Right to Privacy"


def pdf_sections() -> list[str]:
    import pymupdf
    with pymupdf.open(ROOT / "eval/files" / NAME) as pdf:
        return [f"{NAME} > Page {number}\n{page.get_text()}" for number, page in enumerate(pdf, 1)]


@pytest.fixture
def policy(store, verified):
    """The PDF as the app stores it (one section per page). Search finds nothing, as on the eval database (no vector index, weak keyword score)."""
    own_file(store, verified, pdf_sections(), name=NAME)
    store.vector_search = lambda name, vec, filters, limit: []; store.keyword_search = lambda name, text, filters, limit: []
    return verified


def ask(store, session, question, *replies):
    llm = FakeLLM(list(replies) or ["the model must not be asked"])
    with log.request("chat") as state:
        result = Chat(store, llm=llm, embeddings=FakeEmbeddings()).turn(question, session_id=session["session_id"])
    return result, llm, state


# ---------------------------------------------------------------- what let the weak match through

def test_the_pdf_never_mentions_mortgages_but_the_section_fallback_still_returns_sections_for_the_word_rates(store, policy):
    filters = {"namespace": "user", "owner_key": policy["session_id"], "lifecycle": "active", "doc_id": "doc_1"}
    found = _best_sections(store, filters, MORTGAGE, 5)
    assert found and not any("mortgage" in item["text"].lower() for item in found)                 # a match on "rates" alone
    assert any("interest rates" in item["text"].lower() for item in found)
    assert upload_view.missing_topic(MORTGAGE, found) == ["mortgage"]                                 # the word the question is about is in none of them


# ---------------------------------------------------------------- UP-05: the topic check declines in code

def test_a_question_about_mortgages_is_declined_in_code_naming_the_file_and_offering_a_person(store, policy):
    result, llm, state = ask(store, policy, MORTGAGE)
    cfg = get_settings()
    assert result["reply"] == f"I couldn't find that in your file ({NAME}). Would you like me to connect you with our team?"
    assert not llm.calls and "bank's documents" not in result["reply"] and "mortgage interest" not in result["reply"]
    assert result["actions"] == [{"id": "handoff", "label": cfg.contact["handoff_button"]}] and result["citations"] == [] and result["tools_called"] == ["search_my_documents"]
    assert "topic_not_in_file" in state["obs"]["reason_codes"] and state["obs"]["outcome"] == "declined"


@pytest.mark.parametrize("question", ["what does this document say about mortgage rates", "does this file mention car loans", "what does this document say about home loan eligibility",
                                      "what is the cryptocurrency policy in this file", "what does this document say about the 15 year tenure"])
def test_every_topic_the_file_lacks_is_declined_without_a_model_call(store, policy, question):
    result, llm, _ = ask(store, policy, question)
    # Either the search found no passage at all ("your uploaded file") or the topic check found the word missing ("your file (name)"): both in code, both about the file.
    assert result["reply"].startswith("I couldn't find that in your") and "bank's documents" not in result["reply"] and not llm.calls and result["actions"]


def test_the_why_panel_explains_the_topic_decline():
    item, = obs_queries.why({"outcome": "declined", "reasons": [{"code": "topic_not_in_file"}]}, [])["items"]
    assert item["sentence"] == get_settings().reasons["turn_reasons"]["topic_not_in_file"]["sentence"] != "topic_not_in_file"


# ---------------------------------------------------------------- UP-04 keeps working

def test_the_right_to_privacy_question_is_still_answered_from_the_cited_passage(store, policy):
    result, llm, state = ask(store, policy, PRIVACY, "Your personal information must be kept confidential unless you consent or the law requires disclosure [1].")
    assert len(llm.calls) == 1 and result["reply"].endswith("[1].") and "couldn't find" not in result["reply"] and result["actions"] == []
    assert "topic_not_in_file" not in state["obs"].get("reason_codes", [])
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "privacy" in prompt.lower() and "Cite each fact with its [n]" in prompt


def test_the_privacy_question_names_only_words_the_pdf_holds():
    text = "\n".join(pdf_sections())
    ignored = {*get_settings().knowledge["retrieval"]["stopwords"], *get_settings().router["upload"]["topic_ignored_words"], *get_settings().verify["show_sources_generic_words"]}
    terms = question_terms(PRIVACY, ignored)
    assert terms == ["customer", "privacy"] and missing_terms(terms, text, get_settings().knowledge["retrieval"]["query_synonyms"]) == []
    assert missing_terms(question_terms(MORTGAGE, ignored), text, get_settings().knowledge["retrieval"]["query_synonyms"]) == ["mortgage"]


# ---------------------------------------------------------------- the answer must be tied to a passage the answer cites

def small_file(store, session):
    own_file(store, session, ["notes.pdf > Page 1\nRight to Privacy: personal information is kept confidential.", "notes.pdf > Page 2\nFees: charges are listed on the notice board."], name="notes.pdf")
    store.vector_search = lambda name, vec, filters, limit: []; store.keyword_search = lambda name, text, filters, limit: []


def test_an_answer_that_cites_a_passage_without_the_topic_is_replaced_in_code(store, verified):
    small_file(store, verified)
    result, llm, state = ask(store, verified, "what does this file say about privacy", "Fees are on the notice board [2].")
    assert len(llm.calls) == 1 and result["reply"] == "I couldn't find that in your file (notes.pdf). Would you like me to connect you with our team?" and result["actions"]
    assert "topic_not_in_file" in state["obs"]["reason_codes"]
    good, _, _ = ask(store, verified, "what does this file say about privacy", "Personal information is kept confidential [1].")
    assert good["reply"] == "Personal information is kept confidential [1]." and good["actions"] == []


def test_a_synonym_counts_as_the_topic_but_an_unrelated_word_does_not(store, verified):
    small_file(store, verified)
    fees, llm, _ = ask(store, verified, "what does this file say about fees", "Charges are listed on the notice board [2].")
    assert fees["reply"] == "Charges are listed on the notice board [2]." and len(llm.calls) == 1
    refused, llm, _ = ask(store, verified, "what does this file say about insurance", "unused")
    assert refused["reply"].startswith("I couldn't find that in your file") and not llm.calls


def test_an_own_file_answer_with_no_citation_fails_the_check_like_a_bank_answer(store, verified):
    small_file(store, verified)
    result, llm, state = ask(store, verified, "what does this file say about privacy", "Personal information is kept confidential.")
    assert result["reply"].startswith(get_settings().messages["answers"]["show_sources"]["citation_own"]) and "bank's documents" not in result["reply"]
    assert result["actions"] and len(llm.calls) == 1
    assert "citation_check_failed" in state["obs"]["reason_codes"]


def test_the_citation_check_now_asks_for_a_citation_on_own_passages_and_keeps_its_exemptions():
    own = [("search_my_documents", {"data": {"items": [{"n": 1, "label": "your file", "text": "Confidential."}]}})]
    bank = [("search_bank_knowledge", {"data": {"items": [{"n": 1, "label": "bank", "text": "Confidential."}]}})]
    for results in (own, bank):
        assert check("Kept confidential.", results)[1]["missing_citation"] is True
        assert check("Kept confidential [1].", results)[0] is True
        assert check("Kept confidential [2].", results)[1]["citations"] == ["2"]
    assert check(get_settings().messages["answers"]["not_found_own"], own)[0] is True                  # a configured decline needs none
    assert check("Hello.", [])[0] is True                                                                 # no passages at all: nothing to cite


@pytest.mark.parametrize("reply,expected", [("I couldn't read that.", False), ("The reference is NXTXN-784219 [1].", True)])
def test_a_slip_answer_passes_when_it_cites_and_the_run_together_words_of_the_ocr_text_still_hold_the_topic(store, verified, reply, expected):
    own_file(store, verified, ["slip.png > Page 1\nTransactionReference:NXTXN-784219\nAmount:INR 25,750.00\nTransactionType:NEFTTransfer"], name="slip_demo.png")
    result, llm, _ = ask(store, verified, "what is the transaction reference on this slip", reply)
    assert (result["reply"] == reply) is expected and len(llm.calls) == 1 and "couldn't find that in your file" not in result["reply"]


def test_a_summary_has_no_topic_to_miss_and_a_decline_about_the_file_names_it(store, verified):
    own_file(store, verified, ["notes.pdf > Page 1\nRight to Privacy: personal information is kept confidential."], name="notes.pdf")
    assert upload_view.missing_topic("summarize this document", [{"text": "unrelated", "body": "unrelated"}]) == []
    result, llm, _ = ask(store, verified, "summarize this document", "Personal information is kept confidential under the Right to Privacy.")
    assert result["reply"].startswith("Personal information is kept confidential") and "(Summary of notes.pdf, page 1.)" in result["reply"] and len(llm.calls) == 1


def test_missing_terms_reads_run_together_words_synonyms_numbers_and_typos():
    groups = get_settings().knowledge["retrieval"]["query_synonyms"]
    assert missing_terms(["transaction", "reference"], "TransactionReference:NXTXN-784219", groups) == []
    assert missing_terms(["fee"], "Charges are listed", groups) == [] and missing_terms(["insurance"], "Charges are listed", groups) == ["insurance"]
    assert missing_terms(["15", "year"], "a 20 year tenure", groups) == ["15"]
    assert missing_terms(["confidential"], "kept confidentail", groups) == [] and missing_terms(["rate"], "integrate", groups) == ["rate"]


def test_the_upload_prompt_asks_for_citations_and_keeps_the_own_file_wording():
    prompt = (ROOT / "prompts/upload_answer.txt").read_text(encoding="utf-8")
    assert "Cite each fact with its [n]" in prompt and 'Say "your file", never "our documents"' in prompt


def test_the_decline_with_a_file_name_comes_from_config_and_other_declines_are_unchanged():
    runner = Runner(FakeLLM(["x"]))
    own = runner._decline("not_in_file", name="a.pdf")
    assert own["reply"] == "I couldn't find that in your file (a.pdf). Would you like me to connect you with our team?" and own["offer_handoff"] and own["reason"] == "not_in_file"
    assert runner._decline("not_found")["reply"] == get_settings().messages["answers"]["not_found"]
