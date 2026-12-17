"""Three findings of the eval run: a rate lookup never ignores a named tenure or segment, a summary of a customer's file reads its own sections in order,
and a file with no readable text gets a reason code. Offline: in-memory store and FakeLLM."""
from datetime import timedelta

import pytest

from app import obs_queries
from app.chat import Chat
from app.config import get_settings
from app.ingest.models import utcnow
from app.llm import FakeLLM
from app.log import log
from app.rag import lookup_rate, named_dims, rate_stated
from app.tools.registry import Registry
from tests.test_chat_fixes import FakeEmbeddings
from tests.test_gate2 import call, store, verified  # noqa: F401  (shared fixtures)


def rate_row(product, months, segment, rate, *, date="2026-10-01"):
    dims = {key: value for key, value in (("tenure_months", months), ("segment", segment)) if value is not None}
    return {"row_id": f"{product}_{months}_{segment}", "namespace": "bank", "owner_key": "bank", "lifecycle": "active", "product": product, "dims": dims, "values": {"rate_percent": rate},
            "raw": {}, "effective_date": date, "needs_review": False, "source": {"doc_id": "d1", "page": 1}}


@pytest.fixture
def rates(store):
    for row in [rate_row("fixed_deposit", 12, "general", "7.10"), rate_row("fixed_deposit", 12, "senior_citizen", "7.60"), rate_row("fixed_deposit", 24, "general", "7.25"),
                rate_row("home_loan", 240, "general", "8.50")]:
        store.data["rate_rows"].append(row)
    return store


# ---------------------------------------------------------------- 1. rates: never ignore a named tenure or segment

@pytest.mark.parametrize("text,expected", [
    ("what is the interest rate on a 15 year home loan", {"tenure_months": 180}),
    ("what is the FD rate for 12 months for a senior citizen", {"tenure_months": 12, "segment": "senior_citizen"}),
    ("rate for a 5-year deposit", {"tenure_months": 60}),
    ("rate for 2 yrs, staff", {"tenure_months": 24, "segment": "staff"}),
    ("what is the fixed deposit rate", {}),
    ("home loan interest for nri customers", {"segment": "nri"}),
])
def test_the_tenure_and_segment_a_customer_names_are_read_by_code(text, expected):
    assert named_dims(text) == expected


def test_a_tenure_the_table_does_not_list_says_which_tenures_are_listed(rates):
    result = lookup_rate("home_loan", tenure_months=180, store=rates)
    assert result["code"] == "NOT_FOUND" and result["data"] == {"not_listed": "tenure", "listed_tenure_months": [240]}
    assert result["display"] == "Home loan rates are listed for 20 years, not for 15 years."
    assert lookup_rate("fixed_deposit", tenure_months=36, store=rates)["display"] == "Fixed deposit rates are listed for 12 months and 24 months, not for 3 years."


def test_a_segment_the_table_does_not_list_for_that_tenure_says_which_are_listed(rates):
    result = lookup_rate("fixed_deposit", tenure_months=12, segment="staff", store=rates)
    assert result["code"] == "NOT_FOUND" and result["data"]["not_listed"] == "segment" and result["data"]["listed_segments"] == ["general", "senior_citizen"]
    assert result["display"] == "Fixed deposit rates for 12 months are listed for the general and senior citizen segment, not for the staff segment."
    assert lookup_rate("fixed_deposit", tenure_months=24, segment="senior_citizen", store=rates)["data"]["listed_segments"] == ["general"]


def test_the_twelve_month_fixed_deposit_cases_keep_working_and_state_the_row_they_used(rates):
    general = lookup_rate("fixed_deposit", tenure_months=12, segment="general", store=rates)
    senior = lookup_rate("fixed_deposit", tenure_months=12, segment="senior_citizen", store=rates)
    assert general["code"] == senior["code"] == "OK" and general["data"]["rate"]["rate_percent"] == "7.10" and senior["data"]["rate"]["rate_percent"] == "7.60"
    assert general["display"] == "Fixed deposit, 12 months, general segment: 7.10% (effective 2026-10-01)."
    assert senior["display"] == "Fixed deposit, 12 months, senior citizen segment: 7.60% (effective 2026-10-01)."
    assert lookup_rate("fixed_deposit", store=rates)["code"] == "NEEDS_MORE_INFO"                      # a missing segment is still asked for
    missing = lookup_rate("fixed_deposit", tenure_months=12, store=rates)["data"]
    assert missing["missing"] == ["segment"] and missing["listing"] == "Fixed deposit, 12 months: general 7.10%, senior citizen 7.60% (effective 2026-10-01)."
    assert lookup_rate("home_loan", store=rates)["display"] == "Home loan, 20 years, general segment: 8.50% (effective 2026-10-01)."


def test_the_customers_words_win_over_the_arguments_the_model_sent(rates, verified):
    def ask(message, **arguments):
        return Registry(verified, rates, message=message).tools["lookup_rate"].invoke(arguments)

    assert ask("what is the interest rate on a 15 year home loan", product="home_loan")["data"]["not_listed"] == "tenure"
    assert ask("what is the interest rate on a 15 year home loan", product="home_loan", tenure_months=240)["code"] == "NOT_FOUND"
    senior = ask("fixed deposit rate for 12 months for a senior citizen", product="fixed_deposit", tenure_months=12, segment="general")
    assert senior["data"]["rate"]["rate_percent"] == "7.60"
    # Nothing named: the model's own arguments stand.
    assert ask("what is the fixed deposit rate", product="fixed_deposit", tenure_months=12, segment="general")["data"]["rate"]["rate_percent"] == "7.10"


def test_a_home_loan_for_15_years_gets_the_listed_tenures_and_the_handoff_button_not_another_rows_rate(rates):
    llm = FakeLLM([call("lookup_rate", product="home_loan"), "The interest rate for a home loan is 8.50% for the general segment."])
    result = Chat(rates, llm=llm).turn("what is the interest rate on a 15 year home loan")
    cfg = get_settings()
    assert result["reply"] == "Home loan rates are listed for 20 years, not for 15 years." and "8.50" not in result["reply"]
    assert result["actions"] == [{"id": "handoff", "label": cfg.contact["handoff_button"]}] and "lookup_rate" in result["tools_called"] and result["citations"] == []


def test_the_reason_for_an_unlisted_rate_is_recorded_and_explained(rates):
    with log.request("chat") as state:
        Chat(rates, llm=FakeLLM([call("lookup_rate", product="home_loan"), "x"])).turn("what is the interest rate on a 15 year home loan")
    assert "rate_not_listed" in state["obs"]["reason_codes"]
    item, = obs_queries.why({"outcome": "declined", "reasons": [{"code": "rate_not_listed"}]}, [])["items"]
    assert item["sentence"] == get_settings().reasons["turn_reasons"]["rate_not_listed"]["sentence"] != "rate_not_listed"


@pytest.mark.parametrize("message,arguments,reply,must_state", [
    ("what is the fixed deposit rate for 12 months for a senior citizen", {"product": "fixed_deposit", "tenure_months": 12}, "The rate is 7.60%.", ["12 months", "senior citizen segment", "7.60%"]),
    ("what is the fixed deposit rate for 12 months for general customers", {"product": "fixed_deposit", "tenure_months": 12, "segment": "general"}, "It is 7.10%.", ["12 months", "general segment", "7.10%"]),
    ("what is the home loan interest rate", {"product": "home_loan"}, "The home loan rate is 8.50%.", ["20 years", "general segment", "8.50%"]),
])
def test_every_rate_answer_states_the_tenure_and_segment_it_used(rates, message, arguments, reply, must_state):
    result = Chat(rates, llm=FakeLLM([call("lookup_rate", **arguments), reply])).turn(message)
    assert all(text in result["reply"] for text in must_state) and result["actions"] == []


def test_a_reply_that_already_states_them_is_not_repeated_and_a_missing_segment_is_still_asked_for(rates):
    said = "The 12-month rate for the general segment is 7.10%."
    result = Chat(rates, llm=FakeLLM([call("lookup_rate", product="fixed_deposit", tenure_months=12, segment="general"), said])).turn("what is the fixed deposit rate for 12 months general")
    assert result["reply"] == said
    # No segment named: code lists every segment's rate (no model call); with no tenure either, the agent asks.
    llm = FakeLLM(["Which tenure do you mean?"])
    listed = Chat(rates, llm=llm).turn("what is the fixed deposit rate for 12 months")
    assert listed["reply"] == "Fixed deposit, 12 months: general 7.10%, senior citizen 7.60% (effective 2026-10-01)." and not llm.calls
    asked = Chat(rates, llm=llm).turn("what is the fixed deposit rate")
    assert asked["reply"].startswith("Which tenure do you mean?") and len(llm.calls) == 1


@pytest.mark.parametrize("reply,dims,stated", [
    ("The 12 months rate is 7.10% for the general segment", {"tenure_months": 12, "segment": "general"}, True),
    ("12-month deposits for senior citizens earn 7.60%", {"tenure_months": 12, "segment": "senior_citizen"}, True),
    ("A 20 year home loan, general customers: 8.50%", {"tenure_months": 240, "segment": "general"}, True),
    ("The rate is 7.10%", {"tenure_months": 12, "segment": "general"}, False),
    ("The 12 months rate is 7.10%", {"tenure_months": 12, "segment": "general"}, False),
    ("For general customers it is 7.10%", {"tenure_months": 12, "segment": "general"}, False),
    ("Savings pay 3.5%", {}, True),
])
def test_rate_stated_looks_for_the_tenure_and_the_segment(reply, dims, stated):
    assert rate_stated(reply, dims) is stated


# ---------------------------------------------------------------- 2. a summary of the customer's own file

SUMMARY = "Section text topic summary overview."        # made of the file's own words (section, text, topic)
POLICY = ["Policy > Policy > Page %d\n" % page + ("Section %d text about topic %d. " % (page, page)) * 120 for page in range(1, 6)]


def own_file(store, session, texts, *, name="policy.pdf", status="Ready"):
    store.data["documents"].append({"doc_id": "doc_1", "owner_key": session["session_id"], "namespace": "user", "filename": name, "processing_state": "ready", "attachment": {"id": "att_1", "status": status},
                                    "warnings": [], "created_at": utcnow(), "expires_at": utcnow() + timedelta(hours=1)})
    for number, text in enumerate(texts, 1):
        store.data["sections"].append({"section_id": f"sec_{number}", "doc_id": "doc_1", "owner_key": session["session_id"], "namespace": "user", "lifecycle": "active", "page_start": number, "text": text})
        store.data["chunks"].append({"chunk_id": f"chk_{number}", "section_id": f"sec_{number}", "doc_id": "doc_1", "owner_key": session["session_id"], "namespace": "user", "lifecycle": "active", "page": number,
                                     "version": "1", "effective_date": "", "confidence": 1.0, "needs_review": False, "expires_at": utcnow() + timedelta(hours=1), "text": text})


def forbid_search(store):
    def refuse(*args):
        raise AssertionError("a summary must not search")
    store.vector_search = store.keyword_search = refuse


def test_a_summary_of_a_large_file_sends_its_own_sections_in_order_without_any_search(store, verified):
    own_file(store, verified, POLICY)
    forbid_search(store)
    llm = FakeLLM([SUMMARY])
    result = Chat(store, llm=llm).turn("summarize this document", session_id=verified["session_id"])
    prompt = llm.calls[0]["messages"][0]["content"]
    positions = [prompt.find(f"Section {number} text") for number in (1, 2)]
    # Section 1 comes before section 2; the text is cut to the context budget, so the last sections are not sent.
    assert result["reply"].startswith(SUMMARY) and "(Summary of policy.pdf, pages 1 to" in result["reply"] and -1 not in positions and positions[0] < positions[1] and "Section 5 text" not in prompt
    assert len(llm.calls) == 1 and "bank's documents" not in result["reply"]


@pytest.mark.parametrize("text", ["summarize this document", "give me a summary of this file", "an overview of the attached file please", "what are the main points of this document"])
def test_summary_wording_is_read_by_code_and_a_summary_is_never_rendered_as_a_table(store, verified, text):
    own_file(store, verified, POLICY)
    forbid_search(store)
    llm = FakeLLM([SUMMARY])
    reply = Chat(store, llm=llm).turn(text, session_id=verified["session_id"])["reply"]
    assert reply.startswith(SUMMARY) and "Summary of policy.pdf" in reply and len(llm.calls) == 1


def test_the_summary_text_is_cut_to_the_context_budget_in_page_order(store, verified):
    from app import upload_view
    own_file(store, verified, POLICY)
    rows = upload_view.sections(store, {"doc_id": "doc_1", "owner_key": verified["session_id"]})
    items = upload_view.summary_items(rows, {"doc_id": "doc_1", "filename": "policy.pdf"})
    assert [item["page"] for item in items] == sorted(item["page"] for item in items) and items[0]["page"] == 1
    assert sum(len(item["body"]) for item in items) // get_settings().chunking["chars_per_token"] <= get_settings().retrieval["context_token_budget"] + 20 and all(item["label"] == "your file" for item in items)


def test_a_question_that_is_not_a_summary_still_searches_a_large_file(store, verified):
    own_file(store, verified, POLICY)
    searched = []
    store.vector_search = lambda name, vec, filters, limit: searched.append(name) or []; store.keyword_search = lambda name, text, filters, limit: []
    Chat(store, llm=FakeLLM(["x"]), embeddings=FakeEmbeddings()).turn("what does this document say about topic 3", session_id=verified["session_id"])
    assert searched


@pytest.mark.parametrize("model_reply", ["NO_ANSWER", "I used search_my_documents and the tool result says [SOURCE 1]."])
def test_a_decline_about_the_customers_file_never_says_the_banks_documents(store, verified, model_reply):
    own_file(store, verified, POLICY)
    forbid_search(store)
    result = Chat(store, llm=FakeLLM([model_reply])).turn("summarize this document", session_id=verified["session_id"])
    cfg = get_settings()
    assert result["reply"] == cfg.messages["answers"]["not_found_own"] and "bank's documents" not in result["reply"] and "your uploaded file" in result["reply"]


def test_a_failed_number_check_about_the_customers_file_says_your_file(store, verified):
    own_file(store, verified, ["Policy > Policy > Page 1\nThe fee is 150 rupees."], name="fees.pdf")
    forbid_search(store)
    llm = FakeLLM(["The fee is 999 rupees.", "NO_ANSWER"])
    result = Chat(store, llm=llm).turn("summarize this document", session_id=verified["session_id"])
    assert "bank's documents" not in result["reply"] and "our documents" not in result["reply"]


# ---------------------------------------------------------------- 3. a file with no readable text gets a reason code

@pytest.mark.parametrize("text", ["what is in this image", "is this a valid payment slip"])
def test_a_file_with_no_readable_text_says_so_and_records_unreadable_image(store, verified, text):
    own_file(store, verified, [], name="blank_image.png")
    llm = FakeLLM(["the model must not be asked"])
    with log.request("chat") as state:
        result = Chat(store, llm=llm).turn(text + " in this file", session_id=verified["session_id"])
    assert result["reply"] == get_settings().messages["file_view"]["empty"] and not llm.calls
    assert "unreadable_image" in state["obs"]["reason_codes"] and state["obs"]["outcome"] == "code_only"
    assert result["reply"].startswith("I couldn't read any text in that file")


def test_a_file_with_text_does_not_get_the_unreadable_reason(store, verified):
    own_file(store, verified, ["Slip > Slip > Page 1\nReference: NXTXN-784219"], name="slip.png")
    with log.request("chat") as state:
        Chat(store, llm=FakeLLM(["x"])).turn("what is in this image", session_id=verified["session_id"])
    assert "unreadable_image" not in state["obs"].get("reason_codes", [])


def test_the_why_panel_explains_the_unreadable_file_in_plain_words():
    item, = obs_queries.why({"outcome": "code_only", "reasons": [{"code": "unreadable_image"}]}, [])["items"]
    assert item["code"] == "unreadable_image" and item["sentence"] == get_settings().reasons["turn_reasons"]["unreadable_image"]["sentence"] and item["sentence"] != "unreadable_image"
