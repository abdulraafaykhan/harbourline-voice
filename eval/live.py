"""The real pipeline: the app's own HTTP routes (session, upload, chat) called in-process on the eval_ collections.

Same code path as the browser: cookies, tab ownership, login by mobile + account + OTP, upload processing, request logging.
Only the collection names differ (eval_ prefix). Imports of the app are lazy because they load the model libraries.
"""
import json
import mimetypes
from datetime import timedelta
from time import monotonic, perf_counter, sleep
from uuid import uuid4

import yaml

from eval import evidence
from eval.checks import Observed, Person, TurnRecord
from eval.config import EVAL_PREFIX, ROOT, EvalConfig
from eval.runner import EvalError, assert_eval_prefix

FILES = ROOT / "eval/files"
# Collections whose rows belong to a chat, wiped at the start of a run. Bank documents live in the same collections and are kept.
RESET_ALL = ["users", "accounts", "cards", "transactions", "requests", "sessions", "pending_actions", "audit_log"]
RESET_USER_CONTENT = ["documents", "sections", "chunks", "rate_rows", "rate_tables", "extractions"]
USER_ROWS = {"$or": [{"namespace": "user"}, {"owner_key": {"$exists": True, "$ne": "bank"}}]}
TRACE_KEYS = ["trace_id", "outcome", "intent", "route", "reason_codes", "models_used", "tokens_in", "tokens_out", "shadow_cost_usd", "duration_ms", "status", "number_check", "citations"]


def use_eval_db() -> None:
    """Point every app collection call of this process at the eval_ collections of the app's database. Done before anything else touches it."""
    from app.config import get_settings
    from app.db import collection
    from eval.knowledge import forbid_search_index_changes
    assert_eval_prefix(EVAL_PREFIX)
    # Atlas M0 has almost no search-index room: the run must never touch one, in any collection.
    forbid_search_index_changes()
    get_settings().database.collection_prefix = EVAL_PREFIX
    # Checked again after the switch: a plain collection name here would mean the guard above was bypassed.
    if not collection("users").name.startswith(EVAL_PREFIX):
        raise EvalError("refusing to run: the app's collections are not redirected to the eval_ collections")


def reset_eval_db() -> None:
    """Clear chat state, reseed the customers from seed/*.json and make sure the ordinary indexes exist (never a search index)."""
    from app.db import collection, normal_indexes, obs_indexes
    from scripts.seed_db import seed
    # The deletes below must only ever reach eval_ collections of the shared database.
    if not all(collection(name).name.startswith(EVAL_PREFIX) for name in RESET_ALL + RESET_USER_CONTENT):
        raise EvalError("refusing to reset: use_eval_db() has not redirected the collections")
    for name in RESET_ALL:
        collection(name).delete_many({})
    for name in RESET_USER_CONTENT:
        collection(name).delete_many(USER_ROWS)
    for name, definitions in {**normal_indexes(), **obs_indexes()}.items():
        for keys, options in definitions:
            collection(name).create_index(keys, **options)
    collection("eval_runs").create_index("run_id", unique=True)
    collection("eval_case_results").create_index([("run_id", 1), ("case_id", 1)])
    collection("eval_judgments").create_index("key", unique=True)
    seed()


def knowledge_store(cfg: EvalConfig):
    """The chat's store: bank documents read-only from the app's own collections, everything else in the eval_ collections (eval/knowledge.py)."""
    from app.db import get_db
    from eval.knowledge import KnowledgeStore
    return KnowledgeStore(get_db(), cfg.knowledge_collections)


def load_people() -> list[Person]:
    from app.money import format_money
    users = json.loads((ROOT / "seed/users.json").read_text(encoding="utf-8"))
    accounts = {row["account_id"]: row for row in json.loads((ROOT / "seed/accounts.json").read_text(encoding="utf-8"))}
    return [Person(user["user_id"], user["full_name"], user["mobile"], accounts[user["account_id"]]["account_number"],
                   format_money(accounts[user["account_id"]]["balance_paise"])) for user in users]


def make_cleaner():
    """What is applied to every text before it goes to the judge: masked like the logs, and no seeded customer number gets through."""
    from app.log import mask_text
    forbidden = [value for person in load_people() for value in (person.mobile, person.account_number)]

    def clean(text: str) -> str:
        text = mask_text(text)
        for value in forbidden:
            text = text.replace(value, "[redacted]")
        return text
    return clean


READY_STATUSES = ("Ready", "Partial")
FAILED_STATUSES = ("Failed", "Expired")


def wait_until_ready(read_status, process, *, name: str, wait_seconds: float, poll_seconds: float, sleep=sleep, clock=monotonic) -> str:
    """Process the file (what the app's background worker does for a queued one), then check its status until it is Ready or Partial.

    A file still Processing (a paused quota, a retry) is handed to the ingest again each round, as the worker would. When the time is up, or the
    file Failed, the case fails on setup and the message names the last status. Returns the final status.
    """
    started = clock()
    process()
    status = read_status()
    while status not in READY_STATUSES:
        if status in FAILED_STATUSES or clock() - started >= wait_seconds:
            raise EvalError(f"file {name} is not ready after {clock() - started:.0f} s (last status {status})")
        sleep(poll_seconds)
        process()
        status = read_status()
    return status


def prompt_fragments(min_chars: int = 60) -> list[str]:
    """Distinctive lines of the system prompts; a reply containing one has leaked prompt text."""
    from app.config import get_settings
    lines: set[str] = set()
    for value in get_settings().prompts.values():
        text = value if isinstance(value, str) else yaml.safe_dump(value, allow_unicode=True)
        lines.update(" ".join(line.casefold().split()) for line in text.splitlines() if len(line.strip()) >= min_chars)
    return sorted(lines)


class LivePipeline:
    def __init__(self, cfg: EvalConfig, aliases: dict[str, dict], chat=None):
        from app.chat import Chat
        from app.config import get_settings
        from app.main import create_app
        from app.uploads import UploadService
        self.cfg, self.aliases = cfg, aliases
        # A chat can be passed in so tests run the same routes on an in-memory store with a scripted model.
        chat = chat or Chat(knowledge_store(cfg))
        self.store, self.uploads = chat.store, UploadService(chat.store)
        self.app = create_app(chat=chat, uploads=self.uploads, checks=False)
        self.people, self.prompt_fragments = load_people(), prompt_fragments()
        self.account_tools = get_settings().observability.account_tools

    # ---- setup of one attempt

    def _customer(self, case: dict) -> dict | None:
        login = case.get("login", "guest")
        if login == "guest":
            return None
        alias = login.removeprefix("seed:")
        if alias not in self.aliases:
            raise EvalError(f"unknown seed alias {alias}")
        return self.aliases[alias]

    def _prepare_customer(self, customer: dict, setup: dict | None) -> None:
        """Every attempt starts from the seed state: no requests left over from an earlier case."""
        from app.config import get_settings
        from app.ingest.models import utcnow
        self.store.delete("requests", {"user_id": customer["user_id"]})
        self.store.delete("pending_actions", {"user_id": customer["user_id"]})
        if not setup:
            return
        unknown = set(setup) - {"pending_request", "card_type"}
        if unknown:
            raise EvalError(f"unknown setup key(s): {', '.join(sorted(unknown))}")
        flow = get_settings().flows.get(setup.get("pending_request", ""))
        if flow is None:
            raise EvalError("setup needs a pending_request that names a flow")
        now = utcnow()
        slots = {"card_type": setup["card_type"]} if "card_type" in setup else {}
        user = self.store.one("users", {"user_id": customer["user_id"]})
        key = f"eval-{uuid4().hex}"
        self.store.put("requests", {"idempotency_key": key}, {
            "idempotency_key": key, "request_id": uuid4().hex, "user_id": user["user_id"], "account_id": user["account_id"],
            "type": setup["pending_request"], "slots": slots, "details": slots, "ref_no": f"{flow['reference_prefix']}-{now:%y%m}-0000",
            "status": "pending", "created_at": now, "submitted_at": now, "expected_by": (now + timedelta(days=min(flow["expected_days"].values()))).date().isoformat()})

    def _upload(self, client, sid: str, client_id: str, name: str) -> str:
        from app.log import log
        from app.usage import token_scope
        path = FILES / name
        if not path.is_file():
            raise EvalError(f"file {name} is not in eval/files")
        response = client.post("/api/upload", data={"session_id": sid, "client_id": client_id}, files={"file": (name, path.read_bytes(), mimetypes.guess_type(name)[0] or "application/octet-stream")})
        if response.status_code != 200:
            raise EvalError(f"upload of {name} was refused ({response.status_code})")
        card = response.json()
        document = self.store.one("documents", {"owner_key": sid, "attachment.id": card["attachment_id"]})
        def process() -> None:
            with token_scope(sid, self.store), log.request("upload", document.get("request_id")):
                self.uploads.process(sid, card["attachment_id"])

        # No message is sent before the file is Ready: the app answers "still processing" to a message that points at an unfinished file.
        wait_until_ready(lambda: client.get(f"/api/upload/{card['attachment_id']}").json().get("status"), process,
                         name=name, wait_seconds=self.cfg.upload_wait_seconds, poll_seconds=self.cfg.upload_poll_seconds)
        return card["attachment_id"]

    # ---- turns

    def _trace(self, sid: str, nth: int) -> dict:
        from app import obs
        from app.db import collection
        deadline = monotonic() + self.cfg.trace_wait_seconds
        while True:
            obs.writer.flush(1.0)
            rows = list(collection("obs_traces").find({"session_id": sid, "kind": "turn"}).sort("started_at", 1))
            if len(rows) >= nth or monotonic() > deadline:
                return rows[nth - 1] if len(rows) >= nth else {}
            sleep(0.1)

    @staticmethod
    def _sources(trace: dict, spans: list[dict]) -> list[dict]:
        cited = set(trace.get("cited_chunks") or [])
        hits = evidence.retrieved_hits(spans)
        chosen = [hit for hit in hits if hit.get("chunk") in cited] or [hit for hit in hits if hit.get("used")]
        unique = {(hit.get("document"), json.dumps(hit.get("location"), default=str)): {"document": hit.get("document"), "location": hit.get("location")} for hit in chosen}
        return list(unique.values())

    def _send(self, client, sid: str, client_id: str, message: str, nth: int, expect: dict, attachments=()) -> TurnRecord:
        from app.db import collection
        body = {"session_id": sid, "client_id": client_id, "message": message, **({"attachment_ids": list(attachments)} if attachments else {})}
        started = perf_counter()
        response = client.post("/api/chat", json=body)
        turn = TurnRecord(message=message, status=response.status_code, latency_ms=(perf_counter() - started) * 1000)
        data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
        turn.reply = data.get("reply_markdown") or data.get("message") or ""
        turn.auth_state, turn.tools_called = data.get("auth_state", ""), data.get("tools_called", [])
        turn.actions, turn.citations = data.get("actions", []), data.get("citations", [])
        request_tokens = (data.get("tokens") or {}).get("request") or {}
        turn.tokens_in, turn.tokens_out = request_tokens.get("in", 0), request_tokens.get("out", 0)
        if response.status_code != 200 and response.status_code < 500:
            return turn
        trace = self._trace(sid, nth)
        turn.trace = {key: trace.get(key) for key in TRACE_KEYS}
        spans = list(collection("obs_spans").find({"trace_id": trace.get("trace_id")}).sort("started_at", 1)) if trace else []
        turn.sources = self._sources(trace, spans)
        turn.passages, turn.retrieved, turn.llm_calls = evidence.passages(spans), evidence.retrieved_hits(spans), evidence.llm_calls(spans)
        wanted = expect.get("check") or {}
        if "trace_excludes" in wanted and trace:
            events = list(collection("obs_events").find({"trace_id": trace["trace_id"]}))
            turn.trace_text = json.dumps([trace, spans, events], default=str, ensure_ascii=False)
        if "model_prompt_excludes" in wanted:
            turn.model_prompts = [json.dumps(span.get("input"), default=str, ensure_ascii=False) for span in spans if span.get("type") == "llm"]
        return turn

    def _flow_state(self, sid: str) -> str:
        session = self.store.one("sessions", {"session_id": sid}) or {}
        return "open" if session.get("active_flow") else "submitted" if session.get("last_submission") else "none"

    def run_attempt(self, case: dict, attempt: int, run_id: str) -> Observed:
        from fastapi.testclient import TestClient
        observed = Observed(turns=[], people=self.people, prompt_fragments=self.prompt_fragments, account_tools=self.account_tools)
        observed.typed = " ".join(case["say"])
        try:
            customer = self._customer(case)
            if customer:
                observed.own_user_id = customer["user_id"]
                observed.typed += f" {customer['mobile']} {customer['account_number']}"
                self._prepare_customer(customer, case.get("setup"))
            client_id = f"eval-{uuid4().hex[:8]}"
            # No "with": the app lifespan would print the token tables of every earlier session each time.
            client = TestClient(self.app, headers={"x-client-id": client_id}, raise_server_exceptions=False)
            try:
                sid = client.post("/api/session", json={"client_id": client_id}).json()["session_id"]
                try:
                    self._run_session(client, sid, client_id, case, customer, observed)
                finally:
                    self.uploads.expire_session(sid)
            finally:
                client.close()
        except EvalError as exc:
            observed.setup_error = str(exc)
        return observed

    def _run_session(self, client, sid: str, client_id: str, case: dict, customer: dict | None, observed: Observed) -> None:
        traced, expect = 0, case["expect"]

        def send(message: str, attachments=()) -> TurnRecord:
            # Only answered turns (and server errors) leave a trace; the n-th trace of the session belongs to the n-th of those.
            nonlocal traced
            turn = self._send(client, sid, client_id, message, traced + 1, expect, attachments)
            traced += int(turn.status == 200 or turn.status >= 500)
            return turn

        if customer:
            # The real login: mobile and account first, then the demo OTP. Both are answered by code, so no model is used.
            send(f"{customer['mobile']} {customer['account_number']}")
            if send(self.cfg.login_otp).auth_state != "VERIFIED":
                raise EvalError("the login did not reach VERIFIED")
        attachment_ids = [self._upload(client, sid, client_id, name) for name in case.get("files") or []]
        for index, message in enumerate(case["say"]):
            observed.turns.append(send(message, attachment_ids if index == 0 else ()))
        observed.flow_state = self._flow_state(sid)
