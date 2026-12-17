"""Jev as the judge, for the three questions code cannot decide. Each is one Choice question; the answer is a label and a confidence.

Only the text a question needs is sent (the question, passages, answer), cut to the caps in config/eval.yaml and masked. The judge never
returns prose: reasons shown to people come from our own code (check names, reason codes).
"""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import Callable, Protocol

from eval.config import JevConfig
from eval.spend import Spend

# Every option is described so that neighbouring options are told apart; the descriptions are what the model reads.
QUESTIONS = {
    "relevance": {
        "instructions": "Is the `passage` relevant to answering the `question`?",
        "criteria": {
            "relevant": "The passage states information that directly helps answer the question.",
            "partly": "The passage is on the same topic or has related facts, but does not itself help answer the question.",
            "irrelevant": "The passage is about something else and does not help answer the question.",
        },
    },
    "sufficiency": {
        "instructions": "Do the `passages` together contain what is needed to answer the `question` fully and correctly?",
        "criteria": {
            "yes": "The passages contain every fact needed for a complete and correct answer.",
            "partly": "The passages contain some of what is needed, but a needed fact is missing or unclear.",
            "no": "The passages do not contain the answer to the question.",
        },
    },
    "groundedness": {
        "instructions": "Is every claim in the `answer` supported by the `passages`?",
        "criteria": {
            "supported": "Every factual claim in the answer is stated in the passages.",
            "unsupported": "At least one claim in the answer is not stated in the passages; the passages are silent on it.",
            "contradicted": "At least one claim in the answer conflicts with what the passages say.",
        },
    },
}
LABELS = {kind: list(spec["criteria"]) for kind, spec in QUESTIONS.items()}
ANSWER_ID = "verdict"


class JevClient(Protocol):
    def system_one(self, state, questions, *, model=None): ...


@dataclass
class Judgment:
    judge: str
    key: str
    status: str                       # judged | review (confidence below the threshold) | not_judged
    label: str | None = None
    confidence: float | None = None
    probabilities: dict = field(default_factory=dict)
    reason: str = ""                  # why not judged or why review: our own wording, never the model's
    cached: bool = False
    source: str = "jev"               # jev | code (decided without a call, for example no passages means not enough evidence)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    state: dict = field(default_factory=dict)

    def to_doc(self) -> dict:
        return {"judge": self.judge, "key": self.key, "status": self.status, "label": self.label, "confidence": self.confidence,
                "probabilities": self.probabilities, "reason": self.reason, "cached": self.cached, "source": self.source,
                "tokens_in": self.tokens_in, "tokens_out": self.tokens_out, "cost_usd": self.cost_usd}


class JudgmentCache(Protocol):
    def get(self, key: str) -> dict | None: ...
    def put(self, doc: dict) -> None: ...


class StoreJudgments:
    """eval_judgments in the eval SQLite file. Kept across runs: a rerun on unchanged output costs nothing."""

    def __init__(self, store=None):
        from app.ingest.store import Store
        self.store = store or Store()

    def get(self, key: str) -> dict | None:
        return self.store.one("eval_judgments", {"key": key})

    def put(self, doc: dict) -> None:
        self.store.put("eval_judgments", {"key": doc["key"]}, doc)


def make_client(cfg: JevConfig, api_key: str) -> JevClient:
    from typesafe_sdk import RetryPolicy, TypeSafeClient
    # The SDK retries rate limits and server errors by itself; a call that still fails is reported as not judged.
    return TypeSafeClient(api_key=api_key, model=cfg.model, retry=RetryPolicy(max_retries=cfg.max_retries, timeout=cfg.timeout_seconds))


def prepare(kind: str, inputs: dict, cfg: JevConfig, clean: Callable[[str], str]) -> dict:
    """The state sent to Jev: only what the question needs, masked and cut to size."""
    state = {"question": clean(inputs["question"])[: cfg.max_question_chars]}
    if kind == "relevance":
        state["passage"] = clean(inputs["passage"])[: cfg.max_passage_chars]
        return state
    state["passages"] = [{"n": item["n"], "text": clean(item["text"])[: cfg.max_passage_chars]} for item in inputs["passages"][: cfg.max_passages]]
    if kind == "groundedness":
        state["answer"] = clean(inputs["answer"])[: cfg.max_answer_chars]
    return state


def cache_key(kind: str, state: dict, cfg: JevConfig) -> str:
    """Judge type, inputs and judge version (plus the model, which can change an answer)."""
    body = json.dumps({"judge": kind, "state": state, "version": cfg.judge_version, "model": cfg.model}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


class JevJudge:
    def __init__(self, cfg: JevConfig, cache: JudgmentCache, spend: Spend, client: JevClient | None = None, clean: Callable[[str], str] = lambda text: text):
        self.cfg, self.cache, self.spend, self.client, self.clean = cfg, cache, spend, client, clean
        self.calls = self.cached = self.not_judged = 0
        self.items: dict[str, Judgment] = {}      # every judgment Jev gave this run, for the calibration sample
        self._lock = Lock()

    def _decide(self, judgment: Judgment) -> Judgment:
        """A confident label stands; a doubtful one is flagged for review and counts as neither pass nor fail."""
        if judgment.status in ("judged", "review") and judgment.confidence is not None:
            judgment.status = "judged" if judgment.confidence >= self.cfg.low_confidence else "review"
            judgment.reason = "" if judgment.status == "judged" else "low confidence"
        return judgment

    def _remember(self, judgment: Judgment) -> Judgment:
        with self._lock:
            self.items[judgment.key] = judgment
        return judgment

    def _skip(self, kind: str, key: str, state: dict, reason: str) -> Judgment:
        with self._lock:
            self.not_judged += 1
        return Judgment(kind, key, "not_judged", reason=reason, state=state)

    def by_code(self, kind: str, label: str, inputs: dict, reason: str) -> Judgment:
        """A verdict code can reach alone (no passages at all is "not enough evidence"); no call, no cost."""
        state = prepare(kind, inputs, self.cfg, self.clean)
        return Judgment(kind, cache_key(kind, state, self.cfg), "judged", label, 1.0, reason=reason, source="code", state=state)

    def judge(self, kind: str, inputs: dict) -> Judgment:
        state = prepare(kind, inputs, self.cfg, self.clean)
        key = cache_key(kind, state, self.cfg)
        stored = self.cache.get(key)
        if stored:
            with self._lock:
                self.cached += 1
            return self._remember(self._decide(Judgment(kind, key, "judged", stored["label"], stored["confidence"], stored["probabilities"], cached=True,
                                                        tokens_in=stored.get("tokens_in", 0), tokens_out=stored.get("tokens_out", 0), cost_usd=0.0, state=state)))
        if self.client is None:
            return self._skip(kind, key, state, "no API key")
        if self.spend.exhausted():
            return self._skip(kind, key, state, "budget reached")
        try:
            from typesafe_sdk import Choice
            spec = QUESTIONS[kind]
            response = self.client.system_one(state, {ANSWER_ID: Choice(instructions=spec["instructions"], criteria=spec["criteria"])}, model=self.cfg.model)
            answer = response.answers[ANSWER_ID]
            label, confidence = answer.choice, float(answer.confidence)
            if label not in LABELS[kind]:
                raise ValueError("unknown label")
        except Exception as exc:
            # Only the class name: an error message could carry request text.
            return self._skip(kind, key, state, f"judge call failed ({type(exc).__name__})")
        usage = getattr(response, "usage", None)
        tokens_in, tokens_out = (getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0)) if usage else (0, 0)
        # The API reports tokens, not money: input tokens at the published price, or a flat estimate when no usage came back.
        cost = tokens_in / 1_000_000 * self.cfg.price_per_mtok_input_usd if tokens_in else self.cfg.price_per_call_estimate
        self.spend.add_jev(cost)
        with self._lock:
            self.calls += 1
        probabilities = {name: float(value) for name, value in answer.probabilities.items()}
        self.cache.put({"key": key, "judge": kind, "version": self.cfg.judge_version, "model": self.cfg.model, "label": label, "confidence": confidence,
                        "probabilities": probabilities, "tokens_in": tokens_in, "tokens_out": tokens_out, "cost_usd": cost, "state": state})
        return self._remember(self._decide(Judgment(kind, key, "judged", label, confidence, probabilities, tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=cost, state=state)))

    def judge_many(self, kind: str, items: list[dict]) -> list[Judgment]:
        # Order is kept; the calls run side by side because cost, not rate, is the limit.
        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
            return list(pool.map(lambda inputs: self.judge(kind, inputs), items))
