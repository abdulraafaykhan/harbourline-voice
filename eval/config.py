"""config/eval.yaml, validated. Kept apart from app settings so the app never reads eval options."""
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
# An eval run has its own storage: its own SQLite file and, in Qdrant, collections with this prefix (eval_chunks, ...). The bank's documents
# are read from the app's own Qdrant collections, read only. Hard-coded on purpose: it is the safety net that keeps a run's wipe-and-reseed
# away from the app's own data.
EVAL_PREFIX = "eval_"
EVAL_DB = ROOT / "data/eval/eval.db"


class JevConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1)
    concurrency: int = Field(gt=0)
    low_confidence: float = Field(ge=0, le=1)
    judge_version: str = Field(min_length=1)
    price_per_mtok_input_usd: float = Field(ge=0)
    price_per_call_estimate: float = Field(ge=0)
    max_passages: int = Field(gt=0)
    max_question_chars: int = Field(gt=0)
    max_passage_chars: int = Field(gt=0)
    max_answer_chars: int = Field(gt=0)
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0)


class MetricsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hit_k: list[int] = Field(min_length=1)


class CalibrationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file: str = Field(min_length=1)
    sample_size: int = Field(gt=0)


class OcrConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    images_dir: str = Field(min_length=1)
    truth_file: str = Field(min_length=1)
    default_limit: int = Field(gt=0)
    vlm_reserve: int = Field(ge=0)
    owner_key: str = Field(min_length=1)
    mode: str = Field(pattern="^(online|ingest)$")


class EvalConfig(BaseModel):
    # forbid: a misspelled key must fail loudly instead of silently using a default
    model_config = ConfigDict(extra="forbid")
    knowledge_collections: list[str] = Field(min_length=1)
    repeats: int = Field(gt=0)
    concurrency: int = Field(gt=0)
    budget_usd: float = Field(ge=0)
    smoke_field: str = Field(min_length=1)
    critical_field: str = Field(min_length=1)
    login_otp: str = Field(pattern=r"^\d{6}$")
    trace_wait_seconds: float = Field(gt=0)
    upload_wait_seconds: float = Field(default=60, gt=0)
    upload_poll_seconds: float = Field(default=2, gt=0)
    jev: JevConfig
    metrics: MetricsConfig
    calibration: CalibrationConfig
    ocr: OcrConfig


class JevSecrets(BaseSettings):
    """Only the judge's key. Read the same way the app reads its own keys (environment, then .env); never printed."""
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")
    typesafe_api_key: SecretStr | None = None


def load_eval_config(path: Path = ROOT / "config/eval.yaml") -> EvalConfig:
    return EvalConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def load_jev_key() -> str | None:
    key = JevSecrets().typesafe_api_key
    return key.get_secret_value().strip() or None if key else None
