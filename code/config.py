"""Runtime configuration, canonical paths, pricing table, and prompt/code hashing."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent

# Load <repo-root>/.env programmatically; never expose or log raw secret values.
load_dotenv(REPO_ROOT / ".env", override=False)

DATASET_DIR = REPO_ROOT / "dataset"
CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"
DATASET_OUTPUT_TEMPLATE = DATASET_DIR / "output.csv"
MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_MARKETING_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"

EVALUATION_DIR = CODE_DIR / "evaluation"
DEV_SAMPLE_OUTPUT_CSV = EVALUATION_DIR / "dev_sample_output.csv"
EVALUATION_MD_PATH = EVALUATION_DIR / "evaluation.md"
USAGE_REPORT_MD_PATH = EVALUATION_DIR / "usage_report.md"

OUTPUT_CSV = REPO_ROOT / "output.csv"

TRACES_DIR = CODE_DIR / "traces"
DEV_TRACES_DIR = TRACES_DIR / "dev"
SCORED_TRACES_DIR = TRACES_DIR / "scored"
MEDIA_CACHE_PATH = TRACES_DIR / "media_cache.json"
SAMPLE_CHECKPOINT_PATH = TRACES_DIR / "sample_checkpoints.jsonl"
SCORED_CHECKPOINT_PATH = TRACES_DIR / "scored_checkpoints.jsonl"
EVAL_CHECKPOINT_PATH = TRACES_DIR / "eval_checkpoints.jsonl"
USAGE_EVENTS_PATH = TRACES_DIR / "usage_events.jsonl"
DEV_USAGE_EVENTS_PATH = TRACES_DIR / "dev_usage_events.jsonl"
MEDIA_INDEX_USAGE_EVENTS_PATH = TRACES_DIR / "media_index_usage_events.jsonl"

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
AGENT_MODEL = os.getenv("AGENT_MODEL") or "nvidia/nemotron-3-ultra-550b-a55b"
VLM_MODEL = os.getenv("VLM_MODEL") or "gemini-3.5-flash-lite"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "gemma-4-31b-it"

MAX_CONCURRENCY = max(1, int((os.getenv("MAX_CONCURRENCY") or "4").strip()))
AGENT_RPM_LIMIT = max(1, int((os.getenv("AGENT_RPM_LIMIT") or "18").strip()))
API_TIMEOUT_SECONDS = max(120, int((os.getenv("API_TIMEOUT_SECONDS") or "180").strip()))
API_MAX_ATTEMPTS = max(1, int((os.getenv("API_MAX_ATTEMPTS") or "8").strip()))
MAX_VERIFY_RETRIES = max(1, int((os.getenv("MAX_VERIFY_RETRIES") or "2").strip()))


@dataclass(frozen=True)
class ModelPricing:
    """USD pricing per 1M tokens for cost estimation."""

    provider: str
    input_per_1m_usd: float
    output_per_1m_usd: float
    cached_input_per_1m_usd: float = 0.0


MODEL_PRICING_TABLE: dict[str, ModelPricing] = {
    "gemini-4-hydrogen": ModelPricing("google-genai", 1.25, 10.00, 0.125),
    "gemini-3.8-flash": ModelPricing("google-genai", 0.30, 2.50, 0.03),
    "gemini-3.6-flash": ModelPricing("google-genai", 0.30, 2.50, 0.03),
    "gemini-3.5-flash-lite": ModelPricing("google-genai", 0.10, 0.40, 0.01),
    "gemma-4-31b-it": ModelPricing("google-genai", 0.00, 0.00, 0.00),
    "nvidia/nemotron-3-ultra-550b-a55b": ModelPricing("nvidia", 0.00, 0.00, 0.00),
    "gemini-4-carbon": ModelPricing("google-genai", 0.50, 3.00, 0.05),
    "gemini-2.5-flash": ModelPricing("google-genai", 0.30, 2.50, 0.03),
    "gemini-2.5-flash-lite": ModelPricing("google-genai", 0.10, 0.40, 0.01),
    "gemini-2.5-pro": ModelPricing("google-genai", 1.25, 10.00, 0.125),
    "gemini-2.0-flash": ModelPricing("google-genai", 0.10, 0.40, 0.025),
    "gemini-3-flash-preview": ModelPricing("google-genai", 0.50, 3.00, 0.05),
    "gemini-3-pro-preview": ModelPricing("google-genai", 2.00, 12.00, 0.20),
    "gpt-4o": ModelPricing("openai", 2.50, 10.00, 1.25),
    "gpt-4o-mini": ModelPricing("openai", 0.15, 0.60, 0.075),
    "claude-sonnet-4-6": ModelPricing("anthropic", 3.00, 15.00, 0.30),
}


def get_gemini_api_key() -> str | None:
    """Return GEMINI_API_KEY or GOOGLE_API_KEY from environment without logging."""
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None


def get_nvidia_api_key() -> str | None:
    """Return NVIDIA_API_KEY from environment without logging."""
    return os.getenv("NVIDIA_API_KEY") or None


def env_key_presence() -> dict[str, bool]:
    """Return boolean presence of supported provider/config env vars."""
    keys = (
        "NVIDIA_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AGENT_MODEL",
        "VLM_MODEL",
        "JUDGE_MODEL",
        "MAX_CONCURRENCY",
        "AGENT_RPM_LIMIT",
    )
    return {k: bool(os.getenv(k)) for k in keys}


def lookup_model_pricing(model: str) -> ModelPricing:
    """Look up exact or prefix-matched pricing; falls back to zero-cost unknown."""
    normalized = model.removeprefix("models/").strip()
    if normalized in MODEL_PRICING_TABLE:
        return MODEL_PRICING_TABLE[normalized]
    for prefix, pricing in sorted(
        MODEL_PRICING_TABLE.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if normalized.startswith(prefix):
            return pricing
    return ModelPricing("unknown", 0.0, 0.0, 0.0)


def estimate_call_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """Compute estimated USD cost for one model invocation."""
    pricing = lookup_model_pricing(model)
    non_cached_input = max(0, input_tokens - max(0, cached_tokens))
    cost = (
        (non_cached_input / 1_000_000.0) * pricing.input_per_1m_usd
        + (max(0, cached_tokens) / 1_000_000.0) * pricing.cached_input_per_1m_usd
        + (max(0, output_tokens) / 1_000_000.0) * pricing.output_per_1m_usd
    )
    return round(cost, 8)


def compute_prompt_code_hash() -> str:
    """Hash core code and prompt files to detect stale checkpoints across versions."""
    tracked_relpaths = (
        "config.py",
        "schemas.py",
        "tools/sql_evidence.py",
        "tools/metrics_engine.py",
        "tools/creative_inspector.py",
        "agent/llm_client.py",
        "agent/prompts.py",
        "agent/campaign_agent.py",
    )
    digest = hashlib.sha256()
    digest.update(f"{AGENT_MODEL}|{VLM_MODEL}|{MAX_VERIFY_RETRIES}".encode("utf-8"))
    for rel in tracked_relpaths:
        path = CODE_DIR / rel
        digest.update(rel.encode("utf-8"))
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


PROMPT_CODE_HASH = compute_prompt_code_hash()
