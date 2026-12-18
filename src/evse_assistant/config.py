"""Settings, read from environment variables (and the git-ignored .env file).

Every knob has a sensible default, so `.env` only needs ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
THRESHOLD_FILE = RESULTS_DIR / "threshold.json"

try:  # python-dotenv is optional for the offline tests
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

# Anthropic list prices, USD per million tokens (input, output). Thinking tokens
# are billed as output tokens. Anthropic list prices as of November 2026.
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

DEFAULT_THRESHOLD = 1.0  # bits; replaced by results/threshold.json after the evaluation


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def chosen_threshold() -> float:
    """Escalation threshold: EVSE_THRESHOLD env var, else the one picked by the evaluation."""
    if os.environ.get("EVSE_THRESHOLD"):
        return float(os.environ["EVSE_THRESHOLD"])
    if THRESHOLD_FILE.exists():
        return float(json.loads(THRESHOLD_FILE.read_text())["threshold"])
    return DEFAULT_THRESHOLD


@dataclass
class Settings:
    local_model: str = "Qwen/Qwen2.5-3B-Instruct"
    local_device: str = "auto"
    local_dtype: str = "auto"
    nli_model: str = "microsoft/deberta-large-mnli"
    num_samples: int = 5
    max_new_tokens: int = 32
    api_model: str = "claude-opus-5-5"
    api_effort: str = "low"
    judge_model: str = "claude-haiku-5-5"
    threshold: float = DEFAULT_THRESHOLD
    gate_score: str = "evse"           # "evse" or "se": which score triggers escalation
    llm_server_url: str = ""           # distributed mode: REST server for the local LLM
    nli_server_url: str = ""           # distributed mode: REST server for the NLI model

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            local_model=_env("LOCAL_MODEL", cls.local_model),
            local_device=_env("LOCAL_DEVICE", cls.local_device),
            local_dtype=_env("LOCAL_DTYPE", cls.local_dtype),
            nli_model=_env("NLI_MODEL", cls.nli_model),
            num_samples=int(_env("NUM_SAMPLES", str(cls.num_samples))),
            max_new_tokens=int(_env("MAX_NEW_TOKENS", str(cls.max_new_tokens))),
            api_model=_env("API_MODEL", cls.api_model),
            api_effort=_env("API_EFFORT", cls.api_effort),
            judge_model=_env("JUDGE_MODEL", cls.judge_model),
            threshold=chosen_threshold(),
            gate_score=_env("GATE_SCORE", cls.gate_score),
            llm_server_url=_env("LLM_SERVER_URL", ""),
            nli_server_url=_env("NLI_SERVER_URL", ""),
        )


def api_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES_PER_MTOK.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1e6
