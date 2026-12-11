"""Central configuration, environment validation, and tunable constants.

All environment variables are loaded from ``.env`` via ``python-dotenv``.
All tunable thresholds, retry limits, batch sizes, and conversion constants live
in this module so no magic numbers are scattered across graph nodes or tools.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv


class ConfigError(RuntimeError):
    """Raised when required environment configuration is missing or invalid."""


# Infrastructure mapping from LangChain ``init_chat_model`` provider name
# to the corresponding API key environment variable.
SUPPORTED_PROVIDER_KEY_ENV: dict[str, str] = {
    "google_genai": "GOOGLE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


# ---------------------------------------------------------------------------
# Tunable constants (Rule 3: all tunable numbers live in this single file)
# ---------------------------------------------------------------------------

# Assessment: split postings into batches when more than 200 postings are fetched.
BATCH_THRESHOLD: int = 200

# Number of postings processed per parallel/chunked batch when > BATCH_THRESHOLD;
# sized to keep cheap-LLM structured extraction well within context limits.
BATCH_SIZE: int = 25

# Assessment: at most 2 broaden-and-fetch retries when results are sparse.
MAX_BROADEN_RETRIES: int = 2

# Assessment: ask between 1 and 3 clarifying questions when a request is ambiguous.
MIN_CLARIFYING_QUESTIONS: int = 1
MAX_CLARIFYING_QUESTIONS: int = 3

# Chosen threshold for "enough relevant postings" to compute reliable medians,
# interquartile ranges, and skill shares without over-broadening niche roles.
MIN_POSTINGS_ENOUGH: int = 15

# Evidence confidence thresholds (assessment requires setting and justifying):
# - High: >= 30 relevant postings gives tighter quartile and skill-share stability.
# - Medium: 10-29 relevant postings provides directional evidence with wider variance.
# - Low: < 10 relevant postings indicates sparse market evidence.
CONFIDENCE_HIGH_MIN_POSTINGS: int = 30
CONFIDENCE_MEDIUM_MIN_POSTINGS: int = 10

# Standard full-time calendar multipliers applied deterministically ONLY after
# the cheap LLM classifies each posting's salary period.
WORK_HOURS_PER_YEAR: int = 2080  # 40 hours/week * 52 weeks
WORK_DAYS_PER_YEAR: int = 260    # 5 days/week * 52 weeks
WORK_WEEKS_PER_YEAR: int = 52
MONTHS_PER_YEAR: int = 12

# Adzuna API HTTP and pagination settings.
ADZUNA_BASE_URL: str = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_TIMEOUT_SECONDS: int = 15
ADZUNA_RESULTS_PER_PAGE: int = 50     # Adzuna API maximum per page
ADZUNA_MAX_PAGES_PER_FETCH: int = 5   # Up to 250 postings per fetch (> BATCH_THRESHOLD)
ADZUNA_DEFAULT_MAX_DAYS_OLD: int = 30 # Default recency window when caller omits max_days_old
ADZUNA_DEFAULT_TARGET_POSTINGS: int = 100
ADZUNA_HTTP_MAX_RETRIES: int = 3      # Tenacity retries for transient HTTP errors
ADZUNA_RETRY_MIN_WAIT_SECONDS: int = 1
ADZUNA_RETRY_MAX_WAIT_SECONDS: int = 16

# LLM reliability and cost-guard caps.
LLM_MAX_STRUCTURED_RETRIES: int = 2   # Retries before falling back to FALLBACK_LLM_MODEL
MAX_OUTPUT_AUDIT_RETRIES: int = 1     # Output guard regenerates brief at most once
MAX_LLM_CALLS_PER_RUN: int = 80       # Hard per-run cap to prevent runaway API spend

# Assessment brief formatting bounds (MarketBrief.summary must be 2-3 sentences).
MIN_SUMMARY_SENTENCES: int = 2
MAX_SUMMARY_SENTENCES: int = 3


def _load_env_file() -> None:
    """Load the nearest .env file without overriding pre-set process env vars."""
    cwd_env = find_dotenv(usecwd=True)
    if cwd_env:
        load_dotenv(dotenv_path=cwd_env, override=False)
        return

    project_root_env = Path(__file__).resolve().parents[2] / ".env"
    if project_root_env.is_file():
        load_dotenv(dotenv_path=project_root_env, override=False)


def _require_env(var_name: str) -> str:
    """Return a non-empty environment variable or raise a clear ConfigError."""
    raw = os.getenv(var_name)
    if raw is None or not raw.strip():
        raise ConfigError(
            f"Missing required environment variable '{var_name}'. "
            "Copy .env.example to .env in the project root and set a valid value."
        )
    return raw.strip()


def load_and_validate_config() -> dict[str, str]:
    """Load .env and validate all required Adzuna and LLM settings."""
    _load_env_file()

    missing: list[str] = []
    values: dict[str, str] = {}

    base_required = (
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "CHEAP_LLM_MODEL",
        "FALLBACK_LLM_MODEL",
    )
    for var_name in base_required:
        raw = os.getenv(var_name)
        if raw is None or not raw.strip():
            missing.append(var_name)
        else:
            values[var_name] = raw.strip()

    if "LLM_PROVIDER" in values:
        provider = values["LLM_PROVIDER"].lower()
        if provider not in SUPPORTED_PROVIDER_KEY_ENV:
            supported = ", ".join(sorted(SUPPORTED_PROVIDER_KEY_ENV))
            raise ConfigError(
                f"Unsupported LLM_PROVIDER '{values['LLM_PROVIDER']}'. "
                f"Expected one of: {supported}."
            )
        values["LLM_PROVIDER"] = provider
        api_key_var = SUPPORTED_PROVIDER_KEY_ENV[provider]
        api_key_raw = os.getenv(api_key_var)
        if api_key_raw is None or not api_key_raw.strip():
            missing.append(api_key_var)
        else:
            values["PROVIDER_API_KEY_NAME"] = api_key_var
            values["PROVIDER_API_KEY"] = api_key_raw.strip()

    if missing:
        missing_list = ", ".join(missing)
        raise ConfigError(
            f"Missing required configuration in .env or environment: {missing_list}. "
            "Copy .env.example to .env and fill in the required keys (see README.md)."
        )

    return values


_CONFIG = load_and_validate_config()

# Public configuration exports (values are never logged or printed).
ADZUNA_APP_ID: str = _CONFIG["ADZUNA_APP_ID"]
ADZUNA_APP_KEY: str = _CONFIG["ADZUNA_APP_KEY"]

LLM_PROVIDER: str = _CONFIG["LLM_PROVIDER"]
LLM_MODEL: str = _CONFIG["LLM_MODEL"]
CHEAP_LLM_MODEL: str = _CONFIG["CHEAP_LLM_MODEL"]
FALLBACK_LLM_MODEL: str = _CONFIG["FALLBACK_LLM_MODEL"]

PROVIDER_API_KEY_NAME: str = _CONFIG["PROVIDER_API_KEY_NAME"]
PROVIDER_API_KEY: str = _CONFIG["PROVIDER_API_KEY"]

GOOGLE_API_KEY: str | None = os.getenv("GOOGLE_API_KEY")
ANTHROPIC_API_KEY: str | None = os.getenv("ANTHROPIC_API_KEY")
OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
