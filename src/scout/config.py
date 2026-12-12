"""Central configuration, environment validation, and tunable constants.

All environment variables are loaded from ``.env`` via ``python-dotenv``.
All tunable thresholds, retry limits, batch sizes, and conversion constants live
in this module so no magic numbers are scattered across graph nodes or tools.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import find_dotenv, load_dotenv


class ConfigError(RuntimeError):
    """Raised when required environment configuration is missing or invalid."""


@dataclass(frozen=True)
class ProviderSpec:
    """Infrastructure mapping from provider key to LangChain init_chat_model args."""

    langchain_provider: str
    api_key_env: str
    base_url: str | None = None


# Infrastructure mapping from configured provider name to LangChain provider,
# API key environment variable, and optional OpenAI-compatible base URL.
SUPPORTED_PROVIDERS: dict[str, ProviderSpec] = {
    "google_genai": ProviderSpec(langchain_provider="google_genai", api_key_env="GOOGLE_API_KEY"),
    "anthropic": ProviderSpec(langchain_provider="anthropic", api_key_env="ANTHROPIC_API_KEY"),
    "openai": ProviderSpec(langchain_provider="openai", api_key_env="OPENAI_API_KEY"),
    "groq": ProviderSpec(
        langchain_provider="openai",
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
    ),
    "deepseek": ProviderSpec(
        langchain_provider="openai",
        api_key_env="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com",
    ),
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

# Step 4: cap human-in-the-loop clarification cycles at 2 rounds before proceeding
# with explicit documented assumptions so the graph can never loop indefinitely.
MAX_CLARIFICATION_ROUNDS: int = 2

# Chosen threshold for "enough relevant postings" to compute reliable medians,
# interquartile ranges, and skill shares without over-broadening niche roles.
MIN_POSTINGS_ENOUGH: int = 30

# Evidence confidence thresholds (assessment requires setting and justifying):
# - High: >= 30 relevant postings gives tighter quartile and skill-share stability.
# - Medium: 10-29 relevant postings provides directional evidence with wider variance.
# - Low: < 10 relevant postings indicates sparse market evidence.
CONFIDENCE_HIGH_MIN_POSTINGS: int = 30
CONFIDENCE_MEDIUM_MIN_POSTINGS: int = 10
CONFIDENCE_HIGH_MIN_CONSISTENCY: float = 0.70  # >= 70% agreement / low spread required for High
CONFIDENCE_MIXED_MIN_CONSISTENCY: float = 0.40  # < 40% consistency drops confidence to Low

# Employer concentration & leader thresholds (Fix Plan F3, Amendment B2):
# A fragmented market (low top-5 share) or narrow #1-vs-#2 lead cannot carry a High leader claim.
EMPLOYER_TOP5_CONCENTRATED_PCT: float = 50.0   # >= 50% share across top 5 employers = concentrated
EMPLOYER_TOP5_MODERATE_PCT: float = 25.0       # 25%..49.9% = moderate; < 25% = fragmented
EMPLOYER_LEADER_MIN_SHARE_PCT: float = 15.0    # #1 employer share >= 15% required to avoid Low leader cap
EMPLOYER_LEADER_MIN_GAP_PCT: float = 5.0       # #1 vs #2 lead >= 5.0 pp required to avoid Low leader cap

# Recency confidence thresholds (Amendment B3):
# 7-day velocity insight earns High only when n >= 30 AND >= 70% of dated postings fall within 7 days.
RECENCY_7D_HIGH_MIN_SHARE_PCT: float = 70.0
RECENCY_7D_MIXED_MIN_SHARE_PCT: float = 40.0

# Demand-side proxy thresholds used to judge whether HiringOutlook='Hard to fill' has >= 2 supporting signals (A3/F4).
OUTLOOK_HIGH_RECENCY_7D_PCT: float = 50.0      # >= 50% posted in 7 days indicates active urgency/churn
OUTLOOK_DOMINANT_SKILL_PCT: float = 65.0       # >= 65% concentration in core skill indicates tight gating
OUTLOOK_HIGH_SKILL_BREADTH: int = 8            # >= 8 distinct top canonical skills indicates broad stack ask
OUTLOOK_LOW_PAY_DISCLOSURE_PCT: float = 20.0   # <= 20% disclosed pay signals opaque compensation market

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
ADZUNA_DEFAULT_TARGET_POSTINGS: int = 40  # Exceeds MIN_POSTINGS_ENOUGH within 1 page (50) to save quota
ADZUNA_HTTP_MAX_RETRIES: int = 3      # Tenacity retries for transient HTTP errors
ADZUNA_RETRY_MIN_WAIT_SECONDS: int = 1
ADZUNA_RETRY_MAX_WAIT_SECONDS: int = 16

# Fetch-tool & Pause-2 controls.
ENABLE_PLAN_APPROVAL_PAUSE: bool = False  # Default OFF for CLI/tests; UI enables Pause 2 explicitly
MAX_TOOL_CALLS_PER_FETCH: int = 2         # Max tool calls per fetch attempt (50 results/call)
MAX_TOOL_CALLS_PER_RUN: int = 6           # Hard cap across initial fetch + max 2 broaden retries
MAX_ADZUNA_CALLS_PER_RUN: int = 6         # Hard cap on Adzuna HTTP requests per run (initial + retries)
RELEVANCE_CHECK_BATCH_SIZE: int = 12      # Smaller chunk (12) keeps Groq within output-token / schema limits
POSTING_SNIPPET_MAX_CHARS: int = 400      # Description snippet length passed to relevance filter

# LLM reliability and per-tier cost-guard caps (Amendment B9).
LLM_TIMEOUT_SECONDS: int = 30             # Bounded per-call timeout so stalled providers fail fast to fallback
LLM_SDK_MAX_RETRIES: int = 0              # Disable hidden SDK retry sleeps; our wrapper handles retries/fallback
LLM_MAX_STRUCTURED_RETRIES: int = 2       # Retries before falling back to FALLBACK_LLM_MODEL
FALLBACK_TRANSIENT_RETRIES: int = 2       # Brief retries on fallback HTTP 429/5xx/503 transient spikes
FALLBACK_TRANSIENT_BACKOFF_SECONDS: float = 2.0  # Backoff base (seconds) for transient fallback retries
MAX_OUTPUT_AUDIT_RETRIES: int = 1         # Output guard regenerates brief at most once
MAX_CHEAP_LLM_CALLS_PER_RUN: int = 60     # Guardrail for intake, clarity, extraction, canonicalisation, guards
MAX_MAIN_LLM_CALLS_PER_RUN: int = 5       # Guardrail for final brief generation + at most 1 audit regeneration
MAX_FALLBACK_LLM_CALLS_PER_RUN: int = 40  # Accommodates multi-retry runs when free-tier cheap endpoints hit 429 TPM caps
MAX_LLM_CALLS_PER_RUN: int = (            # Global sum of per-tier LLM caps per run
    MAX_CHEAP_LLM_CALLS_PER_RUN + MAX_MAIN_LLM_CALLS_PER_RUN + MAX_FALLBACK_LLM_CALLS_PER_RUN
)

# Snippet truncation & skill confidence thresholds (Fix Plan F6, A6, B4).
# ADZUNA_SNIPPET_TRUNCATION_WARN_CHARS is derived directly from measuring real Step 3 Adzuna API
# responses ([500, 500, 500] chars, clipped mid-sentence), not guessed.
ADZUNA_SNIPPET_TRUNCATION_WARN_CHARS: int = 500
ADZUNA_SNIPPET_CEILING_LOW_CHARS: int = 480    # Postings sized 480..500 chars indicate API-clipped snippets
ADZUNA_SNIPPET_TRUNCATED_MIN_SHARE: float = 0.50  # Flag truncation when >= 50% of snippets hit ceiling
SKILL_COMPLETE_EXTRACTION_MIN_RATIO: float = 0.90 # >= 90% extraction completeness needed for uncapped skills
SKILL_LOW_EXTRACTION_COMPLETENESS_RATIO: float = 0.70  # < 70% extraction completeness caps skills at Low

# Assessment brief formatting bounds (MarketBrief.summary must be 2-3 sentences).
MIN_SUMMARY_SENTENCES: int = 2
MAX_SUMMARY_SENTENCES: int = 3

# Analysis dimension settings (Step 6 & Fix Plan SP1).
ANALYSIS_DESCRIPTION_MAX_CHARS: int = 500   # Truncates posting text sensibly per batch
EXTRACTION_CHUNK_SIZE: int = 8              # Smaller chunk (8) reduces free-tier TPM & LengthFinishReasonError
EXTRACTION_RETRY_CHUNK_SIZE: int = 4        # Finer chunk size when retrying missing extraction IDs
TOP_EMPLOYERS_LIMIT: int = 10               # Top 5-10 hiring employers reported
TOP_SKILLS_LIMIT: int = 10                  # Top 10 canonical skills reported
RECENCY_WINDOW_SHORT_DAYS: int = 7          # 7-day posting recency bucket
RECENCY_WINDOW_LONG_DAYS: int = 30          # 30-day posting recency bucket
OUTPUTS_DIR: str = "outputs"                # Directory where per-thread brief.json/md are saved
RUN_CACHE_DIR: str = "run_cache"            # Local cache dir for zero-call analysis/brief replays


def _load_env_file() -> None:
    """Load the nearest .env file without overriding pre-set process env vars."""
    cwd_env = find_dotenv(usecwd=True)
    if cwd_env:
        load_dotenv(dotenv_path=cwd_env, override=False)
        return

    project_root_env = Path(__file__).resolve().parents[2] / ".env"
    if project_root_env.is_file():
        load_dotenv(dotenv_path=project_root_env, override=False)


def _validate_provider(provider_name: str, env_label: str) -> str:
    """Normalize and validate an LLM provider identifier."""
    normalized = provider_name.strip().lower()
    if normalized not in SUPPORTED_PROVIDERS:
        supported = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise ConfigError(
            f"Unsupported {env_label} '{provider_name}'. Expected one of: {supported}."
        )
    return normalized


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
        main_provider = _validate_provider(values["LLM_PROVIDER"], "LLM_PROVIDER")
        values["LLM_PROVIDER"] = main_provider

        cheap_raw = os.getenv("CHEAP_LLM_PROVIDER")
        cheap_provider = (
            _validate_provider(cheap_raw, "CHEAP_LLM_PROVIDER")
            if cheap_raw and cheap_raw.strip()
            else main_provider
        )
        values["CHEAP_LLM_PROVIDER"] = cheap_provider

        fallback_raw = os.getenv("FALLBACK_LLM_PROVIDER")
        fallback_provider = (
            _validate_provider(fallback_raw, "FALLBACK_LLM_PROVIDER")
            if fallback_raw and fallback_raw.strip()
            else main_provider
        )
        values["FALLBACK_LLM_PROVIDER"] = fallback_provider

        active_providers = {main_provider, cheap_provider, fallback_provider}
        for provider in sorted(active_providers):
            key_var = SUPPORTED_PROVIDERS[provider].api_key_env
            key_val = os.getenv(key_var)
            if key_val is None or not key_val.strip():
                if key_var not in missing:
                    missing.append(key_var)

        main_spec = SUPPORTED_PROVIDERS[main_provider]
        values["PROVIDER_API_KEY_NAME"] = main_spec.api_key_env
        values["PROVIDER_API_KEY"] = (os.getenv(main_spec.api_key_env) or "").strip()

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
CHEAP_LLM_PROVIDER: str = _CONFIG["CHEAP_LLM_PROVIDER"]
FALLBACK_LLM_PROVIDER: str = _CONFIG["FALLBACK_LLM_PROVIDER"]

LLM_MODEL: str = _CONFIG["LLM_MODEL"]
CHEAP_LLM_MODEL: str = _CONFIG["CHEAP_LLM_MODEL"]
FALLBACK_LLM_MODEL: str = _CONFIG["FALLBACK_LLM_MODEL"]

PROVIDER_API_KEY_NAME: str = _CONFIG["PROVIDER_API_KEY_NAME"]
PROVIDER_API_KEY: str = _CONFIG["PROVIDER_API_KEY"]

GOOGLE_API_KEY: str | None = os.getenv("GOOGLE_API_KEY")
ANTHROPIC_API_KEY: str | None = os.getenv("ANTHROPIC_API_KEY")
OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
DEEPSEEK_API_KEY: str | None = os.getenv("DEEPSEEK_API_KEY")

# Optional per-tier API key overrides so each role (main/cheap/fallback) can use
# a dedicated free-tier key and isolated rate-limit quota without code changes.
MAIN_LLM_API_KEY: str | None = (os.getenv("MAIN_LLM_API_KEY") or "").strip() or None
CHEAP_LLM_API_KEY: str | None = (os.getenv("CHEAP_LLM_API_KEY") or "").strip() or None
FALLBACK_LLM_API_KEY: str | None = (os.getenv("FALLBACK_LLM_API_KEY") or "").strip() or None
