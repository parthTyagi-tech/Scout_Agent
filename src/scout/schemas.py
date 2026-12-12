"""Pydantic v2 structured schemas and validators for the Talent Market Scout.

All LLM structured outputs (``with_structured_output``), fetched job postings,
deterministic analysis summaries, and final market briefs validate against these
models. Zero regular expressions or hardcoded domain lookup tables are used.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, TypeAdapter, field_validator, model_validator

_HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)

from scout.config import (
    MAX_CLARIFYING_QUESTIONS,
    MAX_SUMMARY_SENTENCES,
    MIN_CLARIFYING_QUESTIONS,
    MIN_SUMMARY_SENTENCES,
)


def _require_non_empty(value: str, field_name: str) -> str:
    """Strip whitespace and reject blank strings."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    return cleaned


def _count_sentences(text: str) -> int:
    """Count sentences via terminal punctuation followed by whitespace or EOF.

    Avoids splitting decimal numbers (e.g. ``$120.5k``) or ellipses (``...``)
    without using regular expressions.
    """
    stripped = text.strip()
    if not stripped:
        return 0

    count = 0
    has_content = False
    length = len(stripped)

    for idx, ch in enumerate(stripped):
        if ch in (".", "!", "?"):
            at_end = idx + 1 == length
            followed_by_space = not at_end and stripped[idx + 1].isspace()
            prev_is_punct = idx > 0 and stripped[idx - 1] in (".", "!", "?")
            if (at_end or followed_by_space) and not prev_is_punct and has_content:
                count += 1
                has_content = False
        elif not ch.isspace():
            has_content = True

    if has_content:
        count += 1

    return count


# ---------------------------------------------------------------------------
# Guard, Resolution, Clarity, and Planning Schemas (Cheap LLM)
# ---------------------------------------------------------------------------


class GuardVerdict(BaseModel):
    """Input guard classification filtering off-topic, empty, or injection input."""

    is_valid_hiring_request: bool
    is_safe: bool
    is_prompt_injection: bool
    language: str
    cleaned_request: str
    rejection_reason: str | None = None

    @model_validator(mode="after")
    def _validate_rejection_consistency(self) -> GuardVerdict:
        if (not self.is_valid_hiring_request or not self.is_safe or self.is_prompt_injection) and not (
            self.rejection_reason and self.rejection_reason.strip()
        ):
            raise ValueError("rejection_reason is required when the input guard rejects a request.")
        return self


class LocationResolution(BaseModel):
    """Cheap-LLM resolution of a free-text location to an Adzuna country code."""

    country_code: str
    supported: bool
    normalised_location: str
    confidence: Literal["High", "Medium", "Low"]
    reason: str

    @field_validator("country_code")
    @classmethod
    def _validate_country_code(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if len(cleaned) != 2 or not (cleaned.isalpha() and cleaned.isascii()):
            raise ValueError("country_code must be a 2-letter ASCII code (e.g. 'us', 'gb').")
        return cleaned

    @field_validator("normalised_location", "reason")
    @classmethod
    def _validate_non_empty_text(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)


class CurrencyDecision(BaseModel):
    """Cheap-LLM decision for reporting currency (user-requested or country default)."""

    currency_code: str
    source: Literal["user_requested", "country_default"]
    reason: str

    @field_validator("currency_code")
    @classmethod
    def _validate_currency_code(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not (cleaned.isalpha() and cleaned.isascii()):
            raise ValueError("currency_code must be a 3-letter ASCII ISO code (e.g. 'USD', 'INR').")
        return cleaned

    @field_validator("reason")
    @classmethod
    def _validate_reason(cls, value: str) -> str:
        return _require_non_empty(value, "reason")


class ParsedRequest(BaseModel):
    """Structured hiring request fields parsed by the cheap LLM during intake."""

    role: str | None = None
    location: str | None = None
    seniority: str | None = None
    work_mode: Literal["remote", "on-site", "hybrid"] | None = None
    currency: str | None = None
    extracted_assumptions: list[str] = Field(default_factory=list)

    @field_validator("role", "location", "seniority")
    @classmethod
    def _empty_str_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("currency")
    @classmethod
    def _validate_optional_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        if not cleaned:
            return None
        if len(cleaned) != 3 or not (cleaned.isalpha() and cleaned.isascii()):
            raise ValueError("currency must be a 3-letter ASCII ISO code when provided.")
        return cleaned


class ClarificationAssumptions(BaseModel):
    """Documented assumptions generated when clarification hits the round cap."""

    default_role: str | None = None
    default_location: str | None = None
    assumptions: list[str] = Field(min_length=1)

    @field_validator("assumptions")
    @classmethod
    def _validate_assumptions(cls, values: list[str]) -> list[str]:
        return [_require_non_empty(item, "assumption") for item in values]


class ClarityDecision(BaseModel):
    """Cheap-LLM routing decision on whether the hiring request needs clarification."""

    is_clear: bool
    reason: str
    questions: list[str] = Field(default_factory=list, max_length=MAX_CLARIFYING_QUESTIONS)

    @field_validator("reason")
    @classmethod
    def _validate_reason(cls, value: str) -> str:
        return _require_non_empty(value, "reason")

    @field_validator("questions")
    @classmethod
    def _validate_questions_non_empty(cls, values: list[str]) -> list[str]:
        return [_require_non_empty(q, "question") for q in values]

    @model_validator(mode="after")
    def _validate_clarity_vs_questions(self) -> ClarityDecision:
        if not self.is_clear and len(self.questions) < MIN_CLARIFYING_QUESTIONS:
            raise ValueError(
                f"Ambiguous requests must include at least {MIN_CLARIFYING_QUESTIONS} clarifying question."
            )
        if self.is_clear and len(self.questions) > 0:
            raise ValueError("Clear requests must not include clarifying questions.")
        return self


class SearchPlan(BaseModel):
    """Structured Adzuna query plan approved or edited before fetching postings."""

    title_variants: list[str] = Field(min_length=1)
    location: str
    country_code: str
    date_range_days: int = Field(ge=1)
    target_postings: int = Field(ge=1)
    keywords_to_exclude: list[str] = Field(default_factory=list)

    @field_validator("title_variants")
    @classmethod
    def _validate_title_variants(cls, values: list[str]) -> list[str]:
        cleaned = [_require_non_empty(v, "title_variant") for v in values]
        return cleaned

    @field_validator("location")
    @classmethod
    def _validate_location(cls, value: str) -> str:
        return _require_non_empty(value, "location")

    @field_validator("country_code")
    @classmethod
    def _validate_country_code(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if len(cleaned) != 2 or not (cleaned.isalpha() and cleaned.isascii()):
            raise ValueError("country_code must be a 2-letter ASCII code (e.g. 'us', 'gb').")
        return cleaned


class BroadenDecision(BaseModel):
    """Cheap-LLM proposal for broadening a sparse search query on retry."""

    title_variants: list[str] = Field(min_length=1)
    date_range_days: int = Field(ge=1)
    location: str
    keywords_to_exclude: list[str] = Field(default_factory=list)
    broadening_summary: str

    @field_validator("location", "broadening_summary")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)


# ---------------------------------------------------------------------------
# Posting & Extraction Schemas
# ---------------------------------------------------------------------------


SalaryPeriod = Literal["annual", "monthly", "weekly", "daily", "hourly", "unknown"]
NormalisedSalaryPeriod = Literal["annual", "monthly", "weekly", "daily", "hourly"]
SeniorityLevel = Literal[
    "intern",
    "junior",
    "mid",
    "senior",
    "lead",
    "staff_plus",
    "manager",
    "executive",
    "unspecified",
]
ConfidenceLevel = Literal["High", "Medium", "Low"]


class Posting(BaseModel):
    """Normalized Adzuna job posting record used for analysis and evidence tracing."""

    id: str
    title: str
    company: str = "Unknown"
    location: str
    salary_min: float | None = Field(default=None, ge=0)
    salary_max: float | None = Field(default=None, ge=0)
    salary_is_predicted: bool = False
    salary_currency: str | None = None
    salary_period: SalaryPeriod = "unknown"
    created: datetime
    description: str
    url: str
    source: str = "adzuna"
    query_variant: str | None = None

    @field_validator("url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        validated = _HTTP_URL_ADAPTER.validate_python(value)
        return str(validated)

    @field_validator("id", "title", "location")
    @classmethod
    def _validate_required_strings(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)

    @model_validator(mode="after")
    def _validate_salary_range(self) -> Posting:
        if self.salary_min is not None and self.salary_max is not None:
            if self.salary_max < self.salary_min:
                raise ValueError("salary_max must be greater than or equal to salary_min.")
        return self


class PostingExtraction(BaseModel):
    """Per-posting structured extraction produced by the cheap LLM."""

    posting_id: str
    is_relevant: bool
    relevance_reason: str
    technical_skills: list[str] = Field(default_factory=list)
    general_competencies: list[str] = Field(default_factory=list)
    normalized_skills: list[str] = Field(default_factory=list)
    seniority_guess: SeniorityLevel
    pay_text_found: str | None = None

    @field_validator("posting_id", "relevance_reason")
    @classmethod
    def _validate_required(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)

    @model_validator(mode="after")
    def _sync_skill_lists(self) -> PostingExtraction:
        """Keep legacy normalized_skills and explicit technical/general lists consistent."""
        if not self.technical_skills and not self.general_competencies and self.normalized_skills:
            self.technical_skills = list(self.normalized_skills)
        elif (self.technical_skills or self.general_competencies) and not self.normalized_skills:
            merged: list[str] = []
            for item in [*self.technical_skills, *self.general_competencies]:
                cleaned = item.strip()
                if cleaned and cleaned not in merged:
                    merged.append(cleaned)
            self.normalized_skills = merged
        return self


class BatchAnalysis(BaseModel):
    """Batch wrapper holding per-posting extractions from a single LLM call."""

    extractions: list[PostingExtraction]


class RelevanceDecision(BaseModel):
    """Cheap-LLM relevance check over posting title and snippet before analysis."""

    posting_id: str
    is_relevant: bool
    reason: str

    @field_validator("posting_id", "reason")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)


class RelevanceBatch(BaseModel):
    """Batch wrapper holding relevance decisions for a chunk of postings."""

    decisions: list[RelevanceDecision]


class SalaryDecision(BaseModel):
    """Cheap-LLM classification of salary period and plausibility for one posting."""

    posting_id: str
    detected_period: SalaryPeriod
    is_plausible: bool
    reason: str

    @field_validator("posting_id", "reason")
    @classmethod
    def _validate_required(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)


class SalaryNormalisation(BaseModel):
    """Batch wrapper for cheap-LLM salary period and plausibility decisions."""

    decisions: list[SalaryDecision]


class SkillAliasMapping(BaseModel):
    """Single raw-to-canonical skill mapping produced during run-level merging."""

    raw_skill: str
    canonical_skill: str
    category: Literal["technical", "general"] = "technical"
    is_searched_role_only: bool = False

    @field_validator("raw_skill", "canonical_skill")
    @classmethod
    def _validate_skill_strings(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)


class SkillCanonicalisation(BaseModel):
    """Run-level mapping merging distinct raw skill strings into canonical names."""

    mappings: list[SkillAliasMapping]


# ---------------------------------------------------------------------------
# Deterministic Analysis Summary & Pipeline Reconciliation (Computed in Python)
# ---------------------------------------------------------------------------

TerminalStatus = Literal[
    "duplicate",
    "extraction_failed",
    "judged_irrelevant",
    "relevant_analysed",
]
DecidingStage = Literal["fetch_prefilter", "extraction"]


class FallbackEvent(BaseModel):
    """Structured record of one primary-to-fallback model transition."""

    schema_or_node: str
    exception_type: str
    status_code: int | None = None
    reason_code: str
    primary_model: str = ""
    fallback_model: str = ""


class ApiQueryMatch(BaseModel):
    """Exact per-query Adzuna search metadata paired with its API match count (Section 4)."""

    query: str
    location: str
    country_code: str
    date_range_days: int = Field(ge=1)
    page: int = Field(default=1, ge=1)
    total_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    fetched_at: str
    is_initial_primary: bool = False
    retry_step: int = Field(default=0, ge=0)


class PipelineCounts(BaseModel):
    """Disjoint reconciliation of every fetched posting across terminal statuses and stages."""

    raw_fetched: int = Field(ge=0)
    duplicates_removed: int = Field(ge=0)
    fetch_prefilter_irrelevant: int = Field(ge=0)
    sent_to_extraction: int = Field(ge=0)
    extraction_failed: int = Field(ge=0)
    extraction_irrelevant: int = Field(ge=0)
    relevant_analysed: int = Field(ge=0)
    total_irrelevant: int = Field(default=0, ge=0)
    reconciled_sum: int = Field(default=0, ge=0)
    reconciled_ok: bool = True
    mismatch_detail: str | None = None

    @model_validator(mode="after")
    def _reconcile_without_crashing(self) -> PipelineCounts:
        """Compute reconciliation totals without raising inside the graph (Amendment A4)."""
        self.total_irrelevant = self.fetch_prefilter_irrelevant + self.extraction_irrelevant
        self.reconciled_sum = (
            self.duplicates_removed
            + self.extraction_failed
            + self.total_irrelevant
            + self.relevant_analysed
        )
        extraction_sum = (
            self.extraction_failed + self.extraction_irrelevant + self.relevant_analysed
        )
        fetch_sum = (
            self.duplicates_removed + self.fetch_prefilter_irrelevant + self.sent_to_extraction
        )
        mismatches: list[str] = []
        if fetch_sum != self.raw_fetched:
            mismatches.append(
                f"raw_fetched ({self.raw_fetched}) != duplicates ({self.duplicates_removed}) "
                f"+ fetch_prefilter_irrelevant ({self.fetch_prefilter_irrelevant}) "
                f"+ sent_to_extraction ({self.sent_to_extraction}) [sum={fetch_sum}]"
            )
        if self.reconciled_sum != self.raw_fetched:
            mismatches.append(
                f"raw_fetched ({self.raw_fetched}) != duplicates ({self.duplicates_removed}) "
                f"+ extraction_failed ({self.extraction_failed}) "
                f"+ irrelevant ({self.total_irrelevant}) "
                f"+ relevant_analysed ({self.relevant_analysed}) [sum={self.reconciled_sum}]"
            )
        if extraction_sum != self.sent_to_extraction:
            mismatches.append(
                f"sent_to_extraction ({self.sent_to_extraction}) != extraction_failed "
                f"({self.extraction_failed}) + extraction_irrelevant ({self.extraction_irrelevant}) "
                f"+ relevant_analysed ({self.relevant_analysed}) [sum={extraction_sum}]"
            )
        if mismatches:
            self.reconciled_ok = False
            self.mismatch_detail = "; ".join(mismatches)
        else:
            self.reconciled_ok = True
            self.mismatch_detail = None
        return self


class SkillFrequency(BaseModel):
    """Deterministic frequency count, share, and backing IDs for one canonical skill."""

    skill: str
    count: int = Field(ge=0)
    share_pct: float = Field(ge=0.0, le=100.0)
    category: Literal["technical", "general"] = "technical"
    posting_ids: list[str] = Field(default_factory=list)


class EmployerFrequency(BaseModel):
    """Deterministic posting count for one employer."""

    employer: str
    count: int = Field(ge=0)


class SalaryStats(BaseModel):
    """Deterministic annual compensation statistics computed from plausible postings."""

    currency: str
    period: NormalisedSalaryPeriod = "annual"
    sample_count: int = Field(ge=0)
    disclosed_count: int = Field(default=0, ge=0)
    disclosure_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    predicted_count: int = Field(ge=0)
    excluded_implausible_count: int = Field(ge=0)
    min: float | None = None
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    max: float | None = None
    iqr: float | None = None
    currency_conversion_note: str | None = None
    note: str | None = None


class ComponentConfidence(BaseModel):
    """Deterministic confidence rating and justification rule for one analysis dimension."""

    n: int = Field(ge=0)
    confidence: ConfidenceLevel
    rule: str


class AnalysisSummary(BaseModel):
    """All deterministic counts, percentiles, and distributions computed in Python."""

    total_fetched: int = Field(ge=0)
    duplicates_removed: int = Field(ge=0)
    relevant_postings: int = Field(ge=0)
    irrelevant_postings: int = Field(ge=0)
    confidence_level: ConfidenceLevel
    salary_stats: SalaryStats
    top_skills: list[SkillFrequency] = Field(default_factory=list)
    top_general_competencies: list[SkillFrequency] = Field(default_factory=list)
    top_employers: list[EmployerFrequency] = Field(default_factory=list)
    seniority_counts: dict[str, int] = Field(default_factory=dict)
    posting_age_median_days: float | None = None
    posted_last_7_days_count: int = Field(default=0, ge=0)
    posted_last_7_days_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    posted_last_30_days_count: int = Field(default=0, ge=0)
    posted_last_30_days_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    recency_sample_size: int = Field(default=0, ge=0)
    employers_sample_size: int = Field(default=0, ge=0)
    skills_sample_size: int = Field(default=0, ge=0)
    avg_description_length: float = Field(default=0.0, ge=0.0)
    max_description_length: int = Field(default=0, ge=0)
    truncated_snippets_count: int = Field(default=0, ge=0)
    descriptions_truncated: bool = False
    extraction_completeness_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    top_employer_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    top_5_employers_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    employer_leader_gap_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    employer_market_structure: Literal["concentrated", "moderate", "fragmented"] = "fragmented"
    component_confidences: dict[str, ComponentConfidence] = Field(default_factory=dict)
    run_timestamp: datetime | None = None
    market_counts_by_query: dict[str, int] = Field(default_factory=dict)
    market_total_openings: int | None = None
    market_headline_query: str = ""
    market_headline_location: str = ""
    market_headline_date_range_days: int | None = None
    market_query_details: list[ApiQueryMatch] = Field(default_factory=list)
    market_headline_label: str = ""
    sampled_relevant_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    pipeline_counts: PipelineCounts | None = None


# ---------------------------------------------------------------------------
# Brief & Output Guard Schemas (Main LLM + Cheap Audit LLM)
# ---------------------------------------------------------------------------

FIXED_OUTLOOK_LIMITATIONS_NOTE: str = (
    "Candidate supply, applicant volume, and actual time-to-hire were not measured. "
    "This classification is inferred strictly from available job-posting and employer-distribution signals."
)
FIXED_SALARY_SELECTION_BIAS_NOTE: str = (
    "Selection-bias caveat: employers that choose to disclose compensation in postings "
    "may not be representative of all hiring employers in this market."
)
FIXED_SKILL_SNIPPET_NOTE: str = (
    "Skill frequencies are extracted strictly from Adzuna API description snippets "
    "(external job URLs were not scraped)."
)
FIXED_SUPPLY_DATA_LIMITATION: str = (
    "Candidate supply, applicant counts, and actual time-to-hire are not available from Adzuna; "
    "hiring outlook is a demand-side proxy inferred solely from job postings."
)
FIXED_ADZUNA_COVERAGE_LIMITATION: str = (
    "Adzuna aggregates indexed job boards in supported countries only and is not an exhaustive "
    "census of hidden/internal or unindexed openings."
)
FIXED_API_COUNT_REPRODUCIBILITY_NOTE: str = (
    "Headline market open counts are reported directly by Adzuna per search query at fetch time "
    "(persisted in run_cache/) and are not filtered for relevance or de-duplicated across title variants; "
    "they are API-reported search counts rather than sums derived from evidence.json rows."
)


class Insight(BaseModel):
    """Single evidence-backed market insight referencing a computed metric."""

    statement: str
    confidence: ConfidenceLevel
    supporting_postings: int = Field(ge=0)
    evidence_n: int | None = Field(default=None, ge=0)
    sample_n: int | None = Field(default=None, ge=0)
    api_reported_count: int | None = Field(default=None, ge=0)
    evidence: str
    metric_key: str
    posting_ids: list[str] = Field(default_factory=list)
    confidence_rule: str = ""

    @field_validator("statement", "evidence", "metric_key")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)

    @model_validator(mode="after")
    def _sync_evidence_counts(self) -> Insight:
        if self.evidence_n is None:
            self.evidence_n = self.supporting_postings
        else:
            self.supporting_postings = self.evidence_n
        return self


class OutlookSignals(BaseModel):
    """Deterministic demand-side signals passed to the brief writer as an outlook proxy."""

    posting_volume: int = Field(ge=0)
    market_total_openings: int | None = None
    employer_concentration_pct: float = Field(ge=0.0, le=100.0)
    top_employer_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    top_5_employers_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    employer_leader_gap_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    employer_market_structure: Literal["concentrated", "moderate", "fragmented"] = "fragmented"
    distinct_top_employers_count: int = Field(ge=0)
    recent_7d_share_pct: float = Field(ge=0.0, le=100.0)
    recent_30d_share_pct: float = Field(ge=0.0, le=100.0)
    pay_disclosure_share_pct: float = Field(ge=0.0, le=100.0)
    skill_breadth_count: int = Field(ge=0)
    top_skill_share_pct: float = Field(ge=0.0, le=100.0)
    hard_to_fill_supporting_signals: list[str] = Field(default_factory=list)
    proxy_caveat: str


VALID_OUTLOOK_SIGNAL_KEYS: frozenset[str] = frozenset(
    {
        "posting_volume",
        "market_total_openings",
        "employer_concentration_pct",
        "top_employer_share_pct",
        "top_5_employers_share_pct",
        "employer_leader_gap_pct",
        "employer_market_structure",
        "distinct_top_employers_count",
        "recent_7d_share_pct",
        "recent_30d_share_pct",
        "pay_disclosure_share_pct",
        "skill_breadth_count",
        "top_skill_share_pct",
    }
)


class SalaryBand(BaseModel):
    """Recommended compensation range (Q1 to Q3 IQR) grounded in computed salary statistics."""

    min: float | None = Field(default=None, ge=0)
    max: float | None = Field(default=None, ge=0)
    currency: str
    period: NormalisedSalaryPeriod
    band_basis: Literal["IQR_Q1_to_Q3", "not_disclosed"] = "IQR_Q1_to_Q3"
    sample_count: int = Field(default=0, ge=0)
    context_min: float | None = Field(default=None, ge=0)
    context_max: float | None = Field(default=None, ge=0)
    small_sample_caveat: str | None = None
    selection_bias_note: str = FIXED_SALARY_SELECTION_BIAS_NOTE
    note: str | None = None

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not (cleaned.isalpha() and cleaned.isascii()):
            raise ValueError("currency must be a 3-letter ASCII ISO code.")
        return cleaned

    @model_validator(mode="after")
    def _validate_band_order(self) -> SalaryBand:
        if self.min is not None and self.max is not None and self.max < self.min:
            raise ValueError("salary_band.max must be greater than or equal to salary_band.min.")
        return self


class Recommendations(BaseModel):
    """Actionable client recommendations grounded in the analysed postings."""

    suggested_job_title: str
    salary_band: SalaryBand
    top_skills: list[str] = Field(min_length=1)
    top_skills_confidence: ConfidenceLevel = "Low"
    top_skills_confidence_rule: str = ""
    skill_evidence_note: str = FIXED_SKILL_SNIPPET_NOTE

    @field_validator("suggested_job_title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        return _require_non_empty(value, "suggested_job_title")

    @field_validator("top_skills")
    @classmethod
    def _validate_top_skills(cls, values: list[str]) -> list[str]:
        return [_require_non_empty(s, "top_skill") for s in values]


class HiringOutlook(BaseModel):
    """Overall market difficulty rating with one-line reason, >= 2 signal keys, and fixed caveat."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    classification_label: str = "Provisional demand-side classification"
    reason: str
    signals_used: list[str] = Field(min_length=2)
    limitations_note: str = FIXED_OUTLOOK_LIMITATIONS_NOTE

    @field_validator("reason")
    @classmethod
    def _validate_single_line_reason(cls, value: str) -> str:
        cleaned = _require_non_empty(value, "reason")
        if "\n" in cleaned or "\r" in cleaned:
            raise ValueError("HiringOutlook.reason must be a single line with no line breaks.")
        return cleaned

    @field_validator("signals_used")
    @classmethod
    def _validate_signals_used(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        invalid: list[str] = []
        for raw_key in values:
            key = raw_key.strip()
            if not key:
                continue
            if key not in VALID_OUTLOOK_SIGNAL_KEYS:
                invalid.append(key)
            elif key not in cleaned:
                cleaned.append(key)
        if invalid:
            raise ValueError(
                f"Unknown outlook signal key(s): {', '.join(invalid)}. "
                f"Expected keys from OutlookSignals."
            )
        if len(cleaned) < 2:
            raise ValueError("HiringOutlook.signals_used must reference at least 2 distinct signal keys.")
        return cleaned


class QuestionAnswer(BaseModel):
    """Single clarifying question asked to the user and its recorded answer."""

    question: str
    answer: str

    @field_validator("question", "answer")
    @classmethod
    def _validate_qa(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)


class ModelUsageRecord(BaseModel):
    """Per-model call and token summary tagged with tier role (cheap, main, fallback)."""

    model_name: str
    role: str = "unknown"
    calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class DataQualityAndLimitations(BaseModel):
    """Deterministic Data Quality & Limitations section populated strictly from computed facts (F8)."""

    run_timestamp: datetime | None = None
    role: str = ""
    location: str = ""
    overall_confidence: ConfidenceLevel = "Low"
    pipeline_counts: PipelineCounts | None = None
    market_total_openings: int | None = None
    market_counts_by_query: dict[str, int] = Field(default_factory=dict)
    market_headline_label: str = ""
    sampled_postings_count: int = Field(default=0, ge=0)
    sampled_relevant_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    salary_disclosed_count: int = Field(default=0, ge=0)
    salary_disclosure_share_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    salary_sample_count: int = Field(default=0, ge=0)
    salary_predicted_excluded_count: int = Field(default=0, ge=0)
    salary_implausible_excluded_count: int = Field(default=0, ge=0)
    avg_description_length: float = Field(default=0.0, ge=0.0)
    max_description_length: int = Field(default=0, ge=0)
    descriptions_truncated: bool = False
    extraction_failed_count: int = Field(default=0, ge=0)
    models_used: list[ModelUsageRecord] = Field(default_factory=list)
    fallback_events: list[FallbackEvent] = Field(default_factory=list)
    date_window_days: int | None = None
    supply_data_limitation: str = FIXED_SUPPLY_DATA_LIMITATION
    adzuna_coverage_limitation: str = FIXED_ADZUNA_COVERAGE_LIMITATION
    skills_snippet_limitation: str = FIXED_SKILL_SNIPPET_NOTE
    api_market_count_reproducibility_note: str = FIXED_API_COUNT_REPRODUCIBILITY_NOTE


class RunNotes(BaseModel):
    """Audit trail of clarifications, sample size, assumptions, and warnings."""

    questions_and_answers: list[QuestionAnswer] = Field(default_factory=list)
    postings_analysed: int = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBriefDraft(BaseModel):
    """Lightweight LLM-facing brief schema without dict-heavy embedded summaries (Gemini OpenAPI safe)."""

    summary: str
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes

    @field_validator("summary")
    @classmethod
    def _validate_summary_sentences(cls, value: str) -> str:
        cleaned = _require_non_empty(value, "summary")
        sentence_count = _count_sentences(cleaned)
        if sentence_count < MIN_SUMMARY_SENTENCES or sentence_count > MAX_SUMMARY_SENTENCES:
            raise ValueError(
                f"summary must contain {MIN_SUMMARY_SENTENCES} to {MAX_SUMMARY_SENTENCES} "
                f"sentences (found {sentence_count})."
            )
        return cleaned


class MarketBrief(BaseModel):
    """Final client-ready Talent Market Brief and single-source JSON representation (F9)."""

    role: str = ""
    location: str = ""
    original_user_intent: str = ""
    actual_retrieval_scope: str = ""
    summary: str
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    metrics_summary: AnalysisSummary | None = None
    data_quality: DataQualityAndLimitations | None = None
    retry_count: int = Field(default=0, ge=0)
    broadened: list[str] = Field(default_factory=list)
    fetch_errors: list[str] = Field(default_factory=list)
    consistency_checks_passed: bool | None = None

    @field_validator("summary")
    @classmethod
    def _validate_summary_sentences(cls, value: str) -> str:
        cleaned = _require_non_empty(value, "summary")
        sentence_count = _count_sentences(cleaned)
        if sentence_count < MIN_SUMMARY_SENTENCES or sentence_count > MAX_SUMMARY_SENTENCES:
            raise ValueError(
                f"summary must contain {MIN_SUMMARY_SENTENCES} to {MAX_SUMMARY_SENTENCES} "
                f"sentences (found {sentence_count})."
            )
        return cleaned


class OutputAudit(BaseModel):
    """Cheap-LLM and deterministic grounding audit verifying MarketBrief against AnalysisSummary."""

    passes: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    number_mismatches: list[str] = Field(default_factory=list)
    schema_issues: list[str] = Field(default_factory=list)
    sensitive_content: list[str] = Field(default_factory=list)
    missing_posting_ids: bool = False
    missing_confidence_rule: bool = False
    salary_band_not_iqr: bool = False
    invalid_outlook_signals: list[str] = Field(default_factory=list)
    trivial_insights: list[str] = Field(default_factory=list)
