"""Typed LangGraph state definitions for the Talent Market Scout workflow.

Every field in ``AgentState`` carries a one-line comment explaining its role in
routing, human-in-the-loop interrupts, parallel batch merging, or output auditing.
"""

from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, Any, Literal, Required, TypedDict

from scout.schemas import (
    AnalysisSummary,
    ApiQueryMatch,
    CurrencyDecision,
    FallbackEvent,
    GuardVerdict,
    LocationResolution,
    MarketBrief,
    OutputAudit,
    Posting,
    PostingExtraction,
    QuestionAnswer,
    SalaryDecision,
    SearchPlan,
)


class AgentState(TypedDict, total=False):
    """Shared state passed across nodes in the Talent Market Scout StateGraph."""

    # --- Input & guard ---
    raw_request: Required[str]  # Original hiring prompt entered by the user at graph entry.
    user_id: str  # Optional user identifier keying long-term preference memory in LangGraph Store.
    user_specified_currency: bool  # Tracks whether the user explicitly requested a currency vs country default.
    guard_verdict: GuardVerdict | None  # Input-guard verdict screening invalid, unsafe, or injection text.
    rejected_reason: str | None  # Polite refusal message set when the input guard routes to END.

    # --- Parsed request fields & model resolutions ---
    original_role: str | None  # Initial clarified role preserved separately from broadened search scope (Sec 5).
    original_location: str | None  # Initial clarified location preserved untouched when broaden_node widens geography (Sec 5).
    original_seniority: str | None  # Initial clarified seniority preserved so extraction checks match user intent.
    role: str | None  # Target job title or role extracted from the hiring request.
    location: str | None  # Target hiring geography extracted from the hiring request.
    seniority: str | None  # Optional target seniority level specified by the user.
    work_mode: Literal["remote", "on-site", "hybrid"] | None  # Optional remote/on-site/hybrid work preference.
    currency: str | None  # Optional ISO currency code requested by user or recalled from memory.
    location_resolution: LocationResolution | None  # Cheap-LLM check mapping location to Adzuna country support.
    currency_decision: CurrencyDecision | None  # Cheap-LLM choice of target currency and its provenance.

    # --- Clarity & Pause 1 (interrupt / Command(resume=...)) ---
    needs_clarification: bool  # Conditional-edge flag routing ambiguous requests to pause for answers.
    clarifying_questions: list[str]  # Up to MAX_CLARIFYING_QUESTIONS targeted questions for the user.
    user_answers: list[QuestionAnswer]  # Recorded clarifying questions paired with the user's resumed answers.
    clarification_rounds: int  # Number of clarification interrupts completed so far in this thread.

    # --- Search plan & Pause 2 (recommended plan approval) ---
    initial_search_plan: SearchPlan | None  # Unbroadened SearchPlan preserving primary headline query before retries (Sec 4).
    search_plan: SearchPlan | None  # Structured Adzuna search parameters built before fetching jobs.
    plan_approved: bool  # Approval flag indicating whether the user confirmed the search plan.
    plan_edits: str | None  # Optional natural-language edits provided when reviewing the search plan.

    # --- Fetching & broaden-retry loop ---
    run_timestamp: datetime | None  # Fixed UTC timestamp captured once per run for reproducible recency arithmetic.
    all_fetched_postings: list[Posting]  # Complete un-deduplicated list of valid postings fetched across tool calls.
    postings: list[Posting]  # Deduplicated Adzuna job postings collected across fetch attempts.
    duplicate_postings: list[Posting]  # Duplicate postings dropped during deduplication, tracked for exact reconciliation.
    raw_posting_count: int  # Total postings returned by Adzuna before deduplication by posting ID.
    duplicates_removed: int  # Number of duplicate postings dropped across pages or broadened queries.
    relevant_posting_ids: list[str]  # IDs of deduplicated postings judged relevant by the fetch pre-filter.
    prefilter_irrelevant_ids: list[str]  # IDs rejected at fetch pre-filter so extraction never double-processes them.
    prefilter_reasons: dict[str, str]  # Per-posting rationale produced by the fetch pre-filter for auditability.
    market_counts_by_query: dict[str, int]  # Separate API-reported open match counts per title variant (never summed).
    market_total_openings: int | None  # Headline API-reported match count for the original primary query variant.
    market_headline_query: str | None  # Exact Adzuna query string backing market_total_openings (Sec 4).
    market_headline_location: str | None  # Exact Adzuna location parameter backing market_total_openings (Sec 4).
    market_headline_date_range_days: int | None  # Exact max_days_old backing market_total_openings (Sec 4).
    market_query_details: list[ApiQueryMatch]  # Full per-query metadata (query, location, date window, count, timestamp).
    raw_adzuna_responses: list[dict[str, Any]]  # Timestamped raw Adzuna API response metadata persisted to run_cache.
    tool_calls_made: int  # Cumulative search_jobs tool calls executed in this run (capped at MAX_ADZUNA_CALLS_PER_RUN).
    fetch_errors: list[str]  # Non-fatal API or tool errors captured during Adzuna searches.
    retry_count: int  # Count of broaden-and-fetch retries executed so far (max MAX_BROADEN_RETRIES).
    broadened: list[str]  # Log of each query broadening change applied across retries.

    # --- Batch analysis & deterministic aggregation ---
    batch_results: Annotated[list[PostingExtraction], operator.add]  # Additive reducer merging extractions from sequential or parallel Send branches.
    extraction_failed_ids: list[str]  # IDs sent to extraction that still produced no PostingExtraction after retries.
    salary_decisions: list[SalaryDecision]  # Cheap-LLM salary period and plausibility judgements per posting.
    skill_canonical_map: dict[str, str]  # Run-scoped raw-to-canonical skill alias map from the single merge pass.
    skill_category_map: dict[str, Literal["technical", "general"]]  # Maps canonical skills to technical tool/method vs general competency.
    excluded_role_skills: list[str]  # Raw strings flagged as mere echoes of the searched role title (F10).
    analysis_summary: AnalysisSummary | None  # Deterministic counts, quartiles, and shares computed in Python.
    fallback_events: list[FallbackEvent]  # Structured fallback model trigger log classified by exception type and HTTP status.

    # --- Output, auditing & run notes ---
    thread_id: str  # Active LangGraph thread identifier used to save outputs/<thread_id>/.
    brief: MarketBrief | None  # Final structured brief generated by the main LLM from computed metrics.
    brief_markdown: str  # Client-ready Markdown report rendered from the validated MarketBrief.
    brief_paths: dict[str, str]  # File paths of the saved brief.json and brief.md artifacts.
    output_audit: OutputAudit | None  # Cheap-LLM grounding check verifying brief numbers against analysis_summary.
    output_audit_retries: int  # Number of brief regenerations triggered by output-guard failures (max 1).
    assumptions: list[str]  # Explicit assumptions (e.g. annualization or country scope) for run notes.
    questions_asked_and_answers: list[QuestionAnswer]  # Full Q&A audit trail surfaced in MarketBrief.run_notes.
    postings_analysed: int  # Count of deduplicated postings analysed during extraction and aggregation.
    warnings: list[str]  # Transparency warnings (e.g. sparse data after max retries or dropped insights).


class BatchSliceState(TypedDict):
    """Payload passed to each parallel Send worker branch for batch extraction."""

    batch_postings: list[Posting]  # Subset of postings (size <= BATCH_SIZE) assigned to this worker.
    target_role: str  # Requested role context used to judge each posting's relevance.
    target_location: str  # Requested location context used to judge relevance and seniority.
    target_seniority: str | None  # Optional requested seniority level to inform relevance scoring.
