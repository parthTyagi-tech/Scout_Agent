"""Deterministic Python market metrics across demand, compensation, and skills.

No LLM arithmetic, no regex, and no hardcoded domain aliases or salary-period
thresholds appear here. All period classifications come from the cheap LLM's
``SalaryDecision`` and are converted solely via constants in ``scout.config``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from scout import config
from scout.schemas import (
    AnalysisSummary,
    ApiQueryMatch,
    ComponentConfidence,
    ConfidenceLevel,
    EmployerFrequency,
    OutlookSignals,
    PipelineCounts,
    Posting,
    PostingExtraction,
    SalaryDecision,
    SalaryPeriod,
    SalaryStats,
    SkillFrequency,
)


def compute_percentile(sorted_values: list[float], q: float) -> float:
    """Compute linear-interpolation quantile q in [0.0, 1.0] on sorted values."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if q < 0.0 or q > 1.0:
        raise ValueError("q must be between 0.0 and 1.0.")
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])

    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def annualize_salary(amount: float, period: SalaryPeriod) -> float | None:
    """Convert a salary figure to annual pay using LLM-classified period + config."""
    multipliers: dict[SalaryPeriod, float] = {
        "annual": 1.0,
        "monthly": float(config.MONTHS_PER_YEAR),
        "weekly": float(config.WORK_WEEKS_PER_YEAR),
        "daily": float(config.WORK_DAYS_PER_YEAR),
        "hourly": float(config.WORK_HOURS_PER_YEAR),
    }
    factor = multipliers.get(period)
    if factor is None:
        return None
    return float(amount) * factor


def determine_confidence(relevant_count: int) -> ConfidenceLevel:
    """Map relevant posting count to High/Medium/Low via config thresholds."""
    if relevant_count >= config.CONFIDENCE_HIGH_MIN_POSTINGS:
        return "High"
    if relevant_count >= config.CONFIDENCE_MEDIUM_MIN_POSTINGS:
        return "Medium"
    return "Low"


def compute_salary_stats(
    relevant_postings: list[Posting],
    salary_decisions: list[SalaryDecision],
    target_currency: str,
) -> SalaryStats:
    """Compute annual midpoint min, p25, median, p75, max, and disclosure share."""
    decision_by_id = {dec.posting_id: dec for dec in salary_decisions}
    total_relevant = len(relevant_postings)
    predicted_count = sum(1 for p in relevant_postings if p.salary_is_predicted)

    disclosed_postings = [
        p
        for p in relevant_postings
        if not p.salary_is_predicted and (p.salary_min is not None or p.salary_max is not None)
    ]
    disclosed_count = len(disclosed_postings)
    disclosure_share_pct = (
        round((disclosed_count / total_relevant) * 100.0, 1) if total_relevant > 0 else 0.0
    )

    excluded_implausible_count = 0
    annual_midpoints: list[float] = []

    for posting in disclosed_postings:
        decision = decision_by_id.get(posting.id)
        if decision is None or not decision.is_plausible or decision.detected_period == "unknown":
            excluded_implausible_count += 1
            continue

        if posting.salary_min is not None and posting.salary_max is not None:
            midpoint = (posting.salary_min + posting.salary_max) / 2.0
        elif posting.salary_min is not None:
            midpoint = posting.salary_min
        else:
            midpoint = float(posting.salary_max or 0.0)

        annual_amount = annualize_salary(midpoint, decision.detected_period)
        if annual_amount is None or annual_amount <= 0.0:
            excluded_implausible_count += 1
            continue

        annual_midpoints.append(round(annual_amount, 2))

    if not annual_midpoints:
        return SalaryStats(
            currency=target_currency,
            period="annual",
            sample_count=0,
            disclosed_count=disclosed_count,
            disclosure_share_pct=disclosure_share_pct,
            predicted_count=predicted_count,
            excluded_implausible_count=excluded_implausible_count,
            min=None,
            p25=None,
            median=None,
            p75=None,
            max=None,
            note="No disclosed, plausible non-predicted salary figures were available in relevant postings.",
        )

    sorted_vals = sorted(annual_midpoints)
    p25_val = round(compute_percentile(sorted_vals, 0.25), 2)
    median_val = round(compute_percentile(sorted_vals, 0.50), 2)
    p75_val = round(compute_percentile(sorted_vals, 0.75), 2)
    return SalaryStats(
        currency=target_currency,
        period="annual",
        sample_count=len(sorted_vals),
        disclosed_count=disclosed_count,
        disclosure_share_pct=disclosure_share_pct,
        predicted_count=predicted_count,
        excluded_implausible_count=excluded_implausible_count,
        min=round(sorted_vals[0], 2),
        p25=p25_val,
        median=median_val,
        p75=p75_val,
        max=round(sorted_vals[-1], 2),
        iqr=round(p75_val - p25_val, 2),
        note=None,
    )


def _aggregate_skills_by_category(
    relevant_extractions: list[PostingExtraction],
    canonical_map: dict[str, str],
    *,
    category_map: dict[str, str] | None = None,
    excluded_skills: set[str] | None = None,
    top_limit: int = config.TOP_SKILLS_LIMIT,
) -> tuple[list[SkillFrequency], list[SkillFrequency]]:
    """Canonicalise aliases BEFORE per-posting deduplication and aggregate by category (F6, A6)."""
    total_relevant = len(relevant_extractions)
    if total_relevant == 0:
        return [], []

    cat_map = category_map or {}
    excluded_cf = {s.strip().casefold() for s in (excluded_skills or set()) if s.strip()}

    tech_counts: Counter[str] = Counter()
    general_counts: Counter[str] = Counter()
    tech_posting_ids: dict[str, list[str]] = {}
    gen_posting_ids: dict[str, list[str]] = {}

    for ext in relevant_extractions:
        per_posting_cat: dict[str, Literal["technical", "general"]] = {}
        sources: list[tuple[list[str], Literal["technical", "general"]]] = [
            (list(ext.technical_skills or []), "technical"),
            (list(ext.general_competencies or []), "general"),
        ]
        # Fall back to legacy normalized_skills if explicit split lists are both empty.
        if not ext.technical_skills and not ext.general_competencies:
            sources = [(list(ext.normalized_skills or []), "technical")]

        for raw_list, default_cat in sources:
            for raw_skill in raw_list:
                cleaned = raw_skill.strip()
                if not cleaned or cleaned.casefold() in excluded_cf:
                    continue
                canonical = canonical_map.get(cleaned, cleaned).strip()
                if not canonical or canonical.casefold() in excluded_cf:
                    continue
                resolved_cat = cat_map.get(canonical, default_cat)
                resolved_literal: Literal["technical", "general"] = (
                    "general" if resolved_cat == "general" else "technical"
                )
                # Prefer 'technical' if both appeared in the same posting; count once per posting.
                if canonical not in per_posting_cat or resolved_literal == "technical":
                    per_posting_cat[canonical] = resolved_literal

        for canonical, resolved_literal in per_posting_cat.items():
            if resolved_literal == "general":
                general_counts[canonical] += 1
                gen_posting_ids.setdefault(canonical, []).append(ext.posting_id)
            else:
                tech_counts[canonical] += 1
                tech_posting_ids.setdefault(canonical, []).append(ext.posting_id)

    def _to_freq_list(
        counter: Counter[str],
        cat: Literal["technical", "general"],
        ids_map: dict[str, list[str]],
    ) -> list[SkillFrequency]:
        ranked = sorted(counter.items(), key=lambda pair: (-pair[1], pair[0].casefold()))
        return [
            SkillFrequency(
                skill=skill,
                count=count,
                share_pct=round((count / total_relevant) * 100.0, 1),
                category=cat,
                posting_ids=ids_map.get(skill, []),
            )
            for skill, count in ranked[:top_limit]
        ]

    return (
        _to_freq_list(tech_counts, "technical", tech_posting_ids),
        _to_freq_list(general_counts, "general", gen_posting_ids),
    )


def compute_skill_frequencies(
    relevant_extractions: list[PostingExtraction],
    canonical_map: dict[str, str],
    *,
    category_map: dict[str, str] | None = None,
    excluded_skills: set[str] | None = None,
    top_limit: int = config.TOP_SKILLS_LIMIT,
) -> list[SkillFrequency]:
    """Count each canonical technical skill at most once per posting (A6)."""
    tech_skills, _ = _aggregate_skills_by_category(
        relevant_extractions,
        canonical_map,
        category_map=category_map,
        excluded_skills=excluded_skills,
        top_limit=top_limit,
    )
    return tech_skills


def _compute_description_length_stats(postings: list[Posting]) -> tuple[float, int, int, bool]:
    """Measure average/max posting description length and detect Adzuna snippet truncation (A6, B4)."""
    if not postings:
        return 0.0, 0, 0, False
    lengths = [len((p.description or "").strip()) for p in postings]
    avg_len = round(sum(lengths) / len(lengths), 1)
    max_len = max(lengths)
    ceiling_hits = sum(
        1
        for length in lengths
        if config.ADZUNA_SNIPPET_CEILING_LOW_CHARS
        <= length
        <= config.ADZUNA_SNIPPET_TRUNCATION_WARN_CHARS
    )
    is_truncated = (
        (ceiling_hits / len(lengths)) >= config.ADZUNA_SNIPPET_TRUNCATED_MIN_SHARE
        or (
            config.ADZUNA_SNIPPET_CEILING_LOW_CHARS
            <= avg_len
            <= config.ADZUNA_SNIPPET_TRUNCATION_WARN_CHARS
        )
    )
    return avg_len, max_len, ceiling_hits, is_truncated


def _compute_employer_concentration(
    ranked_employers: list[tuple[str, int]],
    relevant_count: int,
) -> tuple[float, float, float, Literal["concentrated", "moderate", "fragmented"]]:
    """Compute top-1 share, top-5 share, #1-vs-#2 gap, and market structure label."""
    if relevant_count <= 0 or not ranked_employers:
        return 0.0, 0.0, 0.0, "fragmented"

    top_1_count = ranked_employers[0][1]
    top_5_count = sum(cnt for _, cnt in ranked_employers[:5])
    runner_up_count = ranked_employers[1][1] if len(ranked_employers) > 1 else 0

    top_1_share = round((top_1_count / relevant_count) * 100.0, 1)
    top_5_share = round((top_5_count / relevant_count) * 100.0, 1)
    gap_pct = round(((top_1_count - runner_up_count) / relevant_count) * 100.0, 1)

    if top_5_share >= config.EMPLOYER_TOP5_CONCENTRATED_PCT:
        structure: Literal["concentrated", "moderate", "fragmented"] = "concentrated"
    elif top_5_share >= config.EMPLOYER_TOP5_MODERATE_PCT:
        structure = "moderate"
    else:
        structure = "fragmented"

    return top_1_share, top_5_share, gap_pct, structure


_CONFIDENCE_RANK: dict[ConfidenceLevel, int] = {"Low": 0, "Medium": 1, "High": 2}


def min_confidence(*levels: ConfidenceLevel) -> ConfidenceLevel:
    """Return the lowest ConfidenceLevel among provided component ratings."""
    if not levels:
        return "Low"
    return min(levels, key=lambda lvl: _CONFIDENCE_RANK[lvl])


@dataclass(frozen=True)
class MetricEvidence:
    """Resolved direct evidence count, sample denominator, calibrated confidence, rule, and IDs."""

    n: int
    consistency: float
    confidence: ConfidenceLevel
    rule: str
    posting_ids: list[str]
    sample_n: int = 0
    api_reported_count: int | None = None


def compute_analysis_summary(
    *,
    postings: list[Posting],
    extractions: list[PostingExtraction],
    salary_decisions: list[SalaryDecision],
    canonical_map: dict[str, str],
    target_currency: str,
    total_fetched: int,
    duplicates_removed: int,
    reference_time: datetime | None = None,
    prefilter_irrelevant_ids: list[str] | None = None,
    market_counts_by_query: dict[str, int] | None = None,
    market_total_openings: int | None = None,
    market_headline_query: str = "",
    market_headline_location: str = "",
    market_headline_date_range_days: int | None = None,
    market_query_details: list[ApiQueryMatch] | None = None,
    warnings: list[str] | None = None,
    category_map: dict[str, str] | None = None,
    excluded_skills: set[str] | None = None,
) -> AnalysisSummary:
    """Compute all three market dimensions and disjoint pipeline counts deterministically."""
    now_utc = reference_time or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    extraction_by_id: dict[str, PostingExtraction] = {}
    for ext in extractions:
        extraction_by_id[ext.posting_id] = ext

    # Enforce strict stage isolation: any posting judged irrelevant at fetch_prefilter
    # NEVER enters extraction counts, even if extractions contain a duplicate/stale ID (A4).
    prefilter_irr_set = set(prefilter_irrelevant_ids or [])
    relevant_postings: list[Posting] = []
    relevant_extractions: list[PostingExtraction] = []
    extraction_failed_count = 0
    extraction_irrelevant_count = 0
    sent_to_extraction_count = 0

    for posting in postings:
        if posting.id in prefilter_irr_set:
            continue
        sent_to_extraction_count += 1
        ext = extraction_by_id.get(posting.id)
        if ext is None:
            extraction_failed_count += 1
        elif ext.is_relevant:
            relevant_postings.append(posting)
            relevant_extractions.append(ext)
        else:
            extraction_irrelevant_count += 1

    relevant_count = len(relevant_postings)
    pipeline_counts = PipelineCounts(
        raw_fetched=total_fetched,
        duplicates_removed=duplicates_removed,
        fetch_prefilter_irrelevant=len(prefilter_irr_set),
        sent_to_extraction=sent_to_extraction_count,
        extraction_failed=extraction_failed_count,
        extraction_irrelevant=extraction_irrelevant_count,
        relevant_analysed=relevant_count,
    )

    # Dimension 1: Demand & volume (recency + top hiring employers).
    ages_days: list[float] = []
    last_7_count = 0
    last_30_count = 0
    employer_counts: Counter[str] = Counter()

    for posting in relevant_postings:
        created_dt = posting.created
        if created_dt.tzinfo is None:
            created_dt = created_dt.replace(tzinfo=timezone.utc)
        age = max(0.0, (now_utc - created_dt).total_seconds() / 86400.0)
        ages_days.append(age)
        if age <= config.RECENCY_WINDOW_SHORT_DAYS:
            last_7_count += 1
        if age <= config.RECENCY_WINDOW_LONG_DAYS:
            last_30_count += 1

        company = posting.company.strip()
        if company and company.casefold() != "unknown":
            employer_counts[company] += 1

    median_age = round(compute_percentile(sorted(ages_days), 0.5), 1) if ages_days else None
    last_7_share = round((last_7_count / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0
    last_30_share = round((last_30_count / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0

    ranked_employers = sorted(employer_counts.items(), key=lambda pair: (-pair[1], pair[0].casefold()))
    top_employers = [
        EmployerFrequency(employer=name, count=cnt)
        for name, cnt in ranked_employers[: config.TOP_EMPLOYERS_LIMIT]
    ]
    top_1_share, top_5_share, leader_gap, employer_structure = _compute_employer_concentration(
        ranked_employers,
        relevant_count,
    )

    # Dimension 2: Compensation (disclosed, non-predicted, plausible, annualized).
    salary_stats = compute_salary_stats(
        relevant_postings=relevant_postings,
        salary_decisions=salary_decisions,
        target_currency=target_currency,
    )

    # Dimension 3: Canonicalized technical skills vs general competencies (once per posting) + snippet metrics.
    top_skills, top_general = _aggregate_skills_by_category(
        relevant_extractions,
        canonical_map,
        category_map=category_map,
        excluded_skills=excluded_skills,
    )
    seniority_counter: Counter[str] = Counter(ext.seniority_guess for ext in relevant_extractions)

    avg_desc_len, max_desc_len, truncated_count, descriptions_truncated = (
        _compute_description_length_stats(relevant_postings)
    )
    completeness_ratio = (
        round((relevant_count + extraction_irrelevant_count) / sent_to_extraction_count, 3)
        if sent_to_extraction_count > 0
        else 1.0
    )

    sampled_count = len(postings)
    sampled_rel_share = (
        round((relevant_count / sampled_count) * 100.0, 1) if sampled_count > 0 else 0.0
    )
    counts_by_query = dict(market_counts_by_query or {})
    query_details_list = list(market_query_details or [])
    if market_total_openings is not None and market_headline_query:
        headline_label = (
            f"Adzuna indexed search matches for query '{market_headline_query}' "
            f"(where='{market_headline_location}', max_days_old={market_headline_date_range_days}; "
            "not filtered for relevance, not deduplicated across title variants)"
        )
    elif market_total_openings is not None:
        headline_label = (
            "postings matching primary search, as reported by Adzuna "
            "(not filtered for relevance, not de-duplicated across title variants)"
        )
    else:
        headline_label = ""

    provisional = AnalysisSummary(
        total_fetched=total_fetched,
        duplicates_removed=duplicates_removed,
        relevant_postings=relevant_count,
        irrelevant_postings=pipeline_counts.total_irrelevant,
        confidence_level="Low",
        salary_stats=salary_stats,
        top_skills=top_skills,
        top_general_competencies=top_general,
        top_employers=top_employers,
        seniority_counts=dict(sorted(seniority_counter.items())),
        posting_age_median_days=median_age,
        posted_last_7_days_count=last_7_count,
        posted_last_7_days_share_pct=last_7_share,
        posted_last_30_days_count=last_30_count,
        posted_last_30_days_share_pct=last_30_share,
        recency_sample_size=len(ages_days),
        employers_sample_size=sum(employer_counts.values()),
        skills_sample_size=relevant_count,
        avg_description_length=avg_desc_len,
        max_description_length=max_desc_len,
        truncated_snippets_count=truncated_count,
        descriptions_truncated=descriptions_truncated,
        extraction_completeness_ratio=completeness_ratio,
        top_employer_share_pct=top_1_share,
        top_5_employers_share_pct=top_5_share,
        employer_leader_gap_pct=leader_gap,
        employer_market_structure=employer_structure,
        run_timestamp=now_utc,
        market_counts_by_query=counts_by_query,
        market_total_openings=market_total_openings,
        market_headline_query=market_headline_query,
        market_headline_location=market_headline_location,
        market_headline_date_range_days=market_headline_date_range_days,
        market_query_details=query_details_list,
        market_headline_label=headline_label,
        sampled_relevant_share_pct=sampled_rel_share,
        pipeline_counts=pipeline_counts,
    )

    # Compute per-component confidences and enforce F3 rule: overall <= weakest key component,
    # dropping when extraction failures, warnings, or reconciliation issues exist.
    component_keys = {
        "demand": "relevant_postings",
        "compensation": "salary_stats.median",
        "skills": "top_skills",
        "employer_concentration": "employer_concentration",
    }
    component_confidences: dict[str, ComponentConfidence] = {}
    has_warnings = bool(warnings)
    for comp_name, m_key in component_keys.items():
        ev = evaluate_metric_evidence(m_key, provisional, has_warnings=has_warnings)
        component_confidences[comp_name] = ComponentConfidence(
            n=ev.n,
            confidence=ev.confidence,
            rule=ev.rule,
        )

    overall_conf = min_confidence(*(c.confidence for c in component_confidences.values()))
    if not pipeline_counts.reconciled_ok:
        overall_conf = "Low"
    elif (has_warnings or extraction_failed_count > 0) and overall_conf == "High":
        overall_conf = "Medium"

    return provisional.model_copy(
        update={
            "confidence_level": overall_conf,
            "component_confidences": component_confidences,
        }
    )


def confidence_for(n: int, consistency: float | None = None) -> ConfidenceLevel:
    """Deterministically compute High/Medium/Low confidence from sample size and consistency."""
    if n < config.CONFIDENCE_MEDIUM_MIN_POSTINGS:
        return "Low"
    if consistency is not None and consistency < config.CONFIDENCE_MIXED_MIN_CONSISTENCY:
        return "Low"
    if n >= config.CONFIDENCE_HIGH_MIN_POSTINGS and (
        consistency is None or consistency >= config.CONFIDENCE_HIGH_MIN_CONSISTENCY
    ):
        return "High"
    return "Medium"


_SALARY_STAT_KEYS: frozenset[str] = frozenset(
    {
        "salary_stats",
        "salary_stats.min",
        "salary_stats.p25",
        "salary_stats.median",
        "salary_stats.p75",
        "salary_stats.max",
    }
)
_SALARY_DISCLOSURE_KEYS: frozenset[str] = frozenset(
    {"salary_stats.disclosed_count", "salary_stats.disclosure_share_pct"}
)
_RECENCY_7D_KEYS: frozenset[str] = frozenset(
    {"posted_last_7_days_count", "posted_last_7_days_share_pct"}
)
_RECENCY_KEYS: frozenset[str] = frozenset(
    {
        "posted_last_7_days_count",
        "posted_last_7_days_share_pct",
        "posted_last_30_days_count",
        "posted_last_30_days_share_pct",
        "posting_age_median_days",
        "recency_sample_size",
    }
)
_SKILL_KEYS: frozenset[str] = frozenset(
    {"top_skills", "top_general_competencies", "skills_sample_size"}
)
_EMPLOYER_LEADER_KEYS: frozenset[str] = frozenset({"top_employers"})
_EMPLOYER_CONCENTRATION_KEYS: frozenset[str] = frozenset(
    {
        "employer_concentration",
        "top_5_employers_share_pct",
        "top_employer_share_pct",
        "employers_sample_size",
    }
)
_VOLUME_KEYS: frozenset[str] = frozenset(
    {
        "relevant_postings",
        "market_total_openings",
        "sampled_relevant_share_pct",
        "total_fetched",
        "duplicates_removed",
        "irrelevant_postings",
        "seniority_counts",
    }
)


def _apply_data_quality_cap(
    base_conf: ConfidenceLevel,
    summary: AnalysisSummary,
    *,
    has_warnings: bool = False,
) -> tuple[ConfidenceLevel, str]:
    """Lower confidence when pipeline reconciliation fails or extraction/run warnings exist."""
    reasons: list[str] = []
    conf = base_conf
    if summary.pipeline_counts is not None and not summary.pipeline_counts.reconciled_ok:
        conf = "Low"
        reasons.append("capped to Low (reconciliation mismatch)")
    elif summary.pipeline_counts is not None and summary.pipeline_counts.extraction_failed > 0:
        if conf == "High":
            conf = "Medium"
        reasons.append(f"capped ({summary.pipeline_counts.extraction_failed} extraction_failed)")
    if has_warnings and conf == "High":
        conf = "Medium"
        reasons.append("capped from High (warnings present)")
    return conf, "; ".join(reasons)


def _effective_employer_stats(
    summary: AnalysisSummary,
) -> tuple[float, float, float, Literal["concentrated", "moderate", "fragmented"]]:
    """Read stored employer concentration stats or derive from top_employers for test fixtures."""
    if summary.top_5_employers_share_pct > 0.0 or not summary.top_employers:
        return (
            summary.top_employer_share_pct,
            summary.top_5_employers_share_pct,
            summary.employer_leader_gap_pct,
            summary.employer_market_structure,
        )
    ranked = [(e.employer, e.count) for e in summary.top_employers]
    return _compute_employer_concentration(ranked, summary.relevant_postings)


def _apply_skill_caps(
    base_conf: ConfidenceLevel,
    summary: AnalysisSummary,
) -> tuple[ConfidenceLevel, list[str]]:
    """Cap skill confidence deterministically when snippets are truncated or extraction incomplete (A6)."""
    conf = base_conf
    skill_caps: list[str] = []
    comp_ratio = summary.extraction_completeness_ratio
    if comp_ratio < config.SKILL_LOW_EXTRACTION_COMPLETENESS_RATIO:
        conf = "Low"
        skill_caps.append(
            f"capped to Low (extraction completeness={comp_ratio:.2f} < {config.SKILL_LOW_EXTRACTION_COMPLETENESS_RATIO})"
        )
    else:
        if summary.descriptions_truncated:
            conf = min_confidence(conf, "Medium")
            skill_caps.append(
                f"capped at Medium (truncated Adzuna snippets; avg_len={summary.avg_description_length} <= {config.ADZUNA_SNIPPET_TRUNCATION_WARN_CHARS})"
            )
        if comp_ratio < config.SKILL_COMPLETE_EXTRACTION_MIN_RATIO:
            conf = min_confidence(conf, "Medium")
            skill_caps.append(
                f"capped at Medium (extraction completeness={comp_ratio:.2f} < {config.SKILL_COMPLETE_EXTRACTION_MIN_RATIO})"
            )
    return conf, skill_caps


def evaluate_metric_evidence(
    metric_key: str,
    summary: AnalysisSummary,
    *,
    relevant_postings: list[Posting] | None = None,
    salary_decisions: list[SalaryDecision] | None = None,
    has_warnings: bool = False,
) -> MetricEvidence:
    """Resolve evidence_n, sample_n, api_reported_count, ConfidenceLevel, rule, and IDs (Sec 8)."""
    key = metric_key.strip()
    rel_ids = [p.id for p in (relevant_postings or [])]
    sample_n = summary.relevant_postings

    if key == "market_total_openings":
        api_count = summary.market_total_openings
        base_conf = confidence_for(sample_n, round(summary.sampled_relevant_share_pct / 100.0, 3))
        conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
        q_desc = summary.market_headline_query or "primary query"
        rule = (
            f"API-reported search count={api_count} (query='{q_desc}'); "
            f"sample coverage n={sample_n} ({summary.sampled_relevant_share_pct}% relevant) -> {conf}"
        )
        if cap_note:
            rule += f" [{cap_note}]"
        return MetricEvidence(
            n=0,
            sample_n=sample_n,
            api_reported_count=api_count,
            consistency=round(summary.sampled_relevant_share_pct / 100.0, 3),
            confidence=conf,
            rule=rule,
            posting_ids=[],
        )

    if key in _SALARY_STAT_KEYS:
        stats = summary.salary_stats
        n = stats.sample_count
        if n == 0 or stats.median is None or stats.median <= 0:
            conf, cap_note = _apply_data_quality_cap("Low", summary, has_warnings=has_warnings)
            rule = f"Salary sample evidence_n={n} of {sample_n} (< {config.CONFIDENCE_MEDIUM_MIN_POSTINGS}) -> {conf}"
            return MetricEvidence(n=n, sample_n=sample_n, consistency=0.0, confidence=conf, rule=rule, posting_ids=[])

        if stats.p25 is not None and stats.p75 is not None:
            iqr_ratio = (stats.p75 - stats.p25) / stats.median
            consistency = round(max(0.0, min(1.0, 1.0 - iqr_ratio)), 3)
        else:
            consistency = 0.5
        base_conf = confidence_for(n, consistency)
        conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
        sal_ids: list[str] = []
        if relevant_postings and salary_decisions is not None:
            dec_by_id = {d.posting_id: d for d in salary_decisions}
            for p in relevant_postings:
                dec = dec_by_id.get(p.id)
                if (
                    not p.salary_is_predicted
                    and (p.salary_min is not None or p.salary_max is not None)
                    and dec is not None
                    and dec.is_plausible
                    and dec.detected_period != "unknown"
                ):
                    sal_ids.append(p.id)
        rule = (
            f"Disclosed salary evidence_n={n} of sample_n={sample_n} "
            f"(High >= {config.CONFIDENCE_HIGH_MIN_POSTINGS}, Medium >= {config.CONFIDENCE_MEDIUM_MIN_POSTINGS}), "
            f"IQR consistency={consistency}"
        )
        if cap_note:
            rule += f" [{cap_note}]"
        return MetricEvidence(n=n, sample_n=sample_n, consistency=consistency, confidence=conf, rule=rule, posting_ids=sal_ids)

    if key in _SALARY_DISCLOSURE_KEYS:
        n = summary.relevant_postings
        consistency = 1.0 if n > 0 else 0.0
        base_conf = confidence_for(n, consistency) if n > 0 else "Low"
        conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
        rule = (
            f"Pay disclosure share measured over relevant sample n={n} "
            f"(High >= {config.CONFIDENCE_HIGH_MIN_POSTINGS}, Medium >= {config.CONFIDENCE_MEDIUM_MIN_POSTINGS})"
        )
        if cap_note:
            rule += f" [{cap_note}]"
        return MetricEvidence(n=n, sample_n=sample_n, consistency=consistency, confidence=conf, rule=rule, posting_ids=rel_ids)

    if key in _RECENCY_7D_KEYS:
        n = summary.recency_sample_size
        share_7d = summary.posted_last_7_days_share_pct
        consistency = round(share_7d / 100.0, 3) if n > 0 else 0.0
        if n < config.CONFIDENCE_MEDIUM_MIN_POSTINGS:
            base_conf: ConfidenceLevel = "Low"
        elif n >= config.CONFIDENCE_HIGH_MIN_POSTINGS and share_7d >= config.RECENCY_7D_HIGH_MIN_SHARE_PCT:
            base_conf = "High"
        elif share_7d < config.RECENCY_7D_MIXED_MIN_SHARE_PCT:
            base_conf = "Low"
        else:
            base_conf = "Medium"
        conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
        rule = (
            f"7d recency rule (config): n={n} (High >= {config.CONFIDENCE_HIGH_MIN_POSTINGS}), "
            f"7d_share={share_7d}% (High >= {config.RECENCY_7D_HIGH_MIN_SHARE_PCT}%, "
            f"Low < {config.RECENCY_7D_MIXED_MIN_SHARE_PCT}%) -> {conf}"
        )
        if cap_note:
            rule += f" [{cap_note}]"
        return MetricEvidence(n=n, sample_n=sample_n, consistency=consistency, confidence=conf, rule=rule, posting_ids=rel_ids)

    if key in _RECENCY_KEYS:
        n = summary.recency_sample_size
        consistency = round(summary.posted_last_30_days_share_pct / 100.0, 3) if n > 0 else 0.0
        base_conf = confidence_for(n, consistency)
        conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
        rule = f"Recency sample n={n}, 30d share={summary.posted_last_30_days_share_pct}% -> {conf}"
        if cap_note:
            rule += f" [{cap_note}]"
        return MetricEvidence(n=n, sample_n=sample_n, consistency=consistency, confidence=conf, rule=rule, posting_ids=rel_ids)

    if key.startswith("top_skills.") or key.startswith("top_general_competencies."):
        skill_query = key.split(".", 1)[1].strip().casefold()
        pool = (
            summary.top_general_competencies
            if key.startswith("top_general_competencies.")
            else summary.top_skills
        )
        matched = next((s for s in pool if s.skill.strip().casefold() == skill_query), None)
        if matched is not None:
            evidence_n = matched.count
            consistency = round(matched.share_pct / 100.0, 3)
            # Confidence uses direct skill occurrences (evidence_n) + truncation cap (Sec 8).
            base_conf = confidence_for(evidence_n, consistency)
            conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
            conf, skill_caps = _apply_skill_caps(conf, summary)
            rule = (
                f"Skill '{matched.skill}' evidence_n={evidence_n} of sample_n={sample_n} "
                f"({matched.share_pct}%) -> {conf}"
            )
            all_caps = [c for c in (cap_note, "; ".join(skill_caps)) if c]
            if all_caps:
                rule += f" [{'; '.join(all_caps)}]"
            return MetricEvidence(
                n=evidence_n,
                sample_n=sample_n,
                consistency=consistency,
                confidence=conf,
                rule=rule,
                posting_ids=list(matched.posting_ids),
            )

    if key in _SKILL_KEYS:
        n = summary.skills_sample_size
        freq_list = (
            summary.top_general_competencies
            if key == "top_general_competencies"
            else summary.top_skills
        )
        consistency = round((freq_list[0].share_pct / 100.0), 3) if freq_list else 0.0
        base_conf = confidence_for(n, consistency)
        conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
        conf, skill_caps = _apply_skill_caps(conf, summary)

        rule = (
            f"Skills sample n={n}, top-skill consistency={consistency} "
            f"(High >= {config.CONFIDENCE_HIGH_MIN_CONSISTENCY}) -> {conf}"
        )
        all_caps = [c for c in (cap_note, "; ".join(skill_caps)) if c]
        if all_caps:
            rule += f" [{'; '.join(all_caps)}]"
        return MetricEvidence(n=n, sample_n=sample_n, consistency=consistency, confidence=conf, rule=rule, posting_ids=rel_ids)

    if key in _EMPLOYER_LEADER_KEYS or key in _EMPLOYER_CONCENTRATION_KEYS:
        n = summary.employers_sample_size
        top_1, top_5, gap_pct, structure = _effective_employer_stats(summary)
        consistency = round(top_5 / 100.0, 3)
        known_emp_ids = [
            p.id for p in (relevant_postings or [])
            if p.company.strip() and p.company.strip().casefold() != "unknown"
        ]
        if key in _EMPLOYER_LEADER_KEYS and (
            top_1 < config.EMPLOYER_LEADER_MIN_SHARE_PCT
            or gap_pct < config.EMPLOYER_LEADER_MIN_GAP_PCT
        ):
            base_conf = "Low"
            rule = (
                f"Leader threshold rule (config): top_1_share={top_1}% "
                f"(min {config.EMPLOYER_LEADER_MIN_SHARE_PCT}%), gap={gap_pct}pp "
                f"(min {config.EMPLOYER_LEADER_MIN_GAP_PCT}pp) -> Low"
            )
        else:
            base_conf = confidence_for(n, consistency)
            rule = (
                f"Employer concentration ({structure}): n={n}, top_5_share={top_5}% "
                f"(consistency={consistency}) -> {base_conf}"
            )
        conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
        if cap_note:
            rule += f" [{cap_note}]"
        return MetricEvidence(n=n, sample_n=sample_n, consistency=consistency, confidence=conf, rule=rule, posting_ids=known_emp_ids)

    if key in _VOLUME_KEYS:
        n = summary.relevant_postings
        total = summary.relevant_postings + summary.irrelevant_postings
        consistency = round((n / total), 3) if total > 0 else 0.0
        base_conf = confidence_for(n, consistency)
        conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
        rule = f"Relevant volume n={n} of {total} evaluated (relevance ratio={consistency}) -> {conf}"
        if cap_note:
            rule += f" [{cap_note}]"
        return MetricEvidence(n=n, sample_n=sample_n, consistency=consistency, confidence=conf, rule=rule, posting_ids=rel_ids)

    n = summary.relevant_postings
    base_conf = confidence_for(n, 0.5)
    conf, cap_note = _apply_data_quality_cap(base_conf, summary, has_warnings=has_warnings)
    rule = f"Default metric rule: n={n}, consistency=0.5 -> {conf}"
    if cap_note:
        rule += f" [{cap_note}]"
    return MetricEvidence(n=n, sample_n=sample_n, consistency=0.5, confidence=conf, rule=rule, posting_ids=rel_ids)


def resolve_metric_evidence(metric_key: str, summary: AnalysisSummary) -> tuple[int, float]:
    """Return (supporting_postings_n, consistency) for an AnalysisSummary metric_key."""
    ev = evaluate_metric_evidence(metric_key, summary)
    return ev.n, ev.consistency


def compute_outlook_signals(summary: AnalysisSummary) -> OutlookSignals:
    """Compute demand-side hiring outlook proxy signals from AnalysisSummary."""
    relevant = summary.relevant_postings
    top_3_sum = sum(emp.count for emp in summary.top_employers[:3])
    concentration = round((top_3_sum / relevant) * 100.0, 1) if relevant > 0 else 0.0
    top_1, top_5, gap_pct, structure = _effective_employer_stats(summary)
    top_skill_share = summary.top_skills[0].share_pct if summary.top_skills else 0.0

    supporting_hard: list[str] = []
    if structure == "concentrated":
        supporting_hard.append("top_5_employers_share_pct")
    if summary.posted_last_7_days_share_pct >= config.OUTLOOK_HIGH_RECENCY_7D_PCT:
        supporting_hard.append("recent_7d_share_pct")
    if top_skill_share >= config.OUTLOOK_DOMINANT_SKILL_PCT:
        supporting_hard.append("top_skill_share_pct")
    if len(summary.top_skills) >= config.OUTLOOK_HIGH_SKILL_BREADTH:
        supporting_hard.append("skill_breadth_count")
    if summary.salary_stats.disclosure_share_pct <= config.OUTLOOK_LOW_PAY_DISCLOSURE_PCT and relevant > 0:
        supporting_hard.append("pay_disclosure_share_pct")
    if relevant < config.CONFIDENCE_MEDIUM_MIN_POSTINGS:
        supporting_hard.append("posting_volume")

    return OutlookSignals(
        posting_volume=relevant,
        market_total_openings=summary.market_total_openings,
        employer_concentration_pct=concentration,
        top_employer_share_pct=top_1,
        top_5_employers_share_pct=top_5,
        employer_leader_gap_pct=gap_pct,
        employer_market_structure=structure,
        distinct_top_employers_count=len(summary.top_employers),
        recent_7d_share_pct=summary.posted_last_7_days_share_pct,
        recent_30d_share_pct=summary.posted_last_30_days_share_pct,
        pay_disclosure_share_pct=summary.salary_stats.disclosure_share_pct,
        skill_breadth_count=len(summary.top_skills),
        top_skill_share_pct=top_skill_share,
        hard_to_fill_supporting_signals=supporting_hard,
        proxy_caveat=(
            "Demand-side postings only; no candidate-supply or application-rate data is "
            "available from Adzuna, so hiring outlook is a demand-side proxy."
        ),
    )


def validate_outlook_support(
    rating: Literal["Favourable", "Competitive", "Hard to fill"],
    signals_used: list[str],
    signals: OutlookSignals,
) -> list[str]:
    """Verify rating is backed by >= 2 demand-side signals without high-volume-only inflation (A3)."""
    issues: list[str] = []
    if len(signals_used) < 2:
        issues.append("HiringOutlook.signals_used must include at least 2 distinct OutlookSignals keys.")

    if (
        rating == "Hard to fill"
        and signals.posting_volume >= config.CONFIDENCE_MEDIUM_MIN_POSTINGS
        and signals.employer_market_structure != "concentrated"
    ):
        supported_in_choice = [
            key for key in signals_used if key in signals.hard_to_fill_supporting_signals
        ]
        # High/moderate volume + low employer concentration cannot justify 'Hard to fill' alone (A3).
        if len(supported_in_choice) < 2:
            issues.append(
                "HiringOutlook='Hard to fill' with non-concentrated employer hiring "
                f"({signals.employer_market_structure}) requires at least 2 supporting difficulty "
                f"signals from {signals.hard_to_fill_supporting_signals}, got {supported_in_choice}."
            )
    return issues
