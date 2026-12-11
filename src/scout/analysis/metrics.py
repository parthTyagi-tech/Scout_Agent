"""Deterministic Python market metrics across demand, compensation, and skills.

No LLM arithmetic, no regex, and no hardcoded domain aliases or salary-period
thresholds appear here. All period classifications come from the cheap LLM's
``SalaryDecision`` and are converted solely via constants in ``scout.config``.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from scout import config
from scout.schemas import (
    AnalysisSummary,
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
    return SalaryStats(
        currency=target_currency,
        period="annual",
        sample_count=len(sorted_vals),
        disclosed_count=disclosed_count,
        disclosure_share_pct=disclosure_share_pct,
        predicted_count=predicted_count,
        excluded_implausible_count=excluded_implausible_count,
        min=round(sorted_vals[0], 2),
        p25=round(compute_percentile(sorted_vals, 0.25), 2),
        median=round(compute_percentile(sorted_vals, 0.50), 2),
        p75=round(compute_percentile(sorted_vals, 0.75), 2),
        max=round(sorted_vals[-1], 2),
        note=None,
    )


def compute_skill_frequencies(
    relevant_extractions: list[PostingExtraction],
    canonical_map: dict[str, str],
    *,
    top_limit: int = config.TOP_SKILLS_LIMIT,
) -> list[SkillFrequency]:
    """Count each canonical skill at most once per posting across relevant extractions."""
    total_relevant = len(relevant_extractions)
    if total_relevant == 0:
        return []

    counts: Counter[str] = Counter()
    for ext in relevant_extractions:
        unique_for_posting: set[str] = set()
        for raw_skill in ext.normalized_skills:
            cleaned = raw_skill.strip()
            if not cleaned:
                continue
            canonical = canonical_map.get(cleaned, cleaned).strip()
            if canonical:
                unique_for_posting.add(canonical)
        for skill in unique_for_posting:
            counts[skill] += 1

    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0].casefold()))
    return [
        SkillFrequency(
            skill=skill,
            count=count,
            share_pct=round((count / total_relevant) * 100.0, 1),
        )
        for skill, count in ranked[:top_limit]
    ]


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

    # Dimension 2: Compensation (disclosed, non-predicted, plausible, annualized).
    salary_stats = compute_salary_stats(
        relevant_postings=relevant_postings,
        salary_decisions=salary_decisions,
        target_currency=target_currency,
    )

    # Dimension 3: Canonicalized skills (counted once per posting) + seniority counts.
    top_skills = compute_skill_frequencies(relevant_extractions, canonical_map)
    seniority_counter: Counter[str] = Counter(ext.seniority_guess for ext in relevant_extractions)

    confidence = determine_confidence(relevant_count)
    if not pipeline_counts.reconciled_ok:
        confidence = "Low"
    elif extraction_failed_count > 0 and confidence == "High":
        confidence = "Medium"

    sampled_count = len(postings)
    sampled_rel_share = (
        round((relevant_count / sampled_count) * 100.0, 1) if sampled_count > 0 else 0.0
    )
    counts_by_query = dict(market_counts_by_query or {})
    headline_label = (
        "postings matching this search, as reported by Adzuna "
        "(not filtered for relevance, not de-duplicated across title variants)"
        if market_total_openings is not None
        else ""
    )

    return AnalysisSummary(
        total_fetched=total_fetched,
        duplicates_removed=duplicates_removed,
        relevant_postings=relevant_count,
        irrelevant_postings=pipeline_counts.total_irrelevant,
        confidence_level=confidence,
        salary_stats=salary_stats,
        top_skills=top_skills,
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
        run_timestamp=now_utc,
        market_counts_by_query=counts_by_query,
        market_total_openings=market_total_openings,
        market_headline_label=headline_label,
        sampled_relevant_share_pct=sampled_rel_share,
        pipeline_counts=pipeline_counts,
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
_SKILL_KEYS: frozenset[str] = frozenset({"top_skills", "skills_sample_size"})
_EMPLOYER_KEYS: frozenset[str] = frozenset({"top_employers", "employers_sample_size"})
_VOLUME_KEYS: frozenset[str] = frozenset(
    {
        "relevant_postings",
        "total_fetched",
        "duplicates_removed",
        "irrelevant_postings",
        "seniority_counts",
    }
)


def resolve_metric_evidence(metric_key: str, summary: AnalysisSummary) -> tuple[int, float]:
    """Return (supporting_postings_n, consistency) for an AnalysisSummary metric_key."""
    key = metric_key.strip()
    if key in _SALARY_STAT_KEYS:
        stats = summary.salary_stats
        n = stats.sample_count
        if n == 0 or stats.median is None or stats.median <= 0:
            return n, 0.0
        if stats.p25 is not None and stats.p75 is not None:
            iqr_ratio = (stats.p75 - stats.p25) / stats.median
            consistency = max(0.0, min(1.0, 1.0 - iqr_ratio))
            return n, round(consistency, 3)
        return n, 0.5

    if key in _SALARY_DISCLOSURE_KEYS:
        n = summary.salary_stats.disclosed_count
        if n == 0:
            return 0, 0.0
        consistency = round(summary.salary_stats.disclosure_share_pct / 100.0, 3)
        return n, consistency

    if key in _RECENCY_KEYS:
        n = summary.recency_sample_size
        consistency = round(summary.posted_last_30_days_share_pct / 100.0, 3) if n > 0 else 0.0
        return n, consistency

    if key in _SKILL_KEYS:
        n = summary.skills_sample_size
        top_share = (summary.top_skills[0].share_pct / 100.0) if summary.top_skills else 0.0
        return n, round(top_share, 3)

    if key in _EMPLOYER_KEYS:
        n = summary.employers_sample_size
        ratio = (n / summary.relevant_postings) if summary.relevant_postings > 0 else 0.0
        return n, round(min(1.0, ratio), 3)

    if key in _VOLUME_KEYS:
        n = summary.relevant_postings
        total = summary.relevant_postings + summary.irrelevant_postings
        ratio = (n / total) if total > 0 else 0.0
        return n, round(ratio, 3)

    return summary.relevant_postings, 0.5


def compute_outlook_signals(summary: AnalysisSummary) -> OutlookSignals:
    """Compute demand-side hiring outlook proxy signals from AnalysisSummary."""
    relevant = summary.relevant_postings
    top_3_sum = sum(emp.count for emp in summary.top_employers[:3])
    concentration = round((top_3_sum / relevant) * 100.0, 1) if relevant > 0 else 0.0
    top_skill_share = summary.top_skills[0].share_pct if summary.top_skills else 0.0

    return OutlookSignals(
        posting_volume=relevant,
        employer_concentration_pct=concentration,
        distinct_top_employers_count=len(summary.top_employers),
        recent_7d_share_pct=summary.posted_last_7_days_share_pct,
        recent_30d_share_pct=summary.posted_last_30_days_share_pct,
        pay_disclosure_share_pct=summary.salary_stats.disclosure_share_pct,
        skill_breadth_count=len(summary.top_skills),
        top_skill_share_pct=top_skill_share,
        proxy_caveat=(
            "Demand-side postings only; no candidate-supply or application-rate data is "
            "available from Adzuna, so hiring outlook is a demand-side proxy."
        ),
    )
