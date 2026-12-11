"""Mock-only unit tests for Fix Plan 1 Sub-Phase 2.

Verifies:
- Employer concentration metrics & Low confidence cap for fragmented leaders (F3, B2)
- Pay disclosure n = relevant_postings vs salary stats n = salary_stats.sample_count (F3)
- Overall brief confidence bounded by weakest key component and run warnings (F3)
- 7-day recency rule driven strictly by config.RECENCY_7D_* constants (B3)
- Q1-Q3 SalaryBand enforcement, small-sample caveat (< CONFIDENCE_HIGH_MIN_POSTINGS),
  and fixed selection-bias caveat (F5, B1, B6)
- HiringOutlook.signals_used + fixed limitations_note + anti-volume-inflation guard (F4, A3)
- OutputAudit deterministic checks: posting_ids, confidence_rule, Q1-Q3, outlook signals (B7)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from scout import config
from scout.analysis.metrics import (
    compute_analysis_summary,
    compute_outlook_signals,
    evaluate_metric_evidence,
    validate_outlook_support,
)
from scout.nodes.write_brief import output_guard_node, write_brief_node
from scout.schemas import (
    FIXED_OUTLOOK_LIMITATIONS_NOTE,
    FIXED_SALARY_SELECTION_BIAS_NOTE,
    HiringOutlook,
    Insight,
    MarketBrief,
    OutputAudit,
    Posting,
    PostingExtraction,
    Recommendations,
    RunNotes,
    SalaryBand,
    SalaryDecision,
)


def _make_sample_set(
    *,
    count: int = 40,
    disclosed_count: int = 6,
    recent_7d_count: int = 10,
    fragmented_employers: bool = True,
) -> tuple[list[Posting], list[PostingExtraction], list[SalaryDecision]]:
    now = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    postings: list[Posting] = []
    extractions: list[PostingExtraction] = []
    salary_decisions: list[SalaryDecision] = []

    for i in range(count):
        days_old = 2 if i < recent_7d_count else 20
        if fragmented_employers:
            if i < 3:
                company = "LeaderCo"
            elif i < 5:
                company = "RunnerCo"
            else:
                company = f"Employer_{i}"
        else:
            company = f"ConcentratedCo_{i % 3}"

        has_pay = i < disclosed_count
        s_min = float(900000 + (i % 5) * 100000) if has_pay else None
        s_max = float(1200000 + (i % 5) * 100000) if has_pay else None
        pid = f"sp2-{i}"
        postings.append(
            Posting(
                id=pid,
                title="Data Analyst",
                company=company,
                location="Bangalore",
                salary_min=s_min,
                salary_max=s_max,
                salary_is_predicted=False,
                salary_currency="INR" if has_pay else None,
                created=now - timedelta(days=days_old),
                description="SQL and Python analytics role.",
                url=f"https://www.adzuna.in/details/{pid}",
            )
        )
        extractions.append(
            PostingExtraction(
                posting_id=pid,
                is_relevant=True,
                relevance_reason="Relevant Data Analyst posting.",
                normalized_skills=["SQL", "Python"],
                seniority_guess="mid",
            )
        )
        if has_pay:
            salary_decisions.append(
                SalaryDecision(
                    posting_id=pid,
                    detected_period="annual",
                    is_plausible=True,
                    reason="Annual INR compensation.",
                )
            )
    return postings, extractions, salary_decisions


def test_fragmented_employers_disclosure_n_and_weakest_component_confidence() -> None:
    """Fragmented leader (3/40 vs 2/40) cannot be High; overall <= weakest component (F3, B2)."""
    postings, extractions, sal_decs = _make_sample_set(
        count=40,
        disclosed_count=6,
        recent_7d_count=10,
        fragmented_employers=True,
    )
    summary = compute_analysis_summary(
        postings=postings,
        extractions=extractions,
        salary_decisions=sal_decs,
        canonical_map={"SQL": "SQL", "Python": "Python"},
        target_currency="INR",
        total_fetched=40,
        duplicates_removed=0,
        reference_time=datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc),
    )

    assert summary.top_employer_share_pct == 7.5
    assert summary.employer_leader_gap_pct == 2.5
    assert summary.employer_market_structure == "fragmented"
    assert summary.top_5_employers_share_pct < config.EMPLOYER_TOP5_MODERATE_PCT

    ev_leader = evaluate_metric_evidence("top_employers", summary, relevant_postings=postings)
    ev_conc = evaluate_metric_evidence("employer_concentration", summary, relevant_postings=postings)
    assert ev_leader.confidence == "Low"
    assert ev_conc.confidence != "High"

    # Pay disclosure share uses relevant sample n=40; salary median uses disclosed sample n=6 (Low).
    ev_disc = evaluate_metric_evidence(
        "salary_stats.disclosure_share_pct",
        summary,
        relevant_postings=postings,
    )
    ev_sal = evaluate_metric_evidence(
        "salary_stats.median",
        summary,
        relevant_postings=postings,
        salary_decisions=sal_decs,
    )
    assert ev_disc.n == 40
    assert ev_sal.n == 6
    assert ev_sal.confidence == "Low"
    assert len(ev_sal.posting_ids) == 6
    assert len(ev_disc.posting_ids) == 40

    # Overall confidence cannot exceed weakest key component (Low salary & fragmented employer).
    assert summary.confidence_level == "Low"
    assert summary.component_confidences["compensation"].confidence == "Low"


def test_recency_7d_confidence_rule_follows_config_thresholds() -> None:
    """7-day recency tag obeys config.RECENCY_7D_* instead of borrowing 30-day share (B3)."""
    ref_ts = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    # 10/40 = 25% (< 40%) -> Low even though 30-day share is 100%!
    p_low, ext_low, s_low = _make_sample_set(count=40, disclosed_count=40, recent_7d_count=10, fragmented_employers=False)
    sum_low = compute_analysis_summary(
        postings=p_low,
        extractions=ext_low,
        salary_decisions=s_low,
        canonical_map={"SQL": "SQL", "Python": "Python"},
        target_currency="INR",
        total_fetched=40,
        duplicates_removed=0,
        reference_time=ref_ts,
    )
    assert evaluate_metric_evidence("posted_last_7_days_share_pct", sum_low).confidence == "Low"

    # 20/40 = 50% (40%..69.9%) -> Medium
    p_med, ext_med, s_med = _make_sample_set(count=40, disclosed_count=40, recent_7d_count=20, fragmented_employers=False)
    sum_med = compute_analysis_summary(
        postings=p_med,
        extractions=ext_med,
        salary_decisions=s_med,
        canonical_map={"SQL": "SQL", "Python": "Python"},
        target_currency="INR",
        total_fetched=40,
        duplicates_removed=0,
        reference_time=ref_ts,
    )
    assert evaluate_metric_evidence("posted_last_7_days_share_pct", sum_med).confidence == "Medium"

    # 30/40 = 75% (>= 70%) -> High
    p_hi, ext_hi, s_hi = _make_sample_set(count=40, disclosed_count=40, recent_7d_count=30, fragmented_employers=False)
    sum_hi = compute_analysis_summary(
        postings=p_hi,
        extractions=ext_hi,
        salary_decisions=s_hi,
        canonical_map={"SQL": "SQL", "Python": "Python"},
        target_currency="INR",
        total_fetched=40,
        duplicates_removed=0,
        reference_time=ref_ts,
    )
    assert evaluate_metric_evidence("posted_last_7_days_share_pct", sum_hi).confidence == "High"


def test_outlook_rejects_high_volume_fragmented_hard_to_fill_and_fixes_limitations() -> None:
    """High volume + low concentration cannot pass as Hard to fill without >= 2 scarcity signals (A3)."""
    postings, extractions, sal_decs = _make_sample_set(
        count=40,
        disclosed_count=35,  # high disclosure (> 20%), so pay opacity is NOT a scarcity signal
        recent_7d_count=10,  # 25% 7d share (< 50%), so urgency is NOT a scarcity signal
        fragmented_employers=True,  # top-5 < 25%, fragmented!
    )
    summary = compute_analysis_summary(
        postings=postings,
        extractions=extractions,
        salary_decisions=sal_decs,
        canonical_map={"SQL": "SQL", "Python": "Python"},
        target_currency="INR",
        total_fetched=40,
        duplicates_removed=0,
        reference_time=datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc),
    )
    signals = compute_outlook_signals(summary)
    assert signals.employer_market_structure == "fragmented"
    issues = validate_outlook_support("Hard to fill", ["posting_volume", "recent_7d_share_pct"], signals)
    assert issues

    bad_outlook_brief = MarketBrief(
        summary="Forty Data Analyst postings exist across Bangalore employers. Demand centers on SQL and Python.",
        insights=[
            Insight(
                statement="Top-5 employers represent a fragmented market.",
                confidence="Low",
                supporting_postings=40,
                evidence="top_5_employers_share_pct",
                metric_key="employer_concentration",
                posting_ids=[p.id for p in postings],
                confidence_rule="Fragmented",
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band=SalaryBand(
                min=summary.salary_stats.p25,
                max=summary.salary_stats.p75,
                currency="INR",
                period="annual",
                sample_count=summary.salary_stats.sample_count,
            ),
            top_skills=["SQL", "Python"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Hard to fill",
            reason="High volume of 40 postings makes hiring hard.",
            signals_used=["posting_volume", "recent_7d_share_pct"],
            limitations_note="Attempted LLM overwrite should be ignored.",
        ),
        run_notes=RunNotes(postings_analysed=40),
    )

    class _PermissiveAuditLLM:
        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, _msgs):
                    if schema is OutputAudit:
                        return OutputAudit(passes=True)
                    return bad_outlook_brief

            return _Bound()

    written = write_brief_node(
        {
            "raw_request": "Data Analyst, Bangalore",
            "postings": postings,
            "batch_results": extractions,
            "salary_decisions": sal_decs,
            "analysis_summary": summary,
        },
        llm_override=_PermissiveAuditLLM(),
    )
    # Fixed limitations_note is always overwritten deterministically in code.
    assert written["brief"].hiring_outlook.limitations_note == FIXED_OUTLOOK_LIMITATIONS_NOTE

    guarded = output_guard_node(
        {
            "raw_request": "Data Analyst, Bangalore",
            "postings": postings,
            "analysis_summary": summary,
            "brief": written["brief"],
            "output_audit_retries": 0,
        },
        llm_override=_PermissiveAuditLLM(),
    )
    assert guarded["output_audit"].passes is False
    assert guarded["output_audit"].invalid_outlook_signals


def test_q1_q3_salary_band_caveats_and_output_audit_structural_flags() -> None:
    """SalaryBand uses Q1-Q3 with caveats (F5/B1/B6); OutputAudit catches missing fields & non-IQR (B7)."""
    postings, extractions, sal_decs = _make_sample_set(
        count=40,
        disclosed_count=12,  # < CONFIDENCE_HIGH_MIN_POSTINGS (30) -> small sample caveat
        recent_7d_count=15,
        fragmented_employers=False,
    )
    summary = compute_analysis_summary(
        postings=postings,
        extractions=extractions,
        salary_decisions=sal_decs,
        canonical_map={"SQL": "SQL", "Python": "Python"},
        target_currency="INR",
        total_fetched=40,
        duplicates_removed=0,
        reference_time=datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc),
    )

    uncalibrated_brief = MarketBrief(
        summary="Forty Data Analyst postings were analysed in Bangalore. Twelve disclose salary.",
        insights=[
            Insight(
                statement="Median pay is reported across 12 postings.",
                confidence="Medium",
                supporting_postings=12,
                evidence="salary_stats.median",
                metric_key="salary_stats.median",
                posting_ids=[],  # missing!
                confidence_rule="",  # missing!
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            # Deliberately wide/wrong band != Q1-Q3
            salary_band=SalaryBand(min=500000.0, max=2500000.0, currency="INR", period="annual"),
            top_skills=["SQL", "Python"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="Active hiring across 40 postings.",
            signals_used=["posting_volume", "top_5_employers_share_pct"],
        ),
        run_notes=RunNotes(postings_analysed=40),
    )

    class _MockBriefAndAuditLLM:
        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, _msgs):
                    if schema is OutputAudit:
                        return OutputAudit(passes=True)
                    return uncalibrated_brief

            return _Bound()

    # 1) Direct audit against uncalibrated brief catches B7 structural gaps deterministically.
    raw_audit = output_guard_node(
        {
            "raw_request": "Data Analyst, Bangalore",
            "postings": postings,
            "analysis_summary": summary,
            "brief": uncalibrated_brief,
            "output_audit_retries": 0,
        },
        llm_override=_MockBriefAndAuditLLM(),
    )["output_audit"]
    assert raw_audit.passes is False
    assert raw_audit.missing_posting_ids is True
    assert raw_audit.missing_confidence_rule is True
    assert raw_audit.salary_band_not_iqr is True

    # 2) write_brief_node deterministically enforces Q1-Q3, small-sample caveat, bias note, posting_ids, rule.
    written = write_brief_node(
        {
            "raw_request": "Data Analyst, Bangalore",
            "postings": postings,
            "batch_results": extractions,
            "salary_decisions": sal_decs,
            "analysis_summary": summary,
        },
        llm_override=_MockBriefAndAuditLLM(),
    )
    band = written["brief"].recommendations.salary_band
    assert band.min == summary.salary_stats.p25
    assert band.max == summary.salary_stats.p75
    assert band.band_basis == "IQR_Q1_to_Q3"
    assert band.sample_count == 12
    assert band.context_min == summary.salary_stats.min
    assert band.context_max == summary.salary_stats.max
    assert band.small_sample_caveat is not None
    assert str(config.CONFIDENCE_HIGH_MIN_POSTINGS) in band.small_sample_caveat
    assert band.selection_bias_note == FIXED_SALARY_SELECTION_BIAS_NOTE
    assert len(written["brief"].insights[0].posting_ids) == 12
    assert written["brief"].insights[0].confidence_rule != ""
