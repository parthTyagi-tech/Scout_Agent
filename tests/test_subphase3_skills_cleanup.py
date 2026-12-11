"""Mock-only unit tests for Fix Plan 1 Sub-Phase 3.

Verifies:
- Single-pass skill canonicalisation BEFORE counting; two aliases in one posting count ONCE (A6)
- Technical skills separated cleanly from general competencies and role echoes (F6, F10)
- Technical skills lead recommendations; snippet evidence note preserved (F6, A6)
- Measured description length tracking & truncation/completeness confidence caps (A6, B4)
- Trivial 30-day recency insight filtering & run notes for plan approval/predicted pay (F10)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from scout import config
from scout.analysis.metrics import compute_analysis_summary, evaluate_metric_evidence
from scout.nodes.analysis import merge_analysis_node
from scout.nodes.write_brief import output_guard_node, write_brief_node
from scout.schemas import (
    FIXED_SKILL_SNIPPET_NOTE,
    CurrencyDecision,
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
    SalaryNormalisation,
    SearchPlan,
    SkillAliasMapping,
    SkillCanonicalisation,
)


def _posting(pid: str, *, desc: str = "Use SQL, Python, and Tableau.") -> Posting:
    return Posting(
        id=pid,
        title="Data Analyst",
        company="Acme",
        location="Bangalore",
        salary_min=None,
        salary_max=None,
        salary_is_predicted=False,
        created=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc) - timedelta(days=2),
        description=desc,
        url=f"https://www.adzuna.in/details/{pid}",
    )


def test_two_aliases_in_same_posting_count_once_after_canonicalisation(monkeypatch, tmp_path) -> None:
    """Two aliases of the same skill inside one posting merge before counting and count ONCE (A6)."""
    monkeypatch.setattr(config, "RUN_CACHE_DIR", str(tmp_path))
    p1 = _posting("al-1")
    p2 = _posting("al-2")

    extractions = [
        PostingExtraction(
            posting_id="al-1",
            is_relevant=True,
            relevance_reason="Relevant",
            technical_skills=["Postgres", "PostgreSQL", "Python"],
            general_competencies=["Stakeholder Management"],
            seniority_guess="mid",
        ),
        PostingExtraction(
            posting_id="al-2",
            is_relevant=True,
            relevance_reason="Relevant",
            technical_skills=["postgres", "Data Analyst"],
            general_competencies=["Stakeholder Management", "Cross-functional Collaboration"],
            seniority_guess="mid",
        ),
    ]

    class _SkillMergeLLM:
        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, _msgs):
                    if schema is SkillCanonicalisation:
                        return SkillCanonicalisation(
                            mappings=[
                                SkillAliasMapping(raw_skill="Postgres", canonical_skill="PostgreSQL", category="technical"),
                                SkillAliasMapping(raw_skill="PostgreSQL", canonical_skill="PostgreSQL", category="technical"),
                                SkillAliasMapping(raw_skill="postgres", canonical_skill="PostgreSQL", category="technical"),
                                SkillAliasMapping(raw_skill="Python", canonical_skill="Python", category="technical"),
                                SkillAliasMapping(
                                    raw_skill="Data Analyst",
                                    canonical_skill="Data Analyst",
                                    category="general",
                                    is_searched_role_only=True,
                                ),
                                SkillAliasMapping(
                                    raw_skill="Stakeholder Management",
                                    canonical_skill="Stakeholder Management",
                                    category="general",
                                ),
                                SkillAliasMapping(
                                    raw_skill="Cross-functional Collaboration",
                                    canonical_skill="Cross-functional Collaboration",
                                    category="general",
                                ),
                            ]
                        )
                    raise AssertionError(f"Unexpected schema: {schema}")

            return _Bound()

    merged = merge_analysis_node(
        {
            "raw_request": "Data Analyst, Bangalore",
            "role": "Data Analyst",
            "thread_id": "sp3-alias",
            "postings": [p1, p2],
            "raw_posting_count": 2,
            "duplicates_removed": 0,
            "prefilter_irrelevant_ids": [],
            "batch_results": extractions,
            "currency_decision": CurrencyDecision(
                currency_code="INR",
                source="country_default",
                reason="India uses INR.",
            ),
        },
        llm_override=_SkillMergeLLM(),
    )

    summary = merged["analysis_summary"]
    tech_by_name = {s.skill: s for s in summary.top_skills}
    gen_by_name = {g.skill: g for g in summary.top_general_competencies}

    # Both aliases in al-1 count ONCE for al-1 + once for al-2 = 2 total (NOT 3!).
    assert tech_by_name["PostgreSQL"].count == 2
    assert tech_by_name["PostgreSQL"].share_pct == 100.0
    assert tech_by_name["Python"].count == 1
    assert "Data Analyst" not in tech_by_name
    assert "Stakeholder Management" not in tech_by_name

    # General competencies tracked separately with their own counts.
    assert gen_by_name["Stakeholder Management"].count == 2
    assert gen_by_name["Stakeholder Management"].category == "general"
    assert gen_by_name["Cross-functional Collaboration"].count == 1


def test_truncated_snippets_and_incomplete_extraction_cap_skill_confidence() -> None:
    """500-char Adzuna snippets cap skill insights & recommendations at Medium; <70% drops to Low (A6, B4)."""
    clipped_desc = "SQL, Python, and Power BI analytics experience required. " + ("x" * 443)
    assert len(clipped_desc) == config.ADZUNA_SNIPPET_TRUNCATION_WARN_CHARS

    postings = [_posting(f"tr-{i}", desc=clipped_desc) for i in range(35)]
    extractions = [
        PostingExtraction(
            posting_id=p.id,
            is_relevant=True,
            relevance_reason="Relevant",
            technical_skills=["SQL", "Python"],
            general_competencies=["Communication"],
            seniority_guess="mid",
        )
        for p in postings
    ]

    summary_trunc = compute_analysis_summary(
        postings=postings,
        extractions=extractions,
        salary_decisions=[],
        canonical_map={"SQL": "SQL", "Python": "Python", "Communication": "Communication"},
        target_currency="INR",
        total_fetched=35,
        duplicates_removed=0,
        reference_time=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc),
        category_map={"SQL": "technical", "Python": "technical", "Communication": "general"},
    )
    assert summary_trunc.avg_description_length == 500.0
    assert summary_trunc.max_description_length == 500
    assert summary_trunc.truncated_snippets_count == 35
    assert summary_trunc.descriptions_truncated is True

    ev_skill = evaluate_metric_evidence("top_skills", summary_trunc, relevant_postings=postings)
    assert ev_skill.confidence == "Medium"
    assert "truncated" in ev_skill.rule.lower()

    # Now drop extraction completeness below 70% (20 of 35 extracted = 57.1%).
    summary_incomplete = compute_analysis_summary(
        postings=postings,
        extractions=extractions[:20],
        salary_decisions=[],
        canonical_map={"SQL": "SQL", "Python": "Python"},
        target_currency="INR",
        total_fetched=35,
        duplicates_removed=0,
        reference_time=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc),
    )
    assert summary_incomplete.extraction_completeness_ratio < config.SKILL_LOW_EXTRACTION_COMPLETENESS_RATIO
    ev_low = evaluate_metric_evidence("top_skills", summary_incomplete, relevant_postings=postings[:20])
    assert ev_low.confidence == "Low"


def test_technical_skills_lead_recommendations_and_trivial_insight_cleanup() -> None:
    """Brief drops trivial 30d recency tautology, leads with technical skills, logs plan/predicted notes (F6, F10)."""
    postings = [_posting(f"cl-{i}") for i in range(15)]
    extractions = [
        PostingExtraction(
            posting_id=p.id,
            is_relevant=True,
            relevance_reason="Relevant",
            technical_skills=["SQL", "Tableau"],
            general_competencies=["Business Acumen"],
            seniority_guess="mid",
        )
        for p in postings
    ]
    summary = compute_analysis_summary(
        postings=postings,
        extractions=extractions,
        salary_decisions=[],
        canonical_map={"SQL": "SQL", "Tableau": "Tableau", "Business Acumen": "Business Acumen"},
        target_currency="INR",
        total_fetched=15,
        duplicates_removed=0,
        reference_time=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc),
        category_map={"SQL": "technical", "Tableau": "technical", "Business Acumen": "general"},
    )
    assert summary.posted_last_30_days_share_pct == 100.0

    plan = SearchPlan(
        title_variants=["Data Analyst"],
        location="Bangalore",
        country_code="in",
        date_range_days=30,
        target_postings=40,
    )

    draft_with_trivial = MarketBrief(
        summary="Fifteen Data Analyst postings in Bangalore require SQL and Tableau. Pay is undisclosed in these snippets.",
        insights=[
            Insight(
                statement="100.0% of postings were published in the last 30 days.",
                confidence="High",
                supporting_postings=15,
                evidence="posted_last_30_days_share_pct = 100.0%",
                metric_key="posted_last_30_days_share_pct",
            ),
            Insight(
                statement="SQL is required in 100.0% of relevant postings.",
                confidence="Medium",
                supporting_postings=15,
                evidence="top_skills[0] = SQL (15/15)",
                metric_key="top_skills",
            ),
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band=SalaryBand(min=None, max=None, currency="INR", period="annual", note="Not disclosed"),
            # Model tries to suggest general competency + role name -> code enforces technical skills!
            top_skills=["Business Acumen", "Data Analyst"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="Demand centers on SQL and Tableau across 15 openings.",
            signals_used=["posting_volume", "top_skill_share_pct"],
        ),
        run_notes=RunNotes(postings_analysed=15),
    )

    class _MockBriefAndAuditLLM:
        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, _msgs):
                    if schema is OutputAudit:
                        return OutputAudit(passes=True)
                    return draft_with_trivial

            return _Bound()

    written = write_brief_node(
        {
            "raw_request": "Data Analyst, Bangalore",
            "role": "Data Analyst",
            "location": "Bangalore",
            "search_plan": plan,
            "plan_approved": True,
            "postings": postings,
            "batch_results": extractions,
            "analysis_summary": summary,
        },
        llm_override=_MockBriefAndAuditLLM(),
    )

    brief = written["brief"]
    # Trivial 30-day recency insight dropped, SQL technical insight kept.
    assert [ins.metric_key for ins in brief.insights] == ["top_skills"]
    # Recommendations led strictly by technical skills with snippet note & confidence.
    assert brief.recommendations.top_skills == ["SQL", "Tableau"]
    assert brief.recommendations.skill_evidence_note == FIXED_SKILL_SNIPPET_NOTE
    assert brief.recommendations.top_skills_confidence == "Medium"
    assert any("search plan approval" in a.lower() for a in brief.run_notes.assumptions)
    assert any("predicted salaries are excluded" in a.lower() for a in brief.run_notes.assumptions)

    # Guard also catches trivial insight if passed uncalibrated brief directly.
    unfiltered_audit = output_guard_node(
        {
            "raw_request": "Data Analyst, Bangalore",
            "search_plan": plan,
            "postings": postings,
            "analysis_summary": summary,
            "brief": draft_with_trivial,
            "output_audit_retries": 0,
        },
        llm_override=_MockBriefAndAuditLLM(),
    )["output_audit"]
    assert unfiltered_audit.passes is False
    assert unfiltered_audit.trivial_insights
