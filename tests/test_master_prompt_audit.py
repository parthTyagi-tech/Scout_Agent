"""Comprehensive Section 15 audit tests covering Master Prompt fixes and invariants."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scout import config
from scout.analysis.evidence import build_evidence_payload
from scout.analysis.metrics import compute_analysis_summary, evaluate_metric_evidence
from scout.analysis.render import render_brief_markdown
from scout.graph import build_graph, create_checkpointer
from scout.nodes.fetch import broaden_node, fetch_node
from scout.nodes.plan import plan_node
from scout.nodes.write_brief import (
    _build_run_notes,
    render_and_save_node,
    write_brief_node,
)
from scout.schemas import (
    ClarificationAssumptions,
    ClarityDecision,
    CurrencyDecision,
    GuardVerdict,
    HiringOutlook,
    Insight,
    LocationResolution,
    MarketBrief,
    OutputAudit,
    ParsedRequest,
    PipelineCounts,
    Posting,
    PostingExtraction,
    Recommendations,
    RunNotes,
    SalaryBand,
    SalaryDecision,
    SearchPlan,
    SkillAliasMapping,
)
from verify_brief import verify_brief_data


def _make_posting(
    pid: str,
    *,
    title: str = "Junior Software Engineer",
    company: str = "Acme",
    location: str = "Bangalore, Karnataka",
    salary_min: float | None = None,
    salary_max: float | None = None,
    predicted: bool = False,
    description: str = "Python SQL",
    query_variant: str = "Junior Software Engineer",
) -> Posting:
    return Posting(
        id=pid,
        title=title,
        company=company,
        location=location,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=predicted,
        salary_currency="INR" if (salary_min is not None or salary_max is not None) else None,
        salary_period="unknown",
        created=datetime(2026, 12, 10, tzinfo=timezone.utc),
        description=description,
        url=f"https://example.com/{pid}",
        query_variant=query_variant,
        source="adzuna",
    )


def test_headline_api_count_preserved_and_retry2_enforces_broadened_location() -> None:
    """Initial primary query count stays headline across broaden retries & Retry 2 forces broadened location."""
    initial_plan = SearchPlan(
        title_variants=["Junior Software Engineer", "Software Engineer"],
        location="Bangalore, India",
        country_code="in",
        date_range_days=30,
        target_postings=40,
    )
    broadened_plan = SearchPlan(
        title_variants=["Software Developer", "Junior Software Engineer"],
        location="Karnataka, India",
        country_code="in",
        date_range_days=90,
        target_postings=40,
    )

    class _StubToolLLM:
        def bind_tools(self, _tools):
            class _Bound:
                def invoke(self, _msgs):
                    # Even if LLM proposes old city name, fetch_node retry 2 must enforce Karnataka, India.
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc-1",
                                "name": "search_jobs",
                                "args": {
                                    "what": "Software Developer",
                                    "where": "Bangalore",
                                    "country": "in",
                                    "max_days_old": 30,
                                    "page": 1,
                                    "results_per_page": 50,
                                },
                            }
                        ],
                    )

            return _Bound()

    seen_requests: list[dict] = []

    def _fake_requests_get(_url: str, *, params: dict, timeout: int = 15):
        seen_requests.append(dict(params))
        what = params["what"]
        where = params["where"]
        payload = {
            "count": 3356 if what == "Software Developer" else 15,
            "results": [
                {
                    "id": f"sd-{i}",
                    "title": "Software Developer",
                    "company": {"display_name": f"Co{i}"},
                    "location": {"display_name": where},
                    "created": "2026-12-10T00:00:00Z",
                    "description": "Python",
                    "redirect_url": "https://example.com/1",
                }
                for i in range(2)
            ]
            if what == "Software Developer"
            else [],
        }
        return type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: payload})()

    # Initial primary run captured headline count = 15.
    state = {
        "role": "Software Engineer",
        "original_role": "Software Engineer",
        "location": "Bangalore, India",
        "original_location": "Bangalore, India",
        "original_seniority": "Junior",
        "search_plan": broadened_plan,
        "initial_search_plan": initial_plan,
        "retry_count": 2,
        "market_counts_by_query": {"Junior Software Engineer": 15, "Junior Software Developer": 13},
        "market_total_openings": 15,
        "market_headline_query": "Junior Software Engineer",
        "market_headline_location": "Bangalore, India",
        "market_headline_date_range_days": 30,
        "market_query_details": [],
        "raw_adzuna_responses": [],
        "raw_posting_count": 15,
    }
    with patch("scout.tools.requests.get", side_effect=_fake_requests_get):
        out = fetch_node(state, llm_override=_StubToolLLM())

    assert seen_requests[0]["where"] == "Karnataka, India"
    assert seen_requests[0]["max_days_old"] == 90

    assert out["market_total_openings"] == 15
    assert out["market_headline_query"] == "Junior Software Engineer"
    assert out["market_counts_by_query"]["Software Developer"] == 3356
    assert out["market_query_details"][0].location == "Karnataka, India"
    assert out["market_query_details"][0].date_range_days == 90

    # Verify broaden_node leaves original_location intact even when Retry 2 expands search_plan.location.
    class _BroadenLLM:
        def with_structured_output(self, _schema):
            class _Bound:
                def invoke(self, _msgs):
                    from scout.schemas import BroadenDecision

                    return BroadenDecision(
                        title_variants=["Software Developer"],
                        location="Karnataka, India",
                        date_range_days=90,
                        keywords_to_exclude=[],
                        broadening_summary="Expand geography from Bangalore to Karnataka.",
                    )

            return _Bound()

    b_out = broaden_node(
        {
            "role": "Software Engineer",
            "location": "Bangalore, India",
            "original_location": "Bangalore, India",
            "retry_count": 1,
            "search_plan": initial_plan,
        },
        llm_override=_BroadenLLM(),
    )
    assert b_out["search_plan"].location == "Karnataka, India"
    assert "location" not in b_out


def test_sparse_warning_replaces_prefilter_candidate_warning_with_exact_19_count() -> None:
    """Only one unified sparse warning citing relevant_postings (e.g. 19) survives to RunNotes."""
    summary = compute_analysis_summary(
        postings=[_make_posting(f"p-{i}") for i in range(20)],
        extractions=[
            PostingExtraction(
                posting_id=f"p-{i}",
                is_relevant=(i < 19),
                relevance_reason="Matches" if i < 19 else "Too senior",
                seniority_guess="junior" if i < 19 else "senior",
                normalized_skills=["Python"],
                technical_skills=["Python"],
            )
            for i in range(20)
        ],
        salary_decisions=[],
        canonical_map={},
        target_currency="INR",
        total_fetched=78,
        duplicates_removed=12,
        prefilter_irrelevant_ids=[f"irr-{j}" for j in range(46)],
    )
    assert summary.pipeline_counts is not None
    assert summary.pipeline_counts.reconciled_ok is True
    assert summary.relevant_postings == 19

    notes, warnings = _build_run_notes(
        {
            "retry_count": 2,
            "warnings": [
                "Sparse market evidence at fetch pre-filter: only 20 candidate posting(s) "
                "matched after 2 broadening retries (target: 30); proceeding to full extraction."
            ],
        },
        summary,
    )
    assert len(warnings) == 1
    assert "19 relevant postings found after 2 broadening retries" in warnings[0]
    assert "20 relevant" not in warnings[0]
    assert notes.warnings == warnings


def test_pipeline_dual_stage_reconciliation_catches_stage_mismatches() -> None:
    """PipelineCounts flags mismatched fetch stage sum and extraction stage sum loudly without crashing."""
    bad = PipelineCounts(
        raw_fetched=78,
        duplicates_removed=12,
        fetch_prefilter_irrelevant=46,
        sent_to_extraction=20,
        extraction_failed=0,
        extraction_irrelevant=0,
        relevant_analysed=19,
    )
    assert bad.reconciled_ok is False
    assert bad.mismatch_detail is not None
    assert "sent_to_extraction (20)" in bad.mismatch_detail


def test_salary_all_periods_and_four_observation_regression_with_iqr() -> None:
    """Verify hourly/daily/weekly/monthly/annual conversions plus exact 4-record INR quartile math."""
    # Check hourly (2080), daily (260), weekly (52), monthly (12), annual (1)
    period_postings = [
        _make_posting("h", salary_min=50.0, salary_max=50.0),      # 50 * 2080 = 104,000
        _make_posting("d", salary_min=400.0, salary_max=400.0),    # 400 * 260 = 104,000
        _make_posting("w", salary_min=2000.0, salary_max=2000.0),  # 2000 * 52 = 104,000
        _make_posting("m", salary_min=10000.0, salary_max=10000.0),# 10000 * 12 = 120,000
        _make_posting("a", salary_min=150000.0, salary_max=150000.0),
    ]
    period_exts = [
        PostingExtraction(
            posting_id=p.id,
            is_relevant=True,
            relevance_reason="ok",
            seniority_guess="junior",
        )
        for p in period_postings
    ]
    period_decs = [
        SalaryDecision(posting_id="h", detected_period="hourly", is_plausible=True, confidence=0.9, reason="hourly"),
        SalaryDecision(posting_id="d", detected_period="daily", is_plausible=True, confidence=0.9, reason="daily"),
        SalaryDecision(posting_id="w", detected_period="weekly", is_plausible=True, confidence=0.9, reason="weekly"),
        SalaryDecision(posting_id="m", detected_period="monthly", is_plausible=True, confidence=0.9, reason="monthly"),
        SalaryDecision(posting_id="a", detected_period="annual", is_plausible=True, confidence=0.9, reason="annual"),
    ]
    p_sum = compute_analysis_summary(
        postings=period_postings,
        extractions=period_exts,
        salary_decisions=period_decs,
        canonical_map={},
        target_currency="INR",
        total_fetched=len(period_postings),
        duplicates_removed=0,
    )
    assert p_sum.salary_stats.sample_count == 5
    assert p_sum.salary_stats.min == 104000.0
    assert p_sum.salary_stats.median == 104000.0
    assert p_sum.salary_stats.max == 150000.0

    # Exact regression on the 4 INR observations audited in Section 6: 350k, 600k, 3.5M, 3.9M.
    four_postings = [
        _make_posting("5925676203", salary_min=250000.0, salary_max=450000.0),
        _make_posting("5925631472", salary_min=400000.0, salary_max=800000.0),
        _make_posting("5925676170", salary_min=2000000.0, salary_max=5000000.0),
        _make_posting("5972375243", salary_min=3000000.0, salary_max=4800000.0),
    ]
    four_exts = [
        PostingExtraction(
            posting_id=p.id,
            is_relevant=True,
            relevance_reason="ok",
            seniority_guess="junior",
        )
        for p in four_postings
    ]
    four_decs = [
        SalaryDecision(posting_id=p.id, detected_period="annual", is_plausible=True, confidence=0.9, reason="annual")
        for p in four_postings
    ]
    summary = compute_analysis_summary(
        postings=four_postings,
        extractions=four_exts,
        salary_decisions=four_decs,
        canonical_map={},
        target_currency="INR",
        total_fetched=len(four_postings),
        duplicates_removed=0,
    )
    assert summary.salary_stats.min == 350000.0
    assert summary.salary_stats.p25 == 537500.0
    assert summary.salary_stats.median == 2050000.0
    assert summary.salary_stats.p75 == 3600000.0
    assert summary.salary_stats.max == 3900000.0
    assert summary.salary_stats.iqr == 3062500.0


def test_evidence_n_vs_sample_n_and_single_source_sections_a_to_g(tmp_path: Path, monkeypatch) -> None:
    """Insight tracks evidence_n vs sample_n vs api_reported_count and brief passes verify_brief."""
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))

    postings = [
        _make_posting(
            "p1",
            company="Cisco",
            salary_min=400000.0,
            salary_max=800000.0,
            description="C" * 500,
        ),
        _make_posting("p2", company="", description=""),  # empty description + missing company
        _make_posting("p3", company="Unknown", description="Python CSS"),
        _make_posting("p4", company="Acme", description="CSS React"),
    ]
    extractions = [
        PostingExtraction(
            posting_id="p1",
            is_relevant=True,
            relevance_reason="Matches",
            seniority_guess="junior",
            technical_skills=["CSS", "React"],
            general_competencies=["Communication"],
            normalized_skills=["CSS", "React", "Communication"],
        ),
        PostingExtraction(
            posting_id="p2",
            is_relevant=True,
            relevance_reason="Matches",
            seniority_guess="junior",
            technical_skills=[],
            general_competencies=[],
            normalized_skills=[],
        ),
        PostingExtraction(
            posting_id="p3",
            is_relevant=True,
            relevance_reason="Matches",
            seniority_guess="junior",
            technical_skills=["CSS", "Python"],
            general_competencies=[],
            normalized_skills=["CSS", "Python"],
        ),
        PostingExtraction(
            posting_id="p4",
            is_relevant=True,
            relevance_reason="Matches",
            seniority_guess="junior",
            technical_skills=["CSS", "React", "css"],
            general_competencies=[],
            normalized_skills=["CSS", "React"],
        ),
    ]
    sal_decisions = [
        SalaryDecision(posting_id="p1", detected_period="annual", is_plausible=True, confidence=0.9, reason="annual")
    ]
    run_ts = datetime(2026, 12, 12, 6, 0, tzinfo=timezone.utc)
    summary = compute_analysis_summary(
        postings=postings,
        extractions=extractions,
        salary_decisions=sal_decisions,
        canonical_map={"css": "CSS"},
        target_currency="INR",
        total_fetched=4,
        duplicates_removed=0,
        reference_time=run_ts,
        market_counts_by_query={"Junior Software Engineer": 15},
        market_total_openings=15,
        market_headline_query="Junior Software Engineer",
        market_headline_location="Bangalore, India",
        market_headline_date_range_days=30,
    )
    assert summary.employers_sample_size == 2  # p2 ("") and p3 ("Unknown") excluded
    assert summary.top_skills[0].skill == "CSS"
    assert summary.top_skills[0].count == 3  # p1, p3, p4 (css counted once on p4)
    assert summary.top_skills[0].posting_ids == ["p1", "p3", "p4"]

    ev_css = evaluate_metric_evidence("top_skills.CSS", summary, relevant_postings=postings)
    assert ev_css.n == 3
    assert ev_css.sample_n == 4
    assert ev_css.posting_ids == ["p1", "p3", "p4"]

    ev_api = evaluate_metric_evidence("market_total_openings", summary, relevant_postings=postings)
    assert ev_api.n == 0
    assert ev_api.sample_n == 4
    assert ev_api.api_reported_count == 15

    draft = MarketBrief(
        summary=(
            "Adzuna reported 15 indexed results for Junior Software Engineer in Bangalore, India. "
            "After deduplication and relevance checks across 4 sampled postings, 4 relevant postings were analysed."
        ),
        insights=[
            Insight(
                statement="Primary query returned 15 API-reported results before relevance filtering.",
                confidence="Low",
                supporting_postings=0,
                evidence="market_total_openings = 15",
                metric_key="market_total_openings",
            ),
            Insight(
                statement="CSS appears in 3 of 4 analysed snippets (75.0%).",
                confidence="Low",
                supporting_postings=3,
                evidence="top_skills.CSS = 3/4",
                metric_key="top_skills.CSS",
            ),
            Insight(
                statement="One disclosed posting sets annual compensation context at INR 600,000 (n=1).",
                confidence="Low",
                supporting_postings=1,
                evidence="salary_stats.median = 600000 (n=1)",
                metric_key="salary_stats.median",
            ),
        ],
        recommendations=Recommendations(
            suggested_job_title="Junior Software Engineer",
            salary_band=SalaryBand(
                min=600000.0,
                max=600000.0,
                currency="INR",
                period="annual",
                sample_count=1,
            ),
            top_skills=["CSS"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="Small sample (4 relevant postings) across 2 named employers.",
            signals_used=["posting_volume", "top_5_employers_share_pct"],
        ),
        run_notes=RunNotes(postings_analysed=4),
    )

    class _MockLLM:
        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, _msgs):
                    if schema is OutputAudit:
                        return OutputAudit(passes=True)
                    return draft

            return _Bound()

    state = {
        "thread_id": "audit-check",
        "role": "Software Engineer",
        "original_role": "Software Engineer",
        "original_seniority": "Junior",
        "location": "Karnataka, India",
        "original_location": "Bangalore, India",
        "search_plan": SearchPlan(
            title_variants=["Junior Software Engineer"],
            location="Karnataka, India",
            country_code="in",
            date_range_days=30,
            target_postings=40,
        ),
        "postings": postings,
        "batch_results": extractions,
        "salary_decisions": sal_decisions,
        "skill_canonical_map": {"css": "CSS"},
        "analysis_summary": summary,
        "raw_posting_count": 4,
        "duplicates_removed": 0,
        "run_timestamp": run_ts.isoformat(),
    }
    w_out = write_brief_node(state, llm_override=_MockLLM())
    state["brief"] = w_out["brief"]
    state["warnings"] = w_out["warnings"]
    s_out = render_and_save_node(state)

    final_brief: MarketBrief = s_out["brief"]
    assert final_brief.consistency_checks_passed is True
    assert final_brief.hiring_outlook.classification_label == "Provisional demand-side classification"
    assert "Junior Software Engineer in Bangalore, India" in final_brief.original_user_intent

    md_text = s_out["brief_markdown"]
    for heading in (
        "## A. Executive Summary",
        "## B. Hiring Outlook",
        "## C. Key Market Insights",
        "## D. Recommendations",
        "## E. Computed Market Metrics",
        "## F. Run Notes",
        "## Data Quality & Limitations",
    ):
        assert heading in md_text
    assert "Provisional demand-side classification" in md_text
    assert "Snippet-based Technical Skill Frequencies" in md_text

    # Tamper IQR in brief.json and confirm verify_brief catches it.
    ev_payload = build_evidence_payload(state=state, summary=summary)
    brief_dict = json.loads(Path(s_out["brief_paths"]["brief_json"]).read_text(encoding="utf-8"))
    ok_clean, errs_clean = verify_brief_data(brief_dict, ev_payload)
    assert ok_clean is True, errs_clean

    brief_dict["metrics_summary"]["salary_stats"]["iqr"] = 999999.0
    ok_bad, errs_bad = verify_brief_data(brief_dict, ev_payload)
    assert ok_bad is False
    assert any("salary_stats.iqr" in e for e in errs_bad)


def test_missing_location_or_unsupported_market_spends_zero_adzuna_calls(tmp_path: Path, monkeypatch) -> None:
    """Role-only requests without resolved location or unsupported countries spend 0 Adzuna calls."""
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))

    # Part A: role-only after clarification rounds with no default_location -> plan_node marks Unspecified & supported=False.
    class _RoleOnlyLLM:
        def bind_tools(self, _tools):
            raise AssertionError("fetch_node must not bind/invoke tool-calling LLM when location is missing/unsupported.")

        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, _msgs):
                    if schema is GuardVerdict:
                        return GuardVerdict(
                            is_valid_hiring_request=True,
                            is_safe=True,
                            is_prompt_injection=False,
                            language="en",
                            cleaned_request="Data Analyst",
                        )
                    if schema is ParsedRequest:
                        return ParsedRequest(role="Data Analyst", location=None)
                    if schema is ClarityDecision:
                        return ClarityDecision(
                            is_clear=False,
                            reason="Location missing.",
                            questions=["Which city or country?"],
                        )
                    if schema is ClarificationAssumptions:
                        return ClarificationAssumptions(
                            default_role="Data Analyst",
                            default_location=None,
                            assumptions=["User provided only a role with no target location."],
                        )
                    if schema is LocationResolution:
                        return LocationResolution(
                            country_code="us",
                            supported=True,  # Verify plan_node overrides to supported=False when location is empty!
                            normalised_location="United States",
                            confidence="Low",
                            reason="LLM attempted default guess.",
                        )
                    if schema is CurrencyDecision:
                        return CurrencyDecision(currency_code="USD", source="country_default", reason="Fallback ISO.")
                    if schema is SearchPlan:
                        return SearchPlan(
                            title_variants=["Data Analyst"],
                            location="Unspecified",
                            country_code="us",
                            date_range_days=30,
                            target_postings=40,
                        )
                    if schema is OutputAudit:
                        return OutputAudit(passes=True)
                    raise AssertionError(f"Unexpected schema: {schema}")

            return _Bound()

    from langgraph.types import Command

    with patch("scout.tools.requests.get") as mock_get:
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=_RoleOnlyLLM(), require_plan_approval=False)
        cfg = {"configurable": {"thread_id": "missing-loc-zero-api"}}
        p1 = graph.invoke({"raw_request": "Data Analyst", "thread_id": "missing-loc-zero-api"}, config=cfg)
        assert "__interrupt__" in p1
        _ = graph.invoke(Command(resume="idk"), config=cfg)
        done = graph.invoke(Command(resume="anywhere"), config=cfg)

    assert mock_get.call_count == 0
    assert done["tool_calls_made"] == 0
    assert done["retry_count"] == 0
    assert done["location_resolution"].supported is False
    assert done["location_resolution"].normalised_location == "Unspecified"
    assert done["analysis_summary"].relevant_postings == 0
    assert "insufficient data" in done["brief"].summary.lower()
    assert any("skipped adzuna fetch" in w.lower() for w in done["brief"].run_notes.warnings)

    # Part B: explicit unsupported country also spends 0 Adzuna calls and skips broaden_node.
    plan_out = plan_node(
        {"raw_request": "Data Engineer, Atlantis", "role": "Data Engineer", "location": "Atlantis"},
        llm_override=type(
            "_UnsupLLM",
            (),
            {
                "with_structured_output": staticmethod(
                    lambda schema: type(
                        "_B",
                        (),
                        {
                            "invoke": staticmethod(
                                lambda _m: (
                                    LocationResolution(
                                        country_code="at",
                                        supported=False,
                                        normalised_location="Atlantis",
                                        confidence="Low",
                                        reason="Not covered by Adzuna.",
                                    )
                                    if schema is LocationResolution
                                    else (
                                        CurrencyDecision(currency_code="EUR", source="country_default", reason="Default.")
                                        if schema is CurrencyDecision
                                        else SearchPlan(
                                            title_variants=["Data Engineer"],
                                            location="Atlantis",
                                            country_code="at",
                                            date_range_days=30,
                                            target_postings=40,
                                        )
                                    )
                                )
                            )
                        },
                    )()
                )
            },
        )(),
    )
    with patch("scout.tools.requests.get") as mock_get_2:
        f_out = fetch_node(
            {
                "role": "Data Engineer",
                "location": "Atlantis",
                "location_resolution": plan_out["location_resolution"],
                "search_plan": plan_out["search_plan"],
            }
        )
    assert mock_get_2.call_count == 0
    assert f_out["tool_calls_made"] == 0
    assert any("skipped adzuna fetch" in w.lower() for w in f_out["warnings"])
