"""Unit tests for Pydantic schemas, validators, and typed LangGraph AgentState."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from scout.schemas import (
    BatchAnalysis,
    ClarityDecision,
    CurrencyDecision,
    GuardVerdict,
    HiringOutlook,
    Insight,
    LocationResolution,
    MarketBrief,
    OutputAudit,
    Posting,
    PostingExtraction,
    QuestionAnswer,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
)
from scout.state import AgentState


def _valid_brief(**overrides) -> MarketBrief:
    """Build a valid MarketBrief instance for schema tests."""
    payload = {
        "summary": (
            "The Austin market shows 42 relevant Data Engineer postings with a median annual pay of $145.5k. "
            "Employers most frequently request Python, SQL, and Spark across mid-to-senior openings."
        ),
        "insights": [
            Insight(
                statement="Median annual base pay across 28 postings with salaries is $145,500.",
                confidence="Medium",
                supporting_postings=28,
                evidence="salary_stats.median = 145500 (n=28)",
                metric_key="salary_stats.median",
            )
        ],
        "recommendations": Recommendations(
            suggested_job_title="Senior Data Engineer",
            salary_band=SalaryBand(min=130000, max=165000, currency="USD", period="annual"),
            top_skills=["Python", "SQL", "Apache Spark"],
        ),
        "hiring_outlook": HiringOutlook(
            rating="Competitive",
            reason="Demand outpaces mid-senior supply across 42 active openings.",
            signals_used=["posting_volume", "employer_concentration_pct"],
        ),
        "run_notes": RunNotes(
            questions_and_answers=[
                QuestionAnswer(question="Which location?", answer="Austin, TX")
            ],
            postings_analysed=42,
            assumptions=["Converted hourly salaries assuming 2080 hours/year."],
            warnings=[],
        ),
    }
    payload.update(overrides)
    return MarketBrief(**payload)


def test_valid_posting_and_search_plan() -> None:
    posting = Posting(
        id="12345",
        title="Data Engineer",
        company="Acme Analytics",
        location="Austin, TX",
        salary_min=130000,
        salary_max=160000,
        salary_is_predicted=False,
        salary_currency="USD",
        salary_period="annual",
        created=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        description="Build ETL pipelines in Python and SQL.",
        url="https://www.adzuna.com/details/12345",
        source="adzuna",
    )
    plan = SearchPlan(
        title_variants=["Data Engineer", "Analytics Engineer"],
        location="Austin, TX",
        country_code="US",
        date_range_days=30,
        target_postings=100,
        keywords_to_exclude=["intern"],
    )
    assert posting.id == "12345"
    assert plan.country_code == "us"


def test_posting_rejects_inverted_salary_range() -> None:
    with pytest.raises(ValidationError):
        Posting(
            id="99",
            title="Data Engineer",
            location="Austin, TX",
            salary_min=180000,
            salary_max=120000,
            created=datetime(2026, 12, 1, tzinfo=timezone.utc),
            description="Role description.",
            url="https://www.adzuna.com/details/99",
        )


def test_hiring_outlook_rejects_invalid_rating_and_multiline_reason() -> None:
    with pytest.raises(ValidationError):
        HiringOutlook(
            rating="Easy",
            reason="Lots of candidates available.",
            signals_used=["posting_volume", "employer_concentration_pct"],
        )

    with pytest.raises(ValidationError):
        HiringOutlook(
            rating="Favourable",
            reason="Line one.\nLine two.",
            signals_used=["posting_volume", "employer_concentration_pct"],
        )

    with pytest.raises(ValidationError):
        HiringOutlook(
            rating="Competitive",
            reason="Single signal only.",
            signals_used=["posting_volume"],
        )

    with pytest.raises(ValidationError):
        HiringOutlook(
            rating="Competitive",
            reason="Unknown signal key.",
            signals_used=["posting_volume", "invented_signal_key"],
        )


def test_clarity_decision_enforces_question_count_and_consistency() -> None:
    valid_ambiguous = ClarityDecision(
        is_clear=False,
        reason="Missing location and target seniority.",
        questions=["Which city or country?", "What seniority level?", "Preferred currency?"],
    )
    assert len(valid_ambiguous.questions) == 3

    with pytest.raises(ValidationError):
        ClarityDecision(
            is_clear=False,
            reason="Too many questions.",
            questions=["Q1?", "Q2?", "Q3?", "Q4?"],
        )

    with pytest.raises(ValidationError):
        ClarityDecision(
            is_clear=False,
            reason="Ambiguous without questions.",
            questions=[],
        )

    with pytest.raises(ValidationError):
        ClarityDecision(
            is_clear=True,
            reason="Clear request should not have questions.",
            questions=["Extra question?"],
        )


def test_market_brief_summary_sentence_validator() -> None:
    two_sentences_with_decimal = _valid_brief()
    assert "145.5k" in two_sentences_with_decimal.summary

    three_sentences = _valid_brief(
        summary="First sentence here. Second sentence here! Third sentence here."
    )
    assert three_sentences.hiring_outlook.rating == "Competitive"

    with pytest.raises(ValidationError):
        _valid_brief(summary="Only one sentence is not allowed.")

    with pytest.raises(ValidationError):
        _valid_brief(summary="One. Two. Three. Four.")


def test_insight_and_guard_and_resolution_schemas() -> None:
    with pytest.raises(ValidationError):
        Insight(
            statement="Strong demand.",
            confidence="Very High",
            supporting_postings=10,
            evidence="10 postings",
            metric_key="relevant_postings",
        )

    verdict = GuardVerdict(
        is_valid_hiring_request=False,
        is_safe=True,
        is_prompt_injection=False,
        language="en",
        cleaned_request="",
        rejection_reason="Input is not a hiring or talent-market request.",
    )
    assert not verdict.is_valid_hiring_request

    loc = LocationResolution(
        country_code="GB",
        supported=True,
        normalised_location="London, UK",
        confidence="High",
        reason="London is a major UK city supported by Adzuna gb.",
    )
    cur = CurrencyDecision(
        currency_code="gbp",
        source="country_default",
        reason="UK Adzuna postings report salaries in GBP.",
    )
    audit = OutputAudit(passes=True)
    assert loc.country_code == "gb"
    assert cur.currency_code == "GBP"
    assert audit.passes


def test_batch_analysis_and_state_graph_reducer_with_memory_saver() -> None:
    ext_a = PostingExtraction(
        posting_id="p1",
        is_relevant=True,
        relevance_reason="Matches Data Engineer scope.",
        normalized_skills=["Python", "SQL"],
        seniority_guess="senior",
        pay_text_found="$150k/yr",
    )
    ext_b = PostingExtraction(
        posting_id="p2",
        is_relevant=False,
        relevance_reason="Role is mechanical engineering.",
        normalized_skills=[],
        seniority_guess="unspecified",
    )
    batch = BatchAnalysis(extractions=[ext_a, ext_b])
    assert len(batch.extractions) == 2

    def node_one(state: AgentState) -> dict:
        return {"batch_results": [ext_a]}

    def node_two(state: AgentState) -> dict:
        return {"batch_results": [ext_b]}

    builder = StateGraph(AgentState)
    builder.add_node("one", node_one)
    builder.add_node("two", node_two)
    builder.add_edge(START, "one")
    builder.add_edge("one", "two")
    builder.add_edge("two", END)

    graph = builder.compile(checkpointer=MemorySaver())
    result = graph.invoke(
        {"raw_request": "Senior Data Engineer in Austin"},
        config={"configurable": {"thread_id": "test-thread-step2"}},
    )
    assert len(result["batch_results"]) == 2
    assert [r.posting_id for r in result["batch_results"]] == ["p1", "p2"]
