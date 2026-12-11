"""Unit tests for deterministic analysis metrics and 250+ parallel Send map-reduce."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from scout import config
from scout.analysis.metrics import (
    compute_analysis_summary,
    compute_percentile,
    compute_salary_stats,
    compute_skill_frequencies,
)
from scout.graph import build_graph, create_checkpointer
from scout.nodes.analysis import fan_out_analysis_batches
from scout.schemas import (
    BatchAnalysis,
    ClarityDecision,
    CurrencyDecision,
    GuardVerdict,
    LocationResolution,
    ParsedRequest,
    Posting,
    PostingExtraction,
    RelevanceBatch,
    RelevanceDecision,
    SalaryDecision,
    SalaryNormalisation,
    SearchPlan,
    SkillAliasMapping,
    SkillCanonicalisation,
)


@pytest.fixture(autouse=True)
def _stub_step7_brief(monkeypatch):
    """Isolate Step 6 analysis/map-reduce tests from Step 7 brief generation."""
    monkeypatch.setattr("scout.graph.write_brief_node", lambda state, **_: {})
    monkeypatch.setattr("scout.graph.output_guard_node", lambda state, **_: {})
    monkeypatch.setattr("scout.graph.render_and_save_node", lambda state: {})


def _make_posting(
    pid: str,
    *,
    company: str = "Acme Corp",
    salary_min: float | None = None,
    salary_max: float | None = None,
    predicted: bool = False,
    created: datetime | None = None,
) -> Posting:
    return Posting(
        id=pid,
        title="Data Engineer",
        company=company,
        location="Austin, TX",
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=predicted,
        created=created or datetime(2026, 12, 10, tzinfo=timezone.utc),
        description="Build Python and PostgreSQL data pipelines.",
        url=f"https://www.adzuna.com/details/{pid}",
    )


def test_skills_counted_once_per_posting_and_merged_via_canonical_map() -> None:
    extractions = [
        PostingExtraction(
            posting_id="p1",
            is_relevant=True,
            relevance_reason="Matches role.",
            normalized_skills=["Postgres", "PostgreSQL", "Python", "Python", "python"],
            seniority_guess="senior",
        ),
        PostingExtraction(
            posting_id="p2",
            is_relevant=True,
            relevance_reason="Matches role.",
            normalized_skills=["PostgreSQL", "SQL"],
            seniority_guess="mid",
        ),
    ]
    canonical_map = {"Postgres": "PostgreSQL", "python": "Python"}
    freqs = compute_skill_frequencies(extractions, canonical_map)
    by_skill = {item.skill: item for item in freqs}

    assert by_skill["PostgreSQL"].count == 2
    assert by_skill["PostgreSQL"].share_pct == 100.0
    assert by_skill["Python"].count == 1
    assert by_skill["Python"].share_pct == 50.0
    assert by_skill["SQL"].count == 1


def test_salary_percentile_period_normalisation_outliers_and_disclosure_share() -> None:
    p1 = _make_posting("p1", salary_min=40.0, salary_max=60.0)     # midpoint 50 * 2080 = 104,000
    p2 = _make_posting("p2", salary_min=8000.0, salary_max=10000.0)  # midpoint 9000 * 12 = 108,000
    p3 = _make_posting("p3", salary_min=110000.0, salary_max=130000.0)  # midpoint 120,000
    p4 = _make_posting("p4", salary_min=1.0, salary_max=1.0)       # implausible outlier
    p5 = _make_posting("p5", predicted=True)                       # predicted -> not disclosed

    decisions = [
        SalaryDecision(posting_id="p1", detected_period="hourly", is_plausible=True, reason="Hourly pay."),
        SalaryDecision(posting_id="p2", detected_period="monthly", is_plausible=True, reason="Monthly pay."),
        SalaryDecision(posting_id="p3", detected_period="annual", is_plausible=True, reason="Annual pay."),
        SalaryDecision(posting_id="p4", detected_period="annual", is_plausible=False, reason="Placeholder $1."),
    ]
    stats = compute_salary_stats([p1, p2, p3, p4, p5], decisions, "USD")

    assert stats.currency == "USD"
    assert stats.period == "annual"
    assert stats.disclosed_count == 4
    assert stats.disclosure_share_pct == 80.0
    assert stats.predicted_count == 1
    assert stats.excluded_implausible_count == 1
    assert stats.sample_count == 3
    assert stats.min == 104000.0
    assert stats.p25 == 106000.0
    assert stats.median == 108000.0
    assert stats.p75 == 114000.0
    assert stats.max == 120000.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 0.25) == 17.5


def test_empty_salary_data_returns_null_bounds_and_explicit_note() -> None:
    postings = [_make_posting("p1"), _make_posting("p2", predicted=True)]
    stats = compute_salary_stats(postings, [], "INR")

    assert stats.sample_count == 0
    assert stats.disclosed_count == 0
    assert stats.disclosure_share_pct == 0.0
    assert stats.predicted_count == 1
    assert stats.min is None
    assert stats.p25 is None
    assert stats.median is None
    assert stats.p75 is None
    assert stats.max is None
    assert stats.note is not None and "no disclosed" in stats.note.lower()


def test_demand_volume_recency_and_top_employers() -> None:
    ref = datetime(2026, 12, 12, tzinfo=timezone.utc)
    postings = [
        _make_posting("p1", company="Alpha Co", created=ref - timedelta(days=2)),
        _make_posting("p2", company="Alpha Co", created=ref - timedelta(days=6)),
        _make_posting("p3", company="Beta Inc", created=ref - timedelta(days=20)),
        _make_posting("p4", company="Unknown", created=ref - timedelta(days=45)),
        _make_posting("p5", company="Gamma Ltd", created=ref - timedelta(days=5)),
    ]
    extractions = [
        PostingExtraction(posting_id=f"p{i}", is_relevant=True, relevance_reason="Relevant", normalized_skills=["SQL"], seniority_guess="mid")
        for i in range(1, 5)
    ] + [
        PostingExtraction(posting_id="p5", is_relevant=False, relevance_reason="Unrelated", normalized_skills=[], seniority_guess="unspecified")
    ]

    summary = compute_analysis_summary(
        postings=postings,
        extractions=extractions,
        salary_decisions=[],
        canonical_map={},
        target_currency="USD",
        total_fetched=6,
        duplicates_removed=1,
        reference_time=ref,
    )

    assert summary.relevant_postings == 4
    assert summary.irrelevant_postings == 1
    assert summary.confidence_level == "Low"
    assert summary.posted_last_7_days_count == 2
    assert summary.posted_last_7_days_share_pct == 50.0
    assert summary.posted_last_30_days_count == 3
    assert summary.posted_last_30_days_share_pct == 75.0
    assert summary.posting_age_median_days == 13.0
    assert summary.top_employers[0].employer == "Alpha Co"
    assert summary.top_employers[0].count == 2
    assert all(e.employer != "Unknown" for e in summary.top_employers)


class _BatchAwareFakeLLM:
    """Thread-safe fake LLM dynamically synthesizing structured outputs from batch payloads."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.batch_sizes: list[int] = []
        self._tool_done = False

    def bind_tools(self, _tools):
        parent = self

        class _Bound:
            def invoke(self, _messages):
                with parent._lock:
                    if not parent._tool_done:
                        parent._tool_done = True
                        return AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "search_jobs",
                                    "args": {"what": "Data Engineer", "where": "Austin", "country": "us"},
                                    "id": "batch-tc-1",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    return AIMessage(content="Fetched.")

        return _Bound()

    def with_structured_output(self, schema):
        parent = self

        class _BoundSchema:
            def invoke(self, messages):
                content = messages[-1].content
                if schema is GuardVerdict:
                    return GuardVerdict(
                        is_valid_hiring_request=True,
                        is_safe=True,
                        is_prompt_injection=False,
                        language="en",
                        cleaned_request="Data Engineer, Austin",
                    )
                if schema is ParsedRequest:
                    return ParsedRequest(role="Data Engineer", location="Austin, TX")
                if schema is ClarityDecision:
                    return ClarityDecision(is_clear=True, reason="Specific.", questions=[])
                if schema is LocationResolution:
                    return LocationResolution(
                        country_code="us",
                        supported=True,
                        normalised_location="Austin, TX",
                        confidence="High",
                        reason="Austin is in the US.",
                    )
                if schema is CurrencyDecision:
                    return CurrencyDecision(currency_code="USD", source="country_default", reason="US uses USD.")
                if schema is SearchPlan:
                    return SearchPlan(
                        title_variants=["Data Engineer"],
                        location="Austin, TX",
                        country_code="us",
                        date_range_days=30,
                        target_postings=255,
                        keywords_to_exclude=[],
                    )
                if schema is RelevanceBatch:
                    raw_json = content.split("\n", 1)[1].rsplit("\n", 1)[0]
                    items = json.loads(raw_json)
                    return RelevanceBatch(
                        decisions=[
                            RelevanceDecision(posting_id=item["posting_id"], is_relevant=True, reason="Relevant.")
                            for item in items
                        ]
                    )
                if schema is BatchAnalysis:
                    raw_json = content.split("\n", 1)[1].rsplit("\n", 1)[0]
                    items = json.loads(raw_json)
                    with parent._lock:
                        parent.batch_sizes.append(len(items))
                    extractions = []
                    for idx, item in enumerate(items):
                        skills = ["Postgres", "Python"] if idx % 2 == 0 else ["PostgreSQL", "SQL"]
                        extractions.append(
                            PostingExtraction(
                                posting_id=item["posting_id"],
                                is_relevant=True,
                                relevance_reason="Matches Data Engineer.",
                                normalized_skills=skills,
                                seniority_guess="senior",
                                pay_text_found="$140,000/yr",
                            )
                        )
                    return BatchAnalysis(extractions=extractions)
                if schema is SalaryNormalisation:
                    raw_json = content.split("\n", 1)[1].rsplit("\n", 1)[0]
                    items = json.loads(raw_json)
                    return SalaryNormalisation(
                        decisions=[
                            SalaryDecision(
                                posting_id=item["posting_id"],
                                detected_period="annual",
                                is_plausible=True,
                                reason="Annual salary.",
                            )
                            for item in items
                        ]
                    )
                if schema is SkillCanonicalisation:
                    return SkillCanonicalisation(
                        mappings=[SkillAliasMapping(raw_skill="Postgres", canonical_skill="PostgreSQL")]
                    )
                raise AssertionError(f"Unexpected schema {schema}")

        return _BoundSchema()


def _make_mock_adzuna_results(count: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"bulk-{i}",
            "title": f"Data Engineer #{i}",
            "company": {"display_name": f"Employer {i % 7}"},
            "location": {"display_name": "Austin, TX"},
            "salary_min": 120000 + (i % 5) * 10000,
            "salary_max": 140000 + (i % 5) * 10000,
            "salary_is_predicted": "0",
            "created": "2026-12-08T12:00:00Z",
            "description": "Data Engineer working with Python, SQL, and PostgreSQL.",
            "redirect_url": f"https://www.adzuna.com/details/bulk-{i}",
        }
        for i in range(count)
    ]


def test_send_single_batch_for_under_200_postings() -> None:
    fake_llm = _BatchAwareFakeLLM()
    raw_12 = _make_mock_adzuna_results(12)
    mock_resp = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 12, "results": raw_12}})()

    with patch("scout.tools.requests.get", return_value=mock_resp):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Data Engineer, Austin", "retry_count": config.MAX_BROADEN_RETRIES},
            config={"configurable": {"thread_id": "step6-single-batch"}},
        )

    assert sum(fake_llm.batch_sizes) == 12
    assert all(sz <= config.EXTRACTION_CHUNK_SIZE for sz in fake_llm.batch_sizes)
    assert len(res["batch_results"]) == 12
    assert res["analysis_summary"].relevant_postings == 12


def test_send_parallel_batches_for_255_postings_and_merge_totals() -> None:
    fake_llm = _BatchAwareFakeLLM()
    raw_255 = _make_mock_adzuna_results(255)
    sends_255 = fan_out_analysis_batches({"postings": [_make_posting(f"p-{i}") for i in range(255)]})
    assert len(sends_255) == 11

    mock_resp = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 255, "results": raw_255}})()

    with patch("scout.tools.requests.get", return_value=mock_resp):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Data Engineer, Austin"},
            config={"configurable": {"thread_id": "step6-parallel-255"}},
        )

    assert len(fake_llm.batch_sizes) >= 11
    assert sum(fake_llm.batch_sizes) == 255
    assert len(res["batch_results"]) == 255

    summary = res["analysis_summary"]
    assert summary.relevant_postings == 255
    assert summary.confidence_level == "High"
    assert summary.salary_stats.sample_count == 255
    assert summary.salary_stats.median == 150000.0
    top_skills = {s.skill: s for s in summary.top_skills}
    assert top_skills["PostgreSQL"].count == 255
    assert top_skills["PostgreSQL"].share_pct == 100.0

    print("\n=== 255-Posting AnalysisSummary ===")
    print(json.dumps(summary.model_dump(mode="json"), indent=2))
