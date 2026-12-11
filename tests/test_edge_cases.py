"""Comprehensive Step 8 edge-case tests (all 8 resilience scenarios, mocked offline)."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from threading import Lock
from typing import Any
from unittest.mock import patch

import requests
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout import config
from scout.graph import build_graph, create_checkpointer
from scout.llm import get_usage_tracker
from scout.nodes.common import invoke_structured_with_fallback
from scout.nodes.write_brief import write_brief_node
from scout.schemas import (
    AnalysisSummary,
    BatchAnalysis,
    BroadenDecision,
    ClarityDecision,
    ClarificationAssumptions,
    CurrencyDecision,
    GuardVerdict,
    HiringOutlook,
    Insight,
    LocationResolution,
    MarketBrief,
    OutputAudit,
    ParsedRequest,
    PostingExtraction,
    Recommendations,
    RelevanceBatch,
    RelevanceDecision,
    RunNotes,
    SalaryBand,
    SalaryDecision,
    SalaryNormalisation,
    SalaryStats,
    SearchPlan,
    SkillCanonicalisation,
)


class _EdgeCaseFakeLLM:
    """Thread-safe configurable fake LLM supporting schemas and bind_tools."""

    def __init__(
        self,
        *,
        postings_count: int = 0,
        supported_country: bool = True,
        disclose_salaries: bool = True,
        salary_period: str = "annual",
        tool_calls_per_turn: int = 1,
        clarity_decisions: deque[ClarityDecision] | None = None,
        broaden_count: int = 2,
    ) -> None:
        self._lock = Lock()
        self.postings_count = postings_count
        self.supported_country = supported_country
        self.disclose_salaries = disclose_salaries
        self.salary_period = salary_period
        self.tool_calls_per_turn = tool_calls_per_turn
        self.clarity_decisions = clarity_decisions or deque(
            [ClarityDecision(is_clear=True, reason="Clear request.", questions=[])]
        )
        self.seen_clarity_prompts: list[str] = []
        self.batch_sizes: list[int] = []
        self._broaden_idx = 0
        self._broaden_limit = broaden_count

    def bind_tools(self, _tools):
        parent = self

        class _BoundTools:
            def invoke(self, _messages):
                calls = [
                    {
                        "name": "search_jobs",
                        "args": {"what": "Data Engineer", "where": "Austin", "country": "us", "page": i + 1},
                        "id": f"ec-tc-{i}",
                        "type": "tool_call",
                    }
                    for i in range(parent.tool_calls_per_turn)
                ]
                return AIMessage(content="", tool_calls=calls)

        return _BoundTools()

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
                        cleaned_request="Target role and location",
                    )
                if schema is ParsedRequest:
                    return ParsedRequest(role="Data Engineer", location="Austin, TX")
                if schema is ClarityDecision:
                    with parent._lock:
                        parent.seen_clarity_prompts.append(content)
                        return parent.clarity_decisions.popleft()
                if schema is ClarificationAssumptions:
                    return ClarificationAssumptions(
                        default_role="Engineer",
                        default_location="Texas",
                        assumptions=["User gave vague answers; using broad defaults."],
                    )
                if schema is LocationResolution:
                    return LocationResolution(
                        country_code="us" if parent.supported_country else "aq",
                        supported=parent.supported_country,
                        normalised_location="Austin, TX" if parent.supported_country else "Atlantis",
                        confidence="High" if parent.supported_country else "Low",
                        reason="Supported US market." if parent.supported_country else "Country not supported by Adzuna.",
                    )
                if schema is CurrencyDecision:
                    return CurrencyDecision(currency_code="USD", source="country_default", reason="USD.")
                if schema is SearchPlan:
                    return SearchPlan(
                        title_variants=["Data Engineer"],
                        location="Austin, TX" if parent.supported_country else "Atlantis",
                        country_code="us" if parent.supported_country else "aq",
                        date_range_days=30,
                        target_postings=max(40, parent.postings_count),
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
                if schema is BroadenDecision:
                    with parent._lock:
                        parent._broaden_idx += 1
                        idx = min(parent._broaden_idx, parent._broaden_limit)
                    return BroadenDecision(
                        title_variants=["Engineer", "Specialist"],
                        date_range_days=60 if idx == 1 else 90,
                        location="Texas" if idx == 1 else "United States",
                        keywords_to_exclude=[],
                        broadening_summary=f"Broadening step {idx}.",
                    )
                if schema is BatchAnalysis:
                    raw_json = content.split("\n", 1)[1].rsplit("\n", 1)[0]
                    items = json.loads(raw_json)
                    with parent._lock:
                        parent.batch_sizes.append(len(items))
                    return BatchAnalysis(
                        extractions=[
                            PostingExtraction(
                                posting_id=item["posting_id"],
                                is_relevant=True,
                                relevance_reason="Matches target role.",
                                normalized_skills=["Python", "SQL"],
                                seniority_guess="mid",
                            )
                            for item in items
                        ]
                    )
                if schema is SalaryNormalisation:
                    raw_json = content.split("\n", 1)[1].rsplit("\n", 1)[0]
                    items = json.loads(raw_json)
                    return SalaryNormalisation(
                        decisions=[
                            SalaryDecision(
                                posting_id=item["posting_id"],
                                detected_period=parent.salary_period,
                                is_plausible=True,
                                reason="Valid salary.",
                            )
                            for item in items
                        ]
                    )
                if schema is SkillCanonicalisation:
                    return SkillCanonicalisation(mappings=[])
                if schema is MarketBrief:
                    raw_json = content.split("\n", 1)[1].rsplit("\n", 1)[0]
                    payload = json.loads(raw_json)
                    summary = payload["analysis_summary"]
                    rel = summary["relevant_postings"]
                    stats = summary["salary_stats"]
                    return MarketBrief(
                        summary=(
                            f"Analysed {rel} relevant postings for the requested role. "
                            "Findings reflect computed Adzuna posting metrics."
                        ),
                        insights=[
                            Insight(
                                statement=f"Found {rel} relevant postings.",
                                confidence="High",
                                supporting_postings=rel,
                                evidence=f"relevant_postings = {rel}",
                                metric_key="relevant_postings",
                            ),
                            Insight(
                                statement=f"Compensation median is {stats['median']} across {stats['sample_count']} disclosed postings.",
                                confidence="High",  # intentionally wrong; write_brief_node overrides
                                supporting_postings=stats["sample_count"],
                                evidence=f"sample_count = {stats['sample_count']}",
                                metric_key="salary_stats.median",
                            ),
                        ],
                        recommendations=Recommendations(
                            suggested_job_title=payload["role"],
                            salary_band=SalaryBand(
                                min=stats["min"],
                                max=stats["max"],
                                currency=stats["currency"],
                                period="annual",
                            ),
                            top_skills=[s["skill"] for s in summary["top_skills"]] or ["Insufficient posting data"],
                        ),
                        hiring_outlook=HiringOutlook(
                            rating="Hard to fill" if rel < 10 else "Competitive",
                            reason=(
                                "Thin data with insufficient posting volume."
                                if rel < 10
                                else "Steady demand across active employers."
                            ),
                            signals_used=["posting_volume", "top_5_employers_share_pct"],
                        ),
                        run_notes=RunNotes(postings_analysed=rel),
                    )
                if schema is OutputAudit:
                    return OutputAudit(passes=True)
                raise AssertionError(f"Unexpected schema: {schema}")

        return _BoundSchema()


def _raw_postings(count: int, *, with_salary: bool = True, hourly: bool = False, predicted: bool = False) -> list[dict]:
    items = []
    for i in range(count):
        s_min = (50.0 if hourly else 120000.0) if with_salary else None
        s_max = (70.0 if hourly else 140000.0) if with_salary else None
        items.append(
            {
                "id": f"ec-{i}",
                "title": f"Data Engineer {i}",
                "company": {"display_name": f"Company {i % 5}"},
                "location": {"display_name": "Austin, TX"},
                "salary_min": s_min,
                "salary_max": s_max,
                "salary_is_predicted": "1" if predicted else "0",
                "created": "2026-12-09T10:00:00Z",
                "description": "Python and SQL data engineering role.",
                "redirect_url": f"https://www.adzuna.com/details/ec-{i}",
            }
        )
    return items


def test_edge_case_1_over_200_postings_end_to_end(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    raw_230 = _raw_postings(230, with_salary=True)
    fake_llm = _EdgeCaseFakeLLM(postings_count=230)
    resp_200 = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 230, "results": raw_230}})()

    with patch("scout.tools.requests.get", return_value=resp_200):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Data Engineer, Austin", "thread_id": "ec-1-230"},
            config={"configurable": {"thread_id": "ec-1-230"}},
        )

    assert sum(fake_llm.batch_sizes) == 230
    assert res["analysis_summary"].relevant_postings == 230
    assert res["brief"].insights[0].confidence == "High"
    assert Path(res["brief_paths"]["brief_json"]).is_file()
    assert Path(res["brief_paths"]["brief_md"]).is_file()


def test_edge_case_2_niche_zero_postings_minimal_honest_brief(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    fake_llm = _EdgeCaseFakeLLM(postings_count=0)
    resp_empty = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 0, "results": []}})()

    with patch("scout.tools.requests.get", return_value=resp_empty):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Underwater Welding Instructor, Leh", "thread_id": "ec-2-zero"},
            config={"configurable": {"thread_id": "ec-2-zero"}},
        )

    assert res["retry_count"] == 2
    assert res["analysis_summary"].relevant_postings == 0
    assert all(ins.confidence == "Low" for ins in res["brief"].insights)
    assert "thin data" in res["brief"].hiring_outlook.reason.lower()
    assert any("fewer postings than target; continued with what we had" in w.lower() for w in res["brief"].run_notes.warnings)


def test_edge_case_3_vague_answers_non_repeating_questions_and_cap(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    clarity_q = deque(
        [
            ClarityDecision(is_clear=False, reason="Role broad.", questions=["Which engineering discipline?"]),
            ClarityDecision(is_clear=False, reason="Still broad.", questions=["Do you prefer remote or on-site in Texas?"]),
        ]
    )
    fake_llm = _EdgeCaseFakeLLM(clarity_decisions=clarity_q)
    resp_empty = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 0, "results": []}})()

    with patch("scout.tools.requests.get", return_value=resp_empty):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        cfg = {"configurable": {"thread_id": "ec-3-vague"}}

        p1 = graph.invoke({"raw_request": "Engineer, Texas", "thread_id": "ec-3-vague"}, config=cfg)
        q1 = p1["__interrupt__"][0].value["questions"][0]

        p2 = graph.invoke(Command(resume="idk"), config=cfg)
        q2 = p2["__interrupt__"][0].value["questions"][0]
        assert q2 != q1
        assert "Previously Asked Questions" in fake_llm.seen_clarity_prompts[1]
        assert q1 in fake_llm.seen_clarity_prompts[1]

        done = graph.invoke(Command(resume="anything"), config=cfg)

    assert done["clarification_rounds"] == 2
    assert any("vague" in a.lower() for a in done["brief"].run_notes.assumptions)


def test_edge_case_4_missing_or_hourly_and_predicted_salaries(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    raw_no_pay = _raw_postings(10, with_salary=True, predicted=True)  # predicted -> excluded
    fake_llm = _EdgeCaseFakeLLM(postings_count=10, disclose_salaries=False)
    resp_pred = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 10, "results": raw_no_pay}})()

    with patch("scout.tools.requests.get", return_value=resp_pred):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Data Engineer, Austin", "thread_id": "ec-4-nopay"},
            config={"configurable": {"thread_id": "ec-4-nopay"}},
        )

    assert res["analysis_summary"].salary_stats.sample_count == 0
    assert res["analysis_summary"].salary_stats.predicted_count == 10
    assert res["brief"].recommendations.salary_band.min is None
    assert res["brief"].recommendations.salary_band.max is None
    assert res["brief"].insights[1].confidence == "Low"
    assert "Not disclosed" in res["brief_markdown"]


def test_edge_case_5_api_partial_errors_recorded_in_run_notes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    monkeypatch.setattr("time.sleep", lambda _: None)

    raw_15 = _raw_postings(15, with_salary=True)
    fake_llm = _EdgeCaseFakeLLM(postings_count=15, tool_calls_per_turn=2)
    resp_ok = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 40, "results": raw_15}})()

    # First call succeeds (15 postings); subsequent page/retry calls time out.
    with patch("scout.tools.requests.get", side_effect=[resp_ok] + [requests.Timeout("timeout")] * 20):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Data Engineer, Austin", "thread_id": "ec-5-partial"},
            config={"configurable": {"thread_id": "ec-5-partial"}},
        )

    assert res["analysis_summary"].relevant_postings == 15
    assert len(res["fetch_errors"]) >= 1
    assert any("fetch error" in a.lower() for a in res["brief"].run_notes.assumptions)
    assert any("adzuna" in w.lower() or "timed out" in w.lower() for w in res["brief"].run_notes.warnings)
    assert "Tool / Fetch Errors" in res["brief_markdown"]


def test_edge_case_6_malformed_llm_retries_switches_fallback_and_degrades() -> None:
    recorded_prompts: list[str] = []

    class _AlwaysInvalidLLM:
        def with_structured_output(self, _schema):
            class _Bound:
                def invoke(self, messages):
                    recorded_prompts.append(messages[-1].content)
                    # Missing required fields -> triggers Pydantic ValidationError
                    return {"rating": "InvalidRating"}

            return _Bound()

    class _ValidFallbackLLM:
        def with_structured_output(self, _schema):
            class _Bound:
                def invoke(self, _messages):
                    return HiringOutlook(
                        rating="Competitive",
                        reason="Recovered via fallback model.",
                        signals_used=["posting_volume", "top_5_employers_share_pct"],
                    )

            return _Bound()

    warnings_list: list[str] = []
    recovered = invoke_structured_with_fallback(
        HiringOutlook,
        [AIMessage(content="Assess market.")],
        llm_override=_AlwaysInvalidLLM(),
        fallback_llm_override=_ValidFallbackLLM(),
        warnings_out=warnings_list,
    )
    assert recovered.rating == "Competitive"
    # Primary tried 1 + 2 retries = 3 attempts; retry prompts contain validation error text.
    assert len(recorded_prompts) == config.LLM_MAX_STRUCTURED_RETRIES + 1
    assert "validation" in recorded_prompts[1].lower()
    assert any("fallback" in w.lower() for w in warnings_list)

    # Now test total failure (both primary and fallback fail) -> write_brief_node degrades gracefully.
    summary = AnalysisSummary(
        total_fetched=10,
        duplicates_removed=0,
        relevant_postings=10,
        irrelevant_postings=0,
        confidence_level="Medium",
        salary_stats=SalaryStats(
            currency="USD",
            sample_count=0,
            disclosed_count=0,
            disclosure_share_pct=0.0,
            predicted_count=0,
            excluded_implausible_count=0,
            note="No disclosed salaries.",
        ),
    )
    degraded = write_brief_node(
        {"raw_request": "Data Engineer, Austin", "role": "Data Engineer", "location": "Austin", "analysis_summary": summary},
        llm_override=_AlwaysInvalidLLM(),
        fallback_llm_override=_AlwaysInvalidLLM(),
    )
    assert isinstance(degraded["brief"], MarketBrief)
    assert any("degraded gracefully" in w.lower() for w in degraded["warnings"])


def test_edge_case_7_unsupported_country_records_assumption_and_completes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    fake_llm = _EdgeCaseFakeLLM(supported_country=False)
    resp_404 = type("Resp", (), {"status_code": 404, "headers": {}})()

    with patch("scout.tools.requests.get", return_value=resp_404):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Data Engineer, Atlantis", "thread_id": "ec-7-unsupported"},
            config={"configurable": {"thread_id": "ec-7-unsupported"}},
        )

    assert res["location_resolution"].supported is False
    assert any("unsupported market" in a.lower() for a in res["brief"].run_notes.assumptions)
    assert any("may not be supported by adzuna" in w.lower() for w in res["brief"].run_notes.warnings)


def test_edge_case_8_global_tool_and_llm_call_caps(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    # Part A: tool call cap stops extra tool calls cleanly with warning.
    fake_llm = _EdgeCaseFakeLLM(tool_calls_per_turn=5)
    resp_empty = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 0, "results": []}})()

    with patch("scout.tools.requests.get", return_value=resp_empty) as mock_get:
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Data Engineer, Austin", "thread_id": "ec-8-toolcap"},
            config={"configurable": {"thread_id": "ec-8-toolcap"}},
        )

    assert mock_get.call_count <= config.MAX_TOOL_CALLS_PER_RUN
    assert res["tool_calls_made"] <= config.MAX_TOOL_CALLS_PER_RUN

    # Part B: LLM call cap triggers graceful degradation instead of crashing.
    tracker = get_usage_tracker()
    monkeypatch.setattr(tracker, "total_calls", lambda: config.MAX_LLM_CALLS_PER_RUN)
    summary = AnalysisSummary(
        total_fetched=5,
        duplicates_removed=0,
        relevant_postings=5,
        irrelevant_postings=0,
        confidence_level="Low",
        salary_stats=SalaryStats(
            currency="USD",
            sample_count=0,
            disclosed_count=0,
            disclosure_share_pct=0.0,
            predicted_count=0,
            excluded_implausible_count=0,
        ),
    )
    capped = write_brief_node(
        {"raw_request": "Data Engineer, Austin", "role": "Data Engineer", "location": "Austin", "analysis_summary": summary},
        llm_override=_EdgeCaseFakeLLM(),
    )
    assert isinstance(capped["brief"], MarketBrief)
    assert any("callcapexceedederror" in w.lower() for w in capped["warnings"])
