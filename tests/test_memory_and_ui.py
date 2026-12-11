"""Tests for LangGraph InMemoryStore long-term memory and Streamlit web UI flows."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import scout.graph as scout_graph
from scout import config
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
    ParsedRequest,
    PostingExtraction,
    Recommendations,
    RelevanceBatch,
    RelevanceDecision,
    RunNotes,
    SalaryBand,
    SalaryNormalisation,
    SearchPlan,
    SkillCanonicalisation,
)


class _MemoryUIFakeLLM:
    """Deterministic fake LLM for multi-run Store memory and Streamlit AppTest runs."""

    def __init__(self, *, ask_clarity_first: bool = False) -> None:
        self.ask_clarity_first = ask_clarity_first
        self.seen_requests: list[str] = []
        self._clarity_calls = 0

    def bind_tools(self, _tools):
        class _BoundTools:
            def invoke(self, _messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"},
                            "id": "ui-tc-1",
                            "type": "tool_call",
                        }
                    ],
                )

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
                        cleaned_request=content.split("\n", 1)[1].rsplit("\n", 1)[0],
                    )
                if schema is ParsedRequest:
                    body = content.split("\n", 1)[1].rsplit("\n", 1)[0]
                    parent.seen_requests.append(body)
                    if "Engineer, Texas" in body and "software engineer" not in body.lower():
                        return ParsedRequest(role="Engineer", location="Texas")
                    if "software engineer" in body.lower():
                        return ParsedRequest(role="Software Engineer", location="Austin, TX")
                    if "Berlin" in body:
                        return ParsedRequest(role="Data Engineer", location="Berlin")
                    if "Austin" in body and "senior" in body.lower():
                        return ParsedRequest(
                            role="Data Analyst",
                            location="Austin, TX",
                            seniority="senior",
                            work_mode="remote",
                            currency="USD",
                        )
                    return ParsedRequest(role="Data Analyst", location="Bangalore")
                if schema is ClarityDecision:
                    parent._clarity_calls += 1
                    if parent.ask_clarity_first and parent._clarity_calls == 1:
                        return ClarityDecision(
                            is_clear=False,
                            reason="Role and city need narrowing.",
                            questions=["Which engineering discipline and city in Texas?"],
                        )
                    return ClarityDecision(is_clear=True, reason="Clear request.", questions=[])
                if schema is LocationResolution:
                    if "Berlin" in content:
                        return LocationResolution(
                            country_code="de",
                            supported=True,
                            normalised_location="Berlin, Germany",
                            confidence="High",
                            reason="Berlin -> de.",
                        )
                    if "Austin" in content:
                        return LocationResolution(
                            country_code="us",
                            supported=True,
                            normalised_location="Austin, TX",
                            confidence="High",
                            reason="Austin -> us.",
                        )
                    return LocationResolution(
                        country_code="in",
                        supported=True,
                        normalised_location="Bangalore, India",
                        confidence="High",
                        reason="Bangalore -> in.",
                    )
                if schema is CurrencyDecision:
                    if "USD" in content:
                        return CurrencyDecision(currency_code="USD", source="user_requested", reason="Remembered/requested USD.")
                    return CurrencyDecision(currency_code="INR", source="country_default", reason="India uses INR.")
                if schema is SearchPlan:
                    return SearchPlan(
                        title_variants=["Data Analyst"],
                        location="Bangalore, India",
                        country_code="in",
                        date_range_days=30,
                        target_postings=40,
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
                    return BatchAnalysis(
                        extractions=[
                            PostingExtraction(
                                posting_id=item["posting_id"],
                                is_relevant=True,
                                relevance_reason="Relevant.",
                                normalized_skills=["SQL", "Python"],
                                seniority_guess="senior",
                            )
                            for item in items
                        ]
                    )
                if schema is SalaryNormalisation:
                    return SalaryNormalisation(decisions=[])
                if schema is SkillCanonicalisation:
                    return SkillCanonicalisation(mappings=[])
                if schema is MarketBrief:
                    raw_json = content.split("\n", 1)[1].rsplit("\n", 1)[0]
                    payload = json.loads(raw_json)
                    rel = payload["analysis_summary"]["relevant_postings"]
                    cur = payload["analysis_summary"]["salary_stats"]["currency"]
                    return MarketBrief(
                        summary=(
                            f"Analysed {rel} relevant postings for {payload['role']} in {payload['location']}. "
                            "SQL and Python lead employer skill demand."
                        ),
                        insights=[
                            Insight(
                                statement=f"Found {rel} relevant postings in {payload['location']}.",
                                confidence="High",
                                supporting_postings=rel,
                                evidence=f"relevant_postings = {rel}",
                                metric_key="relevant_postings",
                            )
                        ],
                        recommendations=Recommendations(
                            suggested_job_title=payload["role"],
                            salary_band=SalaryBand(min=None, max=None, currency=cur, period="annual", note="Not disclosed"),
                            top_skills=["SQL", "Python"],
                        ),
                        hiring_outlook=HiringOutlook(
                            rating="Competitive",
                            reason="Active demand across multiple employers.",
                            signals_used=["posting_volume", "employer_concentration_pct"],
                        ),
                        run_notes=RunNotes(postings_analysed=rel),
                    )
                if schema is OutputAudit:
                    return OutputAudit(passes=True)
                raise AssertionError(f"Unexpected schema: {schema}")

        return _BoundSchema()


def _mock_adzuna_32_results() -> dict[str, Any]:
    return {
        "count": 32,
        "results": [
            {
                "id": f"ui-job-{i}",
                "title": f"Data Analyst {i}",
                "company": {"display_name": f"Employer {i % 5}"},
                "location": {"display_name": "Bangalore"},
                "salary_min": None,
                "salary_max": None,
                "salary_is_predicted": "0",
                "created": "2026-12-10T10:00:00Z",
                "description": "SQL and Python analyst opening.",
                "redirect_url": f"https://www.adzuna.in/details/ui-job-{i}",
            }
            for i in range(32)
        ],
    }


def test_long_term_memory_persists_across_two_runs_same_user_different_threads(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    store = scout_graph.create_store()
    checkpointer = scout_graph.create_checkpointer()
    fake_llm = _MemoryUIFakeLLM(ask_clarity_first=False)
    resp_ok = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: _mock_adzuna_32_results()})()

    with patch("scout.tools.requests.get", return_value=resp_ok):
        graph = scout_graph.build_graph(
            checkpointer=checkpointer,
            store=store,
            llm_override=fake_llm,
            require_plan_approval=False,
        )
        run1 = graph.invoke(
            {
                "raw_request": "Senior remote Data Analyst in Austin, USD",
                "thread_id": "mem-thread-1",
                "user_id": "csm_alice",
            },
            config={"configurable": {"thread_id": "mem-thread-1"}},
        )
        assert run1["currency"] == "USD"
        assert run1["seniority"] == "senior"
        assert run1["work_mode"] == "remote"

        # Second separate run: NEW thread_id, SAME user_id, omits currency/seniority/work_mode.
        run2 = graph.invoke(
            {
                "raw_request": "Data Engineer, Berlin",
                "thread_id": "mem-thread-2",
                "user_id": "csm_alice",
            },
            config={"configurable": {"thread_id": "mem-thread-2"}},
        )

    assert run2["currency"] == "USD"
    assert run2["seniority"] == "senior"
    assert run2["work_mode"] == "remote"
    assert run2["clarification_rounds"] == 0
    assert any("remembered preferences for user 'csm_alice'" in a.lower() for a in run2["brief"].run_notes.assumptions)


def test_streamlit_ui_clear_flow_and_pause_resume(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    resp_ok = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: _mock_adzuna_32_results()})()

    original_build = scout_graph.build_graph
    active_fake = _MemoryUIFakeLLM(ask_clarity_first=False)

    def _mock_build_graph(*, checkpointer=None, store=None, llm_override=None, require_plan_approval=True):
        return original_build(
            checkpointer=checkpointer,
            store=store,
            llm_override=active_fake,
            require_plan_approval=require_plan_approval,
        )

    monkeypatch.setattr(scout_graph, "build_graph", _mock_build_graph)
    app_path = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

    with patch("scout.tools.requests.get", return_value=resp_ok):
        # Flow (a): "Data Analyst, Bangalore" -> no Pause 1, hits Pause 2 plan approval -> brief rendered.
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        assert not at.exception

        at.text_input("hiring_request_input").set_value("Data Analyst, Bangalore")
        scout_btn = [b for b in at.button if b.label == "Scout Market"][0]
        scout_btn.click().run()
        assert not at.exception
        assert any("Review Proposed Search Plan" in msg.value for msg in at.info)

        # Click "Approve & Fetch"
        approve_btns = [b for b in at.button if b.label == "Approve & Fetch"]
        assert len(approve_btns) == 1
        approve_btns[0].click().run()
        assert not at.exception
        assert any("Talent Market Brief: Data Analyst" in md.value for md in at.markdown)

        # Flow (b): "Engineer, Texas" -> Pause 1 -> resume "software engineer, Austin" -> Pause 2 -> brief.
        active_fake = _MemoryUIFakeLLM(ask_clarity_first=True)
        at2 = AppTest.from_file(app_path, default_timeout=20)
        at2.run()
        at2.text_input("hiring_request_input").set_value("Engineer, Texas")
        scout_btn2 = [b for b in at2.button if b.label == "Scout Market"][0]
        scout_btn2.click().run()
        assert not at2.exception
        assert any("Clarification Needed" in msg.value for msg in at2.info)

        # Fill clarifying question input and submit
        at2.text_input("clarify_q_1_0").set_value("software engineer, Austin")
        submit_ans = [b for b in at2.button if b.label == "Submit Answers"]
        assert len(submit_ans) == 1
        submit_ans[0].click().run()
        assert not at2.exception
        assert any("Review Proposed Search Plan" in msg.value for msg in at2.info)

        approve_btns2 = [b for b in at2.button if b.label == "Approve & Fetch"]
        approve_btns2[0].click().run()
        assert not at2.exception
        assert any("Software Engineer" in md.value for md in at2.markdown)


def test_streamlit_ui_shows_clear_error_without_traceback_on_failure(monkeypatch) -> None:
    app_path = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

    def _boom_build_graph(**_kwargs):
        raise RuntimeError("Simulated API outage")

    monkeypatch.setattr(scout_graph, "build_graph", _boom_build_graph)
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    at.text_input("hiring_request_input").set_value("Data Analyst, Bangalore")
    [b for b in at.button if b.label == "Scout Market"][0].click().run()

    assert not at.exception
    assert any("Unable to complete the request" in err.value for err in at.error)
