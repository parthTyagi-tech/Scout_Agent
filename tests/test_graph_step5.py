"""Mocked LangGraph Step 5 tests: plan, Pause 2, tool-calling fetch, dedupe, broaden, errors."""

from __future__ import annotations

from collections import deque
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout import config
from scout.graph import build_graph, create_checkpointer
from scout.schemas import (
    BroadenDecision,
    ClarityDecision,
    CurrencyDecision,
    GuardVerdict,
    LocationResolution,
    ParsedRequest,
    RelevanceBatch,
    RelevanceDecision,
    SearchPlan,
)


class _FakeAgentModel:
    """Mock chat model supporting both with_structured_output() and bind_tools()."""

    def __init__(
        self,
        schema_queue: dict[type, deque[Any]],
        tool_responses: deque[AIMessage] | None = None,
    ) -> None:
        self._schema_queue = schema_queue
        self._tool_responses = tool_responses or deque()
        self.bound_tool_names: list[str] = []

    def with_structured_output(self, schema):
        queue = self._schema_queue[schema]

        class _BoundSchema:
            def invoke(self, _messages):
                if not queue:
                    raise AssertionError(f"No queued output left for {schema.__name__}.")
                return queue.popleft()

        return _BoundSchema()

    def bind_tools(self, tools):
        self.bound_tool_names = [t.name for t in tools]
        parent = self

        class _BoundTools:
            def invoke(self, _messages):
                if not parent._tool_responses:
                    return AIMessage(content="Finished fetching.")
                return parent._tool_responses.popleft()

        return _BoundTools()


def _make_adzuna_raw_list(count: int, *, prefix: str = "id", title: str = "Data Analyst") -> list[dict]:
    return [
        {
            "id": f"{prefix}-{i}",
            "title": f"{title} {i}",
            "company": {"display_name": f"Company {i}"},
            "location": {"display_name": "Bangalore"},
            "salary_min": 900000,
            "salary_max": 1200000,
            "salary_is_predicted": "0",
            "created": "2026-12-01T10:00:00Z",
            "description": "Analyse SQL, Python, and Power BI dashboards.",
            "redirect_url": f"https://www.adzuna.in/details/{prefix}-{i}",
        }
        for i in range(count)
    ]


@pytest.fixture(autouse=True)
def _stub_step6_analysis(monkeypatch):
    """Isolate Step 5 fetch/broaden unit tests from Step 6 extraction/merge LLM calls."""
    monkeypatch.setattr("scout.graph.analyse_batch_node", lambda slice_state, **_: {"batch_results": []})
    monkeypatch.setattr(
        "scout.graph.merge_analysis_node",
        lambda state, **_: {"postings_analysed": len(state.get("relevant_posting_ids", []))},
    )
    monkeypatch.setattr("scout.graph.write_brief_node", lambda state, **_: {})
    monkeypatch.setattr("scout.graph.output_guard_node", lambda state, **_: {})
    monkeypatch.setattr("scout.graph.render_and_save_node", lambda state: {})


def test_normal_fetch_via_bind_tools_meets_threshold_without_broadening() -> None:
    target_count = config.MIN_POSTINGS_ENOUGH + 2
    raw_items = _make_adzuna_raw_list(target_count, prefix="da")
    relevance_decisions = [
        RelevanceDecision(posting_id=item["id"], is_relevant=True, reason="Matches Data Analyst.")
        for item in raw_items
    ]

    fake_llm = _FakeAgentModel(
        schema_queue={
            GuardVerdict: deque(
                [
                    GuardVerdict(
                        is_valid_hiring_request=True,
                        is_safe=True,
                        is_prompt_injection=False,
                        language="en",
                        cleaned_request="Data Analyst, Bangalore",
                    )
                ]
            ),
            ParsedRequest: deque([ParsedRequest(role="Data Analyst", location="Bangalore")]),
            ClarityDecision: deque(
                [ClarityDecision(is_clear=True, reason="Specific role and city.", questions=[])]
            ),
            LocationResolution: deque(
                [
                    LocationResolution(
                        country_code="in",
                        supported=True,
                        normalised_location="Bangalore, India",
                        confidence="High",
                        reason="Bangalore maps to India (in).",
                    )
                ]
            ),
            CurrencyDecision: deque(
                [CurrencyDecision(currency_code="INR", source="country_default", reason="India uses INR.")]
            ),
            SearchPlan: deque(
                [
                    SearchPlan(
                        title_variants=["Data Analyst", "BI Analyst"],
                        location="Bangalore, India",
                        country_code="in",
                        date_range_days=30,
                        target_postings=target_count,
                        keywords_to_exclude=[],
                    )
                ]
            ),
            RelevanceBatch: deque(
                [
                    RelevanceBatch(
                        decisions=relevance_decisions[
                            i : i + config.RELEVANCE_CHECK_BATCH_SIZE
                        ]
                    )
                    for i in range(
                        0,
                        len(relevance_decisions),
                        config.RELEVANCE_CHECK_BATCH_SIZE,
                    )
                ]
            ),
        },
        tool_responses=deque(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "args": {
                                "what": "Data Analyst",
                                "where": "Bangalore",
                                "country": "in",
                                "page": 1,
                                "results_per_page": 50,
                            },
                            "id": "tc-1",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        ),
    )

    mock_http_ok = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": target_count, "results": raw_items}})()

    with patch("scout.tools.requests.get", return_value=mock_http_ok):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Data Analyst, Bangalore"},
            config={"configurable": {"thread_id": "step5-normal"}},
        )

    assert "search_jobs" in fake_llm.bound_tool_names
    assert res["retry_count"] == 0
    assert res["broadened"] == []
    assert len(res["relevant_posting_ids"]) == target_count
    assert res["postings_analysed"] == target_count
    assert res["warnings"] == []


def test_niche_query_triggers_exactly_two_broadenings_and_warns() -> None:
    fake_llm = _FakeAgentModel(
        schema_queue={
            GuardVerdict: deque(
                [
                    GuardVerdict(
                        is_valid_hiring_request=True,
                        is_safe=True,
                        is_prompt_injection=False,
                        language="en",
                        cleaned_request="Underwater Welding Instructor, Leh",
                    )
                ]
            ),
            ParsedRequest: deque(
                [ParsedRequest(role="Underwater Welding Instructor", location="Leh")]
            ),
            ClarityDecision: deque(
                [ClarityDecision(is_clear=True, reason="Role and city are explicit.", questions=[])]
            ),
            LocationResolution: deque(
                [
                    LocationResolution(
                        country_code="in",
                        supported=True,
                        normalised_location="Leh, Ladakh, India",
                        confidence="High",
                        reason="Leh is in India (in).",
                    )
                ]
            ),
            CurrencyDecision: deque(
                [CurrencyDecision(currency_code="INR", source="country_default", reason="India uses INR.")]
            ),
            SearchPlan: deque(
                [
                    SearchPlan(
                        title_variants=["Underwater Welding Instructor"],
                        location="Leh, Ladakh, India",
                        country_code="in",
                        date_range_days=30,
                        target_postings=40,
                        keywords_to_exclude=[],
                    )
                ]
            ),
            BroadenDecision: deque(
                [
                    BroadenDecision(
                        title_variants=["Underwater Welding Instructor", "Welding Instructor", "Commercial Diver"],
                        date_range_days=90,
                        location="Leh, Ladakh, India",
                        keywords_to_exclude=[],
                        broadening_summary="Widened date window to 90 days and added welding/diving title variants.",
                    ),
                    BroadenDecision(
                        title_variants=["Welding Instructor", "Welding Trainer", "Commercial Diver"],
                        date_range_days=90,
                        location="India",
                        keywords_to_exclude=[],
                        broadening_summary="Widened geography from Leh to nationwide India.",
                    ),
                ]
            ),
        },
        tool_responses=deque(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "search_jobs", "args": {"what": "Underwater Welding Instructor", "where": "Leh", "country": "in"}, "id": "tc-1", "type": "tool_call"}
                    ],
                ),
                AIMessage(content="No results."),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "search_jobs", "args": {"what": "Welding Instructor", "where": "Leh", "country": "in", "max_days_old": 90}, "id": "tc-2", "type": "tool_call"}
                    ],
                ),
                AIMessage(content="Still 0 results."),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "search_jobs", "args": {"what": "Welding Instructor", "where": "India", "country": "in", "max_days_old": 90}, "id": "tc-3", "type": "tool_call"}
                    ],
                ),
                AIMessage(content="Done."),
            ]
        ),
    )

    mock_empty = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 0, "results": []}})()

    with patch("scout.tools.requests.get", return_value=mock_empty):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Underwater Welding Instructor, Leh"},
            config={"configurable": {"thread_id": "step5-niche"}},
        )

    assert res["retry_count"] == 2
    assert len(res["broadened"]) == 2
    assert res["relevant_posting_ids"] == []
    assert res["postings_analysed"] == 0
    assert any("sparse market evidence" in w.lower() for w in res["warnings"])


def test_total_tool_failure_survives_and_continues_with_warning(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)

    fake_llm = _FakeAgentModel(
        schema_queue={
            GuardVerdict: deque(
                [
                    GuardVerdict(
                        is_valid_hiring_request=True,
                        is_safe=True,
                        is_prompt_injection=False,
                        language="en",
                        cleaned_request="Data Analyst, Bangalore",
                    )
                ]
            ),
            ParsedRequest: deque([ParsedRequest(role="Data Analyst", location="Bangalore")]),
            ClarityDecision: deque(
                [ClarityDecision(is_clear=True, reason="Clear request.", questions=[])]
            ),
            LocationResolution: deque(
                [
                    LocationResolution(
                        country_code="in",
                        supported=True,
                        normalised_location="Bangalore, India",
                        confidence="High",
                        reason="Bangalore maps to India (in).",
                    )
                ]
            ),
            CurrencyDecision: deque(
                [CurrencyDecision(currency_code="INR", source="country_default", reason="INR.")]
            ),
            SearchPlan: deque(
                [
                    SearchPlan(
                        title_variants=["Data Analyst"],
                        location="Bangalore, India",
                        country_code="in",
                        date_range_days=30,
                        target_postings=40,
                        keywords_to_exclude=[],
                    )
                ]
            ),
            BroadenDecision: deque(
                [
                    BroadenDecision(
                        title_variants=["Data Analyst", "BI Analyst"],
                        date_range_days=60,
                        location="Bangalore, India",
                        keywords_to_exclude=[],
                        broadening_summary="Widened window to 60 days.",
                    ),
                    BroadenDecision(
                        title_variants=["Data Analyst", "Analytics"],
                        date_range_days=60,
                        location="India",
                        keywords_to_exclude=[],
                        broadening_summary="Widened geography to India.",
                    ),
                ]
            ),
        },
        tool_responses=deque(
            [
                AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"}, "id": "f-1", "type": "tool_call"}]),
                AIMessage(content="Failed."),
                AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "BI Analyst", "where": "Bangalore", "country": "in"}, "id": "f-2", "type": "tool_call"}]),
                AIMessage(content="Failed."),
                AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst", "where": "India", "country": "in"}, "id": "f-3", "type": "tool_call"}]),
                AIMessage(content="Failed."),
            ]
        ),
    )

    mock_500 = type("Resp", (), {"status_code": 500, "headers": {}})()
    with patch("scout.tools.requests.get", return_value=mock_500):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=False)
        res = graph.invoke(
            {"raw_request": "Data Analyst, Bangalore"},
            config={"configurable": {"thread_id": "step5-fail"}},
        )

    assert res["retry_count"] == 2
    assert len(res["fetch_errors"]) == 3
    assert res["postings_analysed"] == 0
    assert any("failed" in w.lower() for w in res["warnings"])


def test_optional_pause2_plan_approval_and_edits() -> None:
    fake_llm = _FakeAgentModel(
        schema_queue={
            GuardVerdict: deque(
                [
                    GuardVerdict(
                        is_valid_hiring_request=True,
                        is_safe=True,
                        is_prompt_injection=False,
                        language="en",
                        cleaned_request="Data Analyst, Bangalore",
                    ),
                    GuardVerdict(
                        is_valid_hiring_request=True,
                        is_safe=True,
                        is_prompt_injection=False,
                        language="en",
                        cleaned_request="add Business Analyst and set date_range_days to 60",
                    ),
                ]
            ),
            ParsedRequest: deque([ParsedRequest(role="Data Analyst", location="Bangalore")]),
            ClarityDecision: deque([ClarityDecision(is_clear=True, reason="Clear.", questions=[])]),
            LocationResolution: deque(
                [
                    LocationResolution(
                        country_code="in",
                        supported=True,
                        normalised_location="Bangalore, India",
                        confidence="High",
                        reason="Bangalore -> in.",
                    )
                ]
            ),
            CurrencyDecision: deque(
                [CurrencyDecision(currency_code="INR", source="country_default", reason="INR.")]
            ),
            SearchPlan: deque(
                [
                    SearchPlan(
                        title_variants=["Data Analyst"],
                        location="Bangalore, India",
                        country_code="in",
                        date_range_days=30,
                        target_postings=40,
                        keywords_to_exclude=[],
                    ),
                    SearchPlan(
                        title_variants=["Data Analyst", "Business Analyst"],
                        location="Bangalore, India",
                        country_code="in",
                        date_range_days=60,
                        target_postings=40,
                        keywords_to_exclude=[],
                    ),
                ]
            ),
            BroadenDecision: deque(
                [
                    BroadenDecision(
                        title_variants=["Data Analyst", "Business Analyst"],
                        date_range_days=90,
                        location="Bangalore, India",
                        keywords_to_exclude=[],
                        broadening_summary="Widened to 90 days.",
                    ),
                    BroadenDecision(
                        title_variants=["Data Analyst", "Business Analyst"],
                        date_range_days=90,
                        location="India",
                        keywords_to_exclude=[],
                        broadening_summary="Widened to India.",
                    ),
                ]
            ),
        },
        tool_responses=deque(
            [
                AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"}, "id": "p2-1", "type": "tool_call"}]),
                AIMessage(content="Done."),
                AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Business Analyst", "where": "Bangalore", "country": "in"}, "id": "p2-2", "type": "tool_call"}]),
                AIMessage(content="Done."),
                AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst", "where": "India", "country": "in"}, "id": "p2-3", "type": "tool_call"}]),
                AIMessage(content="Done."),
            ]
        ),
    )

    mock_empty = type("Resp", (), {"status_code": 200, "headers": {}, "json": lambda self: {"count": 0, "results": []}})()
    with patch("scout.tools.requests.get", return_value=mock_empty):
        graph = build_graph(checkpointer=create_checkpointer(), llm_override=fake_llm, require_plan_approval=True)
        cfg = {"configurable": {"thread_id": "step5-pause2"}}

        paused = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=cfg)
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["type"] == "plan_approval"

        resumed = graph.invoke(
            Command(resume={"edits": "add Business Analyst and set date_range_days to 60"}),
            config=cfg,
        )

    assert "__interrupt__" not in resumed
    assert resumed["plan_approved"] is True
    assert "Business Analyst" in resumed["search_plan"].title_variants
    assert resumed["plan_edits"] == "add Business Analyst and set date_range_days to 60"
