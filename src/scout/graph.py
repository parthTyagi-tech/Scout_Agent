"""LangGraph StateGraph assembly with MemorySaver checkpointing and HITL routing."""

from __future__ import annotations

import inspect
from functools import partial
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send
from pydantic import BaseModel

from scout import config, schemas
from scout.nodes.analysis import (
    analyse_batch_node,
    fan_out_analysis_batches,
    merge_analysis_node,
)
from scout.nodes.clarity import check_clarity_node, clarify_node
from scout.nodes.fetch import broaden_node, dedupe_node, fetch_node
from scout.nodes.guard import input_guard_node
from scout.nodes.intake import intake_node
from scout.nodes.plan import approve_plan_node, plan_node
from scout.nodes.write_brief import (
    output_guard_node,
    render_and_save_node,
    write_brief_node,
)
from scout.state import AgentState


def create_checkpointer() -> MemorySaver:
    """Create a MemorySaver allowing all Pydantic schemas from scout.schemas."""
    allowed_types = [
        ("scout.schemas", cls.__name__)
        for _, cls in inspect.getmembers(schemas, inspect.isclass)
        if issubclass(cls, BaseModel) and cls.__module__ == "scout.schemas"
    ]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed_types))


def create_store() -> InMemoryStore:
    """Create an InMemoryStore for cross-thread user preference memory."""
    return InMemoryStore()


def _route_after_guard(state: AgentState) -> str:
    """Stop cleanly at END if the input guard rejected the initial request."""
    if state.get("rejected_reason"):
        return "end"
    return "intake_node"


def _route_after_clarity(state: AgentState) -> str:
    """Conditional edge #1: pause in clarify_node if ambiguous, else proceed to plan_node."""
    if state.get("needs_clarification"):
        return "clarify_node"
    return "plan_node"


def _route_after_clarify(state: AgentState) -> str:
    """Stop cleanly if a resumed reply failed the guard, else re-check clarity."""
    if state.get("rejected_reason"):
        return "end"
    return "check_clarity_node"


def _route_after_plan(state: AgentState, *, require_plan_approval: bool) -> str:
    """Route to optional Pause 2 approval when enabled, else directly to fetch_node."""
    if require_plan_approval:
        return "approve_plan_node"
    return "fetch_node"


def _route_after_approve_plan(state: AgentState) -> str:
    """Stop cleanly if plan edits failed the input guard, else proceed to fetch_node."""
    if state.get("rejected_reason"):
        return "end"
    return "fetch_node"


def _route_after_dedupe(state: AgentState) -> str | list[Send]:
    """Conditional edge #2: broaden if sparse (< MIN_POSTINGS_ENOUGH) and retries remain, else fan out batches."""
    loc_res = state.get("location_resolution")
    search_plan = state.get("search_plan")
    effective_role = str(
        state.get("role")
        or (search_plan.title_variants[0] if search_plan and search_plan.title_variants else "")
    ).strip()
    effective_loc = str(state.get("location") or (search_plan.location if search_plan else "") or "").strip()
    if (
        (loc_res is not None and not loc_res.supported)
        or not effective_role
        or not effective_loc
        or effective_loc.casefold() == "unspecified"
    ):
        # Never waste broaden retries / Adzuna calls when role/location is missing or market is unsupported.
        return fan_out_analysis_batches(state)

    relevant_count = len(state.get("relevant_posting_ids", []))
    retry_count = int(state.get("retry_count", 0))
    if relevant_count < config.MIN_POSTINGS_ENOUGH and retry_count < config.MAX_BROADEN_RETRIES:
        return "broaden_node"
    return fan_out_analysis_batches(state)


def _route_after_output_guard(state: AgentState) -> str:
    """Regenerate brief once on audit failure, else render and save (Rule 6)."""
    audit = state.get("output_audit")
    if audit is None or audit.passes:
        return "render_and_save_node"
    if int(state.get("output_audit_retries", 0)) <= config.MAX_OUTPUT_AUDIT_RETRIES:
        return "write_brief_node"
    return "render_and_save_node"


def build_graph(
    *,
    checkpointer: Any | None = None,
    store: BaseStore | None = None,
    llm_override: BaseChatModel | None = None,
    require_plan_approval: bool = config.ENABLE_PLAN_APPROVAL_PAUSE,
):
    """Compile the Talent Market Scout StateGraph with checkpointer and Store."""
    builder = StateGraph(AgentState)

    if llm_override is not None:
        builder.add_node("input_guard_node", partial(input_guard_node, llm_override=llm_override))
        builder.add_node("intake_node", partial(intake_node, llm_override=llm_override))
        builder.add_node("check_clarity_node", partial(check_clarity_node, llm_override=llm_override))
        builder.add_node("clarify_node", partial(clarify_node, llm_override=llm_override))
        builder.add_node("plan_node", partial(plan_node, llm_override=llm_override))
        builder.add_node("approve_plan_node", partial(approve_plan_node, llm_override=llm_override))
        builder.add_node("fetch_node", partial(fetch_node, llm_override=llm_override))
        builder.add_node("dedupe_node", partial(dedupe_node, llm_override=llm_override))
        builder.add_node("broaden_node", partial(broaden_node, llm_override=llm_override))
        builder.add_node("analyse_batch", partial(analyse_batch_node, llm_override=llm_override))
        builder.add_node("merge_analysis_node", partial(merge_analysis_node, llm_override=llm_override))
        builder.add_node("write_brief_node", partial(write_brief_node, llm_override=llm_override))
        builder.add_node("output_guard_node", partial(output_guard_node, llm_override=llm_override))
    else:
        builder.add_node("input_guard_node", input_guard_node)
        builder.add_node("intake_node", intake_node)
        builder.add_node("check_clarity_node", check_clarity_node)
        builder.add_node("clarify_node", clarify_node)
        builder.add_node("plan_node", plan_node)
        builder.add_node("approve_plan_node", approve_plan_node)
        builder.add_node("fetch_node", fetch_node)
        builder.add_node("dedupe_node", dedupe_node)
        builder.add_node("broaden_node", broaden_node)
        builder.add_node("analyse_batch", analyse_batch_node)
        builder.add_node("merge_analysis_node", merge_analysis_node)
        builder.add_node("write_brief_node", write_brief_node)
        builder.add_node("output_guard_node", output_guard_node)

    builder.add_node("render_and_save_node", render_and_save_node)

    builder.add_edge(START, "input_guard_node")
    builder.add_conditional_edges(
        "input_guard_node",
        _route_after_guard,
        {"end": END, "intake_node": "intake_node"},
    )
    builder.add_edge("intake_node", "check_clarity_node")
    builder.add_conditional_edges(
        "check_clarity_node",
        _route_after_clarity,
        {"clarify_node": "clarify_node", "plan_node": "plan_node"},
    )
    builder.add_conditional_edges(
        "clarify_node",
        _route_after_clarify,
        {"end": END, "check_clarity_node": "check_clarity_node"},
    )
    builder.add_conditional_edges(
        "plan_node",
        partial(_route_after_plan, require_plan_approval=require_plan_approval),
        {"approve_plan_node": "approve_plan_node", "fetch_node": "fetch_node"},
    )
    builder.add_conditional_edges(
        "approve_plan_node",
        _route_after_approve_plan,
        {"end": END, "fetch_node": "fetch_node"},
    )
    builder.add_edge("fetch_node", "dedupe_node")
    builder.add_conditional_edges(
        "dedupe_node",
        _route_after_dedupe,
        ["broaden_node", "analyse_batch"],
    )
    builder.add_edge("broaden_node", "fetch_node")
    builder.add_edge("analyse_batch", "merge_analysis_node")
    builder.add_edge("merge_analysis_node", "write_brief_node")
    builder.add_edge("write_brief_node", "output_guard_node")
    builder.add_conditional_edges(
        "output_guard_node",
        _route_after_output_guard,
        {
            "write_brief_node": "write_brief_node",
            "render_and_save_node": "render_and_save_node",
        },
    )
    builder.add_edge("render_and_save_node", END)

    active_checkpointer = checkpointer if checkpointer is not None else create_checkpointer()
    active_store = store if store is not None else create_store()
    return builder.compile(checkpointer=active_checkpointer, store=active_store)
