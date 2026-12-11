"""LangGraph StateGraph assembly with MemorySaver checkpointing and HITL routing."""

from __future__ import annotations

import inspect
from functools import partial
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from scout import schemas
from scout.nodes.clarity import check_clarity_node, clarify_node
from scout.nodes.guard import input_guard_node
from scout.nodes.intake import intake_node
from scout.nodes.plan import plan_node
from scout.state import AgentState


def create_checkpointer() -> MemorySaver:
    """Create a MemorySaver allowing all Pydantic schemas from scout.schemas."""
    allowed_types = [
        ("scout.schemas", cls.__name__)
        for _, cls in inspect.getmembers(schemas, inspect.isclass)
        if issubclass(cls, BaseModel) and cls.__module__ == "scout.schemas"
    ]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed_types))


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


def build_graph(
    *,
    checkpointer: Any | None = None,
    llm_override: BaseChatModel | None = None,
):
    """Compile the Talent Market Scout StateGraph with a MemorySaver checkpointer."""
    builder = StateGraph(AgentState)

    if llm_override is not None:
        builder.add_node("input_guard_node", partial(input_guard_node, llm_override=llm_override))
        builder.add_node("intake_node", partial(intake_node, llm_override=llm_override))
        builder.add_node("check_clarity_node", partial(check_clarity_node, llm_override=llm_override))
        builder.add_node("clarify_node", partial(clarify_node, llm_override=llm_override))
    else:
        builder.add_node("input_guard_node", input_guard_node)
        builder.add_node("intake_node", intake_node)
        builder.add_node("check_clarity_node", check_clarity_node)
        builder.add_node("clarify_node", clarify_node)

    builder.add_node("plan_node", plan_node)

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
    builder.add_edge("plan_node", END)

    active_checkpointer = checkpointer if checkpointer is not None else create_checkpointer()
    return builder.compile(checkpointer=active_checkpointer)
