"""Search-plan node (Step 4 placeholder; full resolution and Pause 2 in Step 5)."""

from __future__ import annotations

from scout.state import AgentState


def plan_node(state: AgentState) -> dict:
    """Placeholder search-plan node executed once the hiring request is clear."""
    return {
        "plan_approved": bool(state.get("plan_approved", False)),
    }
