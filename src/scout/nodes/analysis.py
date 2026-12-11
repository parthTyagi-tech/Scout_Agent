"""Analysis node (Step 5 placeholder; full parallel batch analysis in Step 6)."""

from __future__ import annotations

from scout.state import AgentState


def analysis_node(state: AgentState) -> dict:
    """Placeholder analysis node reached once sufficient postings or max retries complete."""
    relevant_ids = state.get("relevant_posting_ids", [])
    return {
        "postings_analysed": len(relevant_ids),
    }
