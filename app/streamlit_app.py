"""Minimal Streamlit web UI for the Talent Market Scout Agent."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from langgraph.types import Command

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _sync_streamlit_secrets_to_env() -> None:
    """Copy Streamlit Cloud / HF Spaces secrets into os.environ before config import."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(str(key), str(value))
    except Exception:
        # Running locally without .streamlit/secrets.toml is expected.
        pass


_sync_streamlit_secrets_to_env()

st.set_page_config(
    page_title="Talent Market Scout",
    page_icon="🧭",
    layout="wide",
)

try:
    from scout import config
    from scout.config import ConfigError
    from scout.graph import build_graph, create_checkpointer, create_store
    from scout.llm import get_usage_tracker
    from scout.nodes.common import LLMAuthError

    _IMPORT_ERROR: str | None = None
except ConfigError as exc:
    _IMPORT_ERROR = str(exc)
except Exception as exc:
    _IMPORT_ERROR = f"Failed to initialize Talent Market Scout ({type(exc).__name__})."


_NODE_LABELS: dict[str, str] = {
    "input_guard_node": "Input Guard",
    "intake_node": "Intake & Memory Recall",
    "check_clarity_node": "Clarity Check",
    "clarify_node": "Clarification Pause",
    "plan_node": "Search Plan & Country/Currency Resolution",
    "approve_plan_node": "Plan Approval Pause",
    "fetch_node": "Fetch Live Postings (Adzuna)",
    "dedupe_node": "Deduplicate & Relevance Screen",
    "broaden_node": "Broaden Search Query",
    "analyse_batch": "Analyse Batch",
    "merge_analysis_node": "Merge Analysis & Metrics",
    "write_brief_node": "Write Market Brief",
    "output_guard_node": "Output Grounding Audit",
    "render_and_save_node": "Render & Save Brief",
}


def _init_session_state() -> None:
    """Initialize thread, user, checkpointer, and Store inside st.session_state."""
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = "default_user"
    if "thread_id" not in st.session_state:
        st.session_state["thread_id"] = str(uuid.uuid4())
    if "checkpointer" not in st.session_state:
        st.session_state["checkpointer"] = create_checkpointer()
    if "store" not in st.session_state:
        st.session_state["store"] = create_store()
    if "node_progress" not in st.session_state:
        st.session_state["node_progress"] = []
    if "pending_interrupt" not in st.session_state:
        st.session_state["pending_interrupt"] = None
    if "final_state" not in st.session_state:
        st.session_state["final_state"] = None
    if "error_message" not in st.session_state:
        st.session_state["error_message"] = None
    if "usage_snapshot" not in st.session_state:
        st.session_state["usage_snapshot"] = {}


def _start_new_search() -> None:
    """Reset per-run thread state while preserving user_id and Store memory."""
    st.session_state["thread_id"] = str(uuid.uuid4())
    st.session_state["node_progress"] = []
    st.session_state["pending_interrupt"] = None
    st.session_state["final_state"] = None
    st.session_state["error_message"] = None
    st.session_state["usage_snapshot"] = {}


def _execute_graph_step(payload: dict[str, Any] | Command, *, require_plan_approval: bool) -> None:
    """Run or resume the compiled graph and update session progress/interrupts."""
    st.session_state["error_message"] = None
    if isinstance(payload, dict):
        st.session_state["node_progress"] = []
        st.session_state["final_state"] = None
        get_usage_tracker().reset()

    detected_interrupt: Any = None
    try:
        graph = build_graph(
            checkpointer=st.session_state["checkpointer"],
            store=st.session_state["store"],
            require_plan_approval=require_plan_approval,
        )
        run_config = {"configurable": {"thread_id": st.session_state["thread_id"]}}

        with st.status("Running Talent Market Scout...", expanded=True) as status_box:
            for chunk in graph.stream(payload, config=run_config, stream_mode="updates"):
                if not isinstance(chunk, dict):
                    continue
                for node_name in chunk:
                    if node_name == "__interrupt__":
                        intr_list = chunk[node_name]
                        if intr_list:
                            val = getattr(intr_list[0], "value", intr_list[0])
                            detected_interrupt = val
                        continue
                    label = _NODE_LABELS.get(node_name, node_name)
                    if not st.session_state["node_progress"] or st.session_state["node_progress"][-1] != label:
                        st.session_state["node_progress"].append(label)
                        status_box.write(f"✓ {label}")

            snapshot = graph.get_state(run_config)
            if detected_interrupt is None and snapshot and getattr(snapshot, "tasks", None):
                for task in snapshot.tasks:
                    task_intrs = getattr(task, "interrupts", None)
                    if task_intrs:
                        detected_interrupt = getattr(task_intrs[0], "value", task_intrs[0])
                        break

            if detected_interrupt is not None:
                st.session_state["pending_interrupt"] = detected_interrupt
                status_box.update(label="Waiting for your input...", state="complete")
            else:
                st.session_state["pending_interrupt"] = None
                st.session_state["final_state"] = dict(snapshot.values) if snapshot else {}
                status_box.update(label="Run finished", state="complete")

        tracker_stats = get_usage_tracker().snapshot()
        st.session_state["usage_snapshot"] = {
            name: {
                "calls": s.calls,
                "input_tokens": s.input_tokens,
                "output_tokens": s.output_tokens,
                "total_tokens": s.total_tokens,
            }
            for name, s in tracker_stats.items()
        }
    except LLMAuthError as exc:
        st.session_state["error_message"] = str(exc)
    except ConfigError as exc:
        st.session_state["error_message"] = str(exc)
    except Exception as exc:
        st.session_state["error_message"] = (
            f"Unable to complete the request ({type(exc).__name__}). "
            "Check your API keys, network connectivity, or try a simpler query."
        )


def main() -> None:
    st.title("Talent Market Scout")
    st.caption("Human-in-the-loop LangGraph agent turning hiring requests into evidence-backed briefs.")

    if _IMPORT_ERROR:
        st.error(
            f"Configuration Error: {_IMPORT_ERROR}\n\n"
            "Add your keys in `.env` (local) or Streamlit Secrets (cloud) and restart the app."
        )
        return

    _init_session_state()

    with st.sidebar:
        st.header("Session & Memory")
        user_id_val = st.text_input(
            "User ID (long-term memory key)",
            value=st.session_state["user_id"],
            key="sidebar_user_id",
        )
        st.session_state["user_id"] = user_id_val.strip() or "default_user"
        require_plan_approval = st.checkbox(
            "Require Search Plan Approval (Pause 2)",
            value=True,
            key="require_plan_approval_toggle",
        )
        st.caption(f"Thread ID: `{st.session_state['thread_id']}`")

        if st.button("New Search", use_container_width=True):
            _start_new_search()
            st.rerun()

        saved_item = st.session_state["store"].get(
            ("user_preferences", st.session_state["user_id"]),
            "profile",
        )
        st.subheader("Remembered Preferences")
        if saved_item and isinstance(saved_item.value, dict):
            st.json(saved_item.value)
        else:
            st.caption("No saved preferences yet for this User ID.")

    with st.form("hiring_request_form", clear_on_submit=False):
        request_input = st.text_input(
            "Hiring Request",
            placeholder="e.g. Data Analyst, Bangalore  or  Engineer, Texas",
            key="hiring_request_input",
        )
        submitted = st.form_submit_button("Scout Market", type="primary")

    if submitted:
        cleaned_req = request_input.strip()
        if not cleaned_req:
            st.warning("Please enter a hiring request before submitting.")
        else:
            _start_new_search()
            _execute_graph_step(
                {
                    "raw_request": cleaned_req,
                    "thread_id": st.session_state["thread_id"],
                    "user_id": st.session_state["user_id"],
                },
                require_plan_approval=require_plan_approval,
            )

    if st.session_state["node_progress"]:
        with st.expander("Pipeline Progress", expanded=False):
            for idx, step_label in enumerate(st.session_state["node_progress"], start=1):
                st.write(f"{idx}. {step_label}")

    if st.session_state["error_message"]:
        st.error(st.session_state["error_message"])

    pending = st.session_state["pending_interrupt"]
    if isinstance(pending, dict):
        interrupt_type = pending.get("type")
        if interrupt_type == "clarification_required":
            round_num = pending.get("round", 1)
            max_rounds = pending.get("max_rounds", config.MAX_CLARIFICATION_ROUNDS)
            questions = pending.get("questions") or []
            st.info(f"Clarification Needed (Round {round_num}/{max_rounds})")
            with st.form("clarification_form"):
                answers: dict[str, str] = {}
                for idx, question in enumerate(questions):
                    answers[question] = st.text_input(
                        f"{idx + 1}. {question}",
                        key=f"clarify_q_{round_num}_{idx}",
                    )
                submit_answers = st.form_submit_button("Submit Answers", type="primary")
            if submit_answers:
                _execute_graph_step(
                    Command(resume=answers),
                    require_plan_approval=require_plan_approval,
                )
                st.rerun()

        elif interrupt_type == "plan_approval":
            plan_data = pending.get("search_plan") or {}
            st.info("Review Proposed Search Plan Before Fetching")
            st.json(plan_data)
            col1, col2 = st.columns([1, 2])
            with col1:
                if st.button("Approve & Fetch", type="primary", key="approve_plan_btn"):
                    _execute_graph_step(
                        Command(resume={"approved": True}),
                        require_plan_approval=require_plan_approval,
                    )
                    st.rerun()
            with col2:
                with st.form("edit_plan_form"):
                    edits_input = st.text_input(
                        "Optional Plan Edits",
                        placeholder="e.g. Add BI Analyst and widen date_range_days to 60",
                        key="plan_edits_input",
                    )
                    apply_edits = st.form_submit_button("Apply Edits & Fetch")
                if apply_edits and edits_input.strip():
                    _execute_graph_step(
                        Command(resume={"edits": edits_input.strip()}),
                        require_plan_approval=require_plan_approval,
                    )
                    st.rerun()

    final_state = st.session_state["final_state"]
    if isinstance(final_state, dict) and final_state:
        if final_state.get("rejected_reason"):
            st.error(f"Request rejected by Input Guard: {final_state['rejected_reason']}")
            return

        brief = final_state.get("brief")
        brief_md = final_state.get("brief_markdown") or ""
        brief_paths = final_state.get("brief_paths") or {}

        if brief is not None:
            # F9: Read header cards strictly from the single-source MarketBrief object.
            ms = brief.metrics_summary
            if brief.original_user_intent or brief.actual_retrieval_scope:
                st.caption(
                    f"**Intent:** {brief.original_user_intent}  |  "
                    f"**Actual Scope:** {brief.actual_retrieval_scope}"
                )
            m0, m1, m2, m3, m4 = st.columns(5)
            api_val = (
                f"{ms.market_total_openings:,}"
                if (ms is not None and ms.market_total_openings is not None)
                else "N/A"
            )
            hl_q = ms.market_headline_query if (ms is not None and ms.market_headline_query) else "Primary query"
            m0.metric(f"API Count ({hl_q})", api_val)
            rel_val = ms.relevant_postings if ms is not None else brief.run_notes.postings_analysed
            conf_val = ms.confidence_level if ms is not None else (
                brief.data_quality.overall_confidence if brief.data_quality else "Low"
            )
            m1.metric("Relevant Sample (n)", rel_val)
            m2.metric("Confidence", conf_val)
            m3.metric("Hiring Outlook (Provisional)", brief.hiring_outlook.rating)
            band = brief.recommendations.salary_band
            if ms is not None and ms.salary_stats.median is not None:
                m4.metric(
                    f"Median Annual Pay (n={ms.salary_stats.sample_count})",
                    f"{ms.salary_stats.currency} {ms.salary_stats.median:,.0f}",
                )
            elif band.min is not None and band.max is not None:
                m4.metric(
                    f"Recommended Band Q1-Q3 (n={band.sample_count})",
                    f"{band.currency} {band.min:,.0f} - {band.max:,.0f}",
                )
            else:
                m4.metric("Median Annual Pay (n=0)", "Not disclosed")
            if brief.consistency_checks_passed is True:
                st.success("Consistency check passed: brief.json, evidence.json, and brief.md agree.")
            elif brief.consistency_checks_passed is False:
                st.warning("Consistency check flagged mismatches; see Data Quality & Limitations.")

        if brief_md:
            st.markdown(brief_md)

        if brief is not None and brief_md:
            from pathlib import Path

            dl_col1, dl_col2, dl_col3 = st.columns(3)
            with dl_col1:
                st.download_button(
                    "Download Markdown (.md)",
                    data=brief_md,
                    file_name=f"brief_{st.session_state['thread_id']}.md",
                    mime="text/markdown",
                )
            with dl_col2:
                st.download_button(
                    "Download JSON (.json)",
                    data=brief.model_dump_json(indent=2),
                    file_name=f"brief_{st.session_state['thread_id']}.json",
                    mime="application/json",
                )
            with dl_col3:
                ev_path = brief_paths.get("evidence_json")
                if ev_path and Path(ev_path).is_file():
                    st.download_button(
                        "Download Evidence (.json)",
                        data=Path(ev_path).read_text(encoding="utf-8"),
                        file_name=f"evidence_{st.session_state['thread_id']}.json",
                        mime="application/json",
                    )

        if st.session_state["usage_snapshot"]:
            with st.expander("LLM Usage Summary", expanded=False):
                st.json(st.session_state["usage_snapshot"])


if __name__ == "__main__":
    main()
