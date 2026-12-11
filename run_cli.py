"""Interactive CLI runner supporting LangGraph interrupt/resume on a thread_id."""

from __future__ import annotations

import argparse
import json
import uuid

from langgraph.types import Command

from scout.cache import replay_cached_analysis
from scout.graph import build_graph
from scout.llm import get_usage_tracker


def run_interactive(
    request_text: str,
    thread_id: str | None = None,
    *,
    user_id: str = "default_user",
    require_plan_approval: bool = False,
) -> dict:
    """Execute the Talent Market Scout graph and handle any HITL interrupts."""
    tracker = get_usage_tracker()
    tracker.reset()

    active_thread_id = thread_id or str(uuid.uuid4())
    graph = build_graph(require_plan_approval=require_plan_approval)
    run_config = {"configurable": {"thread_id": active_thread_id}}

    print(f"Thread ID: {active_thread_id}")
    result = graph.invoke(
        {"raw_request": request_text, "thread_id": active_thread_id, "user_id": user_id},
        config=run_config,
    )

    while "__interrupt__" in result:
        interrupts = result["__interrupt__"]
        payload = interrupts[0].value if interrupts else {}
        interrupt_type = payload.get("type") if isinstance(payload, dict) else None

        if interrupt_type == "plan_approval":
            plan_data = payload.get("search_plan", {})
            print("\n[Search Plan Approval]")
            print(json.dumps(plan_data, indent=2))
            reply = input("\nApprove plan? (enter 'yes' or type edits): ").strip()
            if reply.lower() in ("", "y", "yes", "approve", "approved", "ok"):
                resume_val: dict | str = {"approved": True}
            else:
                resume_val = {"edits": reply}
            result = graph.invoke(Command(resume=resume_val), config=run_config)
            continue

        questions = payload.get("questions", []) if isinstance(payload, dict) else []
        round_num = payload.get("round", "?") if isinstance(payload, dict) else "?"
        max_rounds = payload.get("max_rounds", "?") if isinstance(payload, dict) else "?"

        print(f"\n[Clarification Needed - Round {round_num}/{max_rounds}]")
        for idx, question in enumerate(questions, start=1):
            print(f"  {idx}. {question}")

        user_reply = input("\nYour answer: ").strip()
        result = graph.invoke(Command(resume=user_reply), config=run_config)

    print("\n=== Run Result ===")
    if result.get("rejected_reason"):
        print(f"Rejected by Input Guard: {result['rejected_reason']}")
    else:
        print(f"Role: {result.get('role')}")
        print(f"Location: {result.get('location')}")
        print(f"Seniority: {result.get('seniority')}")
        print(f"Work Mode: {result.get('work_mode')}")
        print(f"Currency: {result.get('currency')}")
        print(f"Clarification Rounds: {result.get('clarification_rounds', 0)}")
        if result.get("search_plan"):
            print(f"SearchPlan: {result['search_plan'].model_dump(mode='json')}")
        print(f"Raw Postings Fetched: {result.get('raw_posting_count', 0)}")
        print(f"Duplicates Removed: {result.get('duplicates_removed', 0)}")
        print(f"Unique Postings: {len(result.get('postings', []))}")
        print(f"Relevant Postings: {len(result.get('relevant_posting_ids', []))}")
        print(f"Adzuna Tool Calls Used: {result.get('tool_calls_made', 0)}")
        print(f"Retry Count: {result.get('retry_count', 0)}")
        print(f"Broadened: {result.get('broadened', [])}")
        if result.get("fetch_errors"):
            print(f"Fetch Errors: {result['fetch_errors']}")
        if result.get("analysis_summary"):
            print("\n=== Analysis Summary ===")
            print(json.dumps(result["analysis_summary"].model_dump(mode="json"), indent=2))
        if result.get("brief_markdown"):
            print("\n=== Market Brief (Markdown) ===")
            print(result["brief_markdown"])
        if result.get("brief_paths"):
            print(f"Saved Outputs: {result['brief_paths']}")
        qa = result.get("questions_asked_and_answers") or []
        if qa:
            print("Questions & Answers:")
            for item in qa:
                print(f"  - Q: {item.question}\n    A: {item.answer}")
        assumptions = result.get("assumptions") or []
        if assumptions:
            print("Assumptions:")
            for item in assumptions:
                print(f"  - {item}")
        warnings = result.get("warnings") or []
        if warnings:
            print("Warnings:")
            for item in warnings:
                print(f"  - {item}")

    tracker.print_summary()
    return result


def run_cached_replay(cache_key: str | None = None) -> dict:
    """Replay cached postings and extractions deterministically with zero API calls."""
    tracker = get_usage_tracker()
    tracker.reset()

    result = replay_cached_analysis(cache_key)
    summary = result["analysis_summary"]
    print("\n=== Cached Analysis Replay (Zero Network / Zero LLM Calls) ===")
    print(f"Cache Bundle: {result.get('cache_bundle_path')}")
    print(f"Run Timestamp: {summary.run_timestamp.isoformat() if summary.run_timestamp else 'n/a'}")
    print(json.dumps(summary.model_dump(mode="json"), indent=2))
    tracker.print_summary()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Talent Market Scout CLI.")
    parser.add_argument("--request", type=str, default=None, help="Hiring request text.")
    parser.add_argument("--thread-id", type=str, default=None, help="Optional LangGraph thread_id.")
    parser.add_argument("--user-id", type=str, default="default_user", help="User ID for long-term memory.")
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        help="Enable optional Pause 2 to approve/edit SearchPlan before fetching.",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Replay cached postings/extractions from run_cache/ with zero API calls.",
    )
    parser.add_argument(
        "--cache-key",
        type=str,
        default="latest",
        help="Cache key or path inside run_cache/ to replay when --use-cache is set.",
    )
    args = parser.parse_args()

    if args.use_cache:
        run_cached_replay(args.cache_key)
        return

    request_text = args.request if args.request is not None else input("Enter hiring request: ")
    run_interactive(
        request_text,
        thread_id=args.thread_id,
        user_id=args.user_id,
        require_plan_approval=args.approve_plan,
    )


if __name__ == "__main__":
    main()
