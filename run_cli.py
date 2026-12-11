"""Interactive CLI runner supporting LangGraph interrupt/resume on a thread_id."""

from __future__ import annotations

import argparse
import uuid

from langgraph.types import Command

from scout.graph import build_graph
from scout.llm import get_usage_tracker


def run_interactive(request_text: str, thread_id: str | None = None) -> dict:
    """Execute the Talent Market Scout graph and handle any HITL interrupts."""
    tracker = get_usage_tracker()
    tracker.reset()

    active_thread_id = thread_id or str(uuid.uuid4())
    graph = build_graph()
    run_config = {"configurable": {"thread_id": active_thread_id}}

    print(f"Thread ID: {active_thread_id}")
    result = graph.invoke({"raw_request": request_text}, config=run_config)

    while "__interrupt__" in result:
        interrupts = result["__interrupt__"]
        payload = interrupts[0].value if interrupts else {}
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

    tracker.print_summary()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Talent Market Scout CLI.")
    parser.add_argument("--request", type=str, default=None, help="Hiring request text.")
    parser.add_argument("--thread-id", type=str, default=None, help="Optional LangGraph thread_id.")
    args = parser.parse_args()

    request_text = args.request if args.request is not None else input("Enter hiring request: ")
    run_interactive(request_text, thread_id=args.thread_id)


if __name__ == "__main__":
    main()
