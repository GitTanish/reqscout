# main.py
import argparse
import json
import sys
import uuid
from pathlib import Path
from langgraph.types import Command

from src.graph import build_graph
from src.observability import run_config, setup_observability


def _ask(prompt: str) -> str:
    """input() that treats EOF (piped/closed stdin) as an empty answer."""
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def _get_pending_interrupt(graph, config):
    """Inspects graph state snapshot for any active interrupt() payload."""
    snapshot = graph.get_state(config)
    for task in getattr(snapshot, "tasks", []) or []:
        interrupts = getattr(task, "interrupts", []) or []
        if interrupts:
            return interrupts[0].value
    return None


def run_cli():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows cp1252 consoles choke on ₹/– in briefs
    parser = argparse.ArgumentParser(description="ReqScout — Talent Market Scout Agent")
    parser.add_argument("query", nargs="?", help="Hiring request (e.g., 'Data Analyst, Bangalore')")
    parser.add_argument("--approve-plan", action="store_true", help="Pause to review/edit search plan before fetching")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save brief.json, brief.md, and transcript.txt")
    args = parser.parse_args()

    raw_query = args.query or _ask("Enter hiring request (e.g., 'Engineer, Texas'): ")
    if not raw_query:
        print("Empty hiring request. Exiting.")
        return

    graph = build_graph()
    thread_id = f"reqscout-{uuid.uuid4().hex[:8]}"
    config = run_config(thread_id)
    transcript = [f"QUERY: {raw_query}"]

    print(f"\n[ReqScout] Starting run (thread_id={thread_id})...")
    project = setup_observability()
    if project:
        print(f"[LangSmith] tracing on -> project '{project}'\n")
    else:
        print("[LangSmith] tracing off (no LANGSMITH_API_KEY)\n")

    current_input = {
        "raw_query": raw_query,
        "require_plan_approval": args.approve_plan,
        "assumptions": [],
        "batch_skill_counts": [],
        "search_messages": [],
    }

    while True:
        result = graph.invoke(current_input, config=config)
        interrupt_payload = _get_pending_interrupt(graph, config)

        if interrupt_payload is None:
            break

        # Handle HITL Pause #1 (Clarifying questions) or #2 (Search plan approval)
        print("\n" + "=" * 60)
        print(interrupt_payload.get("message", "Input required:"))

        if interrupt_payload.get("type") == "clarification_needed":
            questions = interrupt_payload.get("questions", [])
            for idx, q in enumerate(questions, 1):
                print(f"  {idx}. {q}")
                transcript.append(f"Q{idx}: {q}")
            user_reply = _ask("\nYour answers: ")
            transcript.append(f"ANSWERS: {user_reply}")

        elif interrupt_payload.get("type") == "plan_approval":
            plan_str = json.dumps(interrupt_payload.get("search_plan", {}), indent=2)
            print(plan_str)
            transcript.append(f"PROPOSED_PLAN:\n{plan_str}")
            user_reply = _ask("\nPress Enter to approve, or type edits: ")
            transcript.append(f"PLAN_FEEDBACK: {user_reply or 'approved'}")

        else:
            user_reply = _ask("\nYour response: ")

        print("=" * 60 + "\n[ReqScout] Resuming...\n")
        current_input = Command(resume=user_reply)

    brief_md = result.get("brief_markdown", "")
    brief_json = result.get("brief_json", {})

    print(brief_md)

    if args.out_dir:
        out_path = Path(args.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "brief.json").write_text(json.dumps(brief_json, indent=2), encoding="utf-8")
        (out_path / "brief.md").write_text(brief_md, encoding="utf-8")
        (out_path / "transcript.txt").write_text("\n".join(transcript) + "\n", encoding="utf-8")
        print(f"[ReqScout] Saved outputs to {out_path.resolve()}")


if __name__ == "__main__":
    run_cli()
