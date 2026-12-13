# src/graph.py
from typing import List, Union
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.config import (
    MAX_SEARCH_RETRIES,
    MAX_TOOL_CALLS,
    MAX_TOOL_ROUNDS,
    MAX_VERIFY_RETRIES,
    MIN_RELEVANT_POSTINGS,
    SKILL_BATCH_SIZE,
)
from src.nodes import (
    approve_plan_node,
    broaden_search_node,
    clarify_user_node,
    compute_market_stats_node,
    execute_tools_node,
    extract_skills_batch_node,
    generate_brief_node,
    intake_check_node,
    merge_skills_node,
    plan_search_node,
    render_outputs_node,
    sanitize_dedupe_grade_node,
    search_agent_node,
    verify_brief_node,
    zero_results_brief_node,
)
from src.state import AgentState


# --- Conditional Routing Functions (All 6 Gates) ---

def route_after_intake(state: AgentState) -> str:
    """Gate 1: Pause for clarification if request is ambiguous; otherwise plan search."""
    return "plan_search" if state.get("is_clear") else "clarify_user"


def route_after_plan(state: AgentState) -> str:
    """Gate 2: Optional HITL plan approval pause."""
    return "approve_plan" if state.get("require_plan_approval") else "search_agent"


def route_after_search_agent(state: AgentState) -> str:
    """Gate 3a: Always execute pending tool_calls so no orphaned tool_calls exist."""
    messages = state.get("search_messages", [])
    last_msg = messages[-1] if messages else None
    if last_msg is not None and getattr(last_msg, "tool_calls", None):
        return "tools"
    return "sanitize_dedupe_grade"


def route_after_tools(state: AgentState) -> str:
    """Gate 3b: Enforce round & call budgets AFTER ToolNode returns ToolMessages.

    The first round normally executes the whole plan (3+ parallel calls), so a
    second search_agent turn only re-reads large tool results to say "done"
    (observed 8-12s wasted per run). Short-circuit once >=3 calls executed;
    broaden_search still recovers volume shortfalls after sanitize.
    """
    rounds = state.get("tool_round_count", 0)
    calls = state.get("tool_call_count", 0)
    if rounds < MAX_TOOL_ROUNDS and calls < MAX_TOOL_CALLS and calls < 3:
        return "search_agent"
    return "sanitize_dedupe_grade"


def route_after_dedupe(state: AgentState) -> str:
    """Gate 4: Exhaustive volume, retry-cap, and zero-result routing."""
    count = len(state.get("deduped_postings", []))
    retries = state.get("retry_count", 0)

    if count < MIN_RELEVANT_POSTINGS and retries < MAX_SEARCH_RETRIES:
        return "broaden_search"
    if count == 0 and retries >= MAX_SEARCH_RETRIES:
        return "zero_results_brief"
    return "compute_market_stats"


def fan_out_skill_batches(state: AgentState) -> Union[List[Send], str]:
    """Gate 5: Parallel Send() fan-out over lean (title + description) chunks."""
    postings = state.get("deduped_postings", [])
    if not postings:
        return "merge_skills"

    lean_postings = [
        {"title": p.get("title", ""), "description": p.get("description", "")}
        for p in postings
    ]
    chunks = [
        lean_postings[i : i + SKILL_BATCH_SIZE]
        for i in range(0, len(lean_postings), SKILL_BATCH_SIZE)
    ]
    return [Send("extract_skills_batch", {"batch": chunk}) for chunk in chunks]


def route_after_verify(state: AgentState) -> str:
    """
    Gate 6: Retry brief generation if verify_brief found errors and retries remain.
    verify_brief increments verify_retries (0 -> 1 on first failure), so <= MAX_VERIFY_RETRIES
    triggers exactly MAX_VERIFY_RETRIES regeneration passes.
    """
    if state.get("verify_errors") and state.get("verify_retries", 0) <= MAX_VERIFY_RETRIES:
        return "generate_brief"
    return "render_outputs"


def build_graph(checkpointer=None):
    """Compiles the ReqScout StateGraph with a checkpointer for HITL pause/resume."""
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("intake_check", intake_check_node)
    builder.add_node("clarify_user", clarify_user_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("search_agent", search_agent_node)
    builder.add_node("tools", execute_tools_node)
    builder.add_node("sanitize_dedupe_grade", sanitize_dedupe_grade_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("zero_results_brief", zero_results_brief_node)
    builder.add_node("compute_market_stats", compute_market_stats_node)
    builder.add_node("extract_skills_batch", extract_skills_batch_node)
    builder.add_node("merge_skills", merge_skills_node)
    builder.add_node("generate_brief", generate_brief_node)
    builder.add_node("verify_brief", verify_brief_node)
    builder.add_node("render_outputs", render_outputs_node)

    # Wire edges
    builder.add_edge(START, "intake_check")
    builder.add_conditional_edges(
        "intake_check",
        route_after_intake,
        {"clarify_user": "clarify_user", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_user", "plan_search")

    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_plan": "approve_plan", "search_agent": "search_agent"},
    )
    builder.add_edge("approve_plan", "search_agent")

    builder.add_conditional_edges(
        "search_agent",
        route_after_search_agent,
        {"tools": "tools", "sanitize_dedupe_grade": "sanitize_dedupe_grade"},
    )
    builder.add_conditional_edges(
        "tools",
        route_after_tools,
        {"search_agent": "search_agent", "sanitize_dedupe_grade": "sanitize_dedupe_grade"},
    )

    builder.add_conditional_edges(
        "sanitize_dedupe_grade",
        route_after_dedupe,
        {
            "broaden_search": "broaden_search",
            "zero_results_brief": "zero_results_brief",
            "compute_market_stats": "compute_market_stats",
        },
    )
    builder.add_edge("broaden_search", "search_agent")
    builder.add_edge("zero_results_brief", "render_outputs")

    builder.add_conditional_edges(
        "compute_market_stats",
        fan_out_skill_batches,
        ["extract_skills_batch", "merge_skills"],
    )
    builder.add_edge("extract_skills_batch", "merge_skills")
    builder.add_edge("merge_skills", "generate_brief")
    builder.add_edge("generate_brief", "verify_brief")

    builder.add_conditional_edges(
        "verify_brief",
        route_after_verify,
        {"generate_brief": "generate_brief", "render_outputs": "render_outputs"},
    )
    builder.add_edge("render_outputs", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
