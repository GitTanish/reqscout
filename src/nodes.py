# src/nodes.py
import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from src.analysis import (
    compute_market_stats,
    extract_and_dedupe_from_messages,
    merge_and_canonicalize_skills,
    render_brief_markdown,
    verify_brief_claims,
)
from src.config import (
    HIGH_CONFIDENCE_MIN_POSTINGS,
    MAX_SEARCH_RETRIES,
    MAX_TOOL_CALLS,
    MAX_TOOL_ROUNDS,
    MEDIUM_CONFIDENCE_MIN_POSTINGS,
    MIN_RELEVANT_POSTINGS,
    SUPPORTED_COUNTRIES,
)
from src.llm import get_llm
from src.prompts import (
    BROADEN_SEARCH_SYSTEM_PROMPT,
    CLARIFY_MERGE_SYSTEM_PROMPT,
    GENERATE_BRIEF_SYSTEM_PROMPT,
    INTAKE_SYSTEM_PROMPT,
    PLAN_EDIT_SYSTEM_PROMPT,
    PLAN_SEARCH_SYSTEM_PROMPT,
    SEARCH_AGENT_SYSTEM_PROMPT,
    SKILL_BATCH_SYSTEM_PROMPT,
)
from src.schemas import (
    Insight,
    IntakeResult,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
    SkillBatchResult,
)
from src.state import AgentState
from src.tools import search_himalayas_jobs, search_jobspipe_jobs


class ClarificationMerge(BaseModel):
    role: str
    location: str
    country_code: str = "us"
    seniority: Optional[str] = None
    work_mode: Optional[str] = None
    currency: str = "USD"
    assumptions_made: List[str] = Field(default_factory=list)


class BroadenedPlan(BaseModel):
    plan: SearchPlan
    broadening_note: str = Field(description="One-line summary of how the query was broadened")


# --- 1. Intake & HITL Clarification ---

def intake_check_node(state: AgentState) -> Dict[str, Any]:
    llm = get_llm(task="intake", max_tokens=1024, schema=IntakeResult)
    res: IntakeResult = llm.invoke([
        SystemMessage(content=INTAKE_SYSTEM_PROMPT),
        HumanMessage(content=f"Hiring request: {state['raw_query']}"),
    ])

    code = res.country_code.lower().strip()
    if code not in SUPPORTED_COUNTRIES:
        code = "us"
    currency = res.currency.upper().strip() or SUPPORTED_COUNTRIES[code]

    return {
        "role": res.role.strip(),
        "location": res.location.strip(),
        "country_code": code,
        "seniority": res.seniority,
        "work_mode": res.work_mode,
        "currency": currency,
        "is_clear": res.is_clear,
        "clarifying_questions": res.clarifying_questions[:3],
        "deduped_postings": [],
        "retry_count": 0,
        "verify_retries": 0,
        "verify_errors": [],
    }


def clarify_user_node(state: AgentState) -> Dict[str, Any]:
    """HITL Pause #1: Pauses via interrupt() with zero side effects before line 1."""
    answers = interrupt({
        "type": "clarification_needed",
        "message": "Please clarify a few details so I can pull accurate market data:",
        "questions": state["clarifying_questions"],
    })

    answer_text = str(answers).strip() if answers is not None else ""
    if not answer_text:
        return {
            "user_answers": "(No answer provided)",
            "is_clear": True,
            "assumptions": [
                f"User submitted an empty response to clarifying questions; proceeded with '{state['role']}' in '{state['location']}'."
            ],
        }

    llm = get_llm(task="intake", max_tokens=1024, schema=ClarificationMerge)
    merged: ClarificationMerge = llm.invoke([
        SystemMessage(content=CLARIFY_MERGE_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Original Role: {state['role']}\n"
                f"Original Location: {state['location']}\n"
                f"Questions Asked: {state['clarifying_questions']}\n"
                f"User Answers: {answer_text}"
            )
        ),
    ])

    code = merged.country_code.lower().strip()
    if code not in SUPPORTED_COUNTRIES:
        code = state.get("country_code", "us")

    return {
        "user_answers": answer_text,
        "role": merged.role.strip() or state["role"],
        "location": merged.location.strip() or state["location"],
        "country_code": code,
        "seniority": merged.seniority or state.get("seniority"),
        "work_mode": merged.work_mode or state.get("work_mode"),
        "currency": merged.currency.upper().strip() or state.get("currency", "USD"),
        "is_clear": True,
        "assumptions": merged.assumptions_made,
    }


# --- 2. Search Planning & HITL Plan Approval ---

def plan_search_node(state: AgentState) -> Dict[str, Any]:
    llm = get_llm(task="plan", max_tokens=2048, schema=SearchPlan)
    plan: SearchPlan = llm.invoke([
        SystemMessage(content=PLAN_SEARCH_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Role: {state['role']}\n"
                f"Seniority: {state.get('seniority') or 'Any'}\n"
                f"Work Mode: {state.get('work_mode') or 'Any'}\n"
                f"Location: {state['location']}\n"
                f"Country Code: {state['country_code']}"
            )
        ),
    ])

    plan_dict = plan.model_dump()
    return {
        "search_plan": plan_dict,
        "tool_call_count": 0,
        "tool_round_count": 0,
        "search_messages": [
            HumanMessage(
                content=(
                    f"Execute this SearchPlan using the job search tools (search_himalayas_jobs, search_jobspipe_jobs):\n"
                    f"{json.dumps(plan_dict, indent=2)}"
                )
            )
        ],
    }


def approve_plan_node(state: AgentState) -> Dict[str, Any]:
    """HITL Pause #2 (Optional): Lets user approve or edit SearchPlan; validates edits against Pydantic."""
    response = interrupt({
        "type": "plan_approval",
        "message": "Review the search plan (press Enter/'approve' to proceed, or provide edits):",
        "search_plan": state["search_plan"],
    })

    if response is None:
        return {}

    removers = [RemoveMessage(id=m.id) for m in state.get("search_messages", []) if getattr(m, "id", None)]

    if isinstance(response, dict):
        try:
            validated = SearchPlan.model_validate(response).model_dump()
            return {
                "search_plan": validated,
                "assumptions": ["User edited and approved the search plan prior to execution."],
                "search_messages": removers + [
                    HumanMessage(content=f"Execute this approved SearchPlan:\n{json.dumps(validated, indent=2)}")
                ],
            }
        except ValidationError as exc:
            return {
                "assumptions": [f"User's edited search plan was invalid ({exc.error_count()} errors); used original plan."]
            }

    text = str(response).strip()
    if not text or text.lower() in {"ok", "yes", "y", "approve", "approved", "looks good"}:
        return {}

    try:
        validated = SearchPlan.model_validate(json.loads(text)).model_dump()
    except (json.JSONDecodeError, ValidationError):
        llm = get_llm(task="plan", max_tokens=1024, schema=SearchPlan)
        edited: SearchPlan = llm.invoke([
            SystemMessage(content=PLAN_EDIT_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Current SearchPlan:\n{json.dumps(state['search_plan'])}\n\nUser feedback: {text}"
            ),
        ])
        validated = edited.model_dump()

    return {
        "search_plan": validated,
        "assumptions": [f"Updated search plan based on user feedback: '{text}'."],
        "search_messages": removers + [
            HumanMessage(content=f"Execute this approved SearchPlan:\n{json.dumps(validated, indent=2)}")
        ],
    }


# --- 3. Bounded Tool-Calling Retrieval Loop ---

def search_agent_node(state: AgentState) -> Dict[str, Any]:
    rounds_used = state.get("tool_round_count", 0)
    calls_used = state.get("tool_call_count", 0)
    remaining_calls = max(0, MAX_TOOL_CALLS - calls_used)

    if remaining_calls == 0 or rounds_used >= MAX_TOOL_ROUNDS:
        return {
            "search_messages": [AIMessage(content="Search tool budget reached; proceeding with fetched postings.")],
            "assumptions": [f"Search pass stopped at tool budget ({rounds_used} rounds, {calls_used} API calls)."],
        }

    llm = get_llm(task="default", max_tokens=1024, tools=[search_himalayas_jobs, search_jobspipe_jobs])
    sys_msg = SystemMessage(
        content=(
            f"{SEARCH_AGENT_SYSTEM_PROMPT}\n\n"
            f"Budget status: {rounds_used}/{MAX_TOOL_ROUNDS} rounds used, "
            f"{calls_used}/{MAX_TOOL_CALLS} API calls used ({remaining_calls} calls remaining)."
        )
    )
    ai_msg: AIMessage = llm.invoke([sys_msg] + state.get("search_messages", []))

    # Cap parallel calls in a single turn so remaining_calls is never overshot
    if getattr(ai_msg, "tool_calls", None) and len(ai_msg.tool_calls) > remaining_calls:
        ai_msg.tool_calls = ai_msg.tool_calls[:remaining_calls]

    return {"search_messages": [ai_msg]}


_job_tool_node = ToolNode(
    [search_himalayas_jobs, search_jobspipe_jobs],
    messages_key="search_messages",
)


def execute_tools_node(state: AgentState) -> Dict[str, Any]:
    """Runs ToolNode so every emitted tool_call gets a ToolMessage, tracking rounds and calls."""
    messages = state.get("search_messages", [])
    last_msg = messages[-1] if messages else None
    num_calls = len(getattr(last_msg, "tool_calls", []) or [])

    result = _job_tool_node.invoke(state)
    return {
        "search_messages": result["search_messages"],
        "tool_round_count": state.get("tool_round_count", 0) + 1,
        "tool_call_count": state.get("tool_call_count", 0) + num_calls,
    }


def sanitize_dedupe_grade_node(state: AgentState) -> Dict[str, Any]:
    existing = state.get("deduped_postings", [])
    merged, notes = extract_and_dedupe_from_messages(
        messages=state.get("search_messages", []),
        existing_postings=existing,
        target_role=state["role"],
    )

    if 0 < len(merged) < MIN_RELEVANT_POSTINGS and state.get("retry_count", 0) >= MAX_SEARCH_RETRIES:
        notes.append(
            f"Thin market inventory: only {len(merged)} relevant postings found after {MAX_SEARCH_RETRIES} search broadening retries."
        )

    return {
        "deduped_postings": merged,
        "assumptions": notes,
    }


def broaden_search_node(state: AgentState) -> Dict[str, Any]:
    next_retry = state.get("retry_count", 0) + 1
    current_count = len(state.get("deduped_postings", []))

    llm = get_llm(task="plan", max_tokens=1024, schema=BroadenedPlan)
    broadened: BroadenedPlan = llm.invoke([
        SystemMessage(content=BROADEN_SEARCH_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Broadening Retry #{next_retry} of {MAX_SEARCH_RETRIES}.\n"
                f"Only {current_count} relevant postings collected so far (target minimum: {MIN_RELEVANT_POSTINGS}).\n"
                f"Role: {state['role']} | Location: {state['location']}\n"
                f"Previous SearchPlan:\n{json.dumps(state['search_plan'], indent=2)}"
            )
        ),
    ])

    plan_dict = broadened.plan.model_dump()
    removers = [RemoveMessage(id=m.id) for m in state.get("search_messages", []) if getattr(m, "id", None)]

    return {
        "retry_count": next_retry,
        "search_plan": plan_dict,
        "tool_call_count": 0,
        "tool_round_count": 0,
        "assumptions": [f"Search broadening retry #{next_retry}: {broadened.broadening_note}"],
        "search_messages": removers + [
            HumanMessage(
                content=(
                    f"Execute this broadened SearchPlan (Retry #{next_retry}):\n"
                    f"{json.dumps(plan_dict, indent=2)}"
                )
            )
        ],
    }


# --- 4. Zero-Results Fallback Path ---

def zero_results_brief_node(state: AgentState) -> Dict[str, Any]:
    """Deterministic fallback validated directly against MarketBrief."""
    assumptions = list(state.get("assumptions", []))
    assumptions.append("0 relevant live postings found across job sources after maximum broadening retries.")

    brief = MarketBrief(
        role=state["role"],
        location=state["location"],
        summary=(
            f"No active job postings matching '{state['role']}' in '{state['location']}' were returned "
            f"across the initial search and {state.get('retry_count', 0)} broadening retries. "
            "Market demand and compensation cannot be quantified from live listings alone."
        ),
        insights=[
            Insight(
                finding=(
                    f"Zero matching postings were found for '{state['role']}' in '{state['location']}', "
                    "indicating either an ultra-niche title, restricted local inventory, or non-standard job naming."
                ),
                confidence="Low",
                postings_count=0,
            )
        ],
        recommendations=Recommendations(
            suggested_job_title=state["role"],
            salary_band="Insufficient salary data disclosed",
            top_skills=[],
        ),
        # Enum requires Favourable | Competitive | Hard to fill; reason flags it as provisional
        hiring_outlook="Hard to fill",
        hiring_outlook_reason="Provisional fallback — 0 listings found; insufficient evidence to confirm actual scarcity.",
        run_notes=RunNotes(
            questions_asked=state.get("clarifying_questions", []),
            answers_given=state.get("user_answers"),
            postings_analyzed=0,
            search_retries=state.get("retry_count", 0),
            assumptions=assumptions,
        ),
    )
    return {"brief_json": brief.model_dump()}


# --- 5. Deterministic Stats & Parallel Map-Reduce Skill Extraction ---

def compute_market_stats_node(state: AgentState) -> Dict[str, Any]:
    stats, notes = compute_market_stats(
        postings=state.get("deduped_postings", []),
        currency=state.get("currency", "USD"),
    )
    return {
        "market_stats": stats,
        "assumptions": notes,
    }


def extract_skills_batch_node(batch_state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parallel Send() worker. Uses standardized 'description' key and surfaces
    over-count anomalies in assumptions rather than silently clamping them.
    """
    batch: List[Dict[str, str]] = batch_state.get("batch", [])
    if not batch:
        return {"batch_skill_counts": []}

    formatted_postings = "\n\n".join(
        f"[{i + 1}] Title: {p.get('title', '')}\nDescription: {p.get('description', '')}"
        for i, p in enumerate(batch)
    )

    llm = get_llm(task="skills", max_tokens=2048, schema=SkillBatchResult)
    messages = [
        SystemMessage(content=SKILL_BATCH_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Batch size: {len(batch)} postings. Remember: max count per skill in this batch is {len(batch)}.\n\n"
                f"{formatted_postings}"
            )
        ),
    ]
    # Providers intermittently return a valid-but-empty result for a non-empty
    # batch (observed live: all 4 batches empty -> Lead JD Skills N/A). An empty
    # parse never triggers with_retry/with_fallbacks, so re-invoke here.
    res: SkillBatchResult = llm.invoke(messages)
    attempts = 1
    while not res.skill_posting_counts and attempts < 3:
        res = llm.invoke(messages)
        attempts += 1

    counts: Dict[str, int] = {}
    warnings: List[str] = []
    for entry in res.skill_posting_counts:
        skill, int_cnt = entry.skill, entry.count
        if int_cnt <= 0:
            continue
        if int_cnt > len(batch):
            warnings.append(
                f"Skill batch anomaly: '{skill}' reported {int_cnt} mentions in a {len(batch)}-posting batch."
            )
        counts[skill] = counts.get(skill, 0) + int_cnt

    return {
        "batch_skill_counts": [counts],
        "assumptions": warnings,
    }


def merge_skills_node(state: AgentState) -> Dict[str, Any]:
    total_postings = len(state.get("deduped_postings", []))
    ranked, warnings = merge_and_canonicalize_skills(
        batch_results=state.get("batch_skill_counts", []),
        total_postings=total_postings,
        strict=False,
    )
    return {
        "merged_skills": ranked,
        "assumptions": warnings,
    }


# --- 6. Brief Generation, Verification & Final Rendering ---

def generate_brief_node(state: AgentState) -> Dict[str, Any]:
    sys_prompt = GENERATE_BRIEF_SYSTEM_PROMPT.format(
        high_min=HIGH_CONFIDENCE_MIN_POSTINGS,
        med_min=MEDIUM_CONFIDENCE_MIN_POSTINGS,
        high_min_minus_1=HIGH_CONFIDENCE_MIN_POSTINGS - 1,
    )

    context_payload = {
        "role": state["role"],
        "location": state["location"],
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "market_stats": state.get("market_stats", {}),
        "top_skills": (state.get("merged_skills") or [])[:15],
        "assumptions": state.get("assumptions", []),
    }

    user_prompt = f"Verified Market Data:\n{json.dumps(context_payload, indent=2)}"
    if state.get("verify_errors"):
        user_prompt += (
            "\n\nCRITICAL — Your previous draft failed deterministic verification. "
            "Fix every error below:\n- " + "\n- ".join(state["verify_errors"])
        )

    llm = get_llm(task="brief", max_tokens=4096, schema=MarketBrief)
    brief: MarketBrief = llm.invoke([
        SystemMessage(content=sys_prompt),
        HumanMessage(content=user_prompt),
    ])

    brief_dict = brief.model_dump()
    # Confidence is a deterministic function of postings_count (our thresholds):
    # clamp tags here instead of burning a full regeneration when the LLM mis-tags
    # (observed live: High on 22 postings -> verify retry cost ~27s).
    for ins in brief_dict.get("insights", []):
        cnt = ins.get("postings_count", 0)
        ins["confidence"] = (
            "High" if cnt >= HIGH_CONFIDENCE_MIN_POSTINGS
            else "Medium" if cnt >= MEDIUM_CONFIDENCE_MIN_POSTINGS
            else "Low"
        )
    merged_assumptions = list(dict.fromkeys(
        list(state.get("assumptions", [])) + brief_dict["run_notes"].get("assumptions", [])
    ))
    brief_dict["run_notes"] = {
        "questions_asked": state.get("clarifying_questions", []),
        "answers_given": state.get("user_answers"),
        "postings_analyzed": len(state.get("deduped_postings", [])),
        "search_retries": state.get("retry_count", 0),
        "assumptions": merged_assumptions,
    }
    return {"brief_json": brief_dict}


def verify_brief_node(state: AgentState) -> Dict[str, Any]:
    errors = verify_brief_claims(
        brief=state.get("brief_json") or {},
        market_stats=state.get("market_stats") or {},
        merged_skills=state.get("merged_skills") or [],
    )
    if errors:
        return {
            "verify_errors": errors,
            "verify_retries": state.get("verify_retries", 0) + 1,
        }
    return {"verify_errors": []}


def render_outputs_node(state: AgentState) -> Dict[str, Any]:
    """
    Renders final Markdown from brief_json. If verification still had leftover errors
    after exhausting retries, discloses them transparently inside run_notes.assumptions.
    """
    brief_dict = dict(state.get("brief_json") or {})
    leftover_errors = state.get("verify_errors") or []

    if leftover_errors and "run_notes" in brief_dict:
        run_notes = dict(brief_dict["run_notes"])
        assumptions = list(run_notes.get("assumptions", []))
        for err in leftover_errors:
            note = f"Residual verification warning: {err}"
            if note not in assumptions:
                assumptions.append(note)
        run_notes["assumptions"] = assumptions
        brief_dict["run_notes"] = run_notes

    md = render_brief_markdown(brief_dict)
    return {
        "brief_json": brief_dict,
        "brief_markdown": md,
    }
