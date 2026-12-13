"""AgentState TypedDict & reducers."""
import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    raw_query: str
    role: str
    location: str
    country_code: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: str
    is_clear: bool
    require_plan_approval: bool
    clarifying_questions: List[str]
    user_answers: Optional[str]
    # Appended across nodes / parallel Send() branches
    assumptions: Annotated[List[str], operator.add]
    search_plan: Optional[Dict[str, Any]]
    search_messages: Annotated[List[Any], add_messages]
    tool_call_count: int
    tool_round_count: int
    deduped_postings: List[Dict[str, Any]]
    retry_count: int
    market_stats: Optional[Dict[str, Any]]
    batch_skill_counts: Annotated[List[Dict[str, int]], operator.add]
    merged_skills: List[Dict[str, Any]]
    brief_json: Optional[Dict[str, Any]]
    brief_markdown: str
    verify_errors: List[str]
    verify_retries: int
