"""Pydantic contracts used by nodes/prompts/llm (structured output schemas)."""
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class IntakeResult(BaseModel):
    role: str
    location: str
    country_code: str = "us"
    seniority: Optional[str] = None
    work_mode: Optional[str] = None
    currency: str = "USD"
    is_clear: bool = False
    clarifying_questions: List[str] = Field(default_factory=list)


class SearchQuery(BaseModel):
    """One executable job-search tool call."""

    what: str
    where: str = ""
    country_code: str = "us"
    max_days_old: int = 30
    results_per_page: int = 50


class SearchPlan(BaseModel):
    role: str
    location: str
    country_code: str = "us"
    currency: str = "USD"
    searches: List[SearchQuery] = Field(default_factory=list)
    rationale: str = ""


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_count: int = Field(default=0, ge=0)


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: str
    top_skills: List[str] = Field(default_factory=list)


class RunNotes(BaseModel):
    questions_asked: List[str] = Field(default_factory=list)
    answers_given: Optional[str] = None
    postings_analyzed: int = Field(default=0, ge=0)
    search_retries: int = Field(default=0, ge=0)
    assumptions: List[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: List[Insight] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str
    run_notes: RunNotes = Field(default_factory=RunNotes)


class SkillCount(BaseModel):
    skill: str
    count: int


class SkillBatchResult(BaseModel):
    # List of {skill, count} entries, NOT Dict[str, int]: OpenAI-compatible
    # providers intermittently return {} for free-form dict keys in tool
    # schemas (observed live: empty Lead JD Skills on a 61-posting run),
    # while an array of fixed-shape objects is reliably populated.
    skill_posting_counts: List[SkillCount] = Field(default_factory=list)
