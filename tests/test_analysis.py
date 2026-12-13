# tests/test_analysis.py
import json
from datetime import datetime, timedelta, timezone
import pytest
from langchain_core.messages import ToolMessage

from src.analysis import (
    compute_market_stats,
    extract_and_dedupe_from_messages,
    merge_and_canonicalize_skills,
    verify_brief_claims,
)
def test_relevance_boundary_and_special_tech_tokens():
    """'AI' must not match 'email', and 'C++' must not match 'C#' or plain 'C'."""
    payload = {
        "postings": [
            {"job_id": "1", "title": "Email Campaign Manager", "company": "Acme", "location": "NYC", "description": "Maintain email lists"},
            {"job_id": "2", "title": "AI Engineer", "company": "Beta", "location": "NYC", "description": "Build LLM systems"},
            {"job_id": "3", "title": "C# Developer", "company": "Gamma", "location": "NYC", "description": ".NET backend"},
            {"job_id": "4", "title": "C++ Systems Engineer", "company": "Delta", "location": "NYC", "description": "Low latency C++"},
        ]
    }
    msg = ToolMessage(content=json.dumps(payload), tool_call_id="tc1")

    ai_res, _ = extract_and_dedupe_from_messages([msg], [], target_role="AI")
    assert [p["job_id"] for p in ai_res] == ["2"]

    cpp_res, _ = extract_and_dedupe_from_messages([msg], [], target_role="C++")
    assert [p["job_id"] for p in cpp_res] == ["4"]


def test_dedupe_rejects_malformed_and_preserves_prior_retries():
    """Empty/malformed postings are dropped; prior retry postings are preserved."""
    existing = [{"job_id": "old1", "title": "Data Analyst", "company": "Flipkart", "location": "Bangalore"}]
    payload = {
        "postings": [
            {"job_id": "", "title": "", "company": "", "location": ""},  # malformed
            {"job_id": "old1", "title": "Data Analyst", "company": "Flipkart", "location": "Bangalore"},  # dup
            {"job_id": "new2", "title": "Senior Data Analyst", "company": "Swiggy", "location": "Bangalore"},
        ]
    }
    bad_msg = ToolMessage(content="[]", tool_call_id="tc_bad")  # JSON list, not dict
    good_msg = ToolMessage(content=json.dumps(payload), tool_call_id="tc_good")

    merged, notes = extract_and_dedupe_from_messages([bad_msg, good_msg], existing, target_role="Data Analyst")
    assert [p["job_id"] for p in merged] == ["old1", "new2"]
    assert any("malformed" in n.lower() for n in notes)


def test_salary_no_heuristic_annualization_and_explicit_period_conversion():
    """Unknown periods stay raw (no x12/x2080 guessing); explicit hourly converts cleanly."""
    # Case 1: INR ₹120,000 with unknown period must NOT be multiplied by 12
    raw_postings = [
        {"title": "Analyst", "company": "CoA", "salary_min": 120_000, "salary_max": 120_000, "salary_period": "unknown", "salary_is_predicted": False},
        {"title": "Analyst", "company": "CoB", "salary_min": 900_000, "salary_max": 900_000, "salary_period": "unknown", "salary_is_predicted": True},  # excluded
    ]
    stats, notes = compute_market_stats(raw_postings, currency="INR")
    assert stats["compensation"]["period"] == "unknown"
    assert stats["compensation"]["disclosed_count"] == 1
    assert stats["compensation"]["median"] == 120_000
    assert any("without heuristic annualization" in n for n in notes)

    # Case 2: Explicit hourly period converts accurately to annual
    hourly_postings = [
        {"title": "Dev", "company": "CoC", "salary_min": 50, "salary_max": 50, "salary_period": "hourly", "salary_is_predicted": False},
    ]
    h_stats, _ = compute_market_stats(hourly_postings, currency="USD")
    assert h_stats["compensation"]["period"] == "annual"
    assert h_stats["compensation"]["median"] == 104_000


def test_recency_handles_non_strings_and_future_dates():
    future_iso = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
    recent_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    postings = [
        {"title": "A", "company": "X", "created_at": recent_iso},
        {"title": "B", "company": "Y", "created_at": future_iso},
        {"title": "C", "company": "", "created_at": 123456789},  # non-string
    ]
    stats, _ = compute_market_stats(postings, currency="USD")
    assert stats["recency"]["days_0_to_7"] == 1
    assert stats["recency"]["invalid_or_future"] == 1
    assert stats["recency"]["older_or_unknown"] == 1
    assert stats["named_employer_postings"] == 2
    assert stats["unknown_employer_postings"] == 1


def test_skill_merge_aliases_and_flags_overcounting():
    batches = [
        {"postgres": 4, "python": 5},
        {"PostgreSQL": 3, "Python": 7},  # Python total = 12 > total_postings (10)
    ]
    ranked, warnings = merge_and_canonicalize_skills(batches, total_postings=10, strict=False)
    by_name = {s["skill"]: s["postings_count"] for s in ranked}
    assert by_name["PostgreSQL"] == 7
    assert by_name["Python"] == 12  # Not silently clamped
    assert len(warnings) == 1 and "Python" in warnings[0]

    with pytest.raises(ValueError):
        merge_and_canonicalize_skills(batches, total_postings=10, strict=True)


def test_verifier_catches_median_disclosure_skill_and_confidence_errors():
    market_stats = {
        "total_postings": 20,
        "named_employer_postings": 18,
        "compensation": {
            "disclosed_count": 8,
            "disclosure_rate_pct": 40.0,
            "median": 120_000,
            "min": 95_000,
            "max": 150_000,
        },
    }
    merged_skills = [{"skill": "Python", "postings_count": 16, "share_pct": 80.0}]

    bad_brief = {
        "summary": "Median salary is $200,000 with 75% pay disclosure.",
        "insights": [
            {"finding": "Strong Python demand", "confidence": "High", "postings_count": 16},  # High requires >=30
        ],
        "recommendations": {
            "suggested_job_title": "Data Analyst",
            "salary_band": "$210,000 - $250,000",  # outside observed envelope
            "top_skills": ["Python", "Rust"],      # Rust not in merged_skills
        },
        "run_notes": {"postings_analyzed": 20},
    }

    errors = verify_brief_claims(bad_brief, market_stats, merged_skills)
    assert len(errors) == 5  # median, disclosure %, confidence tag, salary_band, hallucinated skill


def test_skill_batch_node_converts_list_entries(monkeypatch):
    """SkillBatchResult is List[SkillCount] (providers return {} for Dict[str, int]);
    the node folds entries into the internal counts dict merge_skills expects."""
    from src import nodes
    from src.schemas import SkillBatchResult, SkillCount

    parsed = SkillBatchResult.model_validate(
        {"skill_posting_counts": [{"skill": "Python", "count": 2}]}
    )
    assert parsed.skill_posting_counts == [SkillCount(skill="Python", count=2)]

    calls = {"n": 0}

    class FakeLLM:
        def invoke(self, _messages):
            calls["n"] += 1
            if calls["n"] == 1:
                return SkillBatchResult(skill_posting_counts=[])  # valid-but-empty: node must retry
            return SkillBatchResult(skill_posting_counts=[
                SkillCount(skill="Python", count=2),
                SkillCount(skill="Python", count=1),  # duplicate entry sums
                SkillCount(skill="SQL", count=0),     # non-positive dropped
                SkillCount(skill="Go", count=99),     # over batch size -> warning, kept
            ])

    monkeypatch.setattr(nodes, "get_llm", lambda **_kw: FakeLLM())
    batch = [{"title": "t", "description": "d"}] * 3
    out = nodes.extract_skills_batch_node({"batch": batch})
    assert calls["n"] == 2  # retried once after the empty result
    assert out["batch_skill_counts"] == [{"Python": 3, "Go": 99}]
    assert len(out["assumptions"]) == 1 and "Go" in out["assumptions"][0]


def test_skill_merge_drops_generic_title_restatements():
    """'Data Analysis' (92.9% for Data Analyst postings) and soft skills must not
    consume the #1 Lead JD Skill slot; concrete tooling survives."""
    batches = [{"Data Analysis": 52, "SQL": 40, "communication": 30, "Python": 35}]
    ranked, _ = merge_and_canonicalize_skills(batches, total_postings=56, strict=False)
    assert [s["skill"] for s in ranked] == ["SQL", "Python"]


def test_verifier_flags_range_band_on_sparse_salaries():
    """A salary range on 1 disclosed salary reads as reliable when it is not;
    the 'insufficient data' wording with the single figure must pass."""
    market_stats = {
        "total_postings": 56,
        "named_employer_postings": 50,
        "compensation": {
            "disclosed_count": 1, "median": 690000, "min": 690000, "max": 690000,
            "disclosure_rate_pct": 1.8,
        },
    }
    base = {
        "summary": "Thin salary signal.",
        "insights": [],
        "run_notes": {"postings_analyzed": 56},
    }
    ranged = {**base, "recommendations": {"suggested_job_title": "Data Analyst",
                                          "salary_band": "690000-690000 INR", "top_skills": []}}
    errors = verify_brief_claims(ranged, market_stats, [])
    assert any("reliable band" in e for e in errors)

    labelled = {**base, "recommendations": {
        "suggested_job_title": "Data Analyst",
        "salary_band": "Insufficient data for a reliable band (single disclosed figure: 690000 INR)",
        "top_skills": [],
    }}
    errors = verify_brief_claims(labelled, market_stats, [])
    assert not any("reliable band" in e for e in errors)


def test_route_after_tools_short_circuits_after_full_first_round():
    """Once >=3 tool calls executed, looping back to search_agent only re-reads
    large tool results to say 'done' (8-12s wasted, observed in traces)."""
    from src.graph import route_after_tools

    assert route_after_tools({"tool_round_count": 1, "tool_call_count": 4}) == "sanitize_dedupe_grade"
    assert route_after_tools({"tool_round_count": 1, "tool_call_count": 3}) == "sanitize_dedupe_grade"
    assert route_after_tools({"tool_round_count": 1, "tool_call_count": 2}) == "search_agent"
    assert route_after_tools({"tool_round_count": 0, "tool_call_count": 0}) == "search_agent"


def test_generate_brief_clamps_confidence_tags(monkeypatch):
    """Confidence is deterministic from postings_count; a mis-tagged High (22
    postings) must clamp to Medium instead of triggering a 27s verify retry."""
    from src import nodes
    from src.schemas import Insight, MarketBrief, Recommendations, RunNotes

    draft = MarketBrief(
        role="Data Analyst", location="Bangalore", summary="s",
        insights=[Insight(finding="f", confidence="High", postings_count=22),
                  Insight(finding="g", confidence="Low", postings_count=45)],
        recommendations=Recommendations(suggested_job_title="Data Analyst",
                                        salary_band="n/a", top_skills=["SQL"]),
        hiring_outlook="Competitive", hiring_outlook_reason="r",
        run_notes=RunNotes(),
    )

    class FakeLLM:
        def invoke(self, _messages):
            return draft

    monkeypatch.setattr(nodes, "get_llm", lambda **_kw: FakeLLM())
    out = nodes.generate_brief_node({
        "role": "Data Analyst", "location": "Bangalore",
        "market_stats": {}, "merged_skills": [], "assumptions": [],
    })
    tags = [i["confidence"] for i in out["brief_json"]["insights"]]
    assert tags == ["Medium", "High"]

