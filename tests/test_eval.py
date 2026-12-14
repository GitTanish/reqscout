"""Offline unit tests for eval_run.score_brief (no API spend)."""
import copy

from eval_run import score_brief

STATS = {
    "total_postings": 56,
    "unique_employers": 46,
    "recency": {
        "days_0_to_7": 25, "days_8_to_14": 19, "days_15_to_30": 12,
        "older_or_unknown": 0, "invalid_or_future": 0,
    },
    "compensation": {"disclosed_count": 1, "median": 690000, "currency": "INR", "period": "annual"},
}

BRIEF = {
    "role": "Data Analyst",
    "location": "Bangalore",
    "summary": "56 Data Analyst postings in Bangalore across 46 unique employers.",
    "insights": [
        {"finding": "SQL leads demand.", "confidence": "High", "postings_count": 30},
    ],
    "recommendations": {
        "suggested_job_title": "Data Analyst",
        "salary_band": "Insufficient data for a reliable band (single disclosed figure: 690000 INR)",
        "top_skills": ["SQL", "Python"],
    },
    "hiring_outlook": "Competitive",
    "hiring_outlook_reason": "46 unique employers chase the same profile.",
    "run_notes": {"assumptions": [], "postings_analyzed": 56},
}

SKILLS = [
    {"skill": "SQL", "postings_count": 30, "share_pct": 53.6},
    {"skill": "Python", "postings_count": 17, "share_pct": 30.4},
]


def _check(result, name):
    return next(c for c in result["checks"] if c["name"] == name)


def test_score_brief_passes_clean_brief():
    result = score_brief(copy.deepcopy(BRIEF), copy.deepcopy(STATS), copy.deepcopy(SKILLS),
                         clarification_paused=False, expect_clarification=False)
    assert result["passed"] is True
    assert all(c["pass"] for c in result["checks"])


def test_score_brief_catches_mistagged_confidence():
    brief = copy.deepcopy(BRIEF)
    brief["insights"][0]["confidence"] = "High"
    brief["insights"][0]["postings_count"] = 22  # High requires >=30
    result = score_brief(brief, copy.deepcopy(STATS), copy.deepcopy(SKILLS))
    assert _check(result, "confidence_tags_ok")["pass"] is False


def test_score_brief_catches_invented_band_on_sparse_salaries():
    brief = copy.deepcopy(BRIEF)
    brief["recommendations"]["salary_band"] = "INR 600,000 - INR 900,000 per year"
    result = score_brief(brief, copy.deepcopy(STATS), copy.deepcopy(SKILLS))
    assert _check(result, "salary_band_rule_ok")["pass"] is False


def test_score_brief_catches_generic_top_skill():
    brief = copy.deepcopy(BRIEF)
    brief["recommendations"]["top_skills"] = ["Data Analysis"]
    skills = copy.deepcopy(SKILLS) + [{"skill": "Data Analysis", "postings_count": 40, "share_pct": 71.4}]
    result = score_brief(brief, copy.deepcopy(STATS), skills)
    assert _check(result, "skills_grounded")["pass"] is False


def test_score_brief_catches_missing_expected_clarification():
    result = score_brief(copy.deepcopy(BRIEF), copy.deepcopy(STATS), copy.deepcopy(SKILLS),
                         clarification_paused=False, expect_clarification=True)
    assert _check(result, "clarification_expectation")["pass"] is False
