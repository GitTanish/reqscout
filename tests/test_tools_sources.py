"""Himalayas/JobsPipe normalization (pure, no network) + JobsPipe credential gate."""
import json

from src.tools import (
    _normalize_himalayas_job,
    _normalize_jobspipe_job,
    _iso_from_epoch,
    search_jobspipe_jobs,
)


def test_himalayas_normalization_and_currency_gate():
    item = {
        "guid": "https://himalayas.app/companies/acme/jobs/data-analyst",
        "title": "Data Analyst", "companyName": "Acme",
        "locationRestrictions": ["India"], "description": "<p>SQL role</p>",
        "pubDate": 1750000000, "minSalary": 900000, "maxSalary": 1200000,
        "salaryPeriod": "annual", "currency": "INR", "seniority": ["Senior"],
        "applicationLink": "https://example.com/job",
    }
    n = _normalize_himalayas_job(item, "INR")
    assert n["job_id"].startswith("himalayas:")
    assert n["salary_min"] == 900000 and n["salary_period"] == "annual"
    assert n["created_at"].startswith("2025-06-15")  # epoch 1750000000 -> ISO UTC
    assert n["location"] == "India" and n["description"] == "SQL role"

    usd = _normalize_himalayas_job({**item, "currency": "USD"}, "INR")
    assert usd["salary_min"] is None and usd["salary_max"] is None  # never mix currencies

    assert _normalize_himalayas_job({**item, "title": " "}, "INR") is None


def test_jobspipe_normalization_and_currency_gate():
    item = {
        "id": "abc", "job_title": "Data Analyst", "company": "Acme",
        "location": "Bangalore", "description": "Python role",
        "date_posted": "2026-12-01T00:00:00+00:00",
        "min_annual_salary": 100000, "max_annual_salary": 150000,
        "salary_currency": "USD", "salary_source": "employer",
        "url": "https://example.com/apply", "seniority": "senior", "remote": False,
    }
    n = _normalize_jobspipe_job(item, "USD")
    assert n["job_id"] == "jobspipe:abc"
    assert n["salary_min"] == 100000 and n["salary_period"] == "annual"
    assert n["salary_is_predicted"] is False

    inr = _normalize_jobspipe_job(item, "INR")
    assert inr["salary_min"] is None  # USD salary must not enter INR stats

    est = _normalize_jobspipe_job({**item, "salary_source": "estimated"}, "USD")
    assert est["salary_is_predicted"] is True


def test_iso_from_epoch_ms_and_junk():
    assert _iso_from_epoch(1750000000000).startswith("2025-06-15")  # ms tolerated
    assert _iso_from_epoch("2026-01-01") == "2026-01-01"
    assert _iso_from_epoch(None) is None
    assert _iso_from_epoch("junk") == "junk"  # strings pass through for downstream guards


def test_jobspipe_missing_credentials_returns_structured_error(monkeypatch):
    monkeypatch.delenv("JOBSPIPE_API_KEY", raising=False)
    out = json.loads(search_jobspipe_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country_code": "in"}))
    assert out["error"] == "missing_credentials"
    assert out["postings"] == []
