# src/tools.py
import html
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone

import httpx
from langchain_core.tools import tool

import src.config  # noqa: F401 (ensures load_dotenv runs)
from src.config import (
    DESC_MAX_CHARS,
    HIMALAYAS_BASE_URL,
    HIMALAYAS_TIMEOUT_SEC,
    JOBSPIPE_BASE_URL,
    JOBSPIPE_TIMEOUT_SEC,
    SUPPORTED_COUNTRIES,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_description(raw_text: str, max_chars: int = DESC_MAX_CHARS) -> str:
    """Strip HTML entities/tags and cap length to prevent token bloat in message history."""
    if not isinstance(raw_text, str) or not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:max_chars]


def _iso_from_epoch(value):
    """Epoch seconds/ms -> ISO8601 UTC string; strings pass through, junk -> None."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    try:
        ts = float(value)
    except (TypeError, ValueError):
        return None
    if ts > 1e11:  # milliseconds
        ts /= 1000
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _normalize_himalayas_job(item: dict, expected_currency) -> dict | None:
    title = str(item.get("title") or "").strip()
    if not title:
        return None
    currency = str(item.get("currency") or "").strip().upper()
    salary_min = salary_max = None
    if not expected_currency or not currency or currency == str(expected_currency).upper():
        salary_min, salary_max = item.get("minSalary"), item.get("maxSalary")
    locs = item.get("locationRestrictions")
    location = ", ".join(str(x) for x in locs if x) if isinstance(locs, list) and locs else "Worldwide (remote)"
    seniority = item.get("seniority")
    if isinstance(seniority, list):
        seniority = seniority[0] if seniority else None
    period = str(item.get("salaryPeriod") or "unknown").strip().lower() or "unknown"
    guid = str(item.get("guid") or item.get("id") or "").strip()
    return {
        "job_id": f"himalayas:{guid}",
        "title": title,
        "company": str(item.get("companyName") or "").strip(),
        "location": location,
        "description": clean_description(item.get("description") or item.get("excerpt") or ""),
        "created_at": _iso_from_epoch(item.get("pubDate")),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_period": period,
        "salary_is_predicted": False,
        "currency": currency or (str(expected_currency).upper() if expected_currency else ""),
        "redirect_url": item.get("applicationLink") or guid or None,
        "source": "himalayas",
        "seniority": seniority,
        "remote": True,
    }


@tool
def search_himalayas_jobs(
    what: str,
    where: str = "",
    country_code: str = "us",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> str:
    """
    Search remote jobs on Himalayas (no key required; optional HIMALAYAS_API_KEY raises limits).

    Arguments match the other job tools: Himalayas is remote-first: `where` is advisory and
    filtering is by country eligibility (country_code), results are fixed-size pages, and
    max_days_old is enforced client-side on pubDate. Salaries are dropped when their currency
    does not match the expected currency for country_code (never mixed into other stats).
    """
    code = country_code.lower().strip()
    if code == "uk":
        code = "gb"
    expected_currency = SUPPORTED_COUNTRIES.get(code)
    params = {
        "q": what.strip(),
        "country": code.upper(),
        "sort": "recent",
        "page": max(1, min(page, 5)),
    }
    headers = {}
    key = os.getenv("HIMALAYAS_API_KEY", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"

    cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, min(max_days_old, 365)))
    last_error = "unknown_error"
    for attempt in range(3):
        try:
            with httpx.Client(timeout=HIMALAYAS_TIMEOUT_SEC) as client:
                resp = client.get(HIMALAYAS_BASE_URL, params=params, headers=headers)

            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"http_{resp.status_code}"
                if attempt < 2:
                    time.sleep(2 ** attempt)
                continue
            if resp.status_code != 200:
                return json.dumps({"error": f"http_{resp.status_code}", "message": resp.text[:200], "postings": []})
            try:
                payload = resp.json()
            except (ValueError, json.JSONDecodeError) as exc:
                return json.dumps({"error": "invalid_json", "message": f"Failed to decode Himalayas JSON: {exc}", "postings": []})
            if not isinstance(payload, dict):
                return json.dumps({"error": "unexpected_payload", "message": f"Expected JSON object, got {type(payload).__name__}.", "postings": []})

            raw_jobs = payload.get("jobs", [])
            if not isinstance(raw_jobs, list):
                raw_jobs = []

            normalized, skipped_stale, skipped_currency = [], 0, 0
            for item in raw_jobs:
                if not isinstance(item, dict):
                    continue
                norm = _normalize_himalayas_job(item, expected_currency)
                if norm is None:
                    continue
                if (item.get("minSalary") or item.get("maxSalary")) and norm["salary_min"] is None and norm["salary_max"] is None:
                    skipped_currency += 1
                created = _iso_from_epoch(item.get("pubDate"))
                if created:
                    try:
                        if datetime.fromisoformat(created.replace("Z", "+00:00")) < cutoff:
                            skipped_stale += 1
                            continue
                    except ValueError:
                        pass
                normalized.append(norm)

            return json.dumps({
                "total_available": payload.get("totalCount", len(normalized)),
                "fetched_count": len(normalized),
                "skipped_stale": skipped_stale,
                "skipped_currency_mismatch": skipped_currency,
                "query_used": {"what": what, "where": where, "page": params["page"]},
                "postings": normalized,
            })
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            last_error = f"network_error: {type(exc).__name__}"
            if attempt < 2:
                time.sleep(2 ** attempt)

    return json.dumps({"error": last_error, "message": f"Himalayas API failed after 3 attempts ({last_error}).", "postings": []})


def _normalize_jobspipe_job(item: dict, expected_currency) -> dict | None:
    title = str(item.get("job_title") or "").strip()
    if not title:
        return None
    currency = str(item.get("salary_currency") or "").strip().upper()
    salary_min = salary_max = None
    period = "unknown"
    predicted = "estimat" in str(item.get("salary_source") or "").lower()
    if currency and (not expected_currency or currency == str(expected_currency).upper()):
        # min/max_annual_salary are already annual; *_usd conversions are deliberately not used
        salary_min, salary_max, period = item.get("min_annual_salary"), item.get("max_annual_salary"), "annual"
    location = str(item.get("location") or "").strip()
    if not location:
        cities = item.get("cities") if isinstance(item.get("cities"), list) else []
        location = ", ".join(str(c) for c in cities if c) or str(item.get("country") or "").strip()
    return {
        "job_id": f"jobspipe:{str(item.get('id') or '').strip()}",
        "title": title,
        "company": str(item.get("company") or "").strip(),
        "location": location,
        "description": clean_description(item.get("description") or ""),
        "created_at": item.get("date_posted"),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_period": period,
        "salary_is_predicted": predicted,
        "currency": currency or (str(expected_currency).upper() if expected_currency else ""),
        "redirect_url": item.get("url") or item.get("source_url"),
        "source": "jobspipe",
        "seniority": item.get("seniority"),
        "remote": bool(item.get("remote")),
    }


@tool
def search_jobspipe_jobs(
    what: str,
    where: str = "",
    country_code: str = "us",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> str:
    """
    Search live jobs via JobsPipe (POST /v1/jobs/search, Bearer JOBSPIPE_API_KEY).

    Arguments match the other job tools: Costs credits (1 per new job per month,
    already-paid jobs are free), so limit is capped at 25 per call. Salaries are only
    used when salary_currency matches the expected currency for country_code.
    """
    key = os.getenv("JOBSPIPE_API_KEY", "")
    if not key:
        return json.dumps({
            "error": "missing_credentials",
            "message": "JOBSPIPE_API_KEY is not configured in environment.",
            "postings": [],
        })

    code = country_code.lower().strip()
    if code == "uk":
        code = "gb"
    expected_currency = SUPPORTED_COUNTRIES.get(code)
    body = {
        "job_title_or": [what.strip()],
        "posted_at_max_age_days": max(1, min(max_days_old, 365)),
        "limit": max(1, min(results_per_page, 25)),
        "page": max(0, min(page, 10) - 1),  # JobsPipe page is 0-based; ours is 1-based
    }
    if code in SUPPORTED_COUNTRIES:
        body["job_country_code_or"] = [code.upper()]
    loc_terms = [t.strip() for t in str(where or "").split(",") if t.strip()]
    if loc_terms:
        body["job_location_or"] = loc_terms

    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    last_error = "unknown_error"
    for attempt in range(3):
        try:
            with httpx.Client(timeout=JOBSPIPE_TIMEOUT_SEC) as client:
                resp = client.post(JOBSPIPE_BASE_URL, headers=headers, json=body)

            if resp.status_code in (401, 402):  # bad key / out of credits: retrying cannot help
                return json.dumps({"error": f"http_{resp.status_code}", "message": resp.text[:200], "postings": []})
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"http_{resp.status_code}"
                if attempt < 2:
                    time.sleep(2 ** attempt)
                continue
            if resp.status_code != 200:
                return json.dumps({"error": f"http_{resp.status_code}", "message": resp.text[:200], "postings": []})
            try:
                payload = resp.json()
            except (ValueError, json.JSONDecodeError) as exc:
                return json.dumps({"error": "invalid_json", "message": f"Failed to decode JobsPipe JSON: {exc}", "postings": []})
            if not isinstance(payload, dict):
                return json.dumps({"error": "unexpected_payload", "message": f"Expected JSON object, got {type(payload).__name__}.", "postings": []})

            raw_jobs = payload.get("data", [])
            if not isinstance(raw_jobs, list):
                raw_jobs = []
            normalized = [n for item in raw_jobs if isinstance(item, dict)
                          for n in [_normalize_jobspipe_job(item, expected_currency)] if n is not None]
            metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}

            return json.dumps({
                "total_available": metadata.get("total_results", len(normalized)),
                "fetched_count": len(normalized),
                "credits_charged": metadata.get("credits_charged"),
                "query_used": {"what": what, "where": where, "page": page},
                "postings": normalized,
            })
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            last_error = f"network_error: {type(exc).__name__}"
            if attempt < 2:
                time.sleep(2 ** attempt)

    return json.dumps({"error": last_error, "message": f"JobsPipe API failed after 3 attempts ({last_error}).", "postings": []})
