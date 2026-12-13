# src/analysis.py
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from langchain_core.messages import ToolMessage

from src.config import HIGH_CONFIDENCE_MIN_POSTINGS, MEDIUM_CONFIDENCE_MIN_POSTINGS

SKILL_ALIASES: Dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "pg": "PostgreSQL",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud (GCP)",
    "google cloud": "Google Cloud (GCP)",
    "google cloud platform": "Google Cloud (GCP)",
    "azure": "Microsoft Azure",
    "ms azure": "Microsoft Azure",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react.js": "React",
    "reactjs": "React",
    "react": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "pytorch": "PyTorch",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "golang": "Go",
    "go": "Go",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    ".net": ".NET",
    "dotnet": ".NET",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "rag": "RAG",
    "retrieval augmented generation": "RAG",
}

# Explicit pay-period multipliers ONLY; missing/unknown periods are never guessed
EXPLICIT_ANNUAL_MULTIPLIERS: Dict[str, float] = {
    "annual": 1.0,
    "yearly": 1.0,
    "year": 1.0,
    "per_year": 1.0,
    "monthly": 12.0,
    "month": 12.0,
    "per_month": 12.0,
    "weekly": 52.0,
    "week": 52.0,
    "per_week": 52.0,
    "daily": 260.0,
    "day": 260.0,
    "per_day": 260.0,
    "hourly": 2080.0,
    "hour": 2080.0,
    "per_hour": 2080.0,
}

# Ordered special-token replacements run BEFORE generic punctuation stripping
_SPECIAL_TOKEN_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(?<![a-z0-9])c\+\+(?![a-z0-9])"), " cpp "),
    (re.compile(r"(?<![a-z0-9])c#(?![a-z0-9])"), " csharp "),
    (re.compile(r"(?<![a-z0-9])f#(?![a-z0-9])"), " fsharp "),
    (re.compile(r"(?<![a-z0-9])\.net(?![a-z0-9])"), " dotnet "),
    (re.compile(r"(?<![a-z0-9])node\.js(?![a-z0-9])"), " nodejs "),
    (re.compile(r"(?<![a-z0-9])next\.js(?![a-z0-9])"), " nextjs "),
    (re.compile(r"(?<![a-z0-9])react\.js(?![a-z0-9])"), " reactjs "),
    (re.compile(r"(?<![a-z0-9])ci/cd(?![a-z0-9])"), " cicd "),
]

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ROLE_STOPWORDS = {"of", "in", "at", "to", "for", "and", "the", "a", "an", "with", "on", "as", "or"}


def _norm_key(text: str) -> str:
    """Normalize text while preserving special tech identifiers (C++, C#, .NET, etc.)."""
    if not isinstance(text, str):
        return ""
    s = text.lower()
    for pattern, replacement in _SPECIAL_TOKEN_PATTERNS:
        s = pattern.sub(replacement, s)
    return _NON_ALNUM_RE.sub(" ", s).strip()


def _tokenize(text: str) -> Set[str]:
    """Return boundary-safe lowercase token set."""
    norm = _norm_key(text)
    return set(norm.split()) if norm else set()


def _composite_signature(posting: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    """
    Build a deduplication signature only when enough identifying fields exist.
    Prevents malformed empty records ('', '', '') from collapsing into one bucket.
    """
    t = _norm_key(posting.get("title", ""))
    c = _norm_key(posting.get("company", ""))
    loc = _norm_key(posting.get("location", ""))
    if not t or (not c and not loc):
        return None
    return (t, c, loc)


def extract_and_dedupe_from_messages(
    messages: List[Any],
    existing_postings: List[Dict[str, Any]],
    target_role: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Parses ToolMessages from the current search pass, filters malformed & off-topic postings
    using boundary-safe token intersection, and merges into existing_postings.
    """
    notes: List[str] = []
    seen_ids: Set[str] = {
        str(p["job_id"]).strip()
        for p in existing_postings
        if isinstance(p, dict) and p.get("job_id")
    }
    seen_sigs: Set[Tuple[str, str, str]] = set()
    for p in existing_postings:
        if isinstance(p, dict):
            sig = _composite_signature(p)
            if sig:
                seen_sigs.add(sig)

    merged = list(existing_postings)
    role_tokens = {t for t in _tokenize(target_role) if t not in _ROLE_STOPWORDS}
    dropped_irrelevant = 0
    dropped_malformed = 0

    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue

        content = msg.content
        if isinstance(content, str):
            try:
                data = json.loads(content)
            except (ValueError, json.JSONDecodeError):
                continue
        elif isinstance(content, dict):
            data = content
        else:
            continue

        # Validate decoded payload is actually a dict (not JSON list/null/int)
        if not isinstance(data, dict):
            continue

        if data.get("error"):
            notes.append(f"Jobs API warning during search: {data.get('message', data['error'])}")
            continue

        postings_list = data.get("postings", [])
        if not isinstance(postings_list, list):
            continue

        for p in postings_list:
            if not isinstance(p, dict):
                dropped_malformed += 1
                continue

            title = str(p.get("title") or "").strip()
            jid = str(p.get("job_id") or "").strip()

            # Reject postings with no title (malformed record)
            if not title:
                dropped_malformed += 1
                continue

            sig = _composite_signature(p)
            if (jid and jid in seen_ids) or (sig is not None and sig in seen_sigs):
                continue

            # Boundary-safe token-set intersection (prevents 'ai' matching 'email' or 'go' matching 'good')
            haystack_tokens = _tokenize(f"{title} {str(p.get('description') or '')[:200]}")
            if role_tokens and not (role_tokens & haystack_tokens):
                dropped_irrelevant += 1
                continue

            if jid:
                seen_ids.add(jid)
            if sig is not None:
                seen_sigs.add(sig)
            merged.append(p)

    if dropped_malformed > 0:
        notes.append(f"Rejected {dropped_malformed} malformed postings missing required fields.")
    if dropped_irrelevant > 0:
        notes.append(f"Filtered out {dropped_irrelevant} off-topic postings lacking role keyword overlap.")

    return merged, notes


def _summarize_salary_bucket(values: List[float], currency: str, period: str, total: int) -> Dict[str, Any]:
    sorted_vals = sorted(values)
    count = len(sorted_vals)
    median_val = round(statistics.median(sorted_vals))
    if count >= 4:
        q1, _, q3 = statistics.quantiles(sorted_vals, n=4)
        iqr_low, iqr_high = round(q1), round(q3)
    else:
        iqr_low, iqr_high = round(sorted_vals[0]), round(sorted_vals[-1])

    return {
        "currency": currency,
        "period": period,
        "disclosed_count": count,
        "disclosure_rate_pct": round((count / total) * 100, 1) if total > 0 else 0.0,
        "median": median_val,
        "iqr_25th": iqr_low,
        "iqr_75th": iqr_high,
        "min": round(sorted_vals[0]),
        "max": round(sorted_vals[-1]),
    }


def compute_market_stats(postings: List[Dict[str, Any]], currency: str) -> Tuple[Dict[str, Any], List[str]]:
    """
    Computes deterministic demand, recency, employer concentration, and compensation stats.
    - Excludes ML-predicted salaries from true pay disclosure metrics.
    - Never guesses pay periods from numeric magnitude; only annualizes explicit periods.
    """
    notes: List[str] = []
    total = len(postings)
    if total == 0:
        return {"total_postings": 0}, notes

    # 1. Employer concentration (explicitly tracking named vs. unknown employers)
    named_employers = [
        str(p.get("company")).strip()
        for p in postings
        if isinstance(p.get("company"), str)
        and p.get("company").strip()
        and p.get("company").strip().lower() != "unknown employer"
    ]
    named_count = len(named_employers)
    unknown_employer_count = total - named_count

    company_counts = Counter(named_employers)
    top_employers = [{"company": name, "count": cnt} for name, cnt in company_counts.most_common(5)]
    top_count = top_employers[0]["count"] if top_employers else 0

    top_share_of_all = round((top_count / total) * 100, 1)
    top_share_of_named = round((top_count / named_count) * 100, 1) if named_count > 0 else 0.0

    # 2. Disjoint recency buckets (guarding against non-strings and future timestamps)
    now = datetime.now(timezone.utc)
    recency = {
        "days_0_to_7": 0,
        "days_8_to_14": 0,
        "days_15_to_30": 0,
        "older_or_unknown": 0,
        "invalid_or_future": 0,
    }
    for p in postings:
        raw_dt = p.get("created_at")
        if not isinstance(raw_dt, str) or not raw_dt.strip():
            recency["older_or_unknown"] += 1
            continue
        try:
            dt = datetime.fromisoformat(raw_dt.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = (now - dt).days
            if age_days < 0:
                recency["invalid_or_future"] += 1
            elif age_days <= 7:
                recency["days_0_to_7"] += 1
            elif age_days <= 14:
                recency["days_8_to_14"] += 1
            elif age_days <= 30:
                recency["days_15_to_30"] += 1
            else:
                recency["older_or_unknown"] += 1
        except ValueError:
            recency["invalid_or_future"] += 1

    if recency["invalid_or_future"] > 0:
        notes.append(f"Excluded {recency['invalid_or_future']} postings with malformed or future timestamps from recency buckets.")

    # 3. Compensation (strict period handling: explicit periods annualized; unknown preserved raw)
    explicit_annual_vals: List[float] = []
    unknown_period_vals: List[float] = []
    converted_periods: Set[str] = set()

    for p in postings:
        if p.get("salary_is_predicted"):
            continue
        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        if s_min is None and s_max is None:
            continue

        vals: List[float] = []
        for v in (s_min, s_max):
            if v is None:
                continue
            try:
                fv = float(v)
                if fv > 0:
                    vals.append(fv)
            except (TypeError, ValueError):
                continue

        if not vals:
            continue

        raw_mid = sum(vals) / len(vals)
        period = str(p.get("salary_period") or "unknown").strip().lower()

        if period in EXPLICIT_ANNUAL_MULTIPLIERS:
            mult = EXPLICIT_ANNUAL_MULTIPLIERS[period]
            if mult != 1.0:
                converted_periods.add(period)
            explicit_annual_vals.append(raw_mid * mult)
        else:
            # Never guess hourly/monthly from magnitude; preserve raw value cleanly
            unknown_period_vals.append(raw_mid)

    if converted_periods:
        notes.append(
            f"Converted explicit {', '.join(sorted(converted_periods))} salaries to annual using standard multipliers."
        )

    if explicit_annual_vals:
        compensation = _summarize_salary_bucket(explicit_annual_vals, currency, "annual", total)
        if unknown_period_vals:
            compensation["excluded_unknown_period_count"] = len(unknown_period_vals)
            notes.append(
                f"Excluded {len(unknown_period_vals)} salaries lacking an explicit pay period from verified annual statistics."
            )
    elif unknown_period_vals:
        # API omitted salary_period; compute stats on raw values without guessing
        compensation = _summarize_salary_bucket(unknown_period_vals, currency, "unknown", total)
        notes.append(
            "Jobs API did not specify an explicit pay period; salary statistics reflect raw disclosed figures without heuristic annualization."
        )
    else:
        notes.append("0 postings disclosed verified employer salary (ML-predicted estimates excluded).")
        compensation = {
            "currency": currency,
            "period": "unknown",
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "median": None,
            "iqr_25th": None,
            "iqr_75th": None,
            "min": None,
            "max": None,
        }

    stats = {
        "total_postings": total,
        "named_employer_postings": named_count,
        "unknown_employer_postings": unknown_employer_count,
        "unique_employers": len(company_counts),
        "top_employer_share_of_all_pct": top_share_of_all,
        "top_employer_share_of_named_pct": top_share_of_named,
        "top_employers": top_employers,
        "recency": recency,
        "compensation": compensation,
    }
    return stats, notes


# Generic role restatements / soft skills carry no JD signal and often top the
# counts purely because every posting repeats the role name (observed live:
# "Data Analysis" at 92.9% for Data Analyst postings). Drop them in merge so
# Lead JD Skills and skill insights surface concrete tooling instead.
GENERIC_SKILLS: Set[str] = {
    "data analysis", "data analytics", "analytics", "analysis",
    "business analysis", "business analytics",
    "software development", "software engineering", "engineering", "development",
    "programming", "coding",
    "communication", "teamwork", "collaboration", "problem solving",
    "problem-solving", "leadership", "management",
}


def merge_and_canonicalize_skills(
    batch_results: List[Dict[str, int]],
    total_postings: int,
    strict: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Sums skill counts across parallel Send() batches, collapsing aliases and casing.
    Never silently clamps counts exceeding total_postings: flags anomalies in warnings
    (or raises ValueError if strict=True).
    """
    totals: Counter[str] = Counter()
    display_names: Dict[str, str] = {}
    warnings: List[str] = []

    for batch in batch_results:
        if not isinstance(batch, dict):
            continue
        for raw_skill, count in batch.items():
            if not isinstance(raw_skill, str):
                continue
            cleaned = raw_skill.strip()
            if not cleaned:
                continue
            try:
                int_count = int(count)
            except (TypeError, ValueError):
                continue
            if int_count <= 0:
                continue

            raw_lower = cleaned.lower()
            canonical = SKILL_ALIASES.get(raw_lower, cleaned)
            bucket_key = canonical.lower()
            if bucket_key in GENERIC_SKILLS:
                continue

            totals[bucket_key] += int_count

            if raw_lower in SKILL_ALIASES:
                display_names[bucket_key] = canonical
            elif bucket_key not in display_names or (
                display_names[bucket_key].islower() and not canonical.islower()
            ):
                display_names[bucket_key] = canonical

    ranked: List[Dict[str, Any]] = []
    for bucket_key, count in totals.most_common(20):
        skill_label = display_names[bucket_key]
        if total_postings > 0 and count > total_postings:
            msg = (
                f"Skill count anomaly: '{skill_label}' count ({count}) exceeds "
                f"total_postings ({total_postings}); possible double-counting across batches."
            )
            if strict:
                raise ValueError(msg)
            warnings.append(msg)

        pct = round((count / total_postings) * 100, 1) if total_postings > 0 else 0.0
        ranked.append({
            "skill": skill_label,
            "postings_count": count,
            "share_pct": pct,
        })
    return ranked, warnings


def _parse_numeric_value(num_str: str, suffix: str = "") -> Optional[float]:
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    suf = suffix.strip().lower()
    if suf == "k":
        val *= 1_000
    elif suf == "m":
        val *= 1_000_000
    elif suf in ("l", "lac", "lakh", "lakhs"):
        val *= 100_000
    return val


_MEDIAN_CLAIM_RE = re.compile(
    r"median[^.\n\d%]{0,30}?[\$₹£€]?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|m|lakhs?|lacs?|l\b)?",
    re.IGNORECASE,
)
_DISCLOSURE_AFTER_RE = re.compile(
    r"(?:disclos\w*|transparency)[^.\n\d%]{0,35}?(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
_DISCLOSURE_BEFORE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%[^.\n]{0,35}?disclos\w*",
    re.IGNORECASE,
)
_MONEY_NUM_RE = re.compile(
    r"[\$₹£€]?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|m|lakhs?|lacs?|l\b)?(?!\s*(?:%|hrs?|hours?|days?|months?|years?))",
    re.IGNORECASE,
)


def verify_brief_claims(
    brief: Dict[str, Any],
    market_stats: Dict[str, Any],
    merged_skills: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """
    Outside-judge verification: checks total postings, confidence thresholds, compensation
    median/disclosure/bounds, recommended skills, and employer claims against ground truth.
    """
    errors: List[str] = []
    total = market_stats.get("total_postings", 0)
    comp = market_stats.get("compensation", {})

    # 1. Exact postings_analyzed match
    reported_total = brief.get("run_notes", {}).get("postings_analyzed")
    if reported_total != total:
        errors.append(
            f"run_notes.postings_analyzed is {reported_total}, expected {total}."
        )

    # 2. Insight posting counts & confidence threshold compliance
    all_text_parts = [str(brief.get("summary") or "")]
    for idx, ins in enumerate(brief.get("insights", [])):
        cnt = ins.get("postings_count", 0)
        conf = ins.get("confidence", "")
        finding = str(ins.get("finding") or "")
        all_text_parts.append(finding)

        if cnt > total:
            errors.append(
                f"Insight #{idx + 1} cites {cnt} postings, exceeding total analyzed ({total})."
            )
        if conf == "High" and cnt < HIGH_CONFIDENCE_MIN_POSTINGS:
            errors.append(
                f"Insight #{idx + 1} is tagged 'High' confidence with only {cnt} postings "
                f"(threshold requires >= {HIGH_CONFIDENCE_MIN_POSTINGS})."
            )
        if conf == "Medium" and cnt < MEDIUM_CONFIDENCE_MIN_POSTINGS:
            errors.append(
                f"Insight #{idx + 1} is tagged 'Medium' confidence with only {cnt} postings "
                f"(threshold requires >= {MEDIUM_CONFIDENCE_MIN_POSTINGS})."
            )

    combined_text = "\n".join(all_text_parts)

    # 3. Compensation verification (median, disclosure rate, salary band bounds)
    disclosed = comp.get("disclosed_count", 0)
    salary_band = str(brief.get("recommendations", {}).get("salary_band") or "")

    if disclosed == 0:
        if any(ch.isdigit() for ch in salary_band):
            errors.append(
                f"0 postings disclosed salary, yet salary_band contains numbers ('{salary_band}'). "
                "Set salary_band to 'Insufficient salary data disclosed'."
            )
    else:
        actual_median = comp.get("median")
        actual_rate = comp.get("disclosure_rate_pct")
        actual_min = comp.get("min")
        actual_max = comp.get("max")

        # 3a0. Sparse salaries: never present a range band as reliable on <5 disclosures
        if disclosed < 5 and re.search(r"\d\s*-\s*\d", salary_band) and "insufficient" not in salary_band.lower():
            errors.append(
                f"salary_band presents a range on only {disclosed} disclosed "
                "salaries; label it 'Insufficient data for a reliable band' with the single/few disclosed figure(s) instead."
            )

        # 3a. Verify any claimed median in prose matches computed median within 3%
        if actual_median:
            for match in _MEDIAN_CLAIM_RE.finditer(combined_text):
                parsed = _parse_numeric_value(match.group(1), match.group(2) or "")
                if parsed is not None and abs(parsed - actual_median) / actual_median > 0.03:
                    errors.append(
                        f"Brief claims median of {parsed:,.0f}, but computed median is {actual_median:,}."
                    )

        # 3b. Verify any claimed pay disclosure percentage matches within 1.5 percentage points
        if actual_rate is not None:
            for regex in (_DISCLOSURE_AFTER_RE, _DISCLOSURE_BEFORE_RE):
                for match in regex.finditer(combined_text):
                    claimed_pct = float(match.group(1))
                    if abs(claimed_pct - actual_rate) > 1.5:
                        errors.append(
                            f"Brief claims {claimed_pct}% pay disclosure, but computed rate is {actual_rate}%."
                        )

        # 3c. Verify recommended salary_band numbers stay within a plausible envelope of observed min..max
        if actual_min is not None and actual_max is not None:
            low_bound = actual_min * 0.8
            high_bound = actual_max * 1.2
            for match in _MONEY_NUM_RE.finditer(salary_band):
                parsed = _parse_numeric_value(match.group(1), match.group(2) or "")
                if parsed is not None and not (low_bound <= parsed <= high_bound):
                    errors.append(
                        f"Recommended salary_band value {parsed:,.0f} falls outside observed "
                        f"market envelope [{actual_min:,} - {actual_max:,}]."
                    )
                    break  # one error per band, not per bound (both bounds out of envelope = one finding)

    # 4. Recommended skills verification against extracted merged_skills
    if merged_skills:
        valid_skills = {
            SKILL_ALIASES.get(s["skill"].strip().lower(), s["skill"].strip()).lower()
            for s in merged_skills
            if isinstance(s, dict) and s.get("skill")
        }
        for rec_skill in brief.get("recommendations", {}).get("top_skills", []):
            norm_rec = SKILL_ALIASES.get(rec_skill.strip().lower(), rec_skill.strip()).lower()
            if norm_rec not in valid_skills:
                errors.append(
                    f"Recommended skill '{rec_skill}' was not found in extracted posting skills."
                )

    # 5. Employer claims check when no named employers exist
    if market_stats.get("named_employer_postings", 0) == 0:
        if re.search(r"\btop (?:hiring )?employers?\b", combined_text, re.IGNORECASE):
            errors.append(
                "No named employers were present in the dataset, yet the brief references top hiring employers."
            )

    return errors


def render_brief_markdown(brief: Dict[str, Any]) -> str:
    """Renders a validated MarketBrief dictionary into clean, CSM-ready Markdown."""
    rec = brief["recommendations"]
    notes = brief["run_notes"]

    lines = [
        f"# Talent Market Brief: {brief['role']} — {brief['location']}",
        "",
        "## Summary",
        brief["summary"],
        "",
        "## Key Insights",
    ]
    for ins in brief["insights"]:
        lines.append(
            f"- **[{ins['confidence']} Confidence | {ins['postings_count']} postings]** {ins['finding']}"
        )

    skills_str = ", ".join(rec["top_skills"]) if rec["top_skills"] else "N/A"
    lines.extend([
        "",
        "## Recommendations",
        f"- **Suggested Job Title:** {rec['suggested_job_title']}",
        f"- **Target Salary Band:** {rec['salary_band']}",
        f"- **Lead JD Skills:** {skills_str}",
        "",
        "## Hiring Outlook",
        f"**{brief['hiring_outlook']}** — {brief['hiring_outlook_reason']}",
        "",
        "## Run Notes",
        f"- **Postings Analysed:** {notes['postings_analyzed']} (Search broadening retries: {notes['search_retries']})",
    ])

    if notes.get("questions_asked"):
        q_str = " | ".join(notes["questions_asked"])
        ans_str = notes.get("answers_given") or "None provided"
        lines.append(f"- **Clarifications Asked:** {q_str}")
        lines.append(f"- **User Answers:** {ans_str}")
    else:
        lines.append("- **Clarifications Asked:** None (request was unambiguous)")

    if notes.get("assumptions"):
        lines.append("- **Assumptions & Caveats:**")
        for item in notes["assumptions"]:
            lines.append(f"  - {item}")

    return "\n".join(lines) + "\n"
