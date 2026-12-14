# eval_run.py — small live eval: run fixed queries end-to-end, re-score the
# finished brief with independent checks (the graph's own verifier plus
# confidence/salary/skill/clarification expectations). Writes eval_results.json.
# Requires the same keys as main.py; spends real API credits (~1 min/query).
import json
import os
import sys
import time
import uuid
from pathlib import Path

from langgraph.types import Command

from main import _get_pending_interrupt
from src.analysis import GENERIC_SKILLS, verify_brief_claims
from src.config import (
    HIGH_CONFIDENCE_MIN_POSTINGS,
    MEDIUM_CONFIDENCE_MIN_POSTINGS,
    MIN_POSTINGS,
)
from src.graph import build_graph
from src.observability import run_config, setup_observability

OUTLOOK_LABELS = {"Favourable", "Competitive", "Hard to fill"}
SPARSE_BAND_TEXT = "Insufficient data for a reliable band"

CASES = [
    {
        "name": "clear_data_analyst_blr",
        "query": "Data Analyst, Bangalore",
        "expect_clarification": False,
        "answer": "",
    },
    {
        "name": "ambiguous_engineer_tx",
        "query": "Engineer, Texas",
        "expect_clarification": True,
        "answer": "Backend Engineer, mid-level, hybrid in Austin, TX",
    },
]


def _expected_confidence(postings_count: int) -> str:
    if postings_count >= HIGH_CONFIDENCE_MIN_POSTINGS:
        return "High"
    if postings_count >= MEDIUM_CONFIDENCE_MIN_POSTINGS:
        return "Medium"
    return "Low"


def score_brief(
    brief: dict,
    market_stats: dict,
    merged_skills: list,
    clarification_paused=None,
    expect_clarification=None,
) -> dict:
    """Pure scorer: independent checks over a finished brief + ground-truth state."""
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "pass": bool(ok), "detail": str(detail)})

    brief = brief or {}
    market_stats = market_stats or {}
    merged_skills = merged_skills or []

    errors = verify_brief_claims(brief, market_stats, merged_skills)
    add("verifier_clean", not errors, "; ".join(errors))

    total = market_stats.get("total_postings", 0)
    add("volume_ok", total >= MIN_POSTINGS, f"total_postings={total}, required>={MIN_POSTINGS}")

    insights = brief.get("insights", []) or []
    mistagged = [
        f"#{i} tagged {ins.get('confidence')} at {ins.get('postings_count')} postings"
        for i, ins in enumerate(insights)
        if ins.get("confidence") != _expected_confidence(ins.get("postings_count", 0))
    ]
    add("confidence_tags_ok", not mistagged, "; ".join(mistagged))

    add("outlook_valid", brief.get("hiring_outlook") in OUTLOOK_LABELS,
        f"outlook={brief.get('hiring_outlook')!r}")

    disclosed = (market_stats.get("compensation") or {}).get("disclosed_count", 0)
    band = str((brief.get("recommendations") or {}).get("salary_band", ""))
    if disclosed < 5:
        add("salary_band_rule_ok", SPARSE_BAND_TEXT in band,
            f"disclosed={disclosed}; band={band[:80]!r}")
    else:
        add("salary_band_rule_ok", bool(band) and SPARSE_BAND_TEXT not in band,
            f"disclosed={disclosed}; band={band[:80]!r}")

    merged_names = {str(s.get("skill", "")).casefold() for s in merged_skills}
    top_skills = [str(s) for s in (brief.get("recommendations") or {}).get("top_skills", []) or []]
    ungrounded = [s for s in top_skills if s.casefold() not in merged_names]
    generic = [s for s in top_skills if s.casefold() in GENERIC_SKILLS]
    add("skills_grounded", bool(merged_skills) and not ungrounded and not generic,
        f"ungrounded={ungrounded} generic={generic}")

    recency = market_stats.get("recency") or {}
    add("recency_sums_to_total", bool(recency) and sum(recency.values()) == total,
        f"recency_sum={sum(recency.values()) if recency else 0}, total={total}")

    if expect_clarification is not None:
        add("clarification_expectation", clarification_paused == expect_clarification,
            f"paused={clarification_paused}, expected={expect_clarification}")

    return {"passed": all(c["pass"] for c in checks), "checks": checks}


def run_case(graph, case: dict) -> dict:
    config = run_config(f"eval-{case['name']}-{uuid.uuid4().hex[:8]}")
    current = {
        "raw_query": case["query"],
        "require_plan_approval": False,
        "assumptions": [],
        "batch_skill_counts": [],
        "search_messages": [],
    }
    clarification_paused = False
    t0 = time.time()
    for _ in range(5):
        graph.invoke(current, config=config)
        payload = _get_pending_interrupt(graph, config)
        if payload is None:
            break
        if payload.get("type") == "clarification_needed":
            clarification_paused = True
            current = Command(resume=case.get("answer", ""))
        elif payload.get("type") == "plan_approval":
            current = Command(resume="")
        else:
            current = Command(resume=case.get("answer", ""))
    latency_s = round(time.time() - t0, 1)

    values = graph.get_state(config).values
    brief = values.get("brief_json") or {}
    stats = values.get("market_stats") or {}
    score = score_brief(
        brief, stats, values.get("merged_skills") or [],
        clarification_paused=clarification_paused,
        expect_clarification=case.get("expect_clarification"),
    )
    return {
        "name": case["name"],
        "query": case["query"],
        "passed": score["passed"],
        "latency_s": latency_s,
        "clarification_paused": clarification_paused,
        "postings": stats.get("total_postings", 0),
        "outlook": brief.get("hiring_outlook"),
        "top_skills": (brief.get("recommendations") or {}).get("top_skills", []),
        "checks": score["checks"],
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not any(os.getenv(k) for k in
               ("NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY", "SARVAM_API_KEY", "OPENAI_API_KEY")):
        print("No LLM provider key configured (.env) — live eval cannot run.")
        return 2
    setup_observability()
    graph = build_graph()

    results = []
    for case in CASES:
        print(f"\n[eval] {case['name']}: {case['query']!r}")
        try:
            result = run_case(graph, case)
        except Exception as exc:  # keep going: one failed case shouldn't hide the rest
            result = {"name": case["name"], "query": case["query"], "passed": False,
                      "error": f"{type(exc).__name__}: {exc}", "checks": []}
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[eval] {result['name']}: {status} "
              f"({result.get('latency_s', '-')}s, {result.get('postings', '-')} postings, "
              f"{result.get('outlook')})")
        for check in result.get("checks", []):
            if not check["pass"]:
                print(f"  FAIL {check['name']}: {check['detail']}")
        if "error" in result:
            print(f"  ERROR {result['error']}")

    out_path = Path(__file__).resolve().parent / "eval_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    passed = sum(r["passed"] for r in results)
    print(f"\n[eval] {passed}/{len(results)} cases passed -> {out_path}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
