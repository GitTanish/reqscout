# ReqScout Write-up

## Architecture

The core decision is simple: Python does all the math, and the LLM only handles the parts that need language.

Hand a model fifty job postings and it will invent a salary or round a percentage wrong. Deduplication, HTML cleaning, currency-consistent IQR salary math, recency buckets, employer counts, and verification live in plain Python (`src/analysis.py`), which keeps the numbers exact. The LLM handles only structured tasks: reading the request (`IntakeResult`), writing a search plan (`SearchPlan`), choosing tool calls, extracting skills from 20-posting batches (`SkillBatchResult`), and turning stats into a `MarketBrief`.

The agent is a 15-node LangGraph `StateGraph` (`src/graph.py`) with a typed `AgentState` (`src/state.py`): the query, intake and plan, an append-only `search_messages` log, normalized postings, an operator-reduced `batch_skill_counts` list for parallel workers, `market_stats`, and the final brief. The CLI and Streamlit UI run the same compiled graph. Streamlit was a rapid-prototyping choice for the UI — live HITL forms and trace views without a separate frontend build — while the CLI stays the canonical runner.

Runs move through intake, planning, retrieval, analysis, and verification, with hard caps on every loop. `search_agent` calls Himalayas and JobsPipe through `@tool` wrappers (3 rounds / 10 calls). `sanitize_dedupe_grade` strips HTML, normalizes salaries, dedupes on title, company, and location, and checks volume. Thin results relax the query via `broaden_search` at most twice; zero results route to `zero_results_brief`.

`compute_market_stats` runs in about 10 ms. Postings fan out in batches of 20 through `Send()` (the UI caps concurrency at 3) into `extract_skills_batch`, then `merge_skills` drops generic phrases. `generate_brief` drafts the Pydantic `MarketBrief`; `verify_brief` checks every total, median, recency sum, and skill against `market_stats`. Fewer than 5 disclosed salaries forces "Insufficient data for a reliable band." Failed drafts retry with the exact errors; leftovers are printed in `run_notes`.

Confidence is High at 30+ postings, Medium at 10–29, Low under 10: below 10, one odd listing moves shares by over ten points; 10–29 is directionally useful but noisy; around 30, employer share and top skills hold steady.

## Human-in-the-loop

LangGraph's native `interrupt()` with a `MemorySaver` checkpointer pauses the run on its `thread_id` and resumes at that node with `Command(resume=...)`.

`clarify_user` triggers on underspecified requests like "Engineer, Texas": it asks 1–3 focused questions (discipline, seniority, city or remote), merges the answer into state, and continues to planning. Clear requests skip it.

`approve_plan` is opt-in (`--approve-plan` or a UI checkbox), pausing after planning so a recruiter can review queries before spending JobsPipe credits. Enter approves; edits are validated against `SearchPlan`, and stale search messages are cleared so the new plan runs.

## Failure modes

Almost everything that broke came down to model reliability, and most of it only made sense after reading LangSmith traces.

My first full UI run (56 postings) took 200.5 seconds. The three skill batches finished at +48s, +92s, and +149s, so I assumed NIM was queuing calls. The trace showed all three starting together and hitting `LengthFinishReasonError` at 1024 tokens while enumerating 40–60 skills. Routing skills to `sarvam-105b-conversations` (1.6s and 43 skills), leading the rest with `inkling-2-mini` then `minimax-m3.1-flash`, dropping same-model retries, and skipping a redundant `search_agent` turn brought the run to 54.8 seconds.

Early briefs got two domain things wrong. Seeing 46 employers over 56 fresh postings, the model called the market "Favourable" — the candidate's view, when a Joveo client faces "Competitive." It also listed "Data Analysis" as the top skill for a Data Analyst. Prompts and the merge denylist fixed the obvious cases, though subtler tautologies slip through. A 22-posting insight tagged High also cost 27 seconds, so confidence is now clamped from `postings_count`.

Weaknesses remain. Himalayas filters by country eligibility rather than city, so city coverage leans on JobsPipe. Near-zero pay disclosure (1 of 56 in Bangalore) yields thin compensation guidance. Clarification runs once — a vague answer goes straight to planning. And skill extraction depends on one Sarvam model; if it degrades, fallbacks are much slower.

## What's next

Swap `MemorySaver` for `SqliteSaver` or Postgres so paused threads survive restarts, plus a `Store` for recruiter defaults like currency. Cache normalized `(query, country, recency)` searches so repeated runs stop re-spending JobsPipe credits. Loop partial clarification answers through `intake_check` (two turns max) and add FX conversion for cross-border salary comparisons.
