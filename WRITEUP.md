# ReqScout — Write-up

## Architecture

Most LLM agents built for market research fail the same way: you hand a model fifty job postings, ask for a brief, and it hands back smooth prose with invented salary bands and made-up percentages. So I built ReqScout around one strict boundary: **pure Python computes every number, and the LLM only handles bounded, structured tasks.**

The agent is a 15-node LangGraph `StateGraph` (`src/graph.py`) backed by a typed `AgentState` (`src/state.py`). State carries the raw request, typed `IntakeResult` and `SearchPlan` objects, an append-only `search_messages` log for tool calling, normalized postings, an operator-reduced `batch_skill_counts` list for parallel map-reduce, deterministic `market_stats`, and the final `MarketBrief`. Both the CLI (`main.py`) and the Streamlit Observatory (`app.py`) run the exact same compiled graph.

The flow has five stages, with hard caps on every loop so nothing can spin forever:

1. **Intake & Planning:** `intake_check` parses the request; clear requests go straight to `plan_search`, while ambiguous ones pause at `clarify_user`.
2. **Bounded Retrieval:** `search_agent` calls Himalayas and JobsPipe via LangChain `@tool` wrappers (capped at 3 rounds / 10 calls, with exponential backoff). `sanitize_dedupe_grade` strips HTML, normalizes `"$120k"`-style pay strings, dedupes on title + company + location, and checks volume. Thin runs loop through `broaden_search` (at most twice); truly empty runs route to `zero_results_brief` instead of fabricating numbers.
3. **Deterministic Stats + Parallel Skills:** `compute_market_stats` runs in ~10 ms of pure Python (currency-consistent IQR salary math, recency buckets, employer concentration). Postings fan out in 20-job batches via LangGraph `Send()` (the UI caps batch concurrency at 3) into `extract_skills_batch`, then merge in `merge_skills` behind a denylist that drops generic fluff.
4. **Brief & Outside-Judge Verifier:** `generate_brief` writes a Pydantic `MarketBrief` from the precomputed stats. Before rendering, `verify_brief` — plain Python, not an LLM-as-a-judge — checks that every total, median, recency sum, and skill traces back to `market_stats`, and enforces `"Insufficient data for a reliable band"` whenever fewer than 5 postings disclose pay. Failed drafts loop back with the exact errors (bounded retries); anything unresolved is disclosed in `run_notes`.

**Confidence thresholds:** I set `High ≥ 30` postings, `Medium ≥ 10`, and `Low < 10`. Under 10 postings, a single noisy listing swings shares by double digits; 10–29 is directional with caveats; 30+ is where employer concentration and skill rankings stabilize enough to put in front of a client.

## Human-in-the-loop

Both pauses use native LangGraph `interrupt()` checkpoints compiled with `MemorySaver`, so execution actually freezes on a `thread_id` and resumes via `Command(resume=...)` rather than faking a multi-turn chat loop:

- **Clarification (`clarify_user`, automatic):** When `intake_check` flags an underspecified request like `"Engineer, Texas"`, the graph pauses with 1–3 targeted questions (discipline, seniority, work mode, exact location). On resume, the user's answer merges into state and feeds `plan_search`. Clear requests like `"Data Analyst, Bangalore"` skip this node completely.
- **Plan approval (`approve_plan`, opt-in via `--approve-plan` or the UI toggle):** Pauses after `plan_search` so a CSM can approve the proposed queries before spending API credits, or submit edits that are validated against `SearchPlan` (clearing stale search messages so the edited plan actually runs).

## Failure modes (and what actually broke)

Every serious bug I hit in live runs was a **model-discipline failure**, not a reasoning failure — and most of them only showed up once I read the LangSmith traces:

- **Token-cap looping killed latency:** My first full UI run on `"Data Analyst, Bangalore"` took 200.5 s. I assumed the parallel skill batches were rate-limited, but LangSmith showed all three starting together and then hitting `LengthFinishReasonError` at 1024 tokens as NIM models looped enumerating 40–60 skills, burning retries. Probing models live (which also caught `meta/llama-3.3-70b-instruct` returning HTTP 410 EOL) let me route `task="skills"` to `sarvam-105b-conversations` (1.6 s / 43 skills), lead the rest with `inkling-2-mini → minimax-m3.1-flash`, disable same-model retries, and short-circuit a redundant second `search_agent` turn. Wall time dropped from **200.5 s to 54.8 s**. (I also tested truncating descriptions to 800 chars to save tokens and rejected it immediately when skill recall collapsed from 43 to 7.)
- **Wrong perspective & tautological skills:** Early briefs saw 46 employers chasing 56 fresh Bangalore postings and labeled the market *"Favourable"* — true for a candidate, backwards for an employer buying job ads — and listed *"Data Analysis"* as the #1 skill for a Data Analyst. Prompt tightening and the merge denylist fixed the obvious cases, though subtler role-specific tautologies can still slip through.
- **Confidence mis-tags:** The model occasionally tagged a 22-posting insight as `High`, triggering a 27 s verification retry. Deterministically clamping confidence tags from `postings_count` before verification eliminated that class of retries.
- **Where it still falls short:** Himalayas is remote-first (country-level eligibility, not city), so city-level depth relies heavily on JobsPipe; niche roles or markets with near-zero pay disclosure (e.g., 1/56 in Bangalore) still yield sparse compensation insight. Clarification is also single-pass — if a user gives a vague answer to the clarifying question, it goes straight into `plan_search` rather than asking a follow-up. Finally, skill extraction speed currently leans on one provider (`sarvam-105b-conversations`); if it degrades, fallback batches slow down noticeably.

## What's next

- **Durable checkpointing:** Swap `MemorySaver` for `SqliteSaver` or Postgres so paused HITL threads survive server restarts, and add a LangGraph `Store` to remember recruiter preferences (default currency, target markets) across runs.
- **Query caching:** Add a short-TTL cache keyed on normalized `(query, country, recency)` so repeated or iterative runs don't re-spend JobsPipe credits.
- **Two-turn clarification & multi-currency FX:** Loop partial clarification answers back through `intake_check` (capped at 2 turns), and add live FX normalization so cross-border requisitions don't drop non-local salaries.
