# ReqScout — Write-up

## Problem

A recruiter's first question is not "which jobs exist" but "what does the market
look like for this role, and can I trust the numbers?" ReqScout takes a vague
request, resolves it into a search plan, gathers live postings, and returns a brief
whose every figure is computed and then independently verified — not paraphrased
from the model's memory.

## Architecture

`main.py` / `app.py` → `src/graph.py` StateGraph → `src/nodes.py`:

1. `intake_check` — LLM maps the request to `IntakeResult` (role, location,
   seniority, clarity). Ambiguous input routes to `clarify_user`, which calls
   `interrupt()` and resumes with the answer via `Command(resume=...)`.
2. `plan_search` — LLM produces a typed `SearchPlan` (queries, countries, recency).
   With `--approve-plan`, `approve_plan` pauses to let the user approve or edit it;
   edits are validated against the Pydantic schema.
3. `search_agent` ⇄ `tools` — a bounded tool loop (max 3 rounds / 10 calls) over
   Himalayas and JobsPipe, with exponential backoff and per-source normalizers.
   Once the first planned round (≥ 3 calls) has executed, routing short-circuits:
   a second LLM turn only re-read stacks of postings to say "done".
4. `sanitize_dedupe_grade` — strips HTML, normalizes "$120k"-style salaries, dedupes
   on title+company+location, checks minimum volume. Thin results route to
   `broaden_search` (bounded) or `zero_results_brief`; they never fabricate.
5. `compute_market_stats` + `extract_skills_batch` — the only independent branch.
   Stats run in pure Python; postings fan out to skill batches via `Send()`.
   `merge_skills` unions batch counts and drops generic/tautological skills.
6. `generate_brief` — LLM writes a `MarketBrief` (structured output). `verify_brief`
   compares it to the stats; failures loop back with the verifier's errors, bounded
   by `MAX_VERIFY_RETRIES`. Leftover issues are disclosed in
   `run_notes.assumptions` by `render_outputs` — visible, not silently accepted.

State lives in `src/state.py` with reducers for message and skill accumulators;
the graph is compiled with a `MemorySaver`, so HITL pauses survive within the
process and each UI/CLI thread resumes independently.

## Human in the loop

Two pauses, both real `interrupt()` nodes rather than prompt-side tricks:

- **Clarification** (automatic when intake flags ambiguity) — the pause payload
  includes the missing dimensions; the answer is merged into state before planning.
- **Plan approval** (opt-in via `--approve-plan`) — shows the proposed plan;
  Enter approves, typed JSON edits are schema-validated and replace the plan,
  stale search messages are removed so the edited plan actually takes effect.

Both front ends share the same flow: the CLI loops catching `__interrupt__`, the
Streamlit UI renders HITL forms and streams node updates. `transcript.txt` in each
sample captures a real exchange.

## Output quality

The LLM only writes prose; numbers come from `analysis.py`:

- **Salary band** — currency-consistent IQR-filtered stats. Fewer than five
  disclosed salaries forces the literal string "Insufficient data for a reliable
  band"; the verifier rejects any invented range.
- **Confidence** — deterministic thresholds (High ≥ 30 postings, Medium ≥ 10).
  `generate_brief` clamps tags to these values before verification, because a
  mis-tag (observed: "High" on 22 postings) otherwise costs a full regeneration.
- **Recency** — buckets are computed and must sum to the total; the verifier checks
  the brief didn't cherry-pick.
- **Skills** — brief skills must come from the merged, denylisted skill counts.
- **Outlook** — framed from the employer's perspective: fragmented demand (many
  employers, no concentration) and fresh postings mean `Competitive`, not
  "great time to be a candidate". Generic skills ("communication", role-name
  tautologies) are excluded in the prompt and again in the merge denylist.

## Prompting

- Structured outputs everywhere (`IntakeResult`, `SearchPlan`, `SkillBatchResult`,
  `MarketBrief`) so parsing failures surface as retries, not silent prose drift.
- Skill extraction is batched (20 postings) with explicit count semantics
  (`count` = postings mentioning the skill, bounded by batch size) and node-level
  retries (up to 3) when a valid-but-empty batch returns.
- The brief prompt carries the computed stats verbatim and is told not to invent
  fields; the verifier is the enforcement layer.

## Reliability

- **Provider chain**: `inkling-2-mini → minimax-m3.1-flash → sarvam-105b →
  sarvam-105b-conversations → OpenAI`. Fallbacks are used, not retried-same-model,
  so a stalling model cannot burn its timeout twice.
- **Per-task routing**: skill extraction leads with `sarvam-105b-conversations`
  (probed at 1.6 s / 43 skill entries on a real 20-posting batch, versus NIM models
  looping to the output cap enumerating 40–60 skills).
- **Degradation**: exhausted LLM providers raise with per-provider errors; analysis
  itself is provider-independent, so partial results stay inspectable. Tool failures
  return empty results and trip the volume gate (`broaden_search` / `zero_results_brief`)
  instead of pretending data exists.
- **Budgets**: search rounds/calls, broadening attempts and verify retries are all
  capped; no unbounded loops.

## Performance

A 200.5 s LangSmith trace drove three fixes:

- Skill batches were not queued — NIM models were hitting `LengthFinishReasonError`
  at the 1024-token cap. Sarvam-first skills + 2048-token cap fixed it.
- A second `search_agent` turn wasted 8–12 s re-reading tool output; the ≥ 3-call
  route shortcut removed it.
- One verify failure (mis-tagged confidence) cost a 27 s regeneration; deterministic
  clamping removed that class.

Result: 54.8 s CLI wall time on the same query, clean first-shot verification;
UI runs complete end-to-end in roughly a minute including the HITL pause.

## Observability

Env-based LangSmith auto-tracing (`LANGSMITH_API_KEY`, on by default when set)
captures graph, node, LLM and tool spans with no callback wiring — the same traces
used for the performance work above. `LANGSMITH_TRACING=false` disables it cleanly;
without a key the app makes no observability network calls.

## Trade-offs and next steps

- `MemorySaver` keeps the demo dependency-free but pauses die with the process;
  a SQLite saver is the obvious upgrade.
- Clarification currently feeds the plan directly instead of re-running intake.
- Himalayas is remote-first, so "Bangalore" narrows by country eligibility rather
  than city; JobsPipe supplies local volume.
- Salary normalization is single-currency per run; per-posting FX conversion is
  deliberately out of scope for the assessment.
- Search results are not cached; repeated runs re-spend JobsPipe credits.
