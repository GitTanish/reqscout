# reqscout — Writeup

## Architecture
`main.py` (CLI/HITL loop) -> `graph.py` StateGraph -> `nodes.py`:
`intake` (LLM -> IntakeResult) -> conditional: `clarify` (interrupt) or `plan`
(LLM -> SearchPlan) -> bounded `search_agent` tool loop (job search tools —
Himalayas + JobsPipe, exponential backoff) -> `analyze` (pure Python in
`analysis.py`: sanitize -> dedupe -> IQR salary stats -> `Send()` parallel
skill batches merged -> `verify_brief`) -> `MarketBrief` + Markdown.
`app.py` is an optional Streamlit UI over the same graph (live node trace +
HITL panels). LLM factory (`llm.py`):
NIM inkling-2-mini primary, Sarvam fallbacks (Groq dropped; old NIM llama-3.3-70b hit end-of-life). All prompts in `prompts.py`; contracts
in `schemas.py`; state/reducers in `state.py`; compiled with a `MemorySaver`
checkpointer by default (pause/resume state is per-process).

## HITL
Ambiguous intake sets `is_clear=false`; `clarify_node` calls `interrupt()`.
`main.py` catches `__interrupt__`, prompts the user, resumes with
`Command(resume=answer)` on the same thread_id.

## Failure modes
- No LLM key / provider down: `llm.get_llm` falls through providers, then
  raises with per-provider errors; `analyze_node` degrades to stats-only brief.
- Job API down/timeout: retries with backoff (`MAX_RETRIES=2`), returns [];
  `verify_brief` then flags `< MIN_POSTINGS` instead of fabricating numbers.
- Thin/dirty data: sanitizer strips HTML, normalizes "$120k" salaries,
  dedupes title+company+location; IQR filter drops outliers.

## What's next
Persistent SqliteSaver by default, re-intake after clarification answer,
caching of search results, and per-source salary currency normalization
beyond the current supported-country map.
