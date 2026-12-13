# reqscout

Job-market brief generator: vague request -> clarified intake -> parallel
multi-source search (Himalayas / JobsPipe) -> deterministic
salary/skill analysis -> verified brief.

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate   # Windows; `source .venv/bin/activate` on POSIX
pip install -r requirements.txt
copy .env.example .env   # then fill in keys (never commit .env)
```

## Architecture
```
user ─> intake ─┬─(ambiguous)─> clarify [interrupt/HITL] ─> plan
                └─(clear)─────────────────────────────────> plan
plan ─> search agent (Himalayas/JobsPipe tools, backoff) ─> analyze ─Send()─> skills ─> MarketBrief (.md/.json)
```
See `WRITEUP.md` for failure modes and design notes. Samples: `samples/clear_run/`,
`samples/ambiguous_run/`.

## Usage
```bash
python main.py
# > Data Analyst, Bangalore
streamlit run app.py   # optional web UI over the same graph (.env locally; Streamlit secrets when deployed)
pytest tests/ -q
```

## Observability
Set `LANGSMITH_API_KEY` (+ optional `LANGSMITH_PROJECT`, default `reqscout`) in `.env`
and every run is traced to LangSmith automatically (graph, nodes, LLM and tool calls
via env-based auto-tracing — see `src/observability.py`). Set
`LANGSMITH_TRACING=false` to disable. No key configured = tracing off, no network calls
for observability.

## Known limitations
- Himalayas is remote-first: location filtering is by country eligibility, not city.
- Clarification answer feeds `plan` directly; intake is not re-run automatically.
- Requires at least one LLM provider key and `JOBSPIPE_API_KEY` for live runs
  (Himalayas works without a key); without JobsPipe, volume depends on Himalayas alone.
- Salary normalization assumes a single currency per run.
