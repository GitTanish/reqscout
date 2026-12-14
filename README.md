# ReqScout

Talent-market brief agent: a vague hiring request in, a verified market brief out.
LangGraph pipeline with two human-in-the-loop pauses, multi-source job search,
deterministic statistics, and an LLM-written brief that a code verifier must pass.

A hiring manager types *"Data Analyst, Bangalore"*. ReqScout clarifies what matters
(seniority, work mode, constraints), searches Himalayas + JobsPipe, computes salary,
skill and freshness statistics in pure Python, and writes an employer-perspective
brief: competitive outlook, lead JD skills, salary band, and confidence-tagged
insights. Every number in the brief is checked against the computed stats before
the run completes.

**Live demo:** https://reqscout-tgvrkhvu9bvsckxzostzcx.streamlit.app/ — the same
Streamlit UI, deployed on Streamlit Community Cloud with keys held in its secrets.

## Features

- **HITL by design** — pauses for clarification on ambiguous requests and,
  optionally (`--approve-plan`), for search-plan approval. State persists on the
  thread so `Command(resume=...)` continues exactly where it stopped.
- **Deterministic core** — sanitizing, dedupe, IQR salary stats, skill merging and
  verification are plain Python; the LLM never decides a number.
- **Verifier gate** — totals, medians, confidence thresholds, salary disclosure
  rules, recency buckets and skill claims are checked against ground truth;
  failures regenerate the brief (bounded retries), and anything still unresolved
  is disclosed in `run_notes` rather than silently shipped.
- **Provider fallback** — NIM → Sarvam → OpenAI model chain with per-task routing
  (skill extraction leads with a faster Sarvam model), no same-model retry burn.
- **Observability** — every graph / node / LLM / tool call traced to LangSmith when
  a key is configured (env-based auto-tracing, no callback wiring).
- **Two front ends** — CLI and a Streamlit "observatory" UI over the same graph:
  live node trace, HITL forms, brief tabs, run history.

## Quickstart

Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; source .venv/bin/activate on POSIX
pip install -r requirements.txt
copy .env.example .env            # then fill in keys (never commit .env)
```

## Usage

```bash
python main.py "Data Analyst, Bangalore"
python main.py "Data Analyst, Bangalore" --approve-plan --out-dir samples/my_run
streamlit run app.py              # optional UI over the same graph
pytest tests/ -q
```

`--out-dir` writes `brief.json`, `brief.md` and `transcript.txt` (including the
HITL exchange). Two live samples are committed:

- [`samples/clear_run/`](samples/clear_run/) — clear request, no clarification
  (Data Analyst, Bangalore; 56 postings, Competitive).
- [`samples/ambiguous_run/`](samples/ambiguous_run/) — ambiguous request, real
  clarification pause (40 postings, Competitive).

## UI

![ReqScout Observatory — live graph trace, stats ribbon and execution log](img/1.png)

The Stats & Skills Audit tab (deterministic market stats, verifier result, skill
frequency) and the Structured JSON output:

| Stats & Skills Audit | Structured JSON |
| --- | --- |
| ![Stats and skills audit tab](img/2.png) | ![Structured JSON tab](img/3.png) |

## How it works

```
intake_check ──ambiguous──> clarify_user [HITL] ──┐
      └─────────clear─────────────────────────────┴─> plan_search
plan_search ──(--approve-plan)──> approve_plan [HITL] ──> search_agent ⇄ tools
                                                          (bounded rounds/calls)
search_agent ─> sanitize_dedupe_grade ──thin/empty──> broaden_search ↺ / zero_results_brief
                    ├─> compute_market_stats ─────────────────────────┐
                    └─> extract_skills_batch ×N (Send, parallel) ─> merge_skills
                                                                      └─> generate_brief
                                                                            └─> verify_brief
                                                                                  ├─fail─> retry
                                                                                  └─pass─> render_outputs
```

- **Gates** (`graph.py`): intake clarity, optional plan approval, tool round/call
  budgets, thin-volume broadening, verify retries.
- **Skills** (`nodes.py` + `prompts.py`): postings fanned out in batches of
  `SKILL_BATCH_SIZE` (20) via LangGraph `Send()`; batch results are merged with a
  denylist that drops generic/tautological "skills".
- **Stats** (`analysis.py`): currency-consistent salary filtering (IQR), recency
  buckets, employer concentration, skill counts — all computed, never generated.
- **Brief** (`schemas.py`): `MarketBrief` Pydantic contract rendered to Markdown;
  `verify_brief` compares the LLM's claims to the stats before `render_outputs`.

## Configuration

Everything lives in `.env` (see `.env.example`); `.streamlit/secrets.toml` is read
for the deployed UI.

| Variable | Required | Purpose |
| --- | --- | --- |
| `JOBSPIPE_API_KEY` | for that source | JobsPipe search (1 credit per new job/month) |
| `HIMALAYAS_API_KEY` | no | Keyless works; a free key raises limits to 60 RPM / 10k req/day |
| `NVIDIA_API_KEY` | one LLM key | NIM models (`NIM_MODEL`, `NIM_FALLBACK_MODEL` overrides) |
| `SARVAM_API_KEY` | one LLM key | Sarvam fallbacks (`SARVAM_MODEL` override) |
| `OPENAI_API_KEY` | one LLM key | Last-resort provider |
| `LANGSMITH_API_KEY` | no | Enables tracing; `LANGSMITH_PROJECT` (default `reqscout`), `LANGSMITH_TRACING=false` disables |

At least one LLM provider key is required for live runs. Model order is
`inkling-2-mini → minimax-m3.1-flash → sarvam-105b → sarvam-105b-conversations →
OpenAI`; `task="skills"` starts at `sarvam-105b-conversations`.

## Output

`brief.md` / `brief.json` contain: summary, confidence-tagged insights (High ≥ 30
postings, Medium ≥ 10), suggested title, target salary band, lead JD skills, and a
hiring outlook (`Favourable` / `Competitive` / `Hard to fill`). With fewer than five
disclosed salaries the band reads *"Insufficient data for a reliable band"* — the
verifier enforces this rather than letting the LLM interpolate.

## Known limitations

- Himalayas is remote-first: location filtering is by country eligibility, not city.
- A clarification answer feeds `plan_search` directly; intake is not re-run.
- Checkpointing uses an in-process `MemorySaver`; pauses survive reruns of the
  process only, not restarts (SQLite saver is the next step).
- Salary stats assume a single currency per run (country-mapped).
- No Adzuna source (requires a key); Himalayas + JobsPipe only.

See [`WRITEUP.md`](WRITEUP.md) for design decisions, failure handling and the
evidence-driven latency work.
