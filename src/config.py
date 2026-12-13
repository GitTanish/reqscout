"""Env vars & tuning constants. No secrets in code — see .env.example."""
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # dotenv optional in tests
    pass

# Tuning
MIN_POSTINGS = 15
MAX_RETRIES = 2
REQUEST_TIMEOUT = 10  # seconds
BACKOFF_BASE = 1.0  # seconds, doubled per retry
DESC_MAX_CHARS = int(os.getenv("DESC_MAX_CHARS", "2000"))
HIGH_CONFIDENCE_MIN_POSTINGS = 30
MEDIUM_CONFIDENCE_MIN_POSTINGS = 10
MIN_RELEVANT_POSTINGS = MIN_POSTINGS
MAX_SEARCH_RETRIES = 2
MAX_TOOL_CALLS = 10
MAX_TOOL_ROUNDS = 3
MAX_VERIFY_RETRIES = 2
SKILL_BATCH_SIZE = 20

# llm.py reads NVIDIA_API_KEY; accept the older NVIDIA_NIM_API_KEY name too
if os.getenv("NVIDIA_NIM_API_KEY") and not os.getenv("NVIDIA_API_KEY"):
    os.environ["NVIDIA_API_KEY"] = os.environ["NVIDIA_NIM_API_KEY"]

# Country code -> currency (used to keep salaries currency-consistent in stats)
SUPPORTED_COUNTRIES = {
    "us": "USD", "gb": "GBP", "in": "INR", "ca": "CAD", "au": "AUD",
    "sg": "SGD", "nz": "NZD", "ie": "EUR", "de": "EUR", "fr": "EUR",
    "nl": "EUR", "it": "EUR", "es": "EUR", "pt": "EUR", "fi": "EUR",
    "at": "EUR", "be": "EUR", "se": "SEK", "no": "NOK", "dk": "DKK",
    "ch": "CHF", "pl": "PLN", "cz": "CZK", "hu": "HUF", "br": "BRL",
    "mx": "MXN", "za": "ZAR", "il": "ILS", "jp": "JPY", "kr": "KRW",
}

# Himalayas (remote jobs, keyless; optional free key raises limits to 60 RPM / 10k req/day)
HIMALAYAS_API_KEY = os.getenv("HIMALAYAS_API_KEY", "")
HIMALAYAS_BASE_URL = os.getenv("HIMALAYAS_BASE_URL", "https://himalayas.app/jobs/api/search")
HIMALAYAS_TIMEOUT_SEC = int(os.getenv("HIMALAYAS_TIMEOUT_SEC", str(REQUEST_TIMEOUT)))

# JobsPipe (POST /v1/jobs/search, Bearer token from dashboard; 1 credit per new job per month)
JOBSPIPE_API_KEY = os.getenv("JOBSPIPE_API_KEY", "")
JOBSPIPE_BASE_URL = os.getenv("JOBSPIPE_BASE_URL", "https://api.jobspipe.dev/v1/jobs/search")
JOBSPIPE_TIMEOUT_SEC = int(os.getenv("JOBSPIPE_TIMEOUT_SEC", str(REQUEST_TIMEOUT)))

# LLM providers (checked in this order)
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
SARVAM_BASE_URL = os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai/v1")
SARVAM_MODEL = os.getenv("SARVAM_MODEL", "sarvam-30b")
NIM_API_KEY = os.getenv("NVIDIA_NIM_API_KEY", "")
NIM_MODEL = os.getenv("NIM_MODEL", "meta/llama-3.3-70b-instruct")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", "reqscout_checkpoints.db")

# Observability (LangSmith): on when a key exists unless explicitly disabled via LANGSMITH_TRACING=false.
# Env-based auto-tracing only — do NOT also pass explicit tracer callbacks (that double-traces).
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "") or os.getenv("LANGCHAIN_API_KEY", "")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "reqscout"
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT") or os.getenv("LANGCHAIN_ENDPOINT") or "https://api.smith.langchain.com"
_TRACING_RAW = os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "")).strip().lower()
LANGSMITH_TRACING = bool(LANGSMITH_API_KEY) and _TRACING_RAW not in ("false", "0", "no", "off")
if LANGSMITH_TRACING:
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", LANGSMITH_API_KEY)
    os.environ.setdefault("LANGSMITH_PROJECT", LANGSMITH_PROJECT)
    os.environ.setdefault("LANGSMITH_ENDPOINT", LANGSMITH_ENDPOINT)
