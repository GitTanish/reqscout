"""LangSmith observability: env-based auto-tracing (graph, nodes, LLM and tool runs).

No explicit LangChainTracer callbacks on purpose — with LANGSMITH_TRACING=true in env,
langchain-core/langgraph auto-trace, and adding a tracer callback too would duplicate runs.
"""
import os
from typing import Optional

from src import config


def tracing_enabled() -> bool:
    return bool(config.LANGSMITH_TRACING and config.LANGSMITH_API_KEY)


def setup_observability() -> Optional[str]:
    """Enable env auto-tracing if configured. Returns the LangSmith project name, else None."""
    if not tracing_enabled():
        return None
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", config.LANGSMITH_API_KEY)
    os.environ.setdefault("LANGSMITH_PROJECT", config.LANGSMITH_PROJECT)
    os.environ.setdefault("LANGSMITH_ENDPOINT", config.LANGSMITH_ENDPOINT)
    return config.LANGSMITH_PROJECT


def run_config(thread_id: str) -> dict:
    """Graph invoke config: thread (checkpointer/HITL) + LangSmith tags/metadata."""
    return {
        "configurable": {"thread_id": thread_id},
        "tags": ["reqscout"],
        "metadata": {"thread_id": thread_id, "project": config.LANGSMITH_PROJECT},
    }
