# src/llm.py
import os
from typing import Any, List, Optional, Type
from pydantic import BaseModel
from langchain_openai import ChatOpenAI

import src.config  # noqa: F401 (ensures .env is loaded)


def _configure_model(
    llm: ChatOpenAI,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[List[Any]] = None,
    retries: int = 1,
):
    """Apply structured output or tool binding to a single model before chaining fallbacks."""
    runnable: Any = llm
    if schema is not None:
        runnable = runnable.with_structured_output(schema)
    elif tools:
        runnable = runnable.bind_tools(tools)

    if retries > 0:
        runnable = runnable.with_retry(stop_after_attempt=retries + 1)
    return runnable


def get_llm(
    task: str = "default",
    max_tokens: int = 2048,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[List[Any]] = None,
):
    """
    Builds a configured LLM runnable with cross-provider fallback.
    Priority: NIM inkling-2-mini -> NIM minimax-m3.1-flash -> Sarvam sarvam-105b
    -> Sarvam sarvam-105b-conversations -> OpenAI. Exception: task="skills" leads with
    sarvam-105b-conversations (probed 1.6s/43 entries on a real 20-posting batch; the NIM
    models loop to the output-token cap enumerating skills).

    Why: the old NIM default (llama-3.3-70b-instruct) reached end-of-life (HTTP 410,
    2026-08-26) and Groq is dropped by project decision. inkling-2-mini is probed live on
    every shape this app uses (skills/plan/brief/tools, all seconds); minimax-m3.1-flash
    also probed live (brief 7.4s, tool call OK) and is the first fallback. This app needs
    agentic discipline (tool calling, schema adherence, speed), not frontier reasoning:
    stats/dedupe/verification are deterministic Python. Reasoning-class NIM models
    (nemotron-ultra, kimi, nemotron-reasoning) are deliberately NOT in the chain — they
    think long and slow; Sarvam models are deep fallbacks only because they loop to the
    2048-token cap on MarketBrief. `task` kept for call-site compatibility; ordering is uniform.
    """
    candidates: List[ChatOpenAI] = []

    nim_candidates: List[ChatOpenAI] = []
    if os.getenv("NVIDIA_API_KEY"):
        for model in (
            os.getenv("NIM_MODEL", "thinkingmachines/inkling-2-mini"),
            os.getenv("NIM_FALLBACK_MODEL", "minimaxai/minimax-m3.1-flash"),
        ):
            nim_candidates.append(
                ChatOpenAI(
                    model=model,
                    api_key=os.environ["NVIDIA_API_KEY"],
                    base_url="https://integrate.api.nvidia.com/v1",
                    temperature=0.0,
                    max_tokens=min(max_tokens, 2048),
                    timeout=30,
                    max_retries=0,
                )
            )

    sarvam_candidates: List[ChatOpenAI] = []
    if os.getenv("SARVAM_API_KEY"):
        # Sarvam /v1 requires explicit max_tokens so prompt_tokens + max_tokens <= 128K.
        # Its /models catalog exposes only sarvam-105b (+ conversations variant) here.
        for model in (os.getenv("SARVAM_MODEL", "sarvam-105b"), "sarvam-105b-conversations"):
            sarvam_candidates.append(
                ChatOpenAI(
                    model=model,
                    api_key=os.environ["SARVAM_API_KEY"],
                    base_url="https://api.sarvam.ai/v1",
                    temperature=0.0,
                    max_tokens=min(max_tokens, 2048),
                    timeout=30,
                    max_retries=0,
                )
            )

    if task == "skills" and len(sarvam_candidates) > 1:
        candidates = [sarvam_candidates[1], *nim_candidates, sarvam_candidates[0]]
    else:
        candidates = [*nim_candidates, *sarvam_candidates]

    # Convenience fallback so external reviewers can test with a standard OpenAI key
    if os.getenv("OPENAI_API_KEY"):
        candidates.append(
            ChatOpenAI(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                api_key=os.environ["OPENAI_API_KEY"],
                temperature=0.0,
                max_tokens=max_tokens,
                timeout=30,
                max_retries=1,
            )
        )

    if not candidates:
        raise RuntimeError(
            "No LLM API key found. Set at least one of NVIDIA_API_KEY, SARVAM_API_KEY, or OPENAI_API_KEY."
        )

    # No same-model retry: fallbacks (and node-level empty-retry for skills) cover
    # failures; retrying a looping model just doubles its token-cap burn (in traces).
    configured = [
        _configure_model(model, schema=schema, tools=tools, retries=0)
        for model in candidates
    ]
    return configured[0].with_fallbacks(configured[1:]) if len(configured) > 1 else configured[0]
