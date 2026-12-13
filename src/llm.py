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
    Priority: Sarvam sarvam-105b -> NVIDIA NIM llama-3.3-70b -> Groq (small tasks) -> OpenAI (reviewer convenience).
    """
    candidates: List[ChatOpenAI] = []

    if os.getenv("SARVAM_API_KEY"):
        # Sarvam /v1 requires explicit max_tokens so prompt_tokens + max_tokens <= 128K
        candidates.append(
            ChatOpenAI(
                model="sarvam-105b",
                api_key=os.environ["SARVAM_API_KEY"],
                base_url="https://api.sarvam.ai/v1",
                temperature=0.0,
                max_tokens=max_tokens,
                timeout=30,
                max_retries=1,
            )
        )

    if os.getenv("NVIDIA_API_KEY"):
        candidates.append(
            ChatOpenAI(
                model="meta/llama-3.3-70b-instruct",
                api_key=os.environ["NVIDIA_API_KEY"],
                base_url="https://integrate.api.nvidia.com/v1",
                temperature=0.0,
                max_tokens=max_tokens,
                timeout=30,
                max_retries=1,
            )
        )

    # Keep Groq for lightweight tasks to stay under the 8K TPM cap.
    # For briefs/plans it goes FIRST: Sarvam/NVIDIA repeatedly loop to their 2048-token output
    # cap on the MarketBrief schema (LengthFinishReasonError, observed live), Groq does not.
    if os.getenv("GROQ_API_KEY") and task in ("intake", "skills", "brief", "plan"):
        _groq = ChatOpenAI(
            model="openai/gpt-oss-20b",
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
            temperature=0.0,
            max_tokens=min(max_tokens, 2048),
            timeout=20,
            max_retries=0,
        )
        if task in ("brief", "plan"):
            candidates.insert(0, _groq)
        else:
            candidates.append(_groq)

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
            "No LLM API key found. Set at least one of SARVAM_API_KEY, NVIDIA_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY."
        )

    # Zero-credit option: put free NVIDIA NIM first for parallel skill extraction if available
    if task == "skills" and len(candidates) > 1 and os.getenv("NVIDIA_API_KEY") and os.getenv("SARVAM_API_KEY"):
        candidates[0], candidates[1] = candidates[1], candidates[0]

    configured = [
        _configure_model(model, schema=schema, tools=tools, retries=1 if i == 0 else 0)
        for i, model in enumerate(candidates)
    ]
    return configured[0].with_fallbacks(configured[1:]) if len(configured) > 1 else configured[0]
