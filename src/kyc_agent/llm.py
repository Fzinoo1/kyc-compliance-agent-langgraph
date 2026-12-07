"""LLM factory. The graph takes any BaseChatModel, so tests inject a scripted one."""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel


def get_llm(model: str | None = None, temperature: float = 0.0) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env.")
    return ChatAnthropic(
        model=model or os.getenv("KYC_MODEL", "claude-sonnet-4-5"),
        temperature=temperature,
        max_tokens=2048,
    )
