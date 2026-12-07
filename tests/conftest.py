"""Shared fixtures. No network, no API keys: the LLM is scripted."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

EXAMPLES = Path(__file__).parent.parent / "examples"


class ScriptedLLM(GenericFakeChatModel):
    """Returns pre-written AIMessages in order. bind_tools is a no-op so the graph
    can call it exactly as it would on a real model."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedLLM:  # type: ignore[override]
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any):
        # Return the scripted AIMessage untouched (the base class stringifies list content)
        return ChatResult(generations=[ChatGeneration(message=next(self.messages))])


def tool_call_message(calls: list[tuple[str, dict]]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}
            for name, args in calls
        ],
    )


def script_for(case: dict, draft_text: str = "DRAFT MEMO v1") -> list[AIMessage]:
    """The sequence a well-behaved model would produce for a case: one round of tool
    calls, a summary, then a drafted memo."""
    calls: list[tuple[str, dict]] = [("screen_sanctions", {"name": case["entity_name"]})]
    calls += [("screen_sanctions", {"name": p["full_name"]}) for p in case["people"]]
    if case.get("registration_number"):
        calls.append(("lookup_company", {"registration_number": case["registration_number"]}))
    calls.append(
        (
            "required_documents",
            {
                "entity_type": case["entity_type"],
                "documents_provided": case.get("documents_provided", []),
            },
        )
    )
    return [
        tool_call_message(calls),
        AIMessage(content="Evidence gathered; summary follows."),
        AIMessage(content=draft_text),
    ]


def load_case(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.json").read_text())


@pytest.fixture
def low_risk_case() -> dict:
    return load_case("case_low_risk")


@pytest.fixture
def high_risk_case() -> dict:
    return load_case("case_high_risk")


@pytest.fixture
def checkpointer() -> InMemorySaver:
    return InMemorySaver()


def scripted(messages: list[AIMessage]) -> ScriptedLLM:
    it: Iterator[AIMessage] = iter(messages)
    return ScriptedLLM(messages=it)
