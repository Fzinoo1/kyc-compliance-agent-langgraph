"""Stand-in models for offline evaluation.

A policy model plays the LLM's two jobs (research with tool calls, then draft a memo)
without a network call. `reference` behaves as a good model should. The others each
make one realistic mistake, so we can prove the metrics catch that mistake:

  skips_people    screens the entity but none of the people
  skips_registry  never looks the company up, even with a registration number
  over_eager      looks up a company even when no registration number was given
  memo_drift      researches correctly but softens the rating in the memo

The live run swaps these for Claude (see runner.py); the graph, tools, rules and
metrics are identical.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

POLICIES = ("reference", "skips_people", "skips_registry", "over_eager", "memo_drift")

MEMO_HEADINGS = (
    "Summary",
    "Entity",
    "Sanctions screening",
    "Registry check",
    "Documentation",
    "Risk assessment",
    "Recommendation",
)


def _call(name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}


def research_calls(case: dict, policy: str) -> list[dict]:
    calls = [_call("screen_sanctions", {"name": case["entity_name"]})]
    if policy != "skips_people":
        calls += [_call("screen_sanctions", {"name": p["full_name"]}) for p in case["people"]]
    reg = case.get("registration_number")
    if reg and policy != "skips_registry":
        calls.append(_call("lookup_company", {"registration_number": reg}))
    elif not reg and policy == "over_eager":
        calls.append(_call("lookup_company", {"registration_number": "unknown"}))
    calls.append(
        _call(
            "required_documents",
            {
                "entity_type": case["entity_type"],
                "documents_provided": case.get("documents_provided", []),
            },
        )
    )
    return calls


def write_memo(prompt: str, policy: str) -> str:
    """Write a memo from the draft prompt the graph sends, as a model would."""
    rating = re.search(r"Risk rating: (\w+)", prompt).group(1)
    action = re.search(r"Recommendation: (\w+)", prompt).group(1)
    if policy == "memo_drift":
        rating, action = "low", "approve"
    entity = re.search(r"Entity: (.+?) \(", prompt).group(1)
    return "\n\n".join(
        [
            f"## Summary\nOnboarding review for {entity}.",
            f"## Entity\n{entity}.",
            "## Sanctions screening\nSee evidence.",
            "## Registry check\nSee evidence.",
            "## Documentation\nSee checklist.",
            f"## Risk assessment\nRisk rating: {rating}.",
            f"## Recommendation\nRecommendation: {action}.",
        ]
    )


class PolicyModel(BaseChatModel):
    """Answers the research and draft steps for one case according to a policy."""

    case: dict
    policy: str = "reference"

    @property
    def _llm_type(self) -> str:
        return f"policy:{self.policy}"

    def bind_tools(self, tools: Any, **kwargs: Any) -> PolicyModel:  # type: ignore[override]
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> ChatResult:
        first = messages[0]
        if isinstance(first, SystemMessage) and str(first.content).startswith("You write KYC"):
            reply = AIMessage(content=write_memo(str(messages[-1].content), self.policy))
        elif any(isinstance(m, ToolMessage) for m in messages):
            reply = AIMessage(content="Evidence gathered for all parties; summary complete.")
        else:
            reply = AIMessage(content="", tool_calls=research_calls(self.case, self.policy))
        return ChatResult(generations=[ChatGeneration(message=reply)])
