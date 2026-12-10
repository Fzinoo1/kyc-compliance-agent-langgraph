"""The LangGraph state machine.

    intake -> research <-> tools -> assess -> draft -> human_review -> finalise
                                                 ^          |
                                                 +-- rejected (with comments)

* research/tools is a standard tool-calling loop: the model decides which tools to call
  and when it has enough evidence.
* assess is pure Python (rules.py). The model never sets the risk rating.
* human_review calls interrupt(): the run pauses, state is checkpointed, and the process
  can exit. A reviewer resumes later with Command(resume={...}).
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from kyc_agent import rules
from kyc_agent.models import (
    CaseInput,
    CompanyRecord,
    DocumentChecklist,
    ReviewDecision,
    RiskAssessment,
    SanctionsResult,
)
from kyc_agent.tools import TOOLS

MAX_TOOL_ROUNDS = 8


class AgentState(TypedDict, total=False):
    case: dict[str, Any]
    messages: Annotated[list[AnyMessage], add_messages]
    tool_rounds: int
    assessment: dict[str, Any]
    draft: str
    review: dict[str, Any]
    revision: int
    status: Literal["researching", "awaiting_review", "approved", "rejected"]


RESEARCH_SYSTEM = """You are a KYC analyst's research assistant at a UK regulated firm.
You will be given a new customer case. Gather evidence using the tools:
1. screen_sanctions for the entity name AND every person listed.
2. lookup_company if a registration number is given.
3. required_documents for the entity type.
Call the tools you need. When you have all the evidence, reply with a one-paragraph
summary of what you found and stop calling tools. Do not assign a risk rating; that is
done separately."""

DRAFT_SYSTEM = """You write KYC onboarding memos for a UK compliance team. Write in British
English, plain and factual, no marketing language. Use these headings exactly:
Summary, Entity, Sanctions screening, Registry check, Documentation, Risk assessment,
Recommendation. The risk rating and recommendation are given to you and must be reproduced
exactly; explain them, do not change them."""


def _text_of(message: AIMessage) -> str:
    """Models may return a list of content blocks (thinking, text, ...). Keep only the text."""
    content = message.content
    if isinstance(content, str):
        return content
    return "\n".join(
        b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"
    ).strip()


def _case_text(case: CaseInput) -> str:
    people = "\n".join(f"  - {p.full_name} ({p.role}, {p.nationality})" for p in case.people)
    return (
        f"Case {case.case_id}\n"
        f"Entity: {case.entity_name} ({case.entity_type.value}, {case.jurisdiction})\n"
        f"Registration number: {case.registration_number or 'not provided'}\n"
        f"People:\n{people}\n"
        f"Documents provided: {', '.join(case.documents_provided) or 'none'}\n"
        f"Expected annual volume: £{case.expected_annual_volume_gbp:,.0f}"
    )


def _collect_tool_results(
    messages: list[AnyMessage],
) -> tuple[list[SanctionsResult], CompanyRecord | None, DocumentChecklist | None]:
    sanctions: list[SanctionsResult] = []
    company: CompanyRecord | None = None
    checklist: DocumentChecklist | None = None
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        payload = json.loads(m.content) if isinstance(m.content, str) else m.content
        if m.name == "screen_sanctions":
            sanctions.append(SanctionsResult.model_validate(payload))
        elif m.name == "lookup_company":
            company = CompanyRecord.model_validate(payload)
        elif m.name == "required_documents":
            checklist = DocumentChecklist.model_validate(payload)
    return sanctions, company, checklist


def build_graph(llm: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None):
    research_llm = llm.bind_tools(TOOLS)

    def intake(state: AgentState) -> AgentState:
        case = CaseInput.model_validate(state["case"])  # raises on bad input: fail fast
        return {
            "case": case.model_dump(mode="json"),
            "messages": [SystemMessage(RESEARCH_SYSTEM), HumanMessage(_case_text(case))],
            "tool_rounds": 0,
            "revision": 0,
            "status": "researching",
        }

    def research(state: AgentState) -> AgentState:
        response = research_llm.invoke(state["messages"])
        return {"messages": [response], "tool_rounds": state.get("tool_rounds", 0) + 1}

    def after_research(state: AgentState) -> Literal["tools", "assess"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            if state.get("tool_rounds", 0) >= MAX_TOOL_ROUNDS:
                return "assess"  # safety valve: never loop forever
            return "tools"
        return "assess"

    def assess(state: AgentState) -> AgentState:
        case = CaseInput.model_validate(state["case"])
        sanctions, company, checklist = _collect_tool_results(state["messages"])
        # Score against the case's onboarding date, not today, so re-running a case gives the
        # same rating it got at the time (otherwise "incorporated under 12 months" drifts).
        assessment = rules.assess(case, sanctions, company, checklist, today=case.onboarding_date)
        return {"assessment": assessment.model_dump(mode="json")}

    def draft(state: AgentState) -> AgentState:
        case = CaseInput.model_validate(state["case"])
        assessment = RiskAssessment.model_validate(state["assessment"])
        evidence = "\n".join(
            f"[{m.name}] {m.content}" for m in state["messages"] if isinstance(m, ToolMessage)
        )
        factors = "\n".join(f"- {f.code}: {f.description}" for f in assessment.factors) or "- none"
        prompt = (
            f"{_case_text(case)}\n\nEvidence gathered:\n{evidence}\n\n"
            f"Risk score: {assessment.score}/100\nRisk rating: {assessment.rating}\n"
            f"Risk factors:\n{factors}\n"
            f"Recommendation: {assessment.recommended_action}\n"
        )
        review = state.get("review")
        if review and not review.get("approved"):
            prompt += (
                f"\nA reviewer rejected the previous draft with these comments, "
                f"address them:\n{review.get('comments')}\n\nPrevious draft:\n{state['draft']}"
            )
        response = llm.invoke([SystemMessage(DRAFT_SYSTEM), HumanMessage(prompt)])
        text = _text_of(response)
        return {
            "draft": text,
            "status": "awaiting_review",
            "revision": state.get("revision", 0) + 1,
        }

    def human_review(state: AgentState) -> AgentState:
        decision = interrupt(
            {
                "case_id": state["case"]["case_id"],
                "assessment": state["assessment"],
                "draft": state["draft"],
                "revision": state["revision"],
            }
        )
        review = ReviewDecision.model_validate(decision)
        return {"review": review.model_dump()}

    def after_review(state: AgentState) -> Literal["finalise", "draft"]:
        return "finalise" if state["review"]["approved"] else "draft"

    def finalise(state: AgentState) -> AgentState:
        return {"status": "approved"}

    g = StateGraph(AgentState)
    g.add_node("intake", intake)
    g.add_node("research", research)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("assess", assess)
    g.add_node("draft", draft)
    g.add_node("human_review", human_review)
    g.add_node("finalise", finalise)

    g.add_edge(START, "intake")
    g.add_edge("intake", "research")
    g.add_conditional_edges("research", after_research)
    g.add_edge("tools", "research")
    g.add_edge("assess", "draft")
    g.add_edge("draft", "human_review")
    g.add_conditional_edges("human_review", after_review)
    g.add_edge("finalise", END)

    return g.compile(checkpointer=checkpointer)
