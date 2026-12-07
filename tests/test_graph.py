"""End-to-end graph tests with a scripted model and an in-memory checkpointer."""

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from kyc_agent.graph import MAX_TOOL_ROUNDS, build_graph
from tests.conftest import script_for, scripted, tool_call_message


def cfg(case_id: str) -> dict:
    return {"configurable": {"thread_id": case_id}}


def test_low_risk_case_pauses_for_review_then_approves(low_risk_case, checkpointer):
    graph = build_graph(scripted(script_for(low_risk_case)), checkpointer)
    config = cfg(low_risk_case["case_id"])

    result = graph.invoke({"case": low_risk_case}, config)

    # paused at the human gate with a draft and a rules-based assessment
    assert result["status"] == "awaiting_review"
    assert result["assessment"]["rating"] == "low"
    assert result["draft"] == "DRAFT MEMO v1"
    snapshot = graph.get_state(config)
    assert snapshot.next == ("human_review",)
    assert snapshot.tasks[0].interrupts[0].value["case_id"] == low_risk_case["case_id"]

    # the tools really ran: one ToolMessage per requested call
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert {m.name for m in tool_msgs} == {
        "screen_sanctions",
        "lookup_company",
        "required_documents",
    }

    final = graph.invoke(Command(resume={"approved": True, "reviewer": "A. Reviewer"}), config)
    assert final["status"] == "approved"
    assert graph.get_state(config).next == ()


def test_rejection_loops_back_to_draft_with_comments(low_risk_case, checkpointer):
    messages = script_for(low_risk_case, draft_text="DRAFT v1") + [AIMessage(content="DRAFT v2")]
    graph = build_graph(scripted(messages), checkpointer)
    config = cfg(low_risk_case["case_id"])

    graph.invoke({"case": low_risk_case}, config)
    second = graph.invoke(
        Command(
            resume={"approved": False, "reviewer": "A. Reviewer", "comments": "Add PSC detail"}
        ),
        config,
    )
    assert second["draft"] == "DRAFT v2"
    assert second["revision"] == 2
    assert second["status"] == "awaiting_review"
    assert graph.get_state(config).next == ("human_review",)


def test_high_risk_case_is_declined(high_risk_case, checkpointer):
    graph = build_graph(scripted(script_for(high_risk_case)), checkpointer)
    result = graph.invoke({"case": high_risk_case}, cfg(high_risk_case["case_id"]))
    a = result["assessment"]
    assert a["rating"] == "high" and a["recommended_action"] == "decline"
    assert any(f["code"] == "SANCTIONS_HIT" for f in a["factors"])


def test_invalid_case_fails_fast(low_risk_case, checkpointer):
    low_risk_case["people"] = []
    graph = build_graph(scripted([]), checkpointer)
    with pytest.raises(Exception, match="people"):
        graph.invoke({"case": low_risk_case}, cfg("KYC-00999"))


def test_tool_loop_has_a_ceiling(low_risk_case, checkpointer):
    """A model that never stops calling tools is cut off at MAX_TOOL_ROUNDS."""
    endless = [
        tool_call_message([("screen_sanctions", {"name": "x"})]) for _ in range(MAX_TOOL_ROUNDS + 5)
    ]
    endless.append(AIMessage(content="draft"))
    graph = build_graph(scripted(endless), checkpointer)
    result = graph.invoke({"case": low_risk_case}, cfg("KYC-00998"))
    assert result["tool_rounds"] == MAX_TOOL_ROUNDS
    assert result["status"] == "awaiting_review"


def test_state_survives_a_fresh_process(low_risk_case, checkpointer):
    """Build a second graph over the same checkpointer: the paused run is still there."""
    config = cfg(low_risk_case["case_id"])
    build_graph(scripted(script_for(low_risk_case)), checkpointer).invoke(
        {"case": low_risk_case}, config
    )
    fresh = build_graph(scripted([]), checkpointer)
    assert fresh.get_state(config).next == ("human_review",)
    final = fresh.invoke(Command(resume={"approved": True, "reviewer": "B. Lee"}), config)
    assert final["status"] == "approved"


def test_draft_keeps_only_text_blocks(low_risk_case, checkpointer):
    """Models with extended thinking return a list of blocks; the memo must be the text only."""
    messages = script_for(low_risk_case)
    messages[-1] = AIMessage(
        content=[
            {"type": "thinking", "thinking": "private reasoning", "signature": "x"},
            {"type": "text", "text": "# Memo\n\nClean case."},
        ]
    )
    graph = build_graph(scripted(messages), checkpointer)
    result = graph.invoke({"case": low_risk_case}, cfg(low_risk_case["case_id"]))
    assert result["draft"] == "# Memo\n\nClean case."
