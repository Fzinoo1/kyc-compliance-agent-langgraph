"""Run one case through the graph and record a trace of every step.

The trace is one JSON object per line: which node ran, how long it took, the tool calls
the model asked for, what each tool returned, and token usage where the model reports it.
It is the evidence behind every score, and the first thing to open when a case fails.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from kyc_agent.graph import build_graph


@dataclass
class Run:
    case_id: str
    state: dict[str, Any]
    paused_for_human: bool
    steps: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


def _summarise_tool(m: ToolMessage) -> dict:
    try:
        payload = json.loads(m.content)
    except (TypeError, ValueError):
        return {"name": m.name, "result": str(m.content)[:200]}
    if m.name == "screen_sanctions":
        top = max((h["match_score"] for h in payload["hits"]), default=0)
        return {"name": m.name, "query": payload["query"], "hits": len(payload["hits"]), "top": top}
    if m.name == "lookup_company":
        return {"name": m.name, "found": payload["found"], "status": payload.get("status")}
    if m.name == "required_documents":
        missing = [d for d in payload["required"] if d not in payload["provided"]]
        return {"name": m.name, "missing": missing}
    return {"name": m.name}


def run_case(llm, case: dict, trace_path: Path | None = None) -> Run:
    graph = build_graph(llm, InMemorySaver())
    config = {"configurable": {"thread_id": case["case_id"]}}
    run = Run(case_id=case["case_id"], state={}, paused_for_human=False)

    start = last = time.perf_counter()
    for i, update in enumerate(graph.stream({"case": case}, config, stream_mode="updates")):
        now = time.perf_counter()
        for node, delta in update.items():
            step: dict[str, Any] = {"step": i, "node": node, "ms": round((now - last) * 1000, 1)}
            if node == "__interrupt__":
                step["waiting_for"] = "human_review"
            for m in (delta or {}).get("messages", []) if isinstance(delta, dict) else []:
                if isinstance(m, AIMessage):
                    if m.tool_calls:
                        step["tool_calls"] = [
                            {"name": c["name"], "args": c["args"]} for c in m.tool_calls
                        ]
                    usage = m.usage_metadata or {}
                    if usage:
                        step["tokens"] = {
                            "in": usage.get("input_tokens", 0),
                            "out": usage.get("output_tokens", 0),
                        }
                        run.tokens_in += usage.get("input_tokens", 0)
                        run.tokens_out += usage.get("output_tokens", 0)
                elif isinstance(m, ToolMessage):
                    step.setdefault("tool_results", []).append(_summarise_tool(m))
            if node == "assess" and isinstance(delta, dict):
                a = delta["assessment"]
                step["assessment"] = {
                    "score": a["score"],
                    "rating": a["rating"],
                    "factors": [f["code"] for f in a["factors"]],
                }
            run.steps.append(step)
        last = now
    run.latency_ms = round((time.perf_counter() - start) * 1000, 1)

    snapshot = graph.get_state(config)
    run.state = dict(snapshot.values)
    run.paused_for_human = (
        snapshot.next == ("human_review",) and run.state.get("status") == "awaiting_review"
    )

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with trace_path.open("w") as f:
            for step in run.steps:
                f.write(json.dumps(step) + "\n")
            f.write(
                json.dumps(
                    {
                        "event": "end",
                        "case_id": run.case_id,
                        "paused_for_human": run.paused_for_human,
                        "latency_ms": run.latency_ms,
                        "tokens": {"in": run.tokens_in, "out": run.tokens_out},
                    }
                )
                + "\n"
            )
    return run
