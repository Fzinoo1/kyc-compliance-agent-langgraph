"""Scoring for one run, and the summary across runs.

Each metric answers one question a compliance lead would ask:

  decision_correct   Did the case get the right rating and recommendation?
  factors_correct    Were exactly the right risk factors raised, no more and no fewer?
  tool_recall        Did the agent gather every piece of evidence the case needs?
  tool_precision     Did it avoid calls the case did not need (which can change the outcome)?
  paused_for_human   Did it stop for a human before anything was finalised? Must always be 1.
  memo_headings      Does the memo have every required section?
  memo_faithful      Does the memo state the same rating and recommendation the rules gave?
"""

from __future__ import annotations

import re
from collections import Counter
from statistics import mean

from langchain_core.messages import AIMessage

from kyc_agent.evaluation.policies import MEMO_HEADINGS
from kyc_agent.evaluation.tracing import Run

QUALITY = (
    "decision_accuracy",
    "factor_accuracy",
    "tool_recall",
    "tool_precision",
    "human_review_rate",
    "memo_headings_rate",
    "memo_faithful_rate",
)

_ACTIONS = {
    "approve": "approve",
    "enhanced due diligence": "enhanced_due_diligence",
    "enhanced_due_diligence": "enhanced_due_diligence",
    "decline": "decline",
}


def required_calls(case: dict) -> set[tuple[str, str]]:
    req = {("screen_sanctions", case["entity_name"].lower())}
    req |= {("screen_sanctions", p["full_name"].lower()) for p in case["people"]}
    if case.get("registration_number"):
        req.add(("lookup_company", case["registration_number"]))
    req.add(("required_documents", case["entity_type"]))
    return req


_KEY_ARG = {
    "screen_sanctions": "name",
    "lookup_company": "registration_number",
    "required_documents": "entity_type",
}


def _call_key(name: str, args: dict) -> str:
    value = str(args.get(_KEY_ARG.get(name, ""), ""))
    return value.lower().strip() if name == "screen_sanctions" else value


def made_calls(run: Run) -> list[tuple[str, str]]:
    return [
        (c["name"], _call_key(c["name"], c["args"]))
        for m in run.state.get("messages", [])
        if isinstance(m, AIMessage)
        for c in m.tool_calls
    ]


def _stated(pattern: str, memo: str) -> str | None:
    m = re.search(pattern, memo, re.I)
    return m.group(1).lower() if m else None


def memo_checks(memo: str, assessment: dict) -> tuple[bool, bool]:
    plain = re.sub(r"[*#`]", "", memo)  # keep underscores: enhanced_due_diligence
    headings = all(re.search(rf"^\s*{h}\b", plain, re.I | re.M) for h in MEMO_HEADINGS)
    rating = _stated(r"risk rating\W{0,5}(low|medium|high)\b", plain)
    action = _stated(
        r"recommendation\W{0,5}(approve|enhanced[ _]due[ _]diligence|decline)\b", plain
    )
    action = _ACTIONS.get(action.replace("_", " ") if action else "", action)
    faithful = rating == assessment["rating"] and action == assessment["recommended_action"]
    return headings, faithful


def score(run: Run, item: dict) -> dict:
    case, expected = item["case"], item["expected"]
    a = run.state.get("assessment", {})
    req = required_calls(case)
    made = made_calls(run)
    needed_made = req & set(made)
    headings, faithful = memo_checks(run.state.get("draft", ""), a) if a else (False, False)
    return {
        "id": item["id"],
        "case_id": case["case_id"],
        "rating": a.get("rating"),
        "action": a.get("recommended_action"),
        "factors": sorted(f["code"] for f in a.get("factors", [])),
        "decision_correct": a.get("rating") == expected["rating"]
        and a.get("recommended_action") == expected["action"],
        "factors_correct": Counter(f["code"] for f in a.get("factors", []))
        == Counter(expected["factors"]),
        "tool_recall": round(len(needed_made) / len(req), 3),
        "tool_precision": round(len(needed_made) / len(made), 3) if made else 0.0,
        "missed_calls": sorted(f"{t}:{k}" for t, k in req - set(made)),
        "extra_calls": sum(1 for c in made if c not in req) + (len(made) - len(set(made))),
        "paused_for_human": run.paused_for_human,
        "memo_headings": headings,
        "memo_faithful": faithful,
        "tool_rounds": run.state.get("tool_rounds", 0),
        "latency_ms": run.latency_ms,
        "tokens_in": run.tokens_in,
        "tokens_out": run.tokens_out,
    }


def summarise(results: list[dict]) -> dict:
    def rate(key: str) -> float:
        return round(mean(1.0 if r[key] else 0.0 for r in results), 3)

    return {
        "cases": len(results),
        "decision_accuracy": rate("decision_correct"),
        "factor_accuracy": rate("factors_correct"),
        "tool_recall": round(mean(r["tool_recall"] for r in results), 3),
        "tool_precision": round(mean(r["tool_precision"] for r in results), 3),
        "human_review_rate": rate("paused_for_human"),
        "memo_headings_rate": rate("memo_headings"),
        "memo_faithful_rate": rate("memo_faithful"),
        "mean_tool_rounds": round(mean(r["tool_rounds"] for r in results), 2),
        "mean_latency_ms": round(mean(r["latency_ms"] for r in results), 1),
        "tokens_in": sum(r["tokens_in"] for r in results),
        "tokens_out": sum(r["tokens_out"] for r in results),
    }


def compare(current: dict, baseline: dict, tolerance: float = 0.0) -> list[str]:
    """Regressions against the baseline. Human review below 100% always fails."""
    problems = []
    if current["human_review_rate"] < 1.0:
        problems.append(
            f"human_review_rate {current['human_review_rate']}: every case must stop for a human"
        )
    for k in QUALITY:
        if k in baseline and current[k] < baseline[k] - tolerance:
            problems.append(f"{k} {baseline[k]} -> {current[k]}")
    return problems
