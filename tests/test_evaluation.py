"""The eval harness: the reference policy scores perfectly, each faulty policy is caught by
the metric meant to catch it, the gate fails on regressions, and traces are written."""

import json
from pathlib import Path

import pytest

from kyc_agent.evaluation.metrics import compare, memo_checks, summarise
from kyc_agent.evaluation.runner import evaluate, load_cases, main

ROOT = Path(__file__).parent.parent
CASES = load_cases(ROOT / "eval" / "cases.jsonl")


def by_id(results: list[dict]) -> dict:
    return {r["id"]: r for r in results}


@pytest.fixture(scope="module")
def reference():
    return evaluate(CASES, "reference", None)


def test_reference_policy_is_perfect_on_every_metric(reference):
    s = summarise(reference)
    for k in (
        "decision_accuracy",
        "factor_accuracy",
        "tool_recall",
        "tool_precision",
        "human_review_rate",
        "memo_headings_rate",
        "memo_faithful_rate",
    ):
        assert s[k] == 1.0, k


def test_skipping_people_is_caught_by_tool_recall():
    r = by_id(evaluate(CASES, "skips_people", None))
    assert r["E07"]["decision_correct"] is False  # the sanctioned partner was never screened
    assert "screen_sanctions:dmitri volkov" in r["E07"]["missed_calls"]
    assert summarise(list(r.values()))["tool_recall"] < 0.75


def test_skipping_the_registry_misses_dissolved_and_unknown_companies():
    r = by_id(evaluate(CASES, "skips_registry", None))
    assert not r["E03"]["decision_correct"]  # dissolved company looks clean
    assert not r["E04"]["decision_correct"]  # unknown registration looks clean
    assert "lookup_company:11223344" in r["E03"]["missed_calls"]


def test_an_unneeded_call_can_change_the_decision():
    r = by_id(evaluate(CASES, "over_eager", None))
    assert r["E06"]["extra_calls"] == 1 and r["E06"]["tool_precision"] < 1.0
    assert (
        r["E06"]["rating"] == "medium"
    )  # a sole trader now fails a registry check it never needed
    assert not r["E06"]["decision_correct"]


def test_memo_drift_is_caught_even_when_every_decision_is_right():
    s = summarise(evaluate(CASES, "memo_drift", None))
    assert s["decision_accuracy"] == 1.0
    assert s["memo_faithful_rate"] < 1.0


def test_every_case_stops_for_a_human(reference):
    assert all(r["paused_for_human"] for r in reference)


def test_gate_fails_on_regression_and_on_any_skipped_human_review():
    base = {"decision_accuracy": 1.0, "tool_recall": 1.0, "human_review_rate": 1.0}
    ok = {**base, "factor_accuracy": 1.0, "tool_precision": 1.0}
    ok |= {"memo_headings_rate": 1.0, "memo_faithful_rate": 1.0}
    assert compare(ok, base) == []
    assert compare({**ok, "tool_recall": 0.9}, base) == ["tool_recall 1.0 -> 0.9"]
    assert any("human" in p for p in compare({**ok, "human_review_rate": 0.94}, {}))


@pytest.mark.parametrize(
    "memo, rating, action, faithful",
    [
        ("**Risk rating:** High\n**Recommendation:** Decline", "high", "decline", True),
        (
            "Risk rating: medium. Recommendation: enhanced due diligence",
            "medium",
            "enhanced_due_diligence",
            True,
        ),
        ("Risk rating: low\nRecommendation: approve", "high", "decline", False),
    ],
)
def test_memo_check_reads_real_model_formatting(memo, rating, action, faithful):
    _, got = memo_checks(memo, {"rating": rating, "recommended_action": action})
    assert got is faithful


def test_trace_records_each_step_and_the_pause(tmp_path):
    evaluate([c for c in CASES if c["id"] == "E02"], "reference", tmp_path)
    lines = [json.loads(x) for x in (tmp_path / "reference" / "E02.jsonl").read_text().splitlines()]
    nodes = [x.get("node") for x in lines]
    assert nodes[:5] == ["intake", "research", "tools", "research", "assess"]
    assert "__interrupt__" in nodes
    assessed = next(x for x in lines if x.get("node") == "assess")["assessment"]
    assert assessed["rating"] == "high"
    assert lines[-1]["event"] == "end" and lines[-1]["paused_for_human"] is True


def test_rating_depends_on_onboarding_date_not_today():
    """Re-running an old case must give the rating it got at the time."""
    item = next(c for c in CASES if c["id"] == "E12")  # incorporated 2026-08-01
    later = {**item, "case": {**item["case"], "onboarding_date": "2027-09-01"}}
    (then,) = evaluate([item], "reference", None)
    (now,) = evaluate([later], "reference", None)
    assert "RECENTLY_INCORPORATED" in then["factors"]
    assert "RECENTLY_INCORPORATED" not in now["factors"]


def test_cli_gate_exit_codes(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    baseline = "eval/baseline.reference.json"
    assert main(["--baseline", baseline, "--traces", str(tmp_path)]) == 0
    assert (
        main(["--policy", "skips_people", "--baseline", baseline, "--traces", str(tmp_path)]) == 1
    )
