"""CLI: kyc-eval

kyc-eval                                         reference policy, offline, prints the table
kyc-eval --policy all                            every policy side by side (proves the metrics work)
kyc-eval --baseline eval/baseline.reference.json fails (exit 1) on any regression
kyc-eval --live                                  Claude instead of a policy (needs an API key)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from kyc_agent.evaluation.metrics import QUALITY, compare, score, summarise
from kyc_agent.evaluation.policies import POLICIES, PolicyModel
from kyc_agent.evaluation.tracing import run_case

CASES = Path("eval/cases.jsonl")


def load_cases(path: Path = CASES) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(cases: list[dict], policy: str | None, trace_dir: Path | None) -> list[dict]:
    llm = None
    if policy is None:
        from kyc_agent.llm import get_llm

        llm = get_llm()
    results = []
    for item in cases:
        model = llm or PolicyModel(case=item["case"], policy=policy)
        name = policy or "live"
        trace = trace_dir / name / f"{item['id']}.jsonl" if trace_dir else None
        results.append(score(run_case(model, item["case"], trace), item))
    return results


def _table(results: list[dict]) -> str:
    rows = [
        f"{'id':4} {'rating':7} {'action':23} {'ok':3} {'factors':8} {'recall':6} {'prec':5} "
        f"{'human':5} {'memo':4}"
    ]
    for r in results:
        rows.append(
            f"{r['id']:4} {str(r['rating']):7} {str(r['action']):23} "
            f"{'Y' if r['decision_correct'] else 'N':3} {'Y' if r['factors_correct'] else 'N':8} "
            f"{r['tool_recall']:<6} {r['tool_precision']:<5} "
            f"{'Y' if r['paused_for_human'] else 'N':5} {'Y' if r['memo_faithful'] else 'N':4}"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description="Evaluate the KYC agent against the golden cases.")
    p.add_argument("--cases", type=Path, default=CASES)
    p.add_argument("--policy", default="reference", choices=[*POLICIES, "all"])
    p.add_argument("--live", action="store_true", help="use Claude instead of a policy")
    p.add_argument("--baseline", type=Path, help="fail if any metric is worse than this file")
    p.add_argument("--tolerance", type=float, default=0.0)
    p.add_argument("--traces", type=Path, default=Path("eval/traces"))
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)

    cases = load_cases(a.cases)
    if a.policy == "all" and not a.live:
        print(f"{'policy':15} " + " ".join(f"{k[:14]:>14}" for k in QUALITY))
        for pol in POLICIES:
            s = summarise(evaluate(cases, pol, a.traces))
            print(f"{pol:15} " + " ".join(f"{s[k]:>14}" for k in QUALITY))
        return 0

    policy = None if a.live else a.policy
    results = evaluate(cases, policy, a.traces)
    summary = summarise(results)
    print(_table(results))
    print()
    for k, v in summary.items():
        print(f"{k:20} {v}")
    print(f"\nTraces: {a.traces / (policy or 'live')}/")

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps({"policy": policy or "live", "summary": summary, "cases": results}, indent=2)
            + "\n"
        )
    if a.baseline:
        base = json.loads(a.baseline.read_text())["summary"]
        problems = compare(summary, base, a.tolerance)
        print(f"\nCompared with {a.baseline}:")
        for prob in problems:
            print(f"  REGRESSION {prob}")
        if problems:
            return 1
        print("  no regressions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
