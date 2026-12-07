"""Command line entry points.

kyc-agent run examples/case_low_risk.json      # research, assess, draft, then pause
kyc-agent status KYC-00123                      # show the pending draft
kyc-agent review KYC-00123 --approve --by "A. Reviewer"
kyc-agent review KYC-00123 --reject --by "A. Reviewer" --comments "Expand sanctions section"
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from kyc_agent.graph import build_graph
from kyc_agent.llm import get_llm


def _checkpointer() -> SqliteSaver:
    path = os.getenv("KYC_CHECKPOINT_DB", "checkpoints.sqlite")
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def _config(case_id: str) -> dict:
    return {"configurable": {"thread_id": case_id}}


def _print_pending(graph, case_id: str) -> None:
    snapshot = graph.get_state(_config(case_id))
    if not snapshot.values:
        print(f"No run found for {case_id}")
        return
    v = snapshot.values
    print(f"Case {case_id}  status={v.get('status')}  revision={v.get('revision')}")
    if a := v.get("assessment"):
        print(f"Risk: {a['rating']} ({a['score']}/100) -> {a['recommended_action']}")
        for f in a["factors"]:
            print(f"  - {f['code']}: {f['description']}")
    if d := v.get("draft"):
        print("\n--- DRAFT MEMO ---\n" + d + "\n------------------")
    if snapshot.next:
        print(f"\nPaused before: {', '.join(snapshot.next)}. Run 'kyc-agent review' to continue.")


def cmd_run(args: argparse.Namespace) -> None:
    case = json.loads(Path(args.case_file).read_text())
    case_id = case["case_id"]
    checkpointer = _checkpointer()
    graph = build_graph(get_llm(), checkpointer)
    existing = graph.get_state(_config(case_id))
    if existing.values:
        if not args.fresh:
            print(
                f"{case_id} already has a run (status={existing.values.get('status')}). "
                "Use 'kyc-agent status' / 'kyc-agent review', or rerun with --fresh to discard it.",
                file=sys.stderr,
            )
            sys.exit(2)
        checkpointer.delete_thread(case_id)  # start clean: never resume a half-finished run
    graph.invoke({"case": case}, _config(case_id))
    _print_pending(graph, case_id)


def cmd_status(args: argparse.Namespace) -> None:
    graph = build_graph(get_llm(), _checkpointer())
    _print_pending(graph, args.case_id)


def cmd_review(args: argparse.Namespace) -> None:
    graph = build_graph(get_llm(), _checkpointer())
    decision = {"approved": args.approve, "reviewer": args.by, "comments": args.comments or ""}
    result = graph.invoke(Command(resume=decision), _config(args.case_id))
    if result.get("status") == "approved":
        out = Path("output") / f"{args.case_id}.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text(result["draft"])
        print(f"Approved. Memo written to {out}")
    else:
        print("Rejected. A revised draft has been produced:")
        _print_pending(graph, args.case_id)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(prog="kyc-agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="start a case")
    r.add_argument("case_file")
    r.add_argument("--fresh", action="store_true", help="discard any previous run of this case")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("status", help="show a case's current state")
    s.add_argument("case_id")
    s.set_defaults(fn=cmd_status)

    v = sub.add_parser("review", help="approve or reject the pending draft")
    v.add_argument("case_id")
    grp = v.add_mutually_exclusive_group(required=True)
    grp.add_argument("--approve", action="store_true")
    grp.add_argument("--reject", action="store_false", dest="approve")
    v.add_argument("--by", required=True, help="reviewer name")
    v.add_argument("--comments", default="")
    v.set_defaults(fn=cmd_review)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
