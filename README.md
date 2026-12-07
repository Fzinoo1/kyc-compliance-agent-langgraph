# KYC compliance agent (LangGraph)

A production-shaped AI agent for customer onboarding at a regulated firm. It researches a
new KYC case with tools, scores risk with deterministic rules, drafts the compliance memo
with an LLM, then **stops and waits for a human to approve or reject** before anything is
finalised. State is checkpointed to SQLite, so the process can exit and a reviewer can pick
it up hours later.

![CI](https://github.com/fzinoo1/kyc-compliance-agent-langgraph/actions/workflows/ci.yml/badge.svg)

```
intake -> research <-> tools -> assess -> draft -> human_review -> finalise
                                            ^           |
                                            +-- rejected, with comments
```

## Why this exists

At Obira (formerly ChatKYC) I shipped this pattern on Microsoft Copilot Studio and the Claude
API: retrieval-grounded compliance drafting with a human review gate, on regulated financial
data. This repo is the same design rebuilt in plain Python on LangGraph, with synthetic data,
so the architecture decisions are inspectable and testable end to end without any client
material.

## Design decisions

| Decision | Why |
|---|---|
| **The LLM never sets the risk rating.** `rules.py` is pure Python. | Ratings must be reproducible and auditable. A reviewer can read the rule that fired; nobody can read a model's reasoning for a number. |
| **Tool-calling loop with a hard ceiling** (`MAX_TOOL_ROUNDS`). | A model that keeps calling tools burns money and never finishes. The graph routes to `assess` on round 8 whatever the model says. |
| **Human-in-the-loop via `interrupt()`**, not a chat prompt. | The run pauses with state saved. Approval can come from a different process, a web UI or a queue. Rejection loops back to `draft` with the reviewer's comments in the prompt. |
| **Pydantic at every boundary.** Bad input fails in `intake`, tool output is validated before rules run, the reviewer's decision is validated on resume. | Type errors surface at the node that caused them, not three nodes later. |
| **The model is injected** (`build_graph(llm, checkpointer)`). | Tests run a scripted model. Production runs Claude. Nothing else changes. |
| **Tools are deterministic stubs over JSON.** | Swap each body for OFSI, Companies House or your document store; the graph does not change. |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # add your ANTHROPIC_API_KEY

kyc-agent run examples/case_low_risk.json
# ... research, assess, draft, then:
# Paused before: human_review. Run 'kyc-agent review' to continue.

kyc-agent status KYC-00123
kyc-agent review KYC-00123 --reject --by "A. Reviewer" --comments "Expand the PSC section"
kyc-agent review KYC-00123 --approve --by "A. Reviewer"
# Approved. Memo written to output/KYC-00123.md

kyc-agent run examples/case_low_risk.json --fresh   # discard a previous run of the same case
```

Try `examples/case_high_risk.json` for a case that trips a sanctions match, a high-risk
jurisdiction, a one-year-old company with no PSC, missing documents and high volume. It
comes back `high / decline`.

## Tests

```bash
pytest -q        # 21 tests, no network, under a second
ruff check .
```

What is covered:

- **Models**: validation and normalisation, risk banding and the score cap.
- **Tools**: exact and partial sanctions matches, registry hits and misses, missing documents.
- **Rules**: a clean case scores zero; a sanctions hit alone forces review; the high-risk
  example stacks five factors to `decline`.
- **Graph, end to end** with a scripted model: pauses at the human gate with the interrupt
  payload exposed; approval finalises; rejection produces revision 2 with the comments in the
  prompt; invalid input fails fast at intake; the tool loop stops at the ceiling; a paused run
  survives being reopened by a fresh graph instance.
- **CLI** round trip over a real SQLite checkpoint file; re-running a case id is refused
  unless `--fresh`, which deletes the thread rather than resuming a half-finished run.

## Layout

```
src/kyc_agent/
  graph.py     the state machine (nodes, edges, interrupt)
  rules.py     deterministic risk scoring
  tools.py     screen_sanctions, lookup_company, required_documents
  models.py    Pydantic contracts for every node boundary
  llm.py       ChatAnthropic factory
  cli.py       run / status / review
  data/        synthetic sanctions list and company registry
tests/         scripted-model tests, no API key needed
examples/      a low-risk and a high-risk case
docs/architecture.md
```

## What I would add for production

- Real connectors: OFSI consolidated list, Companies House API, the firm's document store.
- Postgres checkpointer (`langgraph-checkpoint-postgres`) instead of SQLite.
- A small FastAPI layer so the review step is a form, not a CLI, with the reviewer's identity
  taken from SSO rather than a flag.
- Structured logging of every tool call and rule hit per case for the audit file.
- An eval set of past cases to regression-test the rules whenever thresholds change.

All data in this repository is synthetic. No client data, prompts or configuration from any
employer is included.
