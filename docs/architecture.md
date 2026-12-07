# Architecture

```mermaid
flowchart LR
    S([start]) --> I[intake\nvalidate CaseInput]
    I --> R[research\nLLM + bound tools]
    R -->|tool_calls| T[tools\nscreen_sanctions · lookup_company · required_documents]
    T --> R
    R -->|no tool_calls or round 8| A[assess\nrules.py, no LLM]
    A --> D[draft\nLLM writes memo]
    D --> H{{human_review\ninterrupt}}
    H -->|approved| F[finalise]
    H -->|rejected + comments| D
    F --> E([end])
```

## State

| Key | Set by | Notes |
|---|---|---|
| `case` | intake | Validated, normalised `CaseInput` as JSON |
| `messages` | intake, research, tools | `add_messages` reducer; the model's working context |
| `tool_rounds` | research | Guards the loop |
| `assessment` | assess | `RiskAssessment` as JSON; never touched by the LLM |
| `draft` | draft | Memo text |
| `review` | human_review | `ReviewDecision` from the resume payload |
| `revision` | draft | Increments on every redraft |
| `status` | several | `researching` → `awaiting_review` → `approved` |

## Human-in-the-loop

`human_review` calls `langgraph.types.interrupt(payload)`. The graph raises `GraphInterrupt`,
the checkpointer persists the full state, and `graph.get_state(config).next` reports
`("human_review",)`. Resuming is `graph.invoke(Command(resume=decision), config)`; the node
re-runs, `interrupt()` returns the decision, and the conditional edge routes to `finalise` or
back to `draft`. Because the checkpoint lives in SQLite, the resume can come from a different
process on a different day.

## Swapping the model

`build_graph` takes any `BaseChatModel`. Tests pass a `GenericFakeChatModel` subclass whose
`bind_tools` returns itself and whose messages are scripted. Production passes `ChatAnthropic`.
To use Azure OpenAI or Bedrock, change `llm.py`; nothing in the graph changes.
