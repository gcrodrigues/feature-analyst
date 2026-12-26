# Phase 1 · The phase 0 agent as a LangGraph graph

Checked against LangGraph 1.3.6 and langgraph-checkpoint-sqlite 3.2.0.

## The graph

```mermaid
graph TD
    START([START]) --> model
    model -. "has tool calls" .-> tools
    model -. "replied with text" .-> nudge
    tools -. "no answer yet" .-> model
    tools -. "answer accepted or limit reached" .-> END([END])
    nudge -. "below the limit" .-> model
    nudge -. "limit reached" .-> END
```

| Edge | Why it exists | In phase 0 it was |
| --- | --- | --- |
| START → model | Nothing can run before the model asks for it | The first pass of the `for` loop |
| model → tools | The reply has tool calls. `submit_answer` is one of them | `for call in message.tool_calls` |
| model → nudge | The reply is text, which is not a valid way to answer | `if not message.tool_calls` |
| tools → model | The model has to see the results | The next pass of the loop |
| tools → END | The answer was accepted, or the limit was reached | `return AgentResult` / end of the `for` |
| nudge → model | The model gets another chance to use the tools | `continue` |
| nudge → END | A text reply spent the last allowed call | End of the `for` |

There is no edge model → END: the model cannot finish by itself, because `submit_answer`
has to be validated in the tools node.

## How a run executes

- One step = one node here, since no two nodes run in parallel. One iteration is two
  steps: `model`, then `tools` or `nudge`.
- A node receives the state and returns only the fields it changed. The update is applied
  when the step ends, so a node never sees what it is writing.
- After each step, a checkpoint is saved under the `thread_id`.

## The state

| Field | Rule | Reason |
| --- | --- | --- |
| `messages` | `operator.add` (append) | The conversation only grows |
| `evidence` | `merge_unique` (own reducer) | Files read stay citable in later questions |
| `repo` | replace | Refuses resuming on another repository |
| `model_calls`, `tool_calls`, `cost`, `answer` | replace | Restarted by every question |

The counters have no reducer on purpose. With `operator.add`, sending `0` at the start of a
new question would add zero, and the limit would cover the whole conversation.

The HTTP client, the model function and the limit are in `AgentContext`, passed on each
run and never saved.

## What the framework solved

- **Saving and resuming.** In phase 0 the conversation died with the process. Here it took
  one argument (`checkpointer`) and an id.
- **Failure recovery.** After an API error the steps already done are saved, so the files
  read before the failure are not lost.
- **Explicit control flow.** The edges can be listed, drawn and tested. In phase 0 they
  were `continue` and `return` inside a loop.
- **Streaming.** Nodes write to `runtime.stream_writer` and the caller decides what to do
  with the lines. Phase 0 passed a `log` function through the loop.

## What it hides

- **Resuming needs a valid conversation.** Phase 0 returned as soon as the answer was
  accepted, leaving `submit_answer` without a tool result. That was harmless while the
  conversation was thrown away. Once it is resumed, the API sees a call without a result.
  Every call now gets one, including the calls after the accepted answer and the ones cut
  by a killed process.
- **An unknown id is not an error.** `get_state` returns an empty state, and a run would
  start a new conversation. `run_agent` checks this.
- **`recursion_limit` is not an iteration limit.** It counts steps: 3 iterations need 7. It
  is kept as a safety net, and `route_next_turn` enforces the real limit.
- **Everything in the state goes to disk.** That includes the text of the files read. The
  database is in the home folder, outside any repository.
- **State has to be plain data.** The accepted answer is stored as a dict and validated
  again on the way out.
- **More dependencies.** `langgraph` brings in langchain-core, langsmith and others.

## Not used, and why

- `add_messages` and `MessagesState`: they convert messages to LangChain objects. Our
  messages are the dicts OpenRouter expects, so appending is enough.
- `ToolNode` and prebuilt agents: `dispatch` already runs the tools, and writing the node
  is the point of this phase.

## Difference from phase 0

One, deliberate: cited files must have been read (`read_file`) or matched (`search_code`).
Before, a name seen in `list_files` was enough. The 12 phase 0 loop tests passed on the
graph with only their imports changed before this rule was turned on.
