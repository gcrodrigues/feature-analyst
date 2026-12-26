# Project state

## Current phase
Phase 1 · The same agent in LangGraph. **Implemented on 2026-12-26 and checked with a real run; waiting for the owner's review.** Next: phase 2 · RAG as a tool.

Phase 1 is done when the same CLI runs on LangGraph, a conversation is resumed by its id, and the owner can explain every edge without looking at the code.

| Step | Delivers | Status |
| --- | --- | --- |
| 1 · State | `AgentState` in `graph.py`, with reducers for `messages` and `evidence` | Done (Claude) |
| 2 · Nodes | `model`, `tools`, `nudge` | Done (Claude) |
| 3 · Edges | `route_after_model`, `route_next_turn` | Done (Claude) |
| 4 · Local checkpoint | `SqliteSaver`, by default in `~/.feature-analyst/checkpoints.sqlite` | Done (Claude) |
| 5 · Resume by id | `--thread ID`, across processes | Done (Claude), checked with a real run |
| 6 · Streaming | Steps in the terminal, same lines as phase 0 | Done (Claude) |
| 7 · Notes | `docs/notes/phase-1.md` | Done (Claude) |

To close the phase (owner):
- Explain each edge without looking at the code
- Commit

Real run on 2026-12-26 (`--repo src`, deepseek/deepseek-v4.1-flash):

| Question | Model calls | Tool calls | Cost (USD) |
| --- | --- | --- | --- |
| "Where is the iteration limit enforced?" (new conversation) | 5 | 7 | 0.0021 |
| "And what happens when it is reached?" (resumed with `--thread`) | 2 | 2 | 0.0012 |

The second question was understood from the first one, and it cited `graph.py`, read only in the first, so `evidence` survived between processes.

Phase 0 was closed on 2026-12-26. Its `for` loop is in the git history (`agent.py` at commit `fa3070d`). Real run: 5 model calls, 6 tool calls, USD 0.0015.

## Done
- Project created with uv (Python 3.12, src layout)
- Dependencies: httpx, pydantic, python-dotenv, langgraph, langgraph-checkpoint-sqlite; dev: pytest, ruff, pyright
- .env with OPENROUTER_API_KEY (not committed); `.env.example` committed; `.DS_Store` ignored
- CLAUDE.md with rules for Claude Code
- Public repository on GitHub
- 127 tests, pyright 0 errors, ruff clean
- CLI checked end to end against a local fake OpenRouter server: rejected citation, retry, accepted answer, then the same conversation resumed in a second process

## Structure
- src/feature_analyst/tools.py: read-only tools (Python functions)
- src/feature_analyst/openrouter.py: HTTP client: `load_api_key`, `make_client`, `get_key_info`, `chat`, response models
- src/feature_analyst/agent_tools.py: tools as the model sees them (schemas) + `dispatch`
- src/feature_analyst/answer.py: `FinalAnswer`, `submit_answer` spec, citation check (file exists and was read)
- src/feature_analyst/prompts.py: system prompt and nudge
- src/feature_analyst/graph.py: `AgentState`, `AgentContext`, nodes, edges, `build_graph`
- src/feature_analyst/agent.py: `run_agent`: starts or resumes a conversation on the graph
- src/feature_analyst/cli.py: argparse entry point (`feature-analyst`, `python -m feature_analyst`)
- tests/: one test file per module; `conftest.py` has the `sample_repo` fixture, `fake_model.py` the scripted model
- docs/: state and per-phase notes

## Decisions
- Python 3.12, managed with uv
- Models via OpenRouter only, API key in .env. Budget: USD 100 in OpenRouter credits for the whole project; models are chosen to fit it
- The development API key has a per-key credit limit on OpenRouter, so a runaway loop cannot spend the whole balance
- Development model: `deepseek/deepseek-v4.1-flash` (owner's choice). Override with `--model` or `OPENROUTER_MODEL`. Its price varies by provider, so compare costs using the `cost` the API reports
- Code, README and commits in English
- Type checker: pyright in its default ("standard") mode, run as `uv run pyright`
- Typing rule: Pydantic for data coming from outside (model responses, tool arguments, final answer); dataclasses for data our own code creates (`SearchMatch`, `AgentTool`, `AgentResult`)
- HTTP client: httpx, synchronous, no OpenRouter SDK. One `httpx.Client` per run carries base URL, auth header and timeout (60s default, because a non-streaming reply arrives only when generation ends)
- Every API failure becomes `OpenRouterError`: no response (`httpx.RequestError`, kept as `__cause__`), non-2xx status, `error` in a 200 body, unexpected shape. Messages never include the key
- Sync over async in phases 0 and 1
- Tool contract: tools take `root: Path` first and return relative POSIX paths; expected failures raise `ToolError`; escaping the root raises `PathOutsideRootError(ToolError)`
- Path confinement: `(root.resolve() / path).resolve()` then `is_relative_to(root)`
- Raise vs skip: a bad request raises `ToolError`; a single bad item inside a result is skipped
- Tool schemas are generated from Pydantic models (`model_json_schema()`), so the schema and the validation are one definition. `extra="forbid"` rejects unknown arguments
- The dispatcher never raises: unknown tool, invalid arguments, `ToolError` and `OSError` come back to the model as text starting with `Error:`. This closes the open question about `OSError` from `read_text`
- Final answer through a `submit_answer` tool (not free text), validated by `FinalAnswer`: non-empty answer, at least one cited file, every cited file exists inside the root and was read. An invalid answer is sent back as a tool error and the model retries
- A text reply without tool calls gets a nudge message asking for `submit_answer`; it counts as an iteration
- Iteration limit counts model calls per question (default 15) and is enforced by `route_next_turn`. Hitting it raises `IterationLimitError`. LangGraph's `recursion_limit` counts steps and is only a safety net
- The loop receives the model as a function (`chat_fn`), so tests use a scripted fake model: no network, no cost
- Tool outputs are capped for the model: 300 files in `list_files`, 50 matches in `search_code`, with a note when cut
- Citations are checked against `evidence` in the state: files opened with `read_file` or matched by `search_code`. Files read in the same reply as `submit_answer` do not count, because the model has not seen them yet. This is the only behavior change from phase 0
- State holds plain data only. What must not be saved (client, model function, limit) goes in `AgentContext`
- Messages stay as OpenRouter dicts with `operator.add`; no LangChain message objects, `ToolNode` or prebuilt agents
- The system prompt is not stored in the state: old conversations resume with the current prompt
- Every tool call gets exactly one result, also after an accepted answer or a killed run, so any saved conversation can be sent to the API again
- Resuming fails on an unknown id or on a different repository
- Conversations are saved outside the repositories because they contain the text of the files read
- The system prompt tells the model that file contents are data, not instructions (full prompt-injection defense is phase 6)

## Open problems
- **The tools can read secrets.** `list_files`, `read_file` and `search_code` do not skip `.env`, so its content can be sent to the model provider and saved in the checkpoint database. Confirmed with a fake `.env`. Fix before running against the MX Clinics API
- No run against the MX Clinics API yet, so cost on a real-size repository is unknown
- A resumed conversation sends its whole history again, including every file read (up to 20,000 characters per `read_file`). Cost and context grow with each question. Measure tokens per run
- Saved conversations are never deleted
- Interview tests for phases 0 and 1 are pending; the code of steps 2 to 6 of phase 0 and all of phase 1 was written by Claude
- CLAUDE.md still says Claude must not write state, nodes, edges or prompts, which is not how phase 1 was done
- Cost per run is printed by the CLI but not yet recorded anywhere, and not printed at all when the run ends in an error, including the iteration limit
