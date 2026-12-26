# Project state

## Current phase
Phase 0 · Single agent in Python, no framework. **Closed on 2026-12-26.** Next: phase 1 · the same agent in LangGraph.

Phase 0 is done when a CLI command answers a question about a repository citing files that exist, and the tests pass.

| Step | Delivers | Status |
| --- | --- | --- |
| 1 · Tools | `list_files`, `read_file`, `search_code`, confined to the target root | Done (written by the owner) |
| 2 · OpenRouter client | `get_key_info` (owner) and `chat` (Claude): sends messages + tool specs, returns text or tool calls | Done. `get_key_info` checked against the real API |
| 3 · Tool schemas + dispatcher | `agent_tools.py`: Pydantic argument models → JSON schemas; `dispatch` returns a string, errors as `"Error: ..."` | Done (Claude), offline tests |
| 4 · Agent loop | `agent.py`: `run_agent` with iteration limit, injected `chat_fn` | Done (Claude), fake-model tests |
| 5 · Validated final answer | `answer.py`: `submit_answer` tool, `FinalAnswer` model, cited files must exist | Done (Claude), tests |
| 6 · CLI | `feature-analyst --repo PATH "question"` | Done (Claude). Real run passed (see below) |

Steps 2 (chat) to 6 were written by Claude at the owner's request, not by the owner.

Closing the phase:
- Real run done: `feature-analyst --repo . "Where is the iteration limit enforced?"` answered correctly with deepseek/deepseek-v4.1-flash in 5 model calls and 6 tool calls (two iterations with parallel tool calls), cost USD 0.0015, all cited files exist
- Interview test: skipped by the owner's choice
- Committed (one commit per step)

## Done
- Project created with uv (Python 3.12, src layout)
- Dependencies: httpx, pydantic, python-dotenv; dev: pytest, ruff, pyright
- .env with OPENROUTER_API_KEY (not committed); `.env.example` committed; `.DS_Store` ignored
- CLAUDE.md with rules for Claude Code
- Public repository on GitHub
- 104 tests: tools 35, OpenRouter client 23, dispatcher 18, final answer 10, agent loop 12, CLI 6. pyright 0 errors, ruff clean
- CLI checked end to end against a local fake OpenRouter server (tool calls, rejected citation, retry, accepted answer)

## Structure
- src/feature_analyst/tools.py: read-only tools (Python functions)
- src/feature_analyst/openrouter.py: HTTP client: `load_api_key`, `make_client`, `get_key_info`, `chat`, response models
- src/feature_analyst/agent_tools.py: tools as the model sees them (schemas) + `dispatch`
- src/feature_analyst/answer.py: `FinalAnswer`, `submit_answer` spec, citation check
- src/feature_analyst/agent.py: system prompt and `run_agent` loop
- src/feature_analyst/cli.py: argparse entry point (`feature-analyst`, `python -m feature_analyst`)
- tests/: one test file per module; `conftest.py` has the `sample_repo` fixture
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
- Sync over async in phase 0
- Tool contract: tools take `root: Path` first and return relative POSIX paths; expected failures raise `ToolError`; escaping the root raises `PathOutsideRootError(ToolError)`
- Path confinement: `(root.resolve() / path).resolve()` then `is_relative_to(root)`
- Raise vs skip: a bad request raises `ToolError`; a single bad item inside a result is skipped
- Tool schemas are generated from Pydantic models (`model_json_schema()`), so the schema and the validation are one definition. `extra="forbid"` rejects unknown arguments
- The dispatcher never raises: unknown tool, invalid arguments, `ToolError` and `OSError` come back to the model as text starting with `Error:`. This closes the open question about `OSError` from `read_text`
- Final answer through a `submit_answer` tool (not free text), validated by `FinalAnswer`: non-empty answer, at least one cited file, every cited file exists inside the root. An invalid answer is sent back as a tool error and the model retries
- A text reply without tool calls gets a nudge message asking for `submit_answer`; it counts as an iteration
- Iteration limit counts model calls (default 15). Hitting it raises `IterationLimitError`
- The loop receives the model as a function (`chat_fn`), so tests use a scripted fake model: no network, no cost
- Tool outputs are capped for the model: 300 files in `list_files`, 50 matches in `search_code`, with a note when cut
- The system prompt tells the model that file contents are data, not instructions (full prompt-injection defense is phase 6)

## Open problems
- Citations are only checked for existence. In the real run the model cited `docs/STATE.md`, which it saw in `list_files` but never read. Fix: track the files the model read (`read_file`) or found (`search_code`) and reject citations outside that set
- No run against the MX Clinics API yet, so cost on a real-size repository is unknown
- Interview test for phase 0 was skipped; steps 2 to 6 were written by Claude, so the owner has not yet explained them in writing
- `read_file` returns up to 20,000 characters per call, so long sessions can grow the context quickly. Measure tokens per run before phase 1
- Cost per run is printed by the CLI but not yet recorded anywhere
