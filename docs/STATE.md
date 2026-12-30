# Project state

## Current phase
Phase 3 · Multi-agent. **Closed on 2026-12-29.** Next: phase 4 · Human approval, persistence and memory.

Phase 3 is done when a feature request produces an impact report and a plan, the test of the critic passes, and the comparison with the single agent is recorded.

| Step | Delivers | Status |
| --- | --- | --- |
| 0 · Fix | `read_file` with `start_line` and `line_count` | Done (Claude) |
| 1 · Contracts | `contracts.py` | Done (Claude) |
| 2 · Specialists | `code_explorer` and `docs_researcher` as subgraphs | Done (Claude), real runs on 2026-12-29 |
| 3 · Router | `Send`, one run per question | Done (Claude), real runs on 2026-12-29 |
| 4 · Planner | Impact report and plan from the findings only | Done (Claude), real runs on 2026-12-29 |
| 5 · Critic | Checks in code, then the model; at most two revisions | Done (Claude), real runs on 2026-12-29 |
| 6 · Test | A plan with a file that does not exist is rejected | Done (Claude) |
| 7 · Comparison | `feature-analyst-compare`, `docs/notes/phase-3.md` | Done: three runs of each |

Comparison on 2026-12-29 (`bodyLimit` in `fastify.register()`, deepseek/deepseek-v4.1-flash, mean of three runs):

| System | Expected files | Working plans | Model calls | Cost (USD) |
| --- | --- | --- | --- | --- |
| Single agent | 4/4 | 2 of 3 | 28.7 | 0.0550 |
| Multi-agent | 4/4 | 2 of 3 | 82.0 | 0.1026 |

The multi-agent system was not more accurate on this request and cost 1.9 times as much.

Phase 2 · RAG as a tool. Closed on 2026-12-26.

Phase 2 is done when recall@5 is measured and recorded, and the agent cites file and section when it answers from the documentation.

| Step | Delivers | Status |
| --- | --- | --- |
| 1 · Database | `docker-compose.yml`; the owner reuses his `knowledge` container (pgvector, port 5434) | Done, in use |
| 2 · Ingestion | `feature-analyst-ingest` | Done (Claude), real run: 42 files, 826 chunks, USD 0.0036 |
| 3 · Tool | `search_docs` and `cited_sections` | Done (Claude), real run cited 4 sections |
| 4 · Questions | `evals/fastify-docs.json`, 20 questions on Fastify v5.12.10 | Done (Claude) |
| 5 · Recall@5 | `feature-analyst-recall`, indexes `default` (1,600 characters) and `small` (500) | Done: recall@5 90% and section recall@5 75% with both sizes. Kept 1,600 |
| 6 · Notes | `docs/notes/phase-2.md` | Done (Claude) |

Real run on 2026-12-26 (Fastify v5.12.10, deepseek/deepseek-v4.1-flash):

| Question | Model calls | Tool calls | Cost (USD) |
| --- | --- | --- | --- |
| "How do I run a hook for one route only?" | 11 | 14 | 0.0092 |

Phase 1 · The same agent in LangGraph. Closed on 2026-12-26.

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

Real run on 2026-12-26 (`--repo src`, deepseek/deepseek-v4.1-flash):

| Question | Model calls | Tool calls | Cost (USD) |
| --- | --- | --- | --- |
| "Where is the iteration limit enforced?" (new conversation) | 5 | 7 | 0.0021 |
| "And what happens when it is reached?" (resumed with `--thread`) | 2 | 2 | 0.0012 |

The second question was understood from the first one, and it cited `graph.py`, read only in the first, so `evidence` survived between processes.

Phase 0 was closed on 2026-12-26. Its `for` loop is in the git history (`agent.py` at commit `fa3070d`). Real run: 5 model calls, 6 tool calls, USD 0.0015.

## Done
- Project created with uv (Python 3.12, src layout)
- Dependencies: httpx, pydantic, python-dotenv, langgraph, langgraph-checkpoint-sqlite, psycopg, pgvector; dev: pytest, ruff, pyright
- .env with OPENROUTER_API_KEY (not committed); `.env.example` committed; `.DS_Store` ignored
- CLAUDE.md with rules for Claude Code
- Public repository on GitHub
- 268 tests, pyright 0 errors, ruff clean. 10 of them need Postgres with pgvector and are skipped unless `TEST_DATABASE_URL` is set
- CLI checked end to end against a local fake OpenRouter server: rejected citation, retry, accepted answer, then the same conversation resumed in a second process

## Structure
- src/feature_analyst/tools.py: read-only tools (Python functions)
- src/feature_analyst/openrouter.py: HTTP client: `load_api_key`, `make_client`, `get_key_info`, `chat`, response models
- src/feature_analyst/agent_tools.py: tools as the model sees them (schemas) + `dispatch`
- src/feature_analyst/answer.py: `FinalAnswer`, `submit_answer` spec, citation check (file exists and was read)
- src/feature_analyst/prompts.py: system prompt and nudge
- src/feature_analyst/graph.py: `AgentState`, `AgentContext`, nodes, edges, `build_graph`
- src/feature_analyst/agent.py: `run_agent`: starts or resumes a conversation on the graph
- src/feature_analyst/markdown.py: documents into sections, sections into chunks
- src/feature_analyst/doc_index.py: chunks and vectors in Postgres
- src/feature_analyst/doc_search.py: the `search_docs` tool
- src/feature_analyst/ingest.py, recall.py: the two commands of phase 2
- evals/: question sets, and their results in evals/results/
- src/feature_analyst/contracts.py: what the agents of phase 3 send to each other
- src/feature_analyst/plan_graph.py: `PlanState`, nodes and edges of the planning system
- src/feature_analyst/specialists.py: runs the graph of `graph.py` as a subgraph, one question at a time
- src/feature_analyst/plan_prompts.py: prompts of the router, specialists, planner and critic
- src/feature_analyst/findings.py, plan_checks.py: what code verifies in a report and in a plan
- src/feature_analyst/structured.py: one question to a model with a validated answer
- src/feature_analyst/planning.py, render.py, plan_cli.py: run it, print it, `feature-analyst-plan`
- src/feature_analyst/compare.py: `feature-analyst-compare`
- src/feature_analyst/session.py, usage.py: model and index for the commands; tokens and cost by agent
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
- Sync over async in phases 0 to 2
- Tool contract: tools take `root: Path` first and return relative POSIX paths; expected failures raise `ToolError`; escaping the root raises `PathOutsideRootError(ToolError)`
- Path confinement: `(root.resolve() / path).resolve()` then `is_relative_to(root)`
- Raise vs skip: a bad request raises `ToolError`; a single bad item inside a result is skipped
- Tool schemas are generated from Pydantic models (`model_json_schema()`), so the schema and the validation are one definition. `extra="forbid"` rejects unknown arguments
- The dispatcher never raises: unknown tool, invalid arguments, `ToolError` and `OSError` come back to the model as text starting with `Error:`. This closes the open question about `OSError` from `read_text`
- Final answer through a `submit_answer` tool (not free text), validated by `FinalAnswer`: non-empty answer, at least one cited file or documentation section, every cited file exists inside the root and was read. An invalid answer is sent back as a tool error and the model retries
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

- `.env*` files are never listed, read, searched or ingested, except `.env.example`
- Demo target: Fastify v5.12.10
- Embedding model: `openai/text-embedding-3-small`. Cheap (USD 0.02 per million tokens) and served with the same key and client
- Chunks: one per Markdown section, at most 1,600 characters, 200 of overlap. Reasons in `docs/notes/phase-2.md`
- Indexes are identified by repository path and name; the agent uses `default`. Search is exact, with no HNSW index
- `cited_sections` accepts only sections that `search_docs` returned and that are still in the file
- Two commands: `feature-analyst` is still the single agent, `feature-analyst-plan` is the planning system
- Phase 3 coordination: router inside a custom workflow, with `Send`. Reasons in `docs/notes/phase-3.md`
- Comparison request: `bodyLimit` in `fastify.register()`. Fastify and not the MX Clinics API because the results are published
- In `feature-analyst-compare` the single agent also has its last three calls kept for submitting, like the specialists. The `feature-analyst` command does not
- Without `DATABASE_URL`, a reachable database or an index, the agent runs without `search_docs`

## Open problems
- **The critic approved a wrong plan** in one of three runs: it saw the symptom and put it in the notes that do not block. Phase 5 has to measure how often this happens
- Agents investigate until their calls run out instead of stopping when they have the answer: 28 or 29 calls per question in the code explorers, 49% of the cost
- The expected files do not separate good plans from bad ones. Phase 5 needs a rubric for the approach
- **First task of phase 5:** accept a documentation folder outside `--repo`. The code of the MX Clinics API and its endpoint docs are in different projects, and citations are only accepted inside `--repo`
- The planner cannot ask for more investigation, and an API failure in any agent loses the whole run (see the limits in `docs/notes/phase-3.md`)
- Documentation search misses 2 of the 20 questions by document and 3 more by section, with both chunk sizes. The cause was not investigated: the results file does not keep the passages returned
- The MX Clinics endpoint docs exist in Markdown and in Notion. Citations are checked inside `--repo`, so the Markdown files must be inside the folder passed there. Ingesting sends their text to the embedding provider
- The index is not updated when documents change: run the ingestion again
- No run against the MX Clinics API yet, so cost on a real-size repository is unknown
- A resumed conversation sends its whole history again, including every file read (up to 20,000 characters per `read_file`). Cost and context grow with each question. Measure tokens per run
- Saved conversations are never deleted
- Interview tests: phase 0 was skipped; for phase 1 Claude wrote the model answers and the owner reported the review as done; the code of steps 2 to 6 of phase 0 and all of phases 1 and 2 was written by Claude. For phases 2 and 3 Claude also wrote the model answers
- CLAUDE.md still says Claude must not write state, nodes, edges or prompts, which is not how phases 1 to 3 were done
- Cost per run is printed by the CLI, also when it ends in an error, but not yet recorded anywhere
