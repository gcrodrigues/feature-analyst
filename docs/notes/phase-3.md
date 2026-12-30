# Phase 3 · Multi-agent

Checked against LangGraph 1.3.6.

**Result: on one feature request, the multi-agent system was not more accurate than the single
agent, and cost 1.9 times as much.** Measured on 2026-12-29.

## The graph

```mermaid
graph TD
    START([START]) --> router
    router -. "Send: one run per question" .-> specialist
    specialist --> planner
    planner --> check
    check -. "no problems" .-> critic
    check -. "problems, revisions left" .-> planner
    check -. "problems, no revisions left" .-> END([END])
    critic -. "problems, revisions left" .-> planner
    critic -. "approved, or no revisions left" .-> END
```

| Node | Receives | Returns | Uses a model |
| --- | --- | --- | --- |
| router | Feature request, top-level entries of the repository | 1 to 4 questions, each for one specialist | Yes |
| specialist | One question | Findings, and what was not found | Yes, in a loop with tools |
| planner | Feature request, findings; in a revision, also its previous plan and the problems | Impact report and plan | Yes |
| check | Plan, repository | Problems | No |
| critic | Feature request, findings, plan | Problems and notes | Yes |

Each specialist run is a subgraph: the graph of phase 1 with another prompt, other tools and
another submission tool. Its state is separate and is dropped when it ends.

## Decisions

| Decision | Choice | Reason | Discarded |
| --- | --- | --- | --- |
| Coordination | Router inside a custom workflow | The order of the stages is known, so it is in the edges, where it can be tested. The model decides only what varies: whom to ask, and what | Supervisor: more flexible, but it accumulates context and the number of calls varies. Handoffs: made for agents that talk to the user |
| Parallel runs | `Send`, one per question | How many questions there are is only known at run time, and each run needs its own input | One fixed edge per specialist: every node would receive the shared state |
| Subgraph called inside a node | Yes | The two states have different fields. The node is the only place where a question goes in and a report comes out | Subgraph as a node, which shares fields with the parent |
| What a specialist sees | Its question, the known facts, the expected findings | Isolation goes both ways: it is not distracted by the rest of the request | The whole request |
| Findings | File, excerpt, reason, checked by code | An excerpt that is not in the file is rejected before the planner sees it | Free text |
| Approval | The list of problems is empty | A separate `approved` field could contradict the list | `approved: bool` |
| Limit | Two revisions, shared by both layers of the critic | A plan with an invented path uses a revision like any other mistake | One limit per layer |
| Rejected plan | Returned with its problems, exit code 3 | It was paid for and may be nearly right. It is never shown as approved | Raising an error |
| Specialist that reaches its limit | Becomes a gap the planner is told about | The others may have found enough | Failing the run |
| Last three calls of a specialist | Can only submit | Otherwise a model that keeps investigating loses all it read | Only stopping at the limit |

## What code checks, and what it cannot

Checked without a model: a changed file exists; a created one does not; every path is inside
the repository; every change points to a finding that exists; steps and impact list the same
files; a path written in the text exists or is created by the plan.

Not checked: whether a finding really supports the item that points to it, whether a file is
missing from the plan, whether the approach works. That is what the model of the critic is for,
and it can be wrong.

## Limits of this design

- The planner cannot ask for more investigation. What the router did not ask becomes an open
  question.
- The critic only sees the findings. If nobody found an important fact, it cannot miss it.
- An API failure in any agent ends the run, and what the specialists found is lost. Saved runs
  are phase 4, and retries are phase 6.
- Every agent uses the same model. The cost is already counted by agent, and choosing a model
  for each one is phase 6.

## Fixed before this phase

`read_file` returned the first 20,000 characters of a file and had no way to reach the rest. It
now takes `start_line` and `line_count`, cuts at the end of a line, and says which `start_line`
continues. The section of `Hooks.md` that the agent could not reach in phase 2 is in the second
part of the file.

## Comparison with the single agent

Request: a `bodyLimit` option in `fastify.register()`, on Fastify v5.12.10. The text, the
expected files and the key facts are in `evals/phase-3-body-limit.json`. They were written from
reading the code, before any run.

Both systems get the same request, model, tools and limit of model calls per agent (30). The
single agent is the one of phase 2, plus the fix to `read_file` and, after the trial run, the
three last calls kept for submitting that the specialists have. The limit is per agent, so the
multi-agent system can make more calls in total.

- **Measured by code:** tokens, cost, time, and how many of the four expected files the text
  names.
- **Judged by reading:** whether the plan would work, using the key facts.
- One request and a few runs show how the systems behave here. They do not prove that one is
  better in general. That is phase 5.

```bash
uv run feature-analyst-compare --repo ~/dev/fastify --case evals/phase-3-body-limit.json
```

## Trial run

2026-12-29, one run of each, deepseek/deepseek-v4.1-flash, saved in
`evals/results/phase-3-body-limit-first-run.json`:

| System | Expected files | Model calls | Tokens in | Tokens out | Cost (USD) | Time | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Single agent | 0/4 | 30 | 773,223 | 44,486 | 0.0319 | 214 s | No answer: reached the limit |
| Multi-agent | 4/4 | 95 | 1,788,864 | 97,165 | 0.1404 | 254 s | Approved in the first draft |

- **It was not a fair comparison.** The specialists had their last three calls kept for
  submitting and the single agent did not. It now has them.
- **The plan works.** Its changes to `lib/plugin-override.js` and `lib/route.js` were applied by
  hand to a copy of Fastify 5.12.10. The 14 behaviors tried were right: limits inside, outside,
  on a route and in nested plugins, `routeOptions.bodyLimit`, and an invalid value. With the
  change to `lib/plugin-override.js` alone, 3 of the 12 limits tried are still not enforced.
- **The code explorers are most of the calls.** 78 of the 95, in three runs. In cost they are
  46%: the planner and the critic made one call each, but with long outputs, and are 45%.
- **The questions overlap.** Two explorers reported the same lines of `lib/route.js` and
  `lib/request.js`.

## Results

2026-12-29, three runs of each, deepseek/deepseek-v4.1-flash, saved in
`evals/results/phase-3-body-limit.json`:

| System | Run | Expected files | Model calls | Tokens in | Tokens out | Cost (USD) | Time | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single agent | 1 | 4/4 | 28 | 880,570 | 50,377 | 0.0430 | 251 s | Answered |
| Single agent | 2 | 4/4 | 29 | 1,041,860 | 72,413 | 0.0737 | 394 s | Answered |
| Single agent | 3 | 4/4 | 29 | 890,177 | 76,514 | 0.0484 | 341 s | Answered |
| Multi-agent | 1 | 4/4 | 68 | 1,395,132 | 98,628 | 0.0694 | 407 s | Approved, 1 draft |
| Multi-agent | 2 | 4/4 | 102 | 2,223,148 | 96,526 | 0.0997 | 368 s | Approved, 1 draft |
| Multi-agent | 3 | 4/4 | 76 | 1,939,636 | 84,356 | 0.1387 | 341 s | Approved, 2 drafts |

| Mean | Single agent | Multi-agent | Ratio |
| --- | --- | --- | --- |
| Model calls | 28.7 | 82.0 | 2.9 |
| Tokens in | 937,536 | 1,852,639 | 2.0 |
| Tokens out | 66,435 | 93,170 | 1.4 |
| Cost (USD) | 0.0550 | 0.1026 | 1.9 |
| Time | 329 s | 372 s | 1.1 |

### Quality

Read by Claude, which also wrote the system, so this is not an independent judgment. What can be
checked by running it was: the change that each plan proposes to `lib/route.js` was applied to
Fastify at the same commit.

| Plan | How it resolves the limit in `lib/route.js` | Works |
| --- | --- | --- |
| Single 1, single 2 | Uses the plugin limit only if a plugin set it. A separate symbol is suggested, and the choice is left to the reader | Yes, implemented with a separate symbol |
| Single 3 | `opts.bodyLimit \|\| this[kBodyLimit] \|\| null` | **No** |
| Multi 1, multi 2 | Uses the plugin limit only if it differs from the limit of the server | Yes |
| Multi 3 | Same as single 3 | **No** |

All of them enforce the limits that the request asks for. The two that do not work break
something that exists: the server always has a limit, so the last `null` is never reached, and a
content type parser with a smaller limit of its own stops enforcing it. One existing Fastify test
fails with that change. None fails with the other two, in the seven test files that were run.

### What this shows

- **Accuracy was the same**: every run found the four files, and one plan in three was wrong in
  each system. The four files were too easy a measure, since it does not separate any run.
- **The critic approved a wrong plan.** In multi 3 it wrote, as a note that does not block, that
  the `null` "is unreachable and can be dropped". It saw the symptom and not the consequence. The
  plan itself had the doubt among its open questions.
- **The checks in code did their work**: in multi 3 they sent a draft back because a file was
  listed twice. No run cited a file that does not exist.
- **Isolation did not save tokens here.** Each specialist reads the repository from zero, and the
  code explorers alone are 49% of the cost. Each of their questions took 28 or 29 calls.
- **What the multi-agent system does give**: findings with an excerpt checked against the file, a
  plan with a fixed structure whose items point to them, and cost by agent.
- **Neither stops by itself.** The single agent and every code explorer investigated until
  only the submission tool was left. In the trial run, without those reserved calls, the single
  agent gave no answer at all. That mattered more than the number of agents.

### When it would be worth it

A single agent is the better choice for a request like this one, on a repository of this size. The
multi-agent system should have an advantage when the investigation does not fit in one context, or
when a cheaper model can do the exploring. Neither was tested: the first needs the cases of phase
5, and the second is phase 6.
