"""The specialists: the agent graph run as a subgraph, one question at a time.

Each run has its own state. The caller gets the report and nothing else: the messages,
with the text of every file read, are dropped when the run ends.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from feature_analyst.agent_tools import AGENT_TOOLS, AgentTool
from feature_analyst.contracts import (
    SpecialistName,
    SpecialistReport,
    SpecialistRequest,
)
from feature_analyst.findings import SUBMIT_FINDINGS_SPEC, parse_report
from feature_analyst.graph import AgentContext, Submission, build_graph, new_turn
from feature_analyst.openrouter import ChatFn
from feature_analyst.plan_prompts import SPECIALIST_PROMPTS, specialist_input

FINDINGS_SUBMISSION = Submission(SUBMIT_FINDINGS_SPEC, parse_report)

# The last calls are kept for submitting: one attempt and two corrections.
CLOSING_CALLS = 3

SpecialistTools = dict[SpecialistName, tuple[AgentTool, ...]]


def specialist_tools(docs_tools: Sequence[AgentTool]) -> SpecialistTools:
    """The tools of each specialist. Without `search_docs` there is no researcher."""
    tools: SpecialistTools = {"code_explorer": tuple(AGENT_TOOLS)}
    if docs_tools:
        read = [tool for tool in AGENT_TOOLS if tool.name == "read_file"]
        tools["docs_researcher"] = (*docs_tools, *read)
    return tools


# Compiled without a checkpointer of its own, so every run starts from an empty state.
_SUBGRAPH = build_graph()


def run_specialist(
    root: Path,
    request: SpecialistRequest,
    chat_fn: ChatFn,
    tools: tuple[AgentTool, ...],
    max_iterations: int,
    log: Callable[[str], None],
) -> SpecialistReport:
    context = AgentContext(
        root=root,
        chat_fn=chat_fn,
        max_iterations=max_iterations,
        tools=tools,
        submission=FINDINGS_SUBMISSION,
        prompt=SPECIALIST_PROMPTS[request.specialist],
        # At least one call is left to investigate, whatever the limit.
        closing_calls=min(CLOSING_CALLS, max_iterations - 1),
    )
    question = {"role": "user", "content": specialist_input(request)}
    final: dict[str, Any] = {}
    for part in _SUBGRAPH.stream(
        new_turn(str(root.resolve()), [question]),
        {"recursion_limit": 2 * max_iterations + 1},
        context=context,
        stream_mode=["custom", "values"],
        version="v2",
    ):
        if part["type"] == "custom":
            log(part["data"])
        elif part["type"] == "values":
            final = dict(part["data"])
    if final["answer"] is None:
        # The other specialists may have found enough, so this is not an error. The
        # planner is told what is missing.
        gap = (
            f"{request.objective} (the {request.specialist} reached its limit of "
            f"{max_iterations} model calls without a valid report)"
        )
        return SpecialistReport(findings=[], not_found=[gap])
    return SpecialistReport.model_validate(final["answer"])
