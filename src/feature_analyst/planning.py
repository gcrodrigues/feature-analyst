"""Run the planning system on one feature request."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from feature_analyst.agent import DEFAULT_MAX_ITERATIONS
from feature_analyst.agent_tools import AgentTool
from feature_analyst.contracts import FeaturePlan, Finding, SpecialistRequest
from feature_analyst.openrouter import ChatFn
from feature_analyst.plan_graph import (
    PlanContext,
    PlanState,
    Role,
    build_plan_graph,
    collect_findings,
    current_plan,
)
from feature_analyst.specialists import specialist_tools


def _ignore(_: str) -> None:
    pass


@dataclass(frozen=True)
class PlanResult:
    plan: FeaturePlan
    problems: list[str]
    """What is still wrong after the last allowed revision."""
    notes: list[str]
    drafts: int
    requests: list[SpecialistRequest]
    findings: list[Finding]
    not_found: list[str]

    @property
    def approved(self) -> bool:
        return not self.problems


def run_planning(
    root: Path,
    feature: str,
    chat_fns: Mapping[Role, ChatFn],
    docs_tools: Sequence[AgentTool] = (),
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    log: Callable[[str], None] = _ignore,
) -> PlanResult:
    """Write the impact report and the plan of `feature`.

    `max_iterations` is the limit of model calls of each specialist run. A plan that
    the critic did not approve is also returned, with `problems`.
    """
    start: PlanState = {
        "feature": feature,
        "requests": [],
        "reports": [],
        "plan": None,
        "drafts": 0,
        "problems": [],
        "notes": [],
    }
    context = PlanContext(
        root=root,
        chat_fns=chat_fns,
        tools=specialist_tools(docs_tools),
        max_iterations=max_iterations,
    )
    final = start
    for part in build_plan_graph().stream(
        start, context=context, stream_mode=["custom", "values"], version="v2"
    ):
        if part["type"] == "custom":
            log(part["data"])
        elif part["type"] == "values":
            final = cast(PlanState, part["data"])
    findings, not_found = collect_findings(final)
    return PlanResult(
        plan=current_plan(final),
        problems=final["problems"],
        notes=final["notes"],
        drafts=final["drafts"],
        requests=[SpecialistRequest.model_validate(r) for r in final["requests"]],
        findings=findings,
        not_found=not_found,
    )
