"""The planning system as a graph.

    START -> router -Send-> specialist (one run per question) -> planner -> check
    check  -> critic, or back to planner, or END
    critic -> END, or back to planner

The router only decides what to investigate. The order of everything else is fixed by
the edges, so it can be tested without a model.
"""

import operator
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from feature_analyst.agent import AgentError
from feature_analyst.contracts import (
    FeaturePlan,
    Finding,
    RoutingDecision,
    SpecialistReport,
    SpecialistRequest,
    Verdict,
)
from feature_analyst.openrouter import ChatFn
from feature_analyst.plan_checks import check_plan
from feature_analyst.plan_prompts import (
    CRITIC_PROMPT,
    PLANNER_PROMPT,
    critic_input,
    planner_input,
    router_input,
    router_prompt,
)
from feature_analyst.specialists import SpecialistTools, run_specialist
from feature_analyst.structured import structured_call
from feature_analyst.tools import list_files

MAX_REVISIONS = 2

Role = Literal["router", "code_explorer", "docs_researcher", "planner", "critic"]


class NoFindingsError(AgentError):
    """No specialist found anything, so there is nothing to base a plan on."""


class PlanState(TypedDict):
    """What the agents share. Contracts are stored as plain data, like in AgentState.

    The messages of the specialists are not here: they stay in their own state.
    """

    feature: str
    requests: list[dict[str, Any]]
    # Specialists finish in the same step, so their reports are appended.
    reports: Annotated[list[dict[str, Any]], operator.add]
    plan: dict[str, Any] | None
    drafts: int
    # What is wrong with the current plan. Empty after the critic means approved.
    problems: list[str]
    notes: list[str]


class PlanUpdate(TypedDict, total=False):
    requests: list[dict[str, Any]]
    reports: list[dict[str, Any]]
    plan: dict[str, Any] | None
    drafts: int
    problems: list[str]
    notes: list[str]


class SpecialistTask(TypedDict):
    """The input of one specialist run: a question, not the shared state."""

    number: int
    request: dict[str, Any]


@dataclass(frozen=True)
class PlanContext:
    root: Path
    chat_fns: Mapping[Role, ChatFn]
    tools: SpecialistTools
    max_iterations: int


def collect_findings(state: PlanState) -> tuple[list[Finding], list[str]]:
    """The findings of all the reports, in the order that numbers them, and the gaps."""
    reports = [SpecialistReport.model_validate(r) for r in state["reports"]]
    return (
        [finding for report in reports for finding in report.findings],
        [gap for report in reports for gap in report.not_found],
    )


def current_plan(state: PlanState) -> FeaturePlan:
    return FeaturePlan.model_validate(state["plan"])


# Nodes


def router(state: PlanState, runtime: Runtime[PlanContext]) -> PlanUpdate:
    """Decide which questions to investigate, and who answers each one."""
    context = runtime.context
    files = list_files(context.root, max_entries=1_000_000)
    top_level = sorted({f"{f.split('/')[0]}/" if "/" in f else f for f in files})

    def only_available(decision: RoutingDecision) -> list[str]:
        return [
            f"{r.specialist} is not available for this repository"
            for r in decision.requests
            if r.specialist not in context.tools
        ]

    decision = structured_call(
        context.chat_fns["router"],
        router_prompt(list(context.tools)),
        router_input(state["feature"], top_level),
        RoutingDecision,
        "submit_questions",
        only_available,
    )
    for number, request in enumerate(decision.requests, start=1):
        runtime.stream_writer(
            f"router: question {number} to {request.specialist}: {request.objective}"
        )
    return {"requests": [r.model_dump() for r in decision.requests]}


def specialist(state: SpecialistTask, runtime: Runtime[PlanContext]) -> PlanUpdate:
    """Run one specialist on one question, and keep only its report.

    `state` is what `Send` carried, not the shared PlanState.
    """
    context = runtime.context
    request = SpecialistRequest.model_validate(state["request"])
    name = request.specialist

    def log(line: str) -> None:
        # Specialists run at the same time, so their lines are mixed.
        runtime.stream_writer(f"{name} (question {state['number']}) {line}")

    report = run_specialist(
        context.root,
        request,
        context.chat_fns[name],
        context.tools[name],
        context.max_iterations,
        log,
    )
    log(f"done: {len(report.findings)} findings, {len(report.not_found)} not found")
    return {"reports": [report.model_dump()]}


def planner(state: PlanState, runtime: Runtime[PlanContext]) -> PlanUpdate:
    """Write the plan from the findings, or fix the previous one."""
    findings, not_found = collect_findings(state)
    if not findings:
        raise NoFindingsError(
            "The specialists found nothing to base a plan on: " + "; ".join(not_found)
        )
    plan = structured_call(
        runtime.context.chat_fns["planner"],
        PLANNER_PROMPT,
        planner_input(
            state["feature"],
            findings,
            not_found,
            current_plan(state) if state["plan"] else None,
            state["problems"],
        ),
        FeaturePlan,
        "submit_plan",
    )
    drafts = state["drafts"] + 1
    runtime.stream_writer(
        f"planner: draft {drafts}, {len(plan.impact)} files, {len(plan.steps)} steps"
    )
    return {"plan": plan.model_dump(), "drafts": drafts}


def check(state: PlanState, runtime: Runtime[PlanContext]) -> PlanUpdate:
    """First layer of the critic: what code can verify. Costs nothing."""
    findings, _ = collect_findings(state)
    problems = check_plan(runtime.context.root, current_plan(state), len(findings))
    for problem in problems:
        runtime.stream_writer(f"check: {problem}")
    return {"problems": problems, "notes": []}


def critic(state: PlanState, runtime: Runtime[PlanContext]) -> PlanUpdate:
    """Second layer: a model judges the plan against the request and the findings."""
    findings, not_found = collect_findings(state)
    verdict = structured_call(
        runtime.context.chat_fns["critic"],
        CRITIC_PROMPT,
        critic_input(state["feature"], findings, not_found, current_plan(state)),
        Verdict,
        "submit_verdict",
    )
    for problem in verdict.problems:
        runtime.stream_writer(f"critic: {problem}")
    if not verdict.problems:
        runtime.stream_writer("critic: approved")
    return {"problems": verdict.problems, "notes": verdict.notes}


# Edges


def send_to_specialists(state: PlanState) -> list[Send]:
    """One parallel run per question. How many is only known after the router."""
    return [
        Send("specialist", SpecialistTask(number=number, request=request))
        for number, request in enumerate(state["requests"], start=1)
    ]


def _revise_or_stop(state: PlanState) -> str:
    # The first draft is not a revision.
    return "planner" if state["drafts"] <= MAX_REVISIONS else END


def route_after_check(state: PlanState) -> str:
    """The model only judges a plan that passed the checks."""
    return _revise_or_stop(state) if state["problems"] else "critic"


def route_after_critic(state: PlanState) -> str:
    return _revise_or_stop(state) if state["problems"] else END


PlanGraph = CompiledStateGraph[PlanState, PlanContext, PlanState, PlanState]


def build_plan_graph() -> PlanGraph:
    builder = StateGraph(PlanState, context_schema=PlanContext)
    builder.add_node("router", router)
    builder.add_node("specialist", specialist)
    builder.add_node("planner", planner)
    builder.add_node("check", check)
    builder.add_node("critic", critic)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", send_to_specialists, ["specialist"])
    # Runs once, after every specialist of the step has finished.
    builder.add_edge("specialist", "planner")
    builder.add_edge("planner", "check")
    builder.add_conditional_edges(
        "check", route_after_check, ["critic", "planner", END]
    )
    builder.add_conditional_edges("critic", route_after_critic, ["planner", END])
    return builder.compile()
