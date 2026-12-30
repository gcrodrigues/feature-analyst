"""The agent as a LangGraph graph: state, nodes and edges.

    START -> model -> tools -> model ... -> END
                  \\-> nudge -> model

The same graph runs the single agent and, as a subgraph, each specialist. What differs
between them is in `AgentContext`: prompt, tools, and what counts as a finished answer.

Every node returns only the state fields it changed. LangGraph merges them into the
state when the step ends, then saves a checkpoint.
"""

import operator
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel

from feature_analyst.agent_tools import AGENT_TOOLS, AgentTool, dispatch
from feature_analyst.answer import (
    SUBMIT_ANSWER_SPEC,
    InvalidAnswerError,
    parse_final_answer,
)
from feature_analyst.openrouter import ChatFn, Message, add_cost, tool_result
from feature_analyst.prompts import nudge_to_submit, system_prompt


def merge_unique(current: list[str], new: list[str]) -> list[str]:
    """Reducer: append the items of `new` that are not in the list yet."""
    return list(dict.fromkeys([*current, *new]))


def merge_sections(
    current: dict[str, list[str]], new: dict[str, list[str]]
) -> dict[str, list[str]]:
    """Reducer: `merge_unique` for each file."""
    merged = dict(current)
    for file, titles in new.items():
        merged[file] = merge_unique(merged.get(file, []), titles)
    return merged


class AgentState(TypedDict):
    """What a checkpoint stores. Only plain data (dicts, lists, strings, numbers)."""

    # Kept for the whole conversation: updates are combined with the current value.
    messages: Annotated[list[Message], operator.add]
    evidence: Annotated[list[str], merge_unique]
    # Documentation sections the model has seen, by file.
    sections: Annotated[dict[str, list[str]], merge_sections]

    # The repository this conversation is about, to refuse resuming on another one.
    repo: str

    # Restarted by each question: updates replace the current value.
    model_calls: int
    tool_calls: int
    cost: float | None
    answer: dict[str, Any] | None


class AgentUpdate(TypedDict, total=False):
    """What a node may return: any subset of the state."""

    messages: list[Message]
    evidence: list[str]
    sections: dict[str, list[str]]
    model_calls: int
    tool_calls: int
    cost: float | None
    answer: dict[str, Any] | None


ParseFn = Callable[[Path, str, Collection[str], Mapping[str, Sequence[str]]], BaseModel]
"""(root, arguments, evidence, sections) -> the accepted answer, or raises
InvalidAnswerError."""


@dataclass(frozen=True)
class Submission:
    """The tool that ends the run, and the check its arguments must pass."""

    spec: Message
    parse: ParseFn

    @property
    def name(self) -> str:
        return self.spec["function"]["name"]


ANSWER_SUBMISSION = Submission(SUBMIT_ANSWER_SPEC, parse_final_answer)


@dataclass(frozen=True)
class AgentContext:
    """What the nodes need to run but must not be saved in a checkpoint."""

    root: Path
    chat_fn: ChatFn
    max_iterations: int
    tools: tuple[AgentTool, ...] = tuple(AGENT_TOOLS)
    submission: Submission = ANSWER_SUBMISSION
    prompt: str | None = None
    """The system prompt. Default: the one of the single agent, for its tools."""
    closing_calls: int = 0
    """In this many last calls, the model can only submit. Without it, a model that
    keeps investigating reaches the limit and everything it read is lost."""


def new_turn(repo: str, messages: list[Message]) -> AgentState:
    """The input of a run: the new messages, and the per-question fields restarted."""
    return {
        "messages": messages,
        "evidence": [],
        "sections": {},
        "repo": repo,
        "model_calls": 0,
        "tool_calls": 0,
        "cost": None,
        "answer": None,
    }


# Nodes


def call_model(state: AgentState, runtime: Runtime[AgentContext]) -> AgentUpdate:
    """Send the conversation to the model and append its reply."""
    # The system prompt is added here instead of being stored, so an old conversation
    # is resumed with the current prompt.
    context = runtime.context
    prompt = context.prompt or system_prompt([tool.name for tool in context.tools])
    messages = [{"role": "system", "content": prompt}, *state["messages"]]
    specs = [tool.spec() for tool in context.tools]
    if context.max_iterations - state["model_calls"] <= context.closing_calls:
        # Not stored either: it is only true for this call.
        text = f"No more investigation. Call {context.submission.name} now."
        messages.append({"role": "user", "content": text})
        specs = []
    result = context.chat_fn(messages, [*specs, context.submission.spec])
    return {
        "messages": [result.message.to_message()],
        "model_calls": state["model_calls"] + 1,
        "cost": add_cost(state["cost"], result.usage.cost if result.usage else None),
    }


def run_tools(state: AgentState, runtime: Runtime[AgentContext]) -> AgentUpdate:
    """Run every tool call of the last reply, including the submission.

    Each call gets exactly one result, even after an accepted answer: the API rejects
    a conversation in which a tool call has no result, and this one may be resumed.
    """
    root, log = runtime.context.root, runtime.stream_writer
    submission = runtime.context.submission
    step = state["model_calls"]
    results: list[Message] = []
    evidence: list[str] = []
    sections: dict[str, list[str]] = {}
    cost = state["cost"]
    tool_calls = state["tool_calls"]
    answer: dict[str, Any] | None = None

    for call in state["messages"][-1]["tool_calls"]:
        name, arguments = call["function"]["name"], call["function"]["arguments"]
        if answer is not None:
            text = "Skipped: the answer was already accepted."
        elif name == submission.name:
            try:
                # The state does not include what was read in this same step: the model
                # asked for it but has not seen the contents yet.
                accepted = submission.parse(
                    root, arguments, state["evidence"], state["sections"]
                )
            except InvalidAnswerError as exc:
                log(f"[{step}] rejected answer: {exc}")
                text = f"Error: {exc}. Fix it and call {submission.name} again."
            else:
                log(f"[{step}] answer accepted")
                answer = accepted.model_dump()
                text = "Answer accepted."
        else:
            tool_calls += 1
            log(f"[{step}] {name} {arguments}")
            output = dispatch(root, name, arguments, runtime.context.tools)
            evidence.extend(output.files)
            for file, title in output.sections:
                sections.setdefault(file, []).append(title)
            cost = add_cost(cost, output.cost)
            text = output.text
        results.append(tool_result(call["id"], text))

    return {
        "messages": results,
        "evidence": evidence,
        "sections": sections,
        "tool_calls": tool_calls,
        "cost": cost,
        "answer": answer,
    }


def nudge(state: AgentState, runtime: Runtime[AgentContext]) -> AgentUpdate:
    """The model replied with text: remind it to use the submission tool."""
    runtime.stream_writer(
        f"[{state['model_calls']}] model replied with text instead of a tool call"
    )
    text = nudge_to_submit(runtime.context.submission.name)
    return {"messages": [{"role": "user", "content": text}]}


# Edges


def route_after_model(state: AgentState) -> Literal["tools", "nudge"]:
    """Did the model ask for tools or reply with text?"""
    return "tools" if state["messages"][-1].get("tool_calls") else "nudge"


def route_next_turn(state: AgentState, runtime: Runtime[AgentContext]) -> str:
    """Stop on an accepted answer or at the limit of model calls; else ask again."""
    if state["answer"] is not None:
        return END
    if state["model_calls"] >= runtime.context.max_iterations:
        return END
    return "model"


AgentGraph = CompiledStateGraph[AgentState, AgentContext, AgentState, AgentState]


def build_graph(checkpointer: BaseCheckpointSaver[Any] | None = None) -> AgentGraph:
    builder = StateGraph(AgentState, context_schema=AgentContext)
    builder.add_node("model", call_model)
    builder.add_node("tools", run_tools)
    builder.add_node("nudge", nudge)

    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route_after_model)
    builder.add_conditional_edges("tools", route_next_turn, ["model", END])
    builder.add_conditional_edges("nudge", route_next_turn, ["model", END])
    return builder.compile(checkpointer=checkpointer)
