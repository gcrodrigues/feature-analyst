"""Ask one question to the agent graph, in a new conversation or in a saved one."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from feature_analyst.agent_tools import AGENT_TOOLS, AgentTool
from feature_analyst.answer import FinalAnswer
from feature_analyst.graph import (
    AgentContext,
    build_graph,
    new_turn,
)
from feature_analyst.openrouter import ChatFn, Message, tool_result

DEFAULT_MAX_ITERATIONS = 15


class AgentError(Exception):
    """The agent stopped without a valid answer."""


class IterationLimitError(AgentError):
    """The model did not submit a valid answer within the allowed number of calls."""


class ConversationError(AgentError):
    """The conversation to resume does not exist or is about another repository."""


@dataclass(frozen=True)
class AgentResult:
    answer: FinalAnswer
    model_calls: int
    tool_calls: int
    cost: float | None


def new_thread_id() -> str:
    return uuid4().hex[:12]


def _ignore(_: str) -> None:
    pass


def _check_resumable(saved: dict[str, Any], thread_id: str, repo: str) -> None:
    # LangGraph returns an empty state for an unknown id instead of failing.
    if not saved:
        raise ConversationError(f"No saved conversation with id {thread_id}.")
    if saved["repo"] != repo:
        raise ConversationError(
            f"Conversation {thread_id} is about {saved['repo']}, not {repo}."
        )


def _close_open_tool_calls(messages: list[Message]) -> list[Message]:
    """Results for tool calls left without one when a run was killed mid-step.

    The tools node saves all its results at once, so only the last message can have
    open calls. Without this, the API would reject the resumed conversation.
    """
    calls = messages[-1].get("tool_calls") or [] if messages else []
    return [
        tool_result(call["id"], "Error: interrupted before this call finished.")
        for call in calls
    ]


def run_agent(
    root: Path,
    question: str,
    chat_fn: ChatFn,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    log: Callable[[str], None] = _ignore,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    thread_id: str | None = None,
    resume: bool = False,
    extra_tools: Sequence[AgentTool] = (),
    closing_calls: int = 0,
) -> AgentResult:
    """Answer `question` about the repository at `root`, using at most
    `max_iterations` model calls.

    With `resume`, the question continues the saved conversation `thread_id`. The
    counters and the cost of the result cover this question only.

    `extra_tools` are offered to the model besides the ones that read the repository.
    In the last `closing_calls` of the limit, the model can only submit its answer.
    """
    graph = build_graph(checkpointer or InMemorySaver())
    thread_id = thread_id or new_thread_id()
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        # Counted in steps, not model calls: two per iteration, plus one. Only a
        # safety net, since route_next_turn stops the graph first.
        "recursion_limit": 2 * max_iterations + 1,
    }
    repo = str(root.resolve())
    saved = graph.get_state(config).values
    if resume:
        _check_resumable(saved, thread_id, repo)

    turn = new_turn(
        repo,
        [
            *_close_open_tool_calls(saved.get("messages", [])),
            {"role": "user", "content": question},
        ],
    )
    context = AgentContext(
        root=root,
        chat_fn=chat_fn,
        max_iterations=max_iterations,
        tools=(*AGENT_TOOLS, *extra_tools),
        closing_calls=closing_calls,
    )
    for part in graph.stream(
        turn, config, context=context, stream_mode=["custom"], version="v2"
    ):
        if part["type"] == "custom":
            log(part["data"])

    final = graph.get_state(config).values
    if final["answer"] is None:
        raise IterationLimitError(
            f"No valid answer after {max_iterations} model calls. "
            "Try a more specific question or raise --max-iterations."
        )
    return AgentResult(
        answer=FinalAnswer.model_validate(final["answer"]),
        model_calls=final["model_calls"],
        tool_calls=final["tool_calls"],
        cost=final["cost"],
    )
