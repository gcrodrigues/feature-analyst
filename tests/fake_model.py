"""A scripted model, so the agent tests need no network and cost nothing."""

import copy
import json

from feature_analyst.openrouter import (
    AssistantMessage,
    ChatResult,
    Message,
    ToolCall,
    ToolCallFunction,
    Usage,
)


def tool_call(name: str, arguments: dict[str, object], call_id: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCallFunction(name=name, arguments=json.dumps(arguments)),
    )


def reply(*calls: ToolCall, text: str | None = None, cost: float = 0.001) -> ChatResult:
    return ChatResult(
        message=AssistantMessage(content=text, tool_calls=list(calls) or None),
        model="fake/model",
        usage=Usage(cost=cost),
    )


class FakeModel:
    """Returns scripted replies in order and records what it was sent."""

    def __init__(self, *replies: ChatResult) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[list[Message], list[Message]]] = []

    def __call__(self, messages: list[Message], tools: list[Message]) -> ChatResult:
        self.calls.append((copy.deepcopy(messages), tools))
        return self.replies.pop(0)


def read(path: str = "src/auth.py", call_id: str = "r") -> ChatResult:
    return reply(tool_call("read_file", {"path": path}, call_id))


SUBMIT = {"answer": "Login is in src/auth.py.", "cited_files": ["src/auth.py"]}


def submitted(
    tool: str, arguments: dict[str, object], call_id: str = "x"
) -> ChatResult:
    """A reply that is a single call to `tool`."""
    return reply(tool_call(tool, arguments, call_id))
