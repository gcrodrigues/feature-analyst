"""The agent loop, driven by a fake model: no network, no cost."""

import copy
import json
from pathlib import Path

import pytest

from feature_analyst.agent import (
    NUDGE_TO_SUBMIT,
    SYSTEM_PROMPT,
    IterationLimitError,
    run_agent,
)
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


SUBMIT = {"answer": "Login is in src/auth.py.", "cited_files": ["src/auth.py"]}


def test_answers_after_tool_calls(sample_repo: Path) -> None:
    model = FakeModel(
        reply(tool_call("search_code", {"query": "login"}, "c1")),
        reply(tool_call("read_file", {"path": "src/auth.py"}, "c2")),
        reply(tool_call("submit_answer", SUBMIT, "c3")),
    )

    result = run_agent(sample_repo, "Where is login?", model)

    assert result.answer.cited_files == ["src/auth.py"]
    assert result.model_calls == 3
    assert result.tool_calls == 2
    assert result.cost == pytest.approx(0.003)


def test_first_call_has_system_prompt_question_and_all_tools(sample_repo: Path) -> None:
    model = FakeModel(reply(tool_call("submit_answer", SUBMIT, "c1")))

    run_agent(sample_repo, "Where is login?", model)

    messages, tools = model.calls[0]
    assert messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Where is login?"},
    ]
    assert [t["function"]["name"] for t in tools] == [
        "list_files",
        "read_file",
        "search_code",
        "submit_answer",
    ]


def test_tool_result_goes_back_after_the_assistant_message(sample_repo: Path) -> None:
    model = FakeModel(
        reply(tool_call("read_file", {"path": "README.md"}, "c1")),
        reply(tool_call("submit_answer", SUBMIT, "c2")),
    )

    run_agent(sample_repo, "q", model)

    messages, _ = model.calls[1]
    assistant, result = messages[2], messages[3]
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"][0]["id"] == "c1"
    assert result == {"role": "tool", "tool_call_id": "c1", "content": "# Sample\n"}


def test_parallel_tool_calls_each_get_a_result(sample_repo: Path) -> None:
    model = FakeModel(
        reply(
            tool_call("read_file", {"path": "README.md"}, "a"),
            tool_call("list_files", {"path": "src"}, "b"),
        ),
        reply(tool_call("submit_answer", SUBMIT, "c")),
    )

    result = run_agent(sample_repo, "q", model)

    messages, _ = model.calls[1]
    assert [m.get("tool_call_id") for m in messages[3:]] == ["a", "b"]
    assert result.tool_calls == 2


def test_tool_errors_are_sent_back_and_the_loop_continues(sample_repo: Path) -> None:
    model = FakeModel(
        reply(tool_call("read_file", {"path": "../outside.txt"}, "c1")),
        reply(tool_call("submit_answer", SUBMIT, "c2")),
    )

    run_agent(sample_repo, "q", model)

    messages, _ = model.calls[1]
    assert messages[-1]["content"].startswith("Error:")


def test_iteration_limit_stops_the_loop(sample_repo: Path) -> None:
    model = FakeModel(*[reply(tool_call("list_files", {}, f"c{i}")) for i in range(10)])

    with pytest.raises(IterationLimitError, match="after 3 model calls"):
        run_agent(sample_repo, "q", model, max_iterations=3)

    assert len(model.calls) == 3


def test_answer_citing_a_missing_file_is_rejected_and_retried(
    sample_repo: Path,
) -> None:
    bad = {"answer": "In login.py.", "cited_files": ["src/login.py"]}
    model = FakeModel(
        reply(tool_call("submit_answer", bad, "c1")),
        reply(tool_call("submit_answer", SUBMIT, "c2")),
    )

    result = run_agent(sample_repo, "q", model)

    messages, _ = model.calls[1]
    assert messages[-1]["tool_call_id"] == "c1"
    assert "src/login.py (no such file)" in messages[-1]["content"]
    assert result.answer.cited_files == ["src/auth.py"]
    assert result.model_calls == 2


def test_answer_in_the_wrong_format_is_rejected_and_retried(sample_repo: Path) -> None:
    model = FakeModel(
        reply(tool_call("submit_answer", {"answer": "auth.py"}, "c1")),
        reply(tool_call("submit_answer", SUBMIT, "c2")),
    )

    result = run_agent(sample_repo, "q", model)

    messages, _ = model.calls[1]
    assert "wrong format" in messages[-1]["content"]
    assert result.model_calls == 2


def test_text_reply_gets_a_nudge_to_submit(sample_repo: Path) -> None:
    model = FakeModel(
        reply(text="Login is in auth.py."),
        reply(tool_call("submit_answer", SUBMIT, "c1")),
    )

    result = run_agent(sample_repo, "q", model)

    messages, _ = model.calls[1]
    assert messages[-2] == {"role": "assistant", "content": "Login is in auth.py."}
    assert messages[-1] == {"role": "user", "content": NUDGE_TO_SUBMIT}
    assert result.model_calls == 2


def test_only_invalid_answers_still_hit_the_limit(sample_repo: Path) -> None:
    bad = {"answer": "x", "cited_files": ["missing.py"]}
    model = FakeModel(
        *[reply(tool_call("submit_answer", bad, f"c{i}")) for i in range(5)]
    )

    with pytest.raises(IterationLimitError):
        run_agent(sample_repo, "q", model, max_iterations=2)


def test_cost_is_none_when_the_api_reports_no_cost(sample_repo: Path) -> None:
    no_usage = ChatResult(
        message=AssistantMessage(tool_calls=[tool_call("submit_answer", SUBMIT, "c1")]),
        model="fake/model",
    )

    result = run_agent(sample_repo, "q", FakeModel(no_usage))

    assert result.cost is None


def test_log_receives_each_step(sample_repo: Path) -> None:
    lines: list[str] = []
    model = FakeModel(
        reply(tool_call("list_files", {}, "c1")),
        reply(tool_call("submit_answer", SUBMIT, "c2")),
    )

    run_agent(sample_repo, "q", model, log=lines.append)

    assert lines == ["[1] list_files {}", "[2] answer accepted"]
