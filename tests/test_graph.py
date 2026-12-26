"""What the graph adds to phase 0: edges, saved state, resuming, read-only citations."""

from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from feature_analyst.agent import ConversationError, IterationLimitError, run_agent
from feature_analyst.graph import AgentState, build_graph, merge_unique
from feature_analyst.openrouter import ChatResult, Message, OpenRouterError
from tests.fake_model import SUBMIT, FakeModel, read, reply, tool_call

THREAD: RunnableConfig = {"configurable": {"thread_id": "t"}}


def submit(call_id: str = "s", **changes: object) -> ChatResult:
    return reply(tool_call("submit_answer", {**SUBMIT, **changes}, call_id))


def saved_state(checkpointer: InMemorySaver) -> dict[str, Any]:
    return build_graph(checkpointer).get_state(THREAD).values


def assert_every_tool_call_has_one_result(messages: list[Message]) -> None:
    """The rule the chat completions API enforces on a conversation."""
    pending: list[str] = []
    for message in messages:
        if message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert pending == []
            pending = [call["id"] for call in message.get("tool_calls", [])]
    assert pending == []


# Edges


def test_the_graph_has_exactly_the_documented_edges() -> None:
    edges = build_graph(InMemorySaver()).get_graph().edges

    assert {(e.source, e.target, e.conditional) for e in edges} == {
        ("__start__", "model", False),
        ("model", "tools", True),
        ("model", "nudge", True),
        ("tools", "model", True),
        ("tools", "__end__", True),
        ("nudge", "model", True),
        ("nudge", "__end__", True),
    }


def test_answer_on_the_last_allowed_call_is_accepted(sample_repo: Path) -> None:
    result = run_agent(sample_repo, "q", FakeModel(read(), submit()), max_iterations=2)

    assert result.model_calls == 2


def test_text_replies_also_count_towards_the_limit(sample_repo: Path) -> None:
    model = FakeModel(*[reply(text="hm") for _ in range(5)])

    with pytest.raises(IterationLimitError):
        run_agent(sample_repo, "q", model, max_iterations=2)

    assert len(model.calls) == 2


# State


def test_merge_unique_keeps_order_and_drops_repeats() -> None:
    assert merge_unique(["b", "a"], ["a", "c", "c"]) == ["b", "a", "c"]


def test_the_checkpoint_has_only_the_declared_fields(sample_repo: Path) -> None:
    saver = InMemorySaver()
    run_agent(
        sample_repo, "q", FakeModel(read(), submit()), checkpointer=saver, thread_id="t"
    )

    state = saved_state(saver)

    assert set(state) == set(AgentState.__annotations__)
    assert state["evidence"] == ["src/auth.py"]
    assert state["answer"] == {**SUBMIT, "cited_sections": []}
    assert all(m["role"] != "system" for m in state["messages"])


# Citations


def test_citing_a_file_only_seen_in_a_listing_is_rejected(sample_repo: Path) -> None:
    model = FakeModel(
        reply(tool_call("list_files", {}, "l")), submit("s1"), read(), submit("s2")
    )

    result = run_agent(sample_repo, "q", model)

    assert "not read: src/auth.py" in model.calls[2][0][-1]["content"]
    assert result.model_calls == 4


def test_a_search_match_can_be_cited(sample_repo: Path) -> None:
    search = reply(tool_call("search_code", {"query": "def login"}, "f"))

    result = run_agent(sample_repo, "q", FakeModel(search, submit()))

    assert result.answer.cited_files == ["src/auth.py"]


def test_reading_and_submitting_in_the_same_reply_is_rejected(
    sample_repo: Path,
) -> None:
    together = reply(
        tool_call("read_file", {"path": "src/auth.py"}, "a"),
        tool_call("submit_answer", SUBMIT, "b"),
    )
    model = FakeModel(together, submit())

    result = run_agent(sample_repo, "q", model)

    assert "not read" in model.calls[1][0][-1]["content"]
    assert result.model_calls == 2


# Resuming


def test_a_resumed_conversation_keeps_messages_and_restarts_counters(
    sample_repo: Path,
) -> None:
    saver = InMemorySaver()
    run_agent(
        sample_repo,
        "one",
        FakeModel(read(), submit()),
        checkpointer=saver,
        thread_id="t",
    )
    model = FakeModel(submit("s2"))

    result = run_agent(
        sample_repo, "two", model, checkpointer=saver, thread_id="t", resume=True
    )

    messages, _ = model.calls[0]
    assert [m["role"] for m in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
    ]
    assert_every_tool_call_has_one_result(messages)
    # src/auth.py was read in the first question and can still be cited.
    assert (result.model_calls, result.tool_calls) == (1, 0)
    assert result.cost == pytest.approx(0.001)


def test_calls_after_an_accepted_answer_are_skipped_but_get_a_result(
    sample_repo: Path,
) -> None:
    saver = InMemorySaver()
    both = reply(
        tool_call("submit_answer", SUBMIT, "a"), tool_call("list_files", {}, "b")
    )

    result = run_agent(
        sample_repo, "q", FakeModel(read(), both), checkpointer=saver, thread_id="t"
    )

    messages = saved_state(saver)["messages"]
    assert result.tool_calls == 1
    assert messages[-1]["content"].startswith("Skipped")
    assert_every_tool_call_has_one_result(messages)


def test_a_conversation_can_go_on_after_the_limit(sample_repo: Path) -> None:
    saver = InMemorySaver()
    with pytest.raises(IterationLimitError):
        run_agent(
            sample_repo,
            "q",
            FakeModel(read()),
            max_iterations=1,
            checkpointer=saver,
            thread_id="t",
        )

    result = run_agent(
        sample_repo,
        "go on",
        FakeModel(submit()),
        max_iterations=1,
        checkpointer=saver,
        thread_id="t",
        resume=True,
    )

    assert result.model_calls == 1


def test_a_conversation_can_go_on_after_an_api_failure(sample_repo: Path) -> None:
    saver = InMemorySaver()
    replies = [read()]

    def failing(messages: list[Message], tools: list[Message]) -> ChatResult:
        if replies:
            return replies.pop()
        raise OpenRouterError("OpenRouter returned 500: down")

    with pytest.raises(OpenRouterError, match="down"):
        run_agent(sample_repo, "q", failing, checkpointer=saver, thread_id="t")
    model = FakeModel(submit())

    run_agent(
        sample_repo, "again", model, checkpointer=saver, thread_id="t", resume=True
    )

    # The file read before the failure was not lost.
    assert "def login" in model.calls[0][0][3]["content"]


def test_open_tool_calls_of_a_killed_run_are_closed(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saver = InMemorySaver()

    def killed(*_: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("feature_analyst.graph.dispatch", killed)
        with pytest.raises(KeyboardInterrupt):
            run_agent(
                sample_repo, "q", FakeModel(read()), checkpointer=saver, thread_id="t"
            )
    model = FakeModel(read(call_id="r2"), submit())

    run_agent(
        sample_repo, "again", model, checkpointer=saver, thread_id="t", resume=True
    )

    messages, _ = model.calls[0]
    assert_every_tool_call_has_one_result(messages)
    assert "interrupted" in messages[3]["content"]


def test_resuming_an_unknown_id_fails_without_calling_the_model(
    sample_repo: Path,
) -> None:
    model = FakeModel()

    with pytest.raises(ConversationError, match="No saved conversation"):
        run_agent(sample_repo, "q", model, thread_id="nope", resume=True)

    assert model.calls == []


def test_resuming_on_another_repository_fails(
    sample_repo: Path, tmp_path: Path
) -> None:
    saver = InMemorySaver()
    run_agent(
        sample_repo, "q", FakeModel(read(), submit()), checkpointer=saver, thread_id="t"
    )

    with pytest.raises(ConversationError, match="is about"):
        run_agent(
            tmp_path, "q", FakeModel(), checkpointer=saver, thread_id="t", resume=True
        )
