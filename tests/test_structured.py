"""Asking a model for an answer in a given format."""

import pytest
from pydantic import BaseModel

from feature_analyst.structured import StructuredOutputError, structured_call
from tests.fake_model import FakeModel, reply, submitted, tool_call


class Color(BaseModel):
    name: str


def ask(model: FakeModel) -> Color:
    return structured_call(
        model,
        "system",
        "user",
        Color,
        "submit_color",
        lambda color: ["red is not allowed"] if color.name == "red" else [],
    )


def test_a_valid_reply_takes_one_call() -> None:
    model = FakeModel(submitted("submit_color", {"name": "blue"}))

    assert ask(model) == Color(name="blue")
    messages, tools = model.calls[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert [t["function"]["name"] for t in tools] == ["submit_color"]


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (submitted("submit_color", {}), "name: Field required"),
        (submitted("submit_color", {"name": "red"}), "red is not allowed"),
        (submitted("other", {"name": "blue"}), "unknown tool"),
        (reply(text="blue"), "not with text"),
    ],
)
def test_the_model_sees_the_error_and_tries_again(bad: object, error: str) -> None:
    model = FakeModel(bad, submitted("submit_color", {"name": "blue"}))  # type: ignore[arg-type]

    assert ask(model).name == "blue"
    assert error in model.calls[1][0][-1]["content"]


def test_every_call_of_a_rejected_reply_gets_a_result() -> None:
    twice = reply(
        tool_call("submit_color", {}, "a"), tool_call("submit_color", {}, "b")
    )
    model = FakeModel(twice, submitted("submit_color", {"name": "blue"}))

    ask(model)

    results = [m for m in model.calls[1][0] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["a", "b"]


def test_it_gives_up_after_three_attempts() -> None:
    model = FakeModel(*[submitted("submit_color", {}) for _ in range(5)])

    with pytest.raises(StructuredOutputError, match="after 3 attempts.*Field required"):
        ask(model)

    assert len(model.calls) == 3
