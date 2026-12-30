"""Counting tokens and cost by agent."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from feature_analyst.openrouter import (
    AssistantMessage,
    ChatResult,
    EmbeddingResult,
    Message,
    OpenRouterError,
)
from feature_analyst.openrouter import Usage as ReportedUsage
from feature_analyst.usage import UsageMeter


def chat_fn(messages: list[Message], tools: list[Message]) -> ChatResult:
    usage = ReportedUsage(prompt_tokens=10, completion_tokens=2, cost=0.5)
    return ChatResult(message=AssistantMessage(content="hi"), model="m", usage=usage)


def test_usage_is_kept_by_role_and_summed() -> None:
    meter = UsageMeter()
    meter.track("planner", chat_fn)([], [])
    meter.track("critic", chat_fn)([], [])
    meter.record_embedding(EmbeddingResult(vectors=[], tokens=99, cost=0.25))

    total = meter.total()

    assert meter.by_role["planner"].prompt_tokens == 10
    assert (total.model_calls, total.prompt_tokens) == (2, 20)
    assert total.cost == pytest.approx(1.25)


def test_a_failed_call_is_counted_and_still_raises() -> None:
    def down(messages: list[Message], tools: list[Message]) -> ChatResult:
        raise OpenRouterError("down")

    meter = UsageMeter()
    with pytest.raises(OpenRouterError):
        meter.track("planner", down)([], [])

    assert meter.total().summary() == (
        "0 model calls · cost unknown · 1 failed request, cost not reported"
    )


def test_no_call_is_lost_between_threads() -> None:
    meter = UsageMeter()
    tracked = meter.track("explorer", chat_fn)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in range(500):
            pool.submit(tracked, [], [])

    assert meter.total().model_calls == 500
