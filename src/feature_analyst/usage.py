"""Counts what a run spends, by agent, as the replies arrive."""

import threading
from dataclasses import dataclass, field

from feature_analyst.openrouter import (
    ChatFn,
    ChatResult,
    EmbeddingResult,
    Message,
    OpenRouterError,
    add_cost,
)


def format_cost(cost: float | None) -> str:
    return f"${cost:.4f}" if cost is not None else "unknown"


@dataclass
class Usage:
    model_calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float | None = None

    def add(self, other: "Usage") -> None:
        self.model_calls += other.model_calls
        self.failed_calls += other.failed_calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cost = add_cost(self.cost, other.cost)

    def summary(self) -> str:
        text = f"{self.model_calls} model calls · cost {format_cost(self.cost)}"
        if self.failed_calls:
            # A request that got no reply may still have been charged.
            text += f" · {self.failed_calls} failed request, cost not reported"
        return text


@dataclass
class UsageMeter:
    """Kept outside the graph state, so a run that fails still shows its cost."""

    by_role: dict[str, Usage] = field(default_factory=dict)
    # Specialists run in threads, and `x += 1` in two threads can lose one of them.
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, role: str, usage: Usage) -> None:
        with self._lock:
            self.by_role.setdefault(role, Usage()).add(usage)

    def track(self, role: str, chat_fn: ChatFn) -> ChatFn:
        """The same function, recording each reply under `role`."""

        def tracked(messages: list[Message], tools: list[Message]) -> ChatResult:
            try:
                reply = chat_fn(messages, tools)
            except OpenRouterError:
                self.record(role, Usage(failed_calls=1))
                raise
            spent = Usage(model_calls=1)
            if reply.usage:
                spent.prompt_tokens = reply.usage.prompt_tokens
                spent.completion_tokens = reply.usage.completion_tokens
                spent.cost = reply.usage.cost
            self.record(role, spent)
            return reply

        return tracked

    def record_embedding(self, result: EmbeddingResult) -> None:
        """Only the cost: these tokens are of another model, at another price."""
        self.record("search_docs", Usage(cost=result.cost))

    def total(self) -> Usage:
        total = Usage()
        with self._lock:
            for usage in self.by_role.values():
                total.add(usage)
        return total
