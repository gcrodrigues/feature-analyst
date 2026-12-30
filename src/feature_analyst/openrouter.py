"""Minimal synchronous client for the OpenRouter API."""

import os
from collections.abc import Callable
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ValidationError

# How many texts go in one embeddings request.
EMBEDDING_BATCH_SIZE = 64

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"

Message = dict[str, Any]


class OpenRouterError(Exception):
    """Any failure talking to OpenRouter, with a message a human can act on."""


class KeyInfo(BaseModel):
    label: str
    limit: float | None
    limit_remaining: float | None
    usage: float


class ToolCallFunction(BaseModel):
    name: str
    arguments: str  # a JSON-encoded string, not an object


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class AssistantMessage(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] | None = None

    def to_message(self) -> Message:
        """The dict to append to the conversation before sending tool results."""
        message: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [call.model_dump() for call in self.tool_calls]
        return message


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float | None = None


class ChatResult(BaseModel):
    message: AssistantMessage
    finish_reason: str | None = None
    model: str
    usage: Usage | None = None


ChatFn = Callable[[list[Message], list[Message]], ChatResult]
"""Sends the conversation and the tool specs to a model and returns its reply."""


def tool_result(call_id: str, content: str) -> Message:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


class _Embedding(BaseModel):
    index: int
    embedding: list[float]


class _EmbeddingsBody(BaseModel):
    data: list[_Embedding]
    usage: Usage | None = None


class EmbeddingResult(BaseModel):
    vectors: list[list[float]]
    """One per input text, in the same order."""
    tokens: int = 0
    cost: float | None = None


def load_api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise OpenRouterError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in."
        )
    return key


def make_client(api_key: str, timeout: float = 60.0) -> httpx.Client:
    return httpx.Client(
        base_url=BASE_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )


def _check_response(response: httpx.Response) -> dict[str, Any]:
    """Return the JSON body, or raise OpenRouterError if the API reported an error."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise OpenRouterError(
            f"OpenRouter returned {response.status_code} with a non-JSON body: "
            f"{response.text[:200]}"
        )
    if not response.is_success or "error" in body:
        error = body.get("error")
        message = (
            error.get("message", "no message") if isinstance(error, dict) else error
        )
        raise OpenRouterError(f"OpenRouter returned {response.status_code}: {message}")
    return body


def _request(
    client: httpx.Client, method: str, path: str, payload: Message | None = None
) -> dict[str, Any]:
    """Send one request and return the JSON body; every failure is an OpenRouterError."""
    try:
        response = client.request(method, path, json=payload)
    except httpx.RequestError as exc:
        raise OpenRouterError(
            f"Could not reach OpenRouter: {type(exc).__name__}: {exc}"
        ) from exc
    return _check_response(response)


def get_key_info(client: httpx.Client) -> KeyInfo:
    body = _request(client, "GET", "/key")
    try:
        return KeyInfo.model_validate(body["data"])
    except (KeyError, ValidationError) as exc:
        raise OpenRouterError(f"Unexpected response from /key: {exc}") from exc


def chat(
    client: httpx.Client,
    model: str,
    messages: list[Message],
    tools: list[Message] | None = None,
) -> ChatResult:
    """Send the conversation to the model and return its reply (text or tool calls)."""
    payload: Message = {"model": model, "messages": messages}
    if tools:
        payload["tools"] = tools
    body = _request(client, "POST", "/chat/completions", payload)
    try:
        choice = body["choices"][0]
        return ChatResult(
            message=AssistantMessage.model_validate(choice["message"]),
            finish_reason=choice.get("finish_reason"),
            model=body.get("model", model),
            usage=Usage.model_validate(body["usage"]) if body.get("usage") else None,
        )
    except (KeyError, IndexError, TypeError, AttributeError, ValidationError) as exc:
        raise OpenRouterError(
            f"Unexpected response from /chat/completions: {exc}"
        ) from exc


def add_cost(total: float | None, cost: float | None) -> float | None:
    """Sum two costs, where None means the API did not report one."""
    if cost is None:
        return total
    return (total or 0.0) + cost


def embed(client: httpx.Client, model: str, texts: list[str]) -> EmbeddingResult:
    """Turn each text into a vector, in as many requests as needed."""
    vectors: list[list[float]] = []
    tokens = 0
    cost: float | None = None
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]
        payload: Message = {"model": model, "input": batch}
        body = _request(client, "POST", "/embeddings", payload)
        try:
            result = _EmbeddingsBody.model_validate(body)
        except ValidationError as exc:
            raise OpenRouterError(
                f"Unexpected response from /embeddings: {exc}"
            ) from exc
        # `index` says which text each vector belongs to. A wrong pairing would not fail
        # anywhere: it would only make the search return the wrong passages.
        by_index = {item.index: item.embedding for item in result.data}
        if len(result.data) != len(batch) or set(by_index) != set(range(len(batch))):
            raise OpenRouterError(
                f"Unexpected response from /embeddings: {len(result.data)} vectors "
                f"for {len(batch)} texts"
            )
        vectors.extend(by_index[i] for i in range(len(batch)))
        if result.usage:
            tokens += result.usage.total_tokens
            cost = add_cost(cost, result.usage.cost)
    return EmbeddingResult(vectors=vectors, tokens=tokens, cost=cost)
