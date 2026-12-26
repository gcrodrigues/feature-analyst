"""Minimal synchronous client for the OpenRouter API."""

import os
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ValidationError

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"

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
