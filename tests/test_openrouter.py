"""Offline tests for the OpenRouter client. No network, no credit spent."""

import json
from collections.abc import Callable

import httpx
import pytest

from feature_analyst.openrouter import (
    BASE_URL,
    EMBEDDING_BATCH_SIZE,
    ChatResult,
    KeyInfo,
    OpenRouterError,
    chat,
    embed,
    get_key_info,
    load_api_key,
    make_client,
)

Handler = Callable[[httpx.Request], httpx.Response]

KEY_DATA = {
    "label": "dev",
    "limit": 5.0,
    "limit_remaining": 4.9,
    "usage": 0.1,
    "is_free_tier": False,
}


def fake_client(handler: Handler) -> httpx.Client:
    """A client that answers with `handler` instead of going to the network."""
    return httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handler))


# --- load_api_key ---


def test_load_api_key_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert load_api_key() == "sk-or-test"


def test_load_api_key_missing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        load_api_key()


def test_load_api_key_empty_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        load_api_key()


# --- make_client ---


def test_make_client_sets_auth_header_base_url_and_timeout() -> None:
    with make_client("sk-or-test", timeout=30.0) as client:
        assert client.headers["Authorization"] == "Bearer sk-or-test"
        assert str(client.base_url).rstrip("/") == BASE_URL
        assert client.timeout.read == 30.0


def test_make_client_default_timeout_is_longer_than_httpx_default() -> None:
    with make_client("sk-or-test") as client:
        assert client.timeout.read is not None
        assert client.timeout.read > 5.0


# --- get_key_info: success ---


def call_get_key_info(handler: Handler) -> KeyInfo:
    with fake_client(handler) as client:
        return get_key_info(client)


def test_get_key_info_calls_key_endpoint_and_returns_key_info() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"data": KEY_DATA})

    info = call_get_key_info(handler)

    assert seen[0].method == "GET"
    assert seen[0].url.path == "/api/v1/key"
    assert info == KeyInfo(label="dev", limit=5.0, limit_remaining=4.9, usage=0.1)


def test_get_key_info_accepts_unlimited_key() -> None:
    data = {**KEY_DATA, "limit": None, "limit_remaining": None}

    info = call_get_key_info(lambda _: httpx.Response(200, json={"data": data}))

    assert info.limit is None
    assert info.limit_remaining is None


# --- get_key_info: the three kinds of failure ---


def test_no_response_becomes_openrouter_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with pytest.raises(
        OpenRouterError, match="Could not reach OpenRouter.*ConnectTimeout"
    ):
        call_get_key_info(handler)


def test_original_exception_is_kept_as_cause() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(OpenRouterError) as exc_info:
        call_get_key_info(handler)

    assert isinstance(exc_info.value.__cause__, httpx.ConnectError)


def test_http_error_status_includes_status_and_api_message() -> None:
    body = {"error": {"code": 401, "message": "User not found."}}

    with pytest.raises(OpenRouterError, match="401: User not found."):
        call_get_key_info(lambda _: httpx.Response(401, json=body))


def test_error_in_body_with_status_200_raises() -> None:
    body = {"error": {"code": 502, "message": "Provider returned error"}}

    with pytest.raises(OpenRouterError, match="Provider returned error"):
        call_get_key_info(lambda _: httpx.Response(200, json=body))


def test_non_json_body_raises_with_status() -> None:
    html = "<html>Bad Gateway</html>"

    with pytest.raises(OpenRouterError, match="502.*non-JSON"):
        call_get_key_info(lambda _: httpx.Response(502, text=html))


def test_unexpected_shape_raises() -> None:
    body = {"data": {"label": "dev"}}

    with pytest.raises(OpenRouterError, match="Unexpected response"):
        call_get_key_info(lambda _: httpx.Response(200, json=body))


def test_missing_data_field_raises() -> None:
    body = {"something": "else"}

    with pytest.raises(OpenRouterError, match="Unexpected response"):
        call_get_key_info(lambda _: httpx.Response(200, json=body))


# --- chat ---

TEXT_REPLY = {
    "id": "gen-1",
    "model": "deepseek/deepseek-v4.1-flash",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Paris."},
        }
    ],
    "usage": {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
        "cost": 0.00001,
    },
}

TOOL_CALL_REPLY = {
    "id": "gen-2",
    "model": "deepseek/deepseek-v4.1-flash",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path": "README.md"}',
                        },
                    }
                ],
            },
        }
    ],
}

USER_MESSAGES = [{"role": "user", "content": "Capital of France?"}]


def call_chat(
    handler: Handler, tools: list[dict[str, object]] | None = None
) -> ChatResult:
    with fake_client(handler) as client:
        return chat(client, "deepseek/deepseek-v4.1-flash", USER_MESSAGES, tools)


def test_chat_posts_model_and_messages() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=TEXT_REPLY)

    call_chat(handler)

    assert seen[0].method == "POST"
    assert seen[0].url.path == "/api/v1/chat/completions"
    sent = json.loads(seen[0].content)
    assert sent == {"model": "deepseek/deepseek-v4.1-flash", "messages": USER_MESSAGES}


def test_chat_sends_tools_when_given() -> None:
    seen: list[httpx.Request] = []
    tools: list[dict[str, object]] = [{"type": "function", "function": {"name": "x"}}]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=TEXT_REPLY)

    call_chat(handler, tools)

    assert json.loads(seen[0].content)["tools"] == tools


def test_chat_returns_text_reply_and_usage() -> None:
    result = call_chat(lambda _: httpx.Response(200, json=TEXT_REPLY))

    assert result.message.content == "Paris."
    assert result.message.tool_calls is None
    assert result.finish_reason == "stop"
    assert result.usage is not None
    assert result.usage.total_tokens == 15
    assert result.usage.cost == 0.00001


def test_chat_returns_tool_calls_with_arguments_as_json_string() -> None:
    result = call_chat(lambda _: httpx.Response(200, json=TOOL_CALL_REPLY))

    assert result.message.tool_calls is not None
    call = result.message.tool_calls[0]
    assert call.id == "call_1"
    assert call.function.name == "read_file"
    assert json.loads(call.function.arguments) == {"path": "README.md"}
    assert result.usage is None


def test_assistant_message_round_trips_to_a_conversation_message() -> None:
    result = call_chat(lambda _: httpx.Response(200, json=TOOL_CALL_REPLY))

    message = result.message.to_message()

    assert message == TOOL_CALL_REPLY["choices"][0]["message"]  # type: ignore[index]


def test_text_message_has_no_tool_calls_key() -> None:
    result = call_chat(lambda _: httpx.Response(200, json=TEXT_REPLY))

    assert result.message.to_message() == {"role": "assistant", "content": "Paris."}


def test_chat_error_with_status_200_raises() -> None:
    body = {"error": {"code": 502, "message": "Provider returned error"}}

    with pytest.raises(OpenRouterError, match="Provider returned error"):
        call_chat(lambda _: httpx.Response(200, json=body))


def test_chat_without_choices_raises() -> None:
    with pytest.raises(OpenRouterError, match="Unexpected response"):
        call_chat(lambda _: httpx.Response(200, json={"id": "x", "choices": []}))


def test_chat_timeout_becomes_openrouter_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(OpenRouterError, match="ReadTimeout"):
        call_chat(handler)


# --- embed ---


def embeddings_handler(requests: list[list[str]]) -> Handler:
    """Answers out of order; each vector is the number written in its text."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/embeddings"
        texts = json.loads(request.content)["input"]
        requests.append(texts)
        data = [{"index": i, "embedding": [float(t)]} for i, t in enumerate(texts)]
        usage = {"prompt_tokens": 3, "total_tokens": 3, "cost": 0.5}
        return httpx.Response(200, json={"data": data[::-1], "usage": usage})

    return handler


def test_embed_batches_and_keeps_the_order_of_the_texts() -> None:
    requests: list[list[str]] = []
    texts = [str(i) for i in range(EMBEDDING_BATCH_SIZE + 1)]

    result = embed(fake_client(embeddings_handler(requests)), "m", texts)

    assert [len(batch) for batch in requests] == [EMBEDDING_BATCH_SIZE, 1]
    assert result.vectors == [[float(t)] for t in texts]
    assert (result.tokens, result.cost) == (6, 1.0)


def test_embed_with_a_missing_vector_raises() -> None:
    body = {"data": [{"index": 0, "embedding": [1.0]}]}
    client = fake_client(lambda _: httpx.Response(200, json=body))

    with pytest.raises(OpenRouterError, match="1 vectors for 2 texts"):
        embed(client, "m", ["a", "b"])


def test_embed_unexpected_shape_raises() -> None:
    client = fake_client(lambda _: httpx.Response(200, json={"data": "x"}))

    with pytest.raises(OpenRouterError, match="Unexpected response from /embeddings"):
        embed(client, "m", ["a"])
