"""Offline tests for the OpenRouter client. No network, no credit spent."""

from collections.abc import Callable

import httpx
import pytest

from feature_analyst.openrouter import (
    BASE_URL,
    KeyInfo,
    OpenRouterError,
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
