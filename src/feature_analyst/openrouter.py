"""Minimal synchronous client for the OpenRouter API."""

import os
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterError(Exception):
    """Any failure talking to OpenRouter, with a message a human can act on."""


class KeyInfo(BaseModel):
    label: str
    limit: float | None
    limit_remaining: float | None
    usage: float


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


def get_key_info(client: httpx.Client) -> KeyInfo:
    try:
        response = client.get("/key")
    except httpx.RequestError as exc:
        raise OpenRouterError(
            f"Could not reach OpenRouter: {type(exc).__name__}: {exc}"
        ) from exc
    body = _check_response(response)
    try:
        return KeyInfo.model_validate(body["data"])
    except (KeyError, ValidationError) as exc:
        raise OpenRouterError(f"Unexpected response from /key: {exc}") from exc
