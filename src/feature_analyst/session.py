"""What the commands need to reach the outside: the model and the documentation index."""

import os
import sys
from contextlib import ExitStack
from pathlib import Path

import httpx
import psycopg

from feature_analyst.agent_tools import AgentTool
from feature_analyst.doc_index import DEFAULT_INDEX, connect, find_index, repo_key
from feature_analyst.doc_search import make_embed_fn, make_search_docs
from feature_analyst.openrouter import (
    DEFAULT_MODEL,
    ChatFn,
    ChatResult,
    EmbeddingResult,
    Message,
    chat,
)
from feature_analyst.usage import UsageMeter


def print_step(line: str) -> None:
    print(line, file=sys.stderr)


def ignore_step(_: str) -> None:
    pass


def choose_model(option: str | None) -> str:
    return option or os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL


def make_chat_fn(client: httpx.Client, model: str) -> ChatFn:
    def chat_fn(messages: list[Message], tools: list[Message]) -> ChatResult:
        return chat(client, model, messages, tools)

    return chat_fn


def search_docs_tools(
    resources: ExitStack, root: Path, client: httpx.Client, meter: UsageMeter
) -> list[AgentTool]:
    """search_docs, if this repository has a documentation index.

    Without one the agents still work on the code, so this is never an error. The
    connection is closed together with `resources`.
    """
    url = os.getenv("DATABASE_URL")
    if not url:
        return []
    try:
        conn = resources.enter_context(connect(url))
        index = find_index(conn, repo_key(root), DEFAULT_INDEX)
    except psycopg.Error as exc:
        print(f"search_docs is off: {exc}", file=sys.stderr)
        return []
    if index is None:
        print(
            "search_docs is off: this repository has no documentation index "
            "(create it with feature-analyst-ingest)",
            file=sys.stderr,
        )
        return []
    embed_fn = make_embed_fn(client, index.model)

    def counted(texts: list[str]) -> EmbeddingResult:
        result = embed_fn(texts)
        meter.record_embedding(result)
        return result

    return [make_search_docs(conn, index, counted)]
