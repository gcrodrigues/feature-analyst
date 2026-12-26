"""Command line: feature-analyst --repo PATH [--thread ID] "question"."""

import argparse
import os
import sqlite3
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import httpx
import psycopg
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

from feature_analyst.agent import (
    DEFAULT_MAX_ITERATIONS,
    AgentError,
    new_thread_id,
    run_agent,
)
from feature_analyst.agent_tools import AgentTool
from feature_analyst.doc_index import DEFAULT_INDEX, connect, find_index, repo_key
from feature_analyst.doc_search import EmbedFn, make_embed_fn, make_search_docs
from feature_analyst.openrouter import (
    DEFAULT_MODEL,
    ChatResult,
    EmbeddingResult,
    Message,
    OpenRouterError,
    add_cost,
    chat,
    load_api_key,
    make_client,
)

# Outside any repository: checkpoints contain the text of the files the agent read.
DEFAULT_DB = Path.home() / ".feature-analyst" / "checkpoints.sqlite"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feature-analyst",
        description="Answer a question about a repository, citing the files used.",
    )
    parser.add_argument("question", help="The question to answer.")
    parser.add_argument(
        "--repo", required=True, type=Path, help="Folder of the repository to analyze."
    )
    parser.add_argument(
        "--thread",
        metavar="ID",
        default=None,
        help="Continue the saved conversation with this id. Default: start a new one.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help=f"SQLite file where conversations are saved. Default: {DEFAULT_DB}.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"OpenRouter model id. Default: $OPENROUTER_MODEL or {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help=f"Maximum model calls. Default: {DEFAULT_MAX_ITERATIONS}.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for each model reply. Default: 60.",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Do not print the agent's steps."
    )
    return parser


@dataclass
class Spending:
    """What was spent so far, updated after each reply.

    A failed run has no result to read the cost from, so it is also counted here.
    """

    model_calls: int = 0
    failed_calls: int = 0
    cost: float | None = None

    def summary(self) -> str:
        text = f"{self.model_calls} model calls · cost {format_cost(self.cost)}"
        if self.failed_calls:
            # A request that got no reply may still have been charged.
            text += f" · {self.failed_calls} failed request, cost not reported"
        return text


def format_cost(cost: float | None) -> str:
    return f"${cost:.4f}" if cost is not None else "unknown"


def _search_docs_tools(
    resources: ExitStack, root: Path, client: httpx.Client, spending: Spending
) -> list[AgentTool]:
    """search_docs, if this repository has a documentation index.

    Without one the agent still works on the code, so this is never an error. The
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
    return [make_search_docs(conn, index, _counting(embed_fn, spending))]


def _counting(embed_fn: EmbedFn, spending: Spending) -> EmbedFn:
    def counted(texts: list[str]) -> EmbeddingResult:
        result = embed_fn(texts)
        spending.cost = add_cost(spending.cost, result.cost)
        return result

    return counted


def _print_step(line: str) -> None:
    print(line, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()

    root: Path = args.repo
    if not root.is_dir():
        print(f"error: --repo is not a folder: {root}", file=sys.stderr)
        return 2
    if args.max_iterations < 1:
        print("error: --max-iterations must be at least 1", file=sys.stderr)
        return 2
    model: str = args.model or os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL
    thread_id: str = args.thread or new_thread_id()
    spending = Spending()

    try:
        api_key = load_api_key()
        args.db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (
            make_client(api_key, timeout=args.timeout) as client,
            SqliteSaver.from_conn_string(str(args.db)) as checkpointer,
            ExitStack() as resources,
        ):
            # Printed before running, so the id is known even if the run fails.
            print(f"conversation {thread_id}", file=sys.stderr)

            def chat_fn(messages: list[Message], tools: list[Message]) -> ChatResult:
                try:
                    reply = chat(client, model, messages, tools)
                except OpenRouterError:
                    spending.failed_calls += 1
                    raise
                spending.model_calls += 1
                if reply.usage:
                    spending.cost = add_cost(spending.cost, reply.usage.cost)
                return reply

            result = run_agent(
                root,
                args.question,
                chat_fn=chat_fn,
                max_iterations=args.max_iterations,
                log=_ignore_step if args.quiet else _print_step,
                checkpointer=checkpointer,
                thread_id=thread_id,
                resume=args.thread is not None,
                extra_tools=_search_docs_tools(resources, root, client, spending),
            )
    except (OpenRouterError, AgentError, sqlite3.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if spending.model_calls or spending.failed_calls:
            print(f"{model} · {spending.summary()}", file=sys.stderr)
        return 1

    print(result.answer.answer)
    if result.answer.cited_files:
        print("\nFiles:")
        for path in result.answer.cited_files:
            print(f"- {path}")
    if result.answer.cited_sections:
        print("\nDocumentation:")
        for citation in result.answer.cited_sections:
            print(f"- {citation.file} § {citation.section}")

    print(
        f"\n{model} · {result.model_calls} model calls · "
        f"{result.tool_calls} tool calls · cost {format_cost(result.cost)}\n"
        f"To continue: --thread {thread_id}",
        file=sys.stderr,
    )
    return 0


def _ignore_step(_: str) -> None:
    pass
