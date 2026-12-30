"""Command line: feature-analyst --repo PATH [--thread ID] "question"."""

import argparse
import sqlite3
import sys
from contextlib import ExitStack
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

from feature_analyst.agent import (
    DEFAULT_MAX_ITERATIONS,
    AgentError,
    new_thread_id,
    run_agent,
)
from feature_analyst.openrouter import (
    DEFAULT_MODEL,
    OpenRouterError,
    load_api_key,
    make_client,
)
from feature_analyst.session import (
    choose_model,
    ignore_step,
    make_chat_fn,
    print_step,
    search_docs_tools,
)
from feature_analyst.usage import UsageMeter, format_cost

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
    model = choose_model(args.model)
    thread_id: str = args.thread or new_thread_id()
    meter = UsageMeter()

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

            result = run_agent(
                root,
                args.question,
                chat_fn=meter.track("agent", make_chat_fn(client, model)),
                max_iterations=args.max_iterations,
                log=ignore_step if args.quiet else print_step,
                checkpointer=checkpointer,
                thread_id=thread_id,
                resume=args.thread is not None,
                extra_tools=search_docs_tools(resources, root, client, meter),
            )
    except (OpenRouterError, AgentError, sqlite3.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if meter.by_role:
            print(f"{model} · {meter.total().summary()}", file=sys.stderr)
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
