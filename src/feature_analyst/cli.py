"""Command line: feature-analyst --repo PATH "question"."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from feature_analyst.agent import DEFAULT_MAX_ITERATIONS, AgentError, run_agent
from feature_analyst.openrouter import (
    DEFAULT_MODEL,
    ChatResult,
    Message,
    OpenRouterError,
    chat,
    load_api_key,
    make_client,
)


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

    try:
        api_key = load_api_key()
        with make_client(api_key, timeout=args.timeout) as client:

            def chat_fn(messages: list[Message], tools: list[Message]) -> ChatResult:
                return chat(client, model, messages, tools)

            result = run_agent(
                root,
                args.question,
                chat_fn=chat_fn,
                max_iterations=args.max_iterations,
                log=_ignore_step if args.quiet else _print_step,
            )
    except (OpenRouterError, AgentError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(result.answer.answer)
    print("\nFiles:")
    for path in result.answer.cited_files:
        print(f"- {path}")

    cost = f"${result.cost:.4f}" if result.cost is not None else "unknown"
    print(
        f"\n{model} · {result.model_calls} model calls · "
        f"{result.tool_calls} tool calls · cost {cost}",
        file=sys.stderr,
    )
    return 0


def _ignore_step(_: str) -> None:
    pass
