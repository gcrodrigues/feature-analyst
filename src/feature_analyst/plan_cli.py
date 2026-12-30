"""Command line: feature-analyst-plan --repo PATH "feature request"."""

import argparse
import sys
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import get_args

from dotenv import load_dotenv

from feature_analyst.agent import DEFAULT_MAX_ITERATIONS, AgentError
from feature_analyst.openrouter import (
    DEFAULT_MODEL,
    ChatFn,
    OpenRouterError,
    load_api_key,
    make_client,
)
from feature_analyst.plan_graph import Role
from feature_analyst.planning import run_planning
from feature_analyst.render import render_result
from feature_analyst.session import (
    choose_model,
    ignore_step,
    make_chat_fn,
    print_step,
    search_docs_tools,
)
from feature_analyst.usage import UsageMeter, format_cost

# The planner writes long replies, which arrive only when they are complete.
DEFAULT_TIMEOUT = 180.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feature-analyst-plan",
        description="Write the impact report and the plan of a feature request.",
    )
    parser.add_argument("feature", help="The feature request.")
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
        help=(
            "Maximum model calls of each specialist run. "
            f"Default: {DEFAULT_MAX_ITERATIONS}."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Seconds to wait for each model reply. Default: {DEFAULT_TIMEOUT:.0f}.",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Do not print the steps of the agents."
    )
    return parser


def chat_fns_by_role(meter: UsageMeter, chat_fn: ChatFn) -> Mapping[Role, ChatFn]:
    """One model for every agent for now, but counted separately."""
    return {role: meter.track(role, chat_fn) for role in get_args(Role)}


def format_usage(meter: UsageMeter) -> str:
    lines = [f"{'agent':<16} {'calls':>5} {'tokens in':>10} {'tokens out':>10}   cost"]
    for role, usage in [*meter.by_role.items(), ("total", meter.total())]:
        lines.append(
            f"{role:<16} {usage.model_calls:>5} {usage.prompt_tokens:>10,} "
            f"{usage.completion_tokens:>10,}   {format_cost(usage.cost)}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Exit code: 0 for an approved plan, 1 for an error, 3 for a rejected plan."""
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
    meter = UsageMeter()

    try:
        with (
            make_client(load_api_key(), timeout=args.timeout) as client,
            ExitStack() as resources,
        ):
            result = run_planning(
                root,
                args.feature,
                chat_fns_by_role(meter, make_chat_fn(client, model)),
                search_docs_tools(resources, root, client, meter),
                args.max_iterations,
                ignore_step if args.quiet else print_step,
            )
    except (OpenRouterError, AgentError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if meter.by_role:
            print(f"\n{model}\n{format_usage(meter)}", file=sys.stderr)
        return 1

    print(render_result(result))
    print(f"\n{model} · {result.drafts} drafts", file=sys.stderr)
    print(format_usage(meter), file=sys.stderr)
    return 0 if result.approved else 3
