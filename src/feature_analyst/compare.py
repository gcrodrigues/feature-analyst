"""Command line: the same feature request on the single agent and on the planning system.

    feature-analyst-compare --repo PATH --case FILE [--runs N]

It measures tokens, cost, time, and which of the expected files each result names.
Whether the plan is good still has to be read by someone: the texts are saved too.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from feature_analyst.agent import AgentError, run_agent
from feature_analyst.agent_tools import AgentTool
from feature_analyst.doc_index import DocIndexError
from feature_analyst.openrouter import (
    DEFAULT_MODEL,
    ChatFn,
    OpenRouterError,
    load_api_key,
    make_client,
)
from feature_analyst.plan_checks import paths_in_text
from feature_analyst.plan_cli import DEFAULT_TIMEOUT, chat_fns_by_role
from feature_analyst.planning import PlanResult, run_planning
from feature_analyst.recall import current_commit
from feature_analyst.render import render_plan, render_result
from feature_analyst.session import (
    choose_model,
    make_chat_fn,
    print_step,
    search_docs_tools,
)
from feature_analyst.specialists import CLOSING_CALLS
from feature_analyst.usage import UsageMeter, format_cost

LogFn = Callable[[str], None]

System = Literal["single agent", "multi-agent"]

# A feature takes more investigation than a question. The limit is the same for the
# single agent and for each specialist.
DEFAULT_LIMIT = 30

SINGLE_AGENT_QUESTION = """\
Write an impact report and an implementation plan for the feature request below. Do \
not write the code.
- Impact report: every file that has to be changed or created, and why, including \
types, tests and documentation. Then the risks.
- Plan: the steps in order, naming the files of each one.
- Open questions: what you could not confirm.
Write file paths in full, from the repository root.

Feature request:
"""


class ExpectedFile(BaseModel):
    file: str
    reason: str


class Case(BaseModel):
    source: str
    commit: str
    feature: str
    expected_files: list[ExpectedFile] = Field(min_length=1)
    key_facts: list[str] = []
    """For whoever reads the plans. Not checked by code."""


@dataclass(frozen=True)
class RunRecord:
    system: System
    run: int
    error: str | None
    seconds: float
    model_calls: int
    prompt_tokens: int
    completion_tokens: int
    cost: float | None
    expected_found: list[str]
    expected_missing: list[str]
    missing_paths: list[str]
    """Paths the text names that are not in the repository. Files the plan creates are
    here too, for both systems."""
    by_role: dict[str, dict[str, Any]]
    details: dict[str, Any]
    output: str
    steps: list[str]
    """What was printed during the run, to see why it went well or badly."""


def measure(
    system: System,
    run: int,
    root: Path,
    case: Case,
    work: Callable[[UsageMeter, LogFn], tuple[str, str, dict[str, Any]]],
) -> RunRecord:
    """Run `work` once. It returns (text to score, text to save, details)."""
    meter = UsageMeter()
    steps: list[str] = []

    def log(line: str) -> None:
        steps.append(line)
        print_step(line)

    scored, output, details, error = "", "", {}, None
    started = time.monotonic()
    try:
        scored, output, details = work(meter, log)
    except (AgentError, OpenRouterError) as exc:
        # A failure is a result too, and it was paid for.
        error = f"{type(exc).__name__}: {exc}"
    seconds = time.monotonic() - started
    named = set(paths_in_text(root, scored))
    expected = [item.file for item in case.expected_files]
    total = meter.total()
    return RunRecord(
        system=system,
        run=run,
        error=error,
        seconds=round(seconds, 1),
        model_calls=total.model_calls,
        prompt_tokens=total.prompt_tokens,
        completion_tokens=total.completion_tokens,
        cost=total.cost,
        expected_found=[file for file in expected if file in named],
        expected_missing=[file for file in expected if file not in named],
        missing_paths=sorted(p for p in named if not (root / p).exists()),
        by_role={role: asdict(usage) for role, usage in meter.by_role.items()},
        details=details,
        output=output,
        steps=steps,
    )


def _plan_details(result: PlanResult) -> dict[str, Any]:
    return {
        "approved": result.approved,
        "problems": result.problems,
        "drafts": result.drafts,
        "requests": [r.model_dump() for r in result.requests],
        "findings": [f.model_dump() for f in result.findings],
        "not_found": result.not_found,
    }


def run_single(
    root: Path,
    case: Case,
    chat_fn: ChatFn,
    tools: list[AgentTool],
    limit: int,
    log: LogFn,
) -> tuple[str, str, dict[str, Any]]:
    question = SINGLE_AGENT_QUESTION + case.feature
    result = run_agent(
        root,
        question,
        chat_fn,
        limit,
        log,
        extra_tools=tools,
        # The specialists have this too. Without it, the single agent can spend all its
        # calls investigating, and the comparison would measure that and not the design.
        closing_calls=min(CLOSING_CALLS, limit - 1),
    )
    text = result.answer.answer
    # Only the text is scored: cited files are what it read, not what has to change.
    return text, text, {"citations": result.answer.model_dump(exclude={"answer"})}


def format_table(records: list[RunRecord], expected: int) -> str:
    header = (
        f"{'system':<13} {'run':>3} {'expected':>8} {'calls':>5} {'tokens in':>10} "
        f"{'tokens out':>10} {'cost':>8} {'time':>6}  result"
    )
    lines = [header]
    for r in records:
        if r.error:
            outcome = r.error
        elif r.system == "multi-agent":
            verdict = "approved" if r.details["approved"] else "rejected"
            outcome = f"{verdict}, {r.details['drafts']} drafts"
        else:
            outcome = "answered"
        lines.append(
            f"{r.system:<13} {r.run:>3} {f'{len(r.expected_found)}/{expected}':>8} "
            f"{r.model_calls:>5} {r.prompt_tokens:>10,} {r.completion_tokens:>10,} "
            f"{format_cost(r.cost):>8} {r.seconds:>5.0f}s  {outcome}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feature-analyst-compare",
        description="Compare the single agent with the planning system.",
    )
    parser.add_argument("--repo", required=True, type=Path, help="Repository folder.")
    parser.add_argument(
        "--case", required=True, type=Path, help="JSON file with the feature request."
    )
    parser.add_argument(
        "--runs", type=int, default=3, help="Runs of each system. Default: 3."
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"OpenRouter model id. Default: $OPENROUTER_MODEL or {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_LIMIT,
        help=(
            "Maximum model calls of the single agent and of each specialist run. "
            f"Default: {DEFAULT_LIMIT}."
        ),
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        "--out",
        type=Path,
        help="Where to save the results. Default: results/ next to --case.",
    )
    return parser


def compare(args: argparse.Namespace, case: Case, out: Path) -> list[RunRecord]:
    root: Path = args.repo
    model = choose_model(args.model)
    commit = current_commit(root)
    if commit != case.commit:
        print(
            f"warning: the case was written for commit {case.commit}, "
            f"but the repository is at {commit}",
            file=sys.stderr,
        )
    records: list[RunRecord] = []
    with (
        make_client(load_api_key(), timeout=args.timeout) as client,
        ExitStack() as resources,
    ):
        chat_fn = make_chat_fn(client, model)

        def tools_for(meter: UsageMeter) -> list[AgentTool]:
            return search_docs_tools(resources, root, client, meter)

        def single(meter: UsageMeter, log: LogFn) -> tuple[str, str, dict[str, Any]]:
            tracked = meter.track("single agent", chat_fn)
            return run_single(
                root, case, tracked, tools_for(meter), args.max_iterations, log
            )

        def multi(meter: UsageMeter, log: LogFn) -> tuple[str, str, dict[str, Any]]:
            result = run_planning(
                root,
                case.feature,
                chat_fns_by_role(meter, chat_fn),
                tools_for(meter),
                args.max_iterations,
                log,
            )
            return (
                render_plan(result.plan),
                render_result(result),
                _plan_details(result),
            )

        # Without the documentation one of the two specialists is missing, and the
        # result would look like a comparison without being the intended one.
        if not tools_for(UsageMeter()):
            raise DocIndexError("The comparison needs search_docs. Check DATABASE_URL.")

        systems: list[tuple[System, Any]] = [
            ("single agent", single),
            ("multi-agent", multi),
        ]
        for run in range(1, args.runs + 1):
            for system, work in systems:
                print(f"\n=== {system}, run {run} of {args.runs} ===", file=sys.stderr)
                records.append(measure(system, run, root, case, work))
                # Saved after every run: a crash does not lose what was already paid.
                report = {
                    "source": case.source,
                    "commit": commit,
                    "model": model,
                    "max_iterations": args.max_iterations,
                    "feature": case.feature,
                    "runs": [asdict(record) for record in records],
                }
                out.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
    return records


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()
    if not args.repo.is_dir():
        print(f"error: --repo is not a folder: {args.repo}", file=sys.stderr)
        return 2
    if args.runs < 1 or args.max_iterations < 1:
        print("error: --runs and --max-iterations must be at least 1", file=sys.stderr)
        return 2
    case_file: Path = args.case
    out: Path = args.out or case_file.parent / "results" / case_file.name
    try:
        case = Case.model_validate_json(case_file.read_bytes())
        out.parent.mkdir(parents=True, exist_ok=True)
        records = compare(args, case, out)
    except ValidationError as exc:
        print(f"error: {case_file} has the wrong format: {exc}", file=sys.stderr)
        return 1
    except (OpenRouterError, DocIndexError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("\n" + format_table(records, len(case.expected_files)))
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
