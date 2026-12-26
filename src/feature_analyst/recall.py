"""Command line: feature-analyst-recall --repo PATH --questions FILE [--index NAME].

Recall@5 is the share of questions whose expected document is among the 5 chunks the
search returns, which are the same 5 the agent sees when it calls search_docs.
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from feature_analyst.doc_index import (
    DEFAULT_INDEX,
    Connection,
    DocIndex,
    DocIndexError,
    DocMatch,
    connect,
    count_chunks,
    find_index,
    list_sections,
    load_database_url,
    repo_key,
    search,
)
from feature_analyst.doc_search import TOP_K, EmbedFn, make_embed_fn
from feature_analyst.openrouter import OpenRouterError, load_api_key, make_client


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    file: str
    section: str


class QuestionSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    commit: str | None = None
    questions: list[Question] = Field(min_length=1)


@dataclass(frozen=True)
class QuestionResult:
    question: str
    file: str
    section: str
    file_rank: int | None
    """Position of the first chunk of the expected file, from 1. None: not found."""
    section_rank: int | None


@dataclass(frozen=True)
class IndexResult:
    index: str
    model: str
    max_chars: int
    overlap: int
    chunks: int
    recall: float
    section_recall: float
    questions: list[QuestionResult]


def in_section(title: str, expected: str) -> bool:
    """A subsection of the expected section also counts."""
    return title == expected or title.startswith(f"{expected} > ")


def score(question: Question, matches: Sequence[DocMatch]) -> QuestionResult:
    file_rank: int | None = None
    section_rank: int | None = None
    for rank, match in enumerate(matches, start=1):
        if match.file != question.file:
            continue
        file_rank = file_rank or rank
        if in_section(match.section, question.section):
            section_rank = section_rank or rank
    return QuestionResult(
        question.question, question.file, question.section, file_rank, section_rank
    )


def check_expected(
    questions: Sequence[Question], sections: set[tuple[str, str]]
) -> None:
    """Fail on an expected section that is not indexed: it could never be found, and
    would be counted as a search failure."""
    missing = [
        f"{q.file}, {q.section!r}"
        for q in questions
        if not any(file == q.file and in_section(s, q.section) for file, s in sections)
    ]
    if missing:
        raise DocIndexError("Expected but not in the index: " + "; ".join(missing))


def evaluate(
    conn: Connection, index: DocIndex, questions: Sequence[Question], embed_fn: EmbedFn
) -> IndexResult:
    check_expected(questions, list_sections(conn, index))
    vectors = embed_fn([q.question for q in questions]).vectors
    results = [
        score(question, search(conn, index, vector, TOP_K))
        for question, vector in zip(questions, vectors, strict=True)
    ]
    return IndexResult(
        index=index.name,
        model=index.model,
        max_chars=index.max_chars,
        overlap=index.overlap,
        chunks=count_chunks(conn, index),
        recall=sum(r.file_rank is not None for r in results) / len(results),
        section_recall=sum(r.section_rank is not None for r in results) / len(results),
        questions=results,
    )


def current_commit(root: Path) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def format_report(results: Sequence[IndexResult]) -> str:
    header = (
        f"{'index':<12} {'max chars':>9} {'overlap':>7} {'chunks':>6} "
        f"{'recall@5':>9} {'section recall@5':>17}"
    )
    lines = [header]
    for r in results:
        lines.append(
            f"{r.index:<12} {r.max_chars:>9} {r.overlap:>7} {r.chunks:>6} "
            f"{r.recall:>9.0%} {r.section_recall:>17.0%}"
        )
    for r in results:
        misses = [q for q in r.questions if q.section_rank is None]
        if misses:
            lines.append(f"\nNot found by {r.index!r}:")
        for q in misses:
            what = "document" if q.file_rank is None else "section"
            lines.append(f"- [{what}] {q.question} ({q.file} § {q.section})")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feature-analyst-recall",
        description="Measure recall@5 of the documentation search.",
    )
    parser.add_argument("--repo", required=True, type=Path, help="Repository folder.")
    parser.add_argument(
        "--questions", required=True, type=Path, help="JSON file with the questions."
    )
    parser.add_argument(
        "--index",
        action="append",
        help=f"Index to measure. Repeat to compare. Default: {DEFAULT_INDEX}.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Where to save the results. Default: results/ next to --questions.",
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    question_set = QuestionSet.model_validate_json(args.questions.read_bytes())
    commit = current_commit(args.repo)
    if question_set.commit and commit != question_set.commit:
        print(
            f"warning: the questions were written for commit {question_set.commit}, "
            f"but the repository is at {commit}",
            file=sys.stderr,
        )
    results: list[IndexResult] = []
    with connect(load_database_url()) as conn, make_client(load_api_key()) as client:
        for name in args.index or [DEFAULT_INDEX]:
            index = find_index(conn, repo_key(args.repo), name)
            if index is None:
                raise DocIndexError(
                    f"No index {name!r} for {args.repo}. Run feature-analyst-ingest."
                )
            embed_fn = make_embed_fn(client, index.model)
            results.append(evaluate(conn, index, question_set.questions, embed_fn))
    print(format_report(results))
    return {
        "source": question_set.source,
        "commit": commit,
        "top_k": TOP_K,
        "indexes": [asdict(result) for result in results],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()
    questions: Path = args.questions
    out: Path = args.out or questions.parent / "results" / questions.name
    try:
        report = run(args)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except ValidationError as exc:
        print(f"error: {questions} has the wrong format: {exc}", file=sys.stderr)
        return 1
    except (OpenRouterError, DocIndexError, psycopg.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
