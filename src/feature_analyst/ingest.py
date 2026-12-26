"""Command line: feature-analyst-ingest --repo PATH [--docs FOLDER]."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from feature_analyst.doc_index import (
    DEFAULT_INDEX,
    Connection,
    DocIndexError,
    IndexSettings,
    connect,
    load_database_url,
    repo_key,
    save_index,
)
from feature_analyst.doc_search import EmbedFn, make_embed_fn
from feature_analyst.markdown import Chunk, chunk_document
from feature_analyst.openrouter import (
    DEFAULT_EMBEDDING_MODEL,
    OpenRouterError,
    load_api_key,
    make_client,
)
from feature_analyst.tools import ToolError, list_files, resolve_in_root

DEFAULT_MAX_CHARS = 1600
DEFAULT_OVERLAP = 200
MARKDOWN_SUFFIXES = {".md", ".markdown"}


@dataclass(frozen=True)
class IngestReport:
    files: int
    sections: int
    chunks: int
    tokens: int
    cost: float | None


def collect_chunks(root: Path, docs: str, settings: IndexSettings) -> list[Chunk]:
    """The chunks of every Markdown file under `docs`, a folder relative to `root`."""
    chunks: list[Chunk] = []
    # list_files applies the same limits the agent has: nothing outside the root, in
    # node_modules or in .env files.
    for file in list_files(root, docs, max_entries=sys.maxsize):
        if Path(file).suffix.lower() not in MARKDOWN_SUFFIXES:
            continue
        try:
            text = resolve_in_root(root, file).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"skipped, not UTF-8 text: {file}", file=sys.stderr)
            continue
        chunks.extend(chunk_document(file, text, settings.max_chars, settings.overlap))
    return chunks


def ingest(
    conn: Connection,
    root: Path,
    docs: str,
    name: str,
    settings: IndexSettings,
    embed_fn: EmbedFn,
) -> IngestReport:
    chunks = collect_chunks(root, docs, settings)
    if not chunks:
        raise DocIndexError(f"No Markdown documents with text under {root / docs}.")
    embedded = embed_fn([chunk.text_to_embed() for chunk in chunks])
    save_index(conn, repo_key(root), name, settings, chunks, embedded.vectors)
    return IngestReport(
        files=len({chunk.file for chunk in chunks}),
        sections=len({(chunk.file, chunk.section) for chunk in chunks}),
        chunks=len(chunks),
        tokens=embedded.tokens,
        cost=embedded.cost,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feature-analyst-ingest",
        description="Index the Markdown documentation of a repository.",
    )
    parser.add_argument("--repo", required=True, type=Path, help="Repository folder.")
    parser.add_argument(
        "--docs",
        default=".",
        help="Folder with the documents, relative to --repo. Default: all of it.",
    )
    parser.add_argument(
        "--index",
        default=DEFAULT_INDEX,
        help=f"Name of the index. The agent uses {DEFAULT_INDEX!r}, the default.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"Largest chunk, in characters. Default: {DEFAULT_MAX_CHARS}.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help="Characters repeated between chunks of the same section. "
        f"Default: {DEFAULT_OVERLAP}.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"Embedding model on OpenRouter. Default: {DEFAULT_EMBEDDING_MODEL}.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()
    root: Path = args.repo
    if not root.is_dir():
        print(f"error: --repo is not a folder: {root}", file=sys.stderr)
        return 2
    if args.overlap < 0 or args.overlap * 2 >= args.max_chars:
        print("error: --overlap must be less than half of --max-chars", file=sys.stderr)
        return 2
    settings = IndexSettings(args.model, args.max_chars, args.overlap)

    try:
        api_key = load_api_key()
        with connect(load_database_url()) as conn, make_client(api_key) as client:
            embed_fn = make_embed_fn(client, settings.model)
            report = ingest(conn, root, args.docs, args.index, settings, embed_fn)
    except (OpenRouterError, DocIndexError, ToolError, psycopg.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    cost = f"${report.cost:.4f}" if report.cost is not None else "unknown"
    print(
        f"index {args.index!r}: {report.files} files, {report.sections} sections, "
        f"{report.chunks} chunks · {report.tokens} tokens · cost {cost}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
