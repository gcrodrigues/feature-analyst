"""Ingestion, search and recall against a real Postgres with pgvector.

Skipped unless TEST_DATABASE_URL is set.
"""

import json
from pathlib import Path

import psycopg
import pytest

from feature_analyst.doc_index import (
    Connection,
    DocIndex,
    DocIndexError,
    IndexSettings,
    count_chunks,
    find_index,
    list_sections,
    repo_key,
    save_index,
    search,
)
from feature_analyst.doc_search import make_search_docs
from feature_analyst.ingest import ingest
from feature_analyst.markdown import Chunk
from feature_analyst.recall import Question, evaluate
from feature_analyst.tools import ToolError
from tests.fake_embeddings import fake_embed, fake_vector

SETTINGS = IndexSettings("fake/embedding", 500, 50)
RESET = "Auth > Password reset"


def indexed(db: Connection, repo: Path, name: str = "default") -> DocIndex:
    ingest(db, repo, "docs", name, SETTINGS, fake_embed)
    index = find_index(db, repo_key(repo), name)
    assert index is not None
    return index


def test_ingest_stores_every_section_with_its_settings(
    db: Connection, docs_repo: Path
) -> None:
    report = ingest(db, docs_repo, "docs", "default", SETTINGS, fake_embed)

    index = find_index(db, repo_key(docs_repo), "default")
    assert index is not None
    assert (index.model, index.max_chars, index.overlap) == ("fake/embedding", 500, 50)
    assert (report.files, report.sections, report.chunks) == (2, 3, 3)
    assert report.cost == pytest.approx(0.0001)
    assert list_sections(db, index) == {
        ("docs/auth.md", "Auth"),
        ("docs/auth.md", RESET),
        ("docs/deploy.md", "Deploy"),
    }


def test_ingesting_again_replaces_the_index(db: Connection, docs_repo: Path) -> None:
    indexed(db, docs_repo)
    (docs_repo / "docs" / "deploy.md").unlink()

    index = indexed(db, docs_repo)

    assert count_chunks(db, index) == 2


def test_a_failed_save_keeps_the_previous_index(
    db: Connection, docs_repo: Path
) -> None:
    index = indexed(db, docs_repo)
    chunks = [Chunk("a.md", "A", "ok"), Chunk("a.md", "A", "a \x00 byte")]

    with pytest.raises((psycopg.Error, ValueError)):
        save_index(db, repo_key(docs_repo), "default", SETTINGS, chunks, [[1.0], [1.0]])

    assert find_index(db, repo_key(docs_repo), "default") == index


def test_ingesting_a_folder_without_documents_fails(
    db: Connection, docs_repo: Path
) -> None:
    with pytest.raises(DocIndexError, match="No Markdown"):
        ingest(db, docs_repo, "src", "default", SETTINGS, fake_embed)


def test_search_returns_the_closest_chunk_first(
    db: Connection, docs_repo: Path
) -> None:
    index = indexed(db, docs_repo)

    matches = search(db, index, fake_vector("password reset link expires"), 2)

    assert len(matches) == 2
    assert (matches[0].file, matches[0].section) == ("docs/auth.md", RESET)
    assert matches[0].distance < matches[1].distance


def test_search_only_sees_its_own_index(db: Connection, docs_repo: Path) -> None:
    index = indexed(db, docs_repo)
    indexed(db, docs_repo, "small")

    assert len(search(db, index, fake_vector("auth"), 50)) == 3


def test_the_tool_returns_text_sections_and_cost(
    db: Connection, docs_repo: Path
) -> None:
    tool = make_search_docs(db, indexed(db, docs_repo), fake_embed)

    output = tool.run(docs_repo, tool.args_model(query="password reset link expires"))

    assert f"[1] file: docs/auth.md\nsection: {RESET}\n\nA reset link" in output.text
    assert output.sections[0] == ("docs/auth.md", RESET)
    assert output.files == ()
    assert output.cost == pytest.approx(0.0001)


def test_a_vector_of_another_size_is_a_tool_error(
    db: Connection, docs_repo: Path
) -> None:
    index = indexed(db, docs_repo)

    def other_model(texts: list[str]):
        return fake_embed(texts).model_copy(update={"vectors": [[1.0, 2.0]]})

    tool = make_search_docs(db, index, other_model)

    with pytest.raises(ToolError, match="documentation search failed"):
        tool.run(docs_repo, tool.args_model(query="q"))


def test_recall_counts_documents_and_sections(db: Connection, docs_repo: Path) -> None:
    index = indexed(db, docs_repo)
    question = Question(
        question="password reset link expires", file="docs/auth.md", section=RESET
    )

    result = evaluate(db, index, [question], fake_embed)

    assert (result.recall, result.section_recall, result.chunks) == (1.0, 1.0, 3)
    assert result.questions[0].file_rank == 1
    assert json.dumps(result.questions[0].question)
