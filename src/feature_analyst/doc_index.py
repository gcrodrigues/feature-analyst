"""The documentation index: chunks and their embeddings in Postgres with pgvector."""

import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import class_row

from feature_analyst.markdown import Chunk

Connection = psycopg.Connection[Any]

DEFAULT_INDEX = "default"

# `vector` has no dimension on purpose: it lets indexes with different embedding models
# live side by side. There is no HNSW index either, so every search is exact.
SCHEMA = """
CREATE TABLE IF NOT EXISTS doc_indexes (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repo text NOT NULL,
    name text NOT NULL,
    model text NOT NULL,
    max_chars integer NOT NULL,
    overlap integer NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (repo, name)
);
CREATE TABLE IF NOT EXISTS doc_chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    index_id bigint NOT NULL REFERENCES doc_indexes (id) ON DELETE CASCADE,
    file text NOT NULL,
    section text NOT NULL,
    content text NOT NULL,
    embedding vector NOT NULL
);
CREATE INDEX IF NOT EXISTS doc_chunks_index_id ON doc_chunks (index_id);
"""


class DocIndexError(Exception):
    """The documentation index is not configured or does not exist."""


@dataclass(frozen=True)
class IndexSettings:
    """What determines the content of an index, besides the documents."""

    model: str
    max_chars: int
    overlap: int


@dataclass(frozen=True)
class DocIndex:
    id: int
    repo: str
    name: str
    model: str
    max_chars: int
    overlap: int


@dataclass(frozen=True)
class DocMatch:
    file: str
    section: str
    content: str
    distance: float
    """Cosine distance: 0 means same direction, so smaller is more similar."""


def repo_key(root: Path) -> str:
    return str(root.resolve())


def load_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise DocIndexError("DATABASE_URL is not set. See .env.example.")
    return url


@contextmanager
def connect(url: str) -> Generator[Connection]:
    """Open a connection with the pgvector types and the tables ready."""
    # With autocommit, a failed search does not leave a transaction open that would
    # make every later search fail too.
    with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(SCHEMA)
        yield conn


def save_index(
    conn: Connection,
    repo: str,
    name: str,
    settings: IndexSettings,
    chunks: Sequence[Chunk],
    vectors: Sequence[Sequence[float]],
) -> None:
    """Create the index, replacing the one with the same name for the same repository.

    It is a single transaction: if anything fails, the previous index is kept.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    with conn.transaction(), conn.cursor() as cursor:
        cursor.execute(
            "DELETE FROM doc_indexes WHERE repo = %s AND name = %s", (repo, name)
        )
        cursor.execute(
            "INSERT INTO doc_indexes (repo, name, model, max_chars, overlap) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (repo, name, settings.model, settings.max_chars, settings.overlap),
        )
        row = cursor.fetchone()
        assert row is not None  # INSERT ... RETURNING always gives one row
        cursor.executemany(
            "INSERT INTO doc_chunks (index_id, file, section, content, embedding) "
            "VALUES (%s, %s, %s, %s, %s)",
            [
                (row[0], chunk.file, chunk.section, chunk.text, Vector(list(vector)))
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )


def find_index(conn: Connection, repo: str, name: str) -> DocIndex | None:
    with conn.cursor(row_factory=class_row(DocIndex)) as cursor:
        cursor.execute(
            "SELECT id, repo, name, model, max_chars, overlap FROM doc_indexes "
            "WHERE repo = %s AND name = %s",
            (repo, name),
        )
        return cursor.fetchone()


def list_sections(conn: Connection, index: DocIndex) -> set[tuple[str, str]]:
    """Every (file, section) of the index."""
    rows = conn.execute(
        "SELECT DISTINCT file, section FROM doc_chunks WHERE index_id = %s",
        (index.id,),
    )
    return {(file, section) for file, section in rows}


def count_chunks(conn: Connection, index: DocIndex) -> int:
    row = conn.execute(
        "SELECT count(*) FROM doc_chunks WHERE index_id = %s", (index.id,)
    ).fetchone()
    return row[0] if row else 0


def search(
    conn: Connection, index: DocIndex, vector: Sequence[float], limit: int
) -> list[DocMatch]:
    """The chunks closest to `vector`, best first."""
    with conn.cursor(row_factory=class_row(DocMatch)) as cursor:
        cursor.execute(
            "SELECT file, section, content, embedding <=> %s AS distance "
            "FROM doc_chunks WHERE index_id = %s ORDER BY distance, id LIMIT %s",
            (Vector(list(vector)), index.id, limit),
        )
        return cursor.fetchall()
