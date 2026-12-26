"""Fixtures shared by the agent tests."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from feature_analyst.doc_index import Connection, connect


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """A tiny repository for the dispatcher, answer and agent tests."""
    root = tmp_path / "sample"
    (root / "src").mkdir(parents=True)
    (root / "src" / "auth.py").write_text(
        "def login(user):\n    return check_password(user)\n", encoding="utf-8"
    )
    (root / "src" / "main.py").write_text(
        "from auth import login\n\nlogin('ana')\n", encoding="utf-8"
    )
    (root / "README.md").write_text("# Sample\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("outside\n", encoding="utf-8")
    return root


@pytest.fixture
def docs_repo(sample_repo: Path) -> Path:
    """`sample_repo` with two documents."""
    docs = sample_repo / "docs"
    docs.mkdir()
    (docs / "auth.md").write_text(
        "# Auth\n\nHow users sign in.\n\n## Password reset\n\n"
        "A reset link expires after thirty minutes.\n",
        encoding="utf-8",
    )
    (docs / "deploy.md").write_text(
        "# Deploy\n\nPush to main and the pipeline publishes the image.\n",
        encoding="utf-8",
    )
    return sample_repo


@pytest.fixture
def db_url() -> str:
    """A Postgres with pgvector. The tests only touch rows of their own repository."""
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    return url


@pytest.fixture
def db(db_url: str) -> Iterator[Connection]:
    with connect(db_url) as conn:
        conn.execute("BEGIN")
        yield conn
        conn.execute("ROLLBACK")
