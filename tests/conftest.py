"""Fixtures shared by the agent tests."""

from pathlib import Path

import pytest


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
