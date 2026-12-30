"""A specialist cannot report something that is not in the repository."""

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from feature_analyst.answer import InvalidAnswerError
from feature_analyst.contracts import SpecialistReport
from feature_analyst.findings import parse_report

LOGIN = {
    "file": "src/auth.py",
    "excerpt": "return check_password(user)",
    "reason": "login delegates to check_password",
}
SECTIONS = {"docs/auth.md": ["Auth > Password reset"]}


def parse(root: Path, *findings: Mapping[str, object]) -> SpecialistReport:
    arguments = json.dumps({"findings": findings})
    return parse_report(root, arguments, ["src/auth.py"], SECTIONS)


def test_a_finding_that_was_read_is_accepted(sample_repo: Path) -> None:
    report = parse(sample_repo, {**LOGIN, "file": "./src/auth.py"})

    assert report.findings[0].file == "src/auth.py"


def test_spacing_of_the_excerpt_does_not_matter(sample_repo: Path) -> None:
    excerpt = "def login(user):\n        return   check_password(user)"

    assert parse(sample_repo, {**LOGIN, "excerpt": excerpt})


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"file": "src/nope.py"}, "no such file"),
        ({"file": "../outside.txt"}, "outside the target folder"),
        ({"file": "src/main.py"}, "have not read"),
        ({"excerpt": "return verify_token(user)"}, "excerpt is not in the file"),
        ({"excerpt": ""}, "wrong format"),
        ({"file": "docs/auth.md"}, "give its section"),
        ({"file": "docs/auth.md", "section": "Invented"}, "did not return"),
    ],
)
def test_a_finding_without_support_is_rejected(
    docs_repo: Path, change: dict[str, object], error: str
) -> None:
    with pytest.raises(InvalidAnswerError, match=error):
        parse(docs_repo, {**LOGIN, **change})


def test_a_documentation_finding_keeps_its_section(docs_repo: Path) -> None:
    finding = {
        "file": "docs/auth.md",
        "section": "auth > password reset",
        "excerpt": "expires after thirty minutes",
        "reason": "reset links expire",
    }

    assert parse(docs_repo, finding).findings[0].section == "Auth > Password reset"


def test_all_the_wrong_findings_are_reported_at_once(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError) as error:
        parse(
            sample_repo,
            {**LOGIN, "file": "a.py"},
            LOGIN,
            {**LOGIN, "file": "b.py"},
        )

    assert "a.py" in str(error.value)
    assert "b.py" in str(error.value)


def test_finding_nothing_has_to_be_said(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match="what was not found"):
        parse(sample_repo)

    report = parse_report(
        sample_repo, '{"findings": [], "not_found": ["the cache"]}', [], {}
    )
    assert report.not_found == ["the cache"]
