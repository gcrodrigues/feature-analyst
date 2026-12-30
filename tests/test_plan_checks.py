"""The layer of the critic that needs no model."""

from pathlib import Path

import pytest

from feature_analyst.plan_checks import check_plan, paths_in_text
from tests.plans import impact, make_plan, one_file_plan, plan_data


def test_a_consistent_plan_has_no_problems(sample_repo: Path) -> None:
    assert check_plan(sample_repo, make_plan(plan_data()), findings=1) == []


@pytest.mark.parametrize("action", ["modify", "delete"])
def test_changing_a_file_that_does_not_exist_is_a_problem(
    sample_repo: Path, action: str
) -> None:
    plan = make_plan(one_file_plan(impact("src/session.py", action)))

    problems = check_plan(sample_repo, plan, findings=1)

    assert len(problems) == 1
    assert "src/session.py does not exist" in problems[0]


@pytest.mark.parametrize(
    ("item", "error"),
    [
        (impact("src/auth.py", "create"), "already exists"),
        (impact("src"), "src does not exist"),
        (impact("../outside.txt"), "outside the repository"),
        (impact("src/auth.py", evidence=()), "no finding that supports it"),
        (impact("src/auth.py", evidence=(0, 1, 2)), "do not exist: [0, 2]"),
    ],
)
def test_problems_of_an_impact_item(
    sample_repo: Path, item: dict[str, object], error: str
) -> None:
    problems = check_plan(sample_repo, make_plan(one_file_plan(item)), findings=1)

    assert error in problems[0]


def test_steps_and_impact_must_have_the_same_files(sample_repo: Path) -> None:
    steps = [{"description": "Edit main.", "files": ["src/main.py"]}]
    plan = make_plan(one_file_plan(impact("src/auth.py"), steps=steps))

    assert check_plan(sample_repo, plan, findings=1) == [
        "step 1: src/main.py is not in the impact list",
        "impact: src/auth.py is not in any step",
    ]


def test_two_spellings_of_a_path_are_the_same_file(sample_repo: Path) -> None:
    steps = [{"description": "Edit it.", "files": ["./src/auth.py"]}]
    plan = make_plan(one_file_plan(impact("src/../src/auth.py"), steps=steps))

    assert check_plan(sample_repo, plan, findings=1) == []


def test_a_missing_file_named_only_in_the_text_is_a_problem(
    sample_repo: Path,
) -> None:
    item = impact("src/auth.py")
    plan = make_plan(one_file_plan(item, risks=["`src/cache.py` may be stale."]))

    problems = check_plan(sample_repo, plan, findings=1)

    assert len(problems) == 1
    assert "src/cache.py is mentioned but does not exist" in problems[0]


@pytest.mark.parametrize(
    ("text", "paths"),
    [
        ("Change `src/auth.py`, then src/main.py.", ["src/auth.py", "src/main.py"]),
        ("See src/auth.py:12 and src/nope.py", ["src/auth.py", "src/nope.py"]),
        ("README.md is at the root", ["README.md"]),
        ("Node.js and auth.py have no folder", []),
        ("https://example.com/docs/guide.md", []),
        ("require('./auth.py') or '../lib/x.js'", []),
        ("and/or, 1.5/2, v5.12.10, application/json", []),
        ("src/auth.py twice: src/auth.py", ["src/auth.py"]),
    ],
)
def test_paths_in_text(sample_repo: Path, text: str, paths: list[str]) -> None:
    assert paths_in_text(sample_repo, text) == paths
