"""A valid plan for `sample_repo`, to be changed by each test."""

from typing import Any

from feature_analyst.contracts import FeaturePlan


def plan_data(**changes: Any) -> dict[str, Any]:
    return {
        "summary": "Limit the login attempts.",
        "impact": [
            {
                "file": "src/auth.py",
                "action": "modify",
                "reason": "login has to count the attempts",
                "evidence": [1],
            },
            {
                "file": "tests/test_auth.py",
                "action": "create",
                "reason": "cover the limit",
                "evidence": [],
            },
        ],
        "risks": ["A shared address blocks other users."],
        "steps": [
            {"description": "Count attempts in login.", "files": ["src/auth.py"]},
            {"description": "Test the limit.", "files": ["tests/test_auth.py"]},
        ],
        "open_questions": [],
        **changes,
    }


def impact(file: str, action: str = "modify", evidence: tuple[int, ...] = (1,)) -> Any:
    return {
        "file": file,
        "action": action,
        "reason": "because",
        "evidence": list(evidence),
    }


def one_file_plan(item: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """A plan whose only file is `item`, consistent with its steps."""
    steps = [{"description": "Do it.", "files": [item["file"]]}]
    return plan_data(**{"impact": [item], "steps": steps, **changes})


def make_plan(data: dict[str, Any]) -> FeaturePlan:
    return FeaturePlan.model_validate(data)
