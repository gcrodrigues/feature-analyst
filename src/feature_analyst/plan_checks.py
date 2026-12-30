"""The first layer of the critic: what code can verify about a plan, without a model."""

import re
from pathlib import Path

from feature_analyst.agent_tools import normalize_path
from feature_analyst.contracts import FeaturePlan
from feature_analyst.tools import PathOutsideRootError, resolve_in_root

_EXTENSIONS = (
    "cjs|mjs|js|jsx|cts|mts|ts|tsx|vue|py|go|rs|java|kt|rb|php|cs|sql|sh|"
    "md|mdx|json|yaml|yml|toml|css|scss|html"
)
# The characters before and after keep out URLs and pieces of longer names.
_PATH = re.compile(rf"(?<![\w@./:-])[\w@.-]+(?:/[\w@.-]+)*\.(?:{_EXTENSIONS})(?![\w/])")


def _is_file(root: Path, path: str) -> bool:
    try:
        return resolve_in_root(root, path).is_file()
    except PathOutsideRootError:
        return False


def paths_in_text(root: Path, text: str) -> list[str]:
    """The file paths written in `text`, once each.

    A name without a folder, such as "Node.js" or "route.js", only counts if there is
    such a file at the root. Relative imports ("./symbols.js") are left out: they are
    relative to another file, not to the root.
    """
    found: dict[str, None] = {}
    for match in _PATH.finditer(text):
        path = match[0]
        if path.startswith("."):
            is_path = _is_file(root, path)
        else:
            is_path = "/" in path or _is_file(root, path)
        if is_path:
            found[path] = None
    return list(found)


def _prose(plan: FeaturePlan) -> str:
    return "\n".join(
        [
            plan.summary,
            *(item.reason for item in plan.impact),
            *plan.risks,
            *(step.description for step in plan.steps),
            *plan.open_questions,
        ]
    )


def check_plan(root: Path, plan: FeaturePlan, findings: int) -> list[str]:
    """Every problem found, each one written so the planner can fix it.

    `findings` is how many the planner received, numbered from 1.
    """
    problems: list[str] = []
    impacted: set[str] = set()
    created: set[str] = set()

    for item in plan.impact:
        try:
            file = normalize_path(root, item.file)
        except PathOutsideRootError:
            problems.append(f"impact: {item.file} is outside the repository")
            continue
        if file in impacted:
            problems.append(f"impact: {file} is listed more than once")
        impacted.add(file)
        exists = resolve_in_root(root, file).exists()
        if item.action == "create":
            created.add(file)
            if exists:
                problems.append(f"impact: {file} already exists, so it is not created")
        else:
            if not _is_file(root, file):
                problems.append(
                    f"impact: {file} does not exist, so it cannot be changed "
                    f"({item.action})"
                )
            if not item.evidence:
                problems.append(f"impact: {file} has no finding that supports it")
        unknown = [n for n in item.evidence if not 1 <= n <= findings]
        if unknown:
            problems.append(
                f"impact: {file} points to findings that do not exist: {unknown}"
            )

    in_steps: set[str] = set()
    for number, step in enumerate(plan.steps, start=1):
        for path in step.files:
            try:
                file = normalize_path(root, path)
            except PathOutsideRootError:
                problems.append(f"step {number}: {path} is outside the repository")
                continue
            in_steps.add(file)
            if file not in impacted:
                problems.append(f"step {number}: {path} is not in the impact list")
    problems.extend(
        f"impact: {file} is not in any step" for file in sorted(impacted - in_steps)
    )

    problems.extend(
        f"text: {path} is mentioned but does not exist and is not created by the plan"
        for path in paths_in_text(root, _prose(plan))
        # Files of the impact list were already reported above.
        if not _is_file(root, path) and path not in created | impacted
    )
    return problems
