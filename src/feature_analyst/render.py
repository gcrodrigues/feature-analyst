"""The result of the planning system as Markdown."""

from collections.abc import Sequence

from feature_analyst.contracts import FeaturePlan
from feature_analyst.planning import PlanResult


def _bullets(items: Sequence[str]) -> list[str]:
    return [f"- {item}" for item in items] or ["None."]


def render_plan(plan: FeaturePlan) -> str:
    lines = ["# Impact report", "", plan.summary, "", "## Files", ""]
    for item in plan.impact:
        numbers = "".join(f" [{n}]" for n in item.evidence)
        lines.append(f"- `{item.file}` ({item.action}): {item.reason}{numbers}")
    lines += ["", "## Risks", "", *_bullets(plan.risks), "", "# Plan", ""]
    for number, step in enumerate(plan.steps, start=1):
        files = ", ".join(f"`{file}`" for file in step.files)
        lines.append(f"{number}. {step.description}" + (f" ({files})" if files else ""))
    lines += ["", "## Open questions", "", *_bullets(plan.open_questions)]
    return "\n".join(lines)


def render_result(result: PlanResult) -> str:
    """The plan, with the evidence its numbers point to and what the critic said."""
    lines = [render_plan(result.plan), "", "# Evidence", ""]
    for number, finding in enumerate(result.findings, start=1):
        section = f" § {finding.section}" if finding.section else ""
        lines.append(f"[{number}] {finding.file}{section}: {finding.reason}")
    lines += ["", "# Critic", ""]
    if result.approved:
        lines.append("Approved.")
    else:
        lines += ["NOT approved. Still wrong:", *_bullets(result.problems)]
    if result.notes:
        lines += ["", "Notes:", *_bullets(result.notes)]
    return "\n".join(lines)
