"""Checks on a specialist's report: every finding must be in the repository."""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from pydantic import ValidationError

from feature_analyst.agent_tools import format_validation_error, normalize_path
from feature_analyst.answer import (
    InvalidAnswerError,
    SectionCitation,
    check_section,
)
from feature_analyst.contracts import Finding, SpecialistReport
from feature_analyst.openrouter import Message
from feature_analyst.tools import PathOutsideRootError, resolve_in_root

SUBMIT_FINDINGS = "submit_findings"

SUBMIT_FINDINGS_SPEC: Message = {
    "type": "function",
    "function": {
        "name": SUBMIT_FINDINGS,
        "description": "Submit your findings. Call this once, when you are done.",
        "parameters": SpecialistReport.model_json_schema(),
    },
}


def _collapse(text: str) -> str:
    """Models change indentation and line breaks when copying; words they should not."""
    return " ".join(text.split())


def _check_finding(
    root: Path,
    finding: Finding,
    evidence: Collection[str],
    sections: Mapping[str, Sequence[str]],
) -> Finding:
    """Return the finding with its path and section normalized, or raise."""
    try:
        file = normalize_path(root, finding.file)
    except PathOutsideRootError as exc:
        raise InvalidAnswerError(str(exc)) from exc
    path = resolve_in_root(root, file)
    if not path.is_file():
        raise InvalidAnswerError(f"{finding.file}: no such file")

    section = finding.section
    if section is not None:
        citation = SectionCitation(file=file, section=section)
        section = check_section(root, citation, sections).section
    elif file not in evidence:
        hint = " (give its section)" if file in sections else ""
        raise InvalidAnswerError(f"{finding.file}: you have not read this file{hint}")

    text = path.read_text(encoding="utf-8", errors="replace")
    if _collapse(finding.excerpt) not in _collapse(text):
        start = _collapse(finding.excerpt)[:60]
        raise InvalidAnswerError(
            f"{finding.file}: this excerpt is not in the file: {start!r}... "
            "(copy consecutive lines exactly, without '...' or line numbers)"
        )
    return finding.model_copy(update={"file": file, "section": section})


def parse_report(
    root: Path,
    arguments: str,
    evidence: Collection[str],
    sections: Mapping[str, Sequence[str]],
) -> SpecialistReport:
    """Validate the arguments of a submit_findings call, or raise InvalidAnswerError.

    All the wrong findings are reported at once, so one more call can fix them all.
    """
    try:
        report = SpecialistReport.model_validate_json(arguments)
    except ValidationError as exc:
        raise InvalidAnswerError(
            f"wrong format: {format_validation_error(exc)}"
        ) from exc
    checked: list[Finding] = []
    problems: list[str] = []
    for finding in report.findings:
        try:
            checked.append(_check_finding(root, finding, evidence, sections))
        except InvalidAnswerError as exc:
            problems.append(str(exc))
    if problems:
        raise InvalidAnswerError("; ".join(problems))
    return report.model_copy(update={"findings": checked})
