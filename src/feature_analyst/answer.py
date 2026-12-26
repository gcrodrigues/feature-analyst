"""The final answer: its format, and the check that the model read what it cites."""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from feature_analyst.agent_tools import format_validation_error, normalize_path
from feature_analyst.markdown import split_sections
from feature_analyst.openrouter import Message
from feature_analyst.tools import PathOutsideRootError, resolve_in_root

SUBMIT_ANSWER = "submit_answer"


class InvalidAnswerError(Exception):
    """The model's final answer has the wrong format or cites files it did not read."""


class SectionCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str = Field(description="The file, exactly as search_docs returned it.")
    section: str = Field(description="The section, exactly as search_docs returned it.")


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        min_length=1, description="The answer to the question, in plain text."
    )
    cited_files: list[str] = Field(
        description=(
            "Files that support the answer, as paths relative to the repository root. "
            "Only files you opened with read_file or that search_code matched. "
            "Empty if only documentation sections support it."
        ),
    )
    cited_sections: list[SectionCitation] = Field(
        default=[],
        description=(
            "Documentation sections that support the answer. Only sections returned "
            "by search_docs."
        ),
    )

    @model_validator(mode="after")
    def _cites_something(self) -> "FinalAnswer":
        if not self.cited_files and not self.cited_sections:
            raise ValueError("cite at least one file or one documentation section")
        return self


SUBMIT_ANSWER_SPEC: Message = {
    "type": "function",
    "function": {
        "name": SUBMIT_ANSWER,
        "description": (
            "Submit the final answer with the files and documentation "
            "sections that support it. "
            "Call this once, when you are done investigating."
        ),
        "parameters": FinalAnswer.model_json_schema(),
    },
}


def missing_citations(root: Path, answer: FinalAnswer) -> list[str]:
    """Describe each cited file that is outside the root or is not an existing file."""
    problems: list[str] = []
    paths = [*answer.cited_files, *(c.file for c in answer.cited_sections)]
    for path in dict.fromkeys(paths):
        try:
            resolved = resolve_in_root(root, path)
        except PathOutsideRootError:
            problems.append(f"{path} (outside the repository)")
            continue
        if not resolved.is_file():
            problems.append(f"{path} (no such file)")
    return problems


def _comparable(title: str) -> str:
    """Models often change the case, spacing or backticks of a title they copy."""
    return " ".join(title.replace("`", "").split()).casefold()


def _find_title(title: str, titles: Sequence[str]) -> str | None:
    wanted = _comparable(title)
    return next((t for t in titles if _comparable(t) == wanted), None)


def _check_section(
    root: Path, citation: SectionCitation, seen: Mapping[str, Sequence[str]]
) -> SectionCitation:
    """Return the citation with the title as it is in the document."""
    file = normalize_path(root, citation.file)
    title = _find_title(citation.section, seen.get(file, []))
    if title is None:
        options = "; ".join(seen.get(file, [])) or "none"
        raise InvalidAnswerError(
            f"cited section that search_docs did not return: {citation.file}, "
            f"{citation.section!r} (sections you have seen in this file: {options})"
        )
    # The index is a copy made at ingestion time, so the document may have changed.
    markdown = resolve_in_root(root, file).read_text(encoding="utf-8", errors="replace")
    if _find_title(title, [s.title for s in split_sections(markdown)]) is None:
        raise InvalidAnswerError(
            f"cited section is no longer in the file: {file}, {title!r} "
            "(the documentation index is outdated; confirm with read_file and cite "
            "the file)"
        )
    return SectionCitation(file=file, section=title)


def parse_final_answer(
    root: Path,
    arguments: str,
    evidence: Collection[str],
    sections: Mapping[str, Sequence[str]] | None = None,
) -> FinalAnswer:
    """Validate the arguments of a submit_answer call, or raise InvalidAnswerError.

    `evidence` has the files whose contents the model has seen, and `sections` the
    documentation sections it has seen, by file.
    """
    sections = sections or {}
    try:
        answer = FinalAnswer.model_validate_json(arguments)
    except ValidationError as exc:
        raise InvalidAnswerError(
            f"wrong format: {format_validation_error(exc)}"
        ) from exc
    problems = missing_citations(root, answer)
    if problems:
        raise InvalidAnswerError("cited files not found: " + ", ".join(problems))
    only_searched = [
        p
        for p in answer.cited_files
        if (file := normalize_path(root, p)) not in evidence and file in sections
    ]
    if only_searched:
        raise InvalidAnswerError(
            "files you only saw through search_docs: "
            + ", ".join(only_searched)
            + " (cite their sections in cited_sections instead)"
        )
    unread = [p for p in answer.cited_files if normalize_path(root, p) not in evidence]
    if unread:
        raise InvalidAnswerError(
            "cited files you have not read: "
            + ", ".join(unread)
            + " (open them with read_file or remove them)"
        )
    checked = [_check_section(root, c, sections) for c in answer.cited_sections]
    return answer.model_copy(update={"cited_sections": checked})
