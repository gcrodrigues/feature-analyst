"""The final answer: its format, and the check that the model read what it cites."""

from collections.abc import Collection
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from feature_analyst.agent_tools import format_validation_error, normalize_path
from feature_analyst.openrouter import Message
from feature_analyst.tools import PathOutsideRootError, resolve_in_root

SUBMIT_ANSWER = "submit_answer"


class InvalidAnswerError(Exception):
    """The model's final answer has the wrong format or cites files it did not read."""


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        min_length=1, description="The answer to the question, in plain text."
    )
    cited_files: list[str] = Field(
        min_length=1,
        description=(
            "Files that support the answer, as paths relative to the repository root. "
            "Only files you opened with read_file or that search_code matched."
        ),
    )


SUBMIT_ANSWER_SPEC: Message = {
    "type": "function",
    "function": {
        "name": SUBMIT_ANSWER,
        "description": (
            "Submit the final answer with the files that support it. "
            "Call this once, when you are done investigating."
        ),
        "parameters": FinalAnswer.model_json_schema(),
    },
}


def missing_citations(root: Path, answer: FinalAnswer) -> list[str]:
    """Describe each cited file that is outside the root or is not an existing file."""
    problems: list[str] = []
    for path in answer.cited_files:
        try:
            resolved = resolve_in_root(root, path)
        except PathOutsideRootError:
            problems.append(f"{path} (outside the repository)")
            continue
        if not resolved.is_file():
            problems.append(f"{path} (no such file)")
    return problems


def parse_final_answer(
    root: Path, arguments: str, evidence: Collection[str]
) -> FinalAnswer:
    """Validate the arguments of a submit_answer call, or raise InvalidAnswerError.

    `evidence` has the files whose contents the model has seen.
    """
    try:
        answer = FinalAnswer.model_validate_json(arguments)
    except ValidationError as exc:
        raise InvalidAnswerError(
            f"wrong format: {format_validation_error(exc)}"
        ) from exc
    problems = missing_citations(root, answer)
    if problems:
        raise InvalidAnswerError("cited files not found: " + ", ".join(problems))
    unread = [p for p in answer.cited_files if normalize_path(root, p) not in evidence]
    if unread:
        raise InvalidAnswerError(
            "cited files you have not read: "
            + ", ".join(unread)
            + " (open them with read_file or remove them)"
        )
    return answer
