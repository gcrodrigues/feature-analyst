"""The final answer: wrong formats and bad citations are detected."""

import json
from pathlib import Path

import pytest

from feature_analyst.answer import (
    SUBMIT_ANSWER_SPEC,
    FinalAnswer,
    InvalidAnswerError,
    parse_final_answer,
)

EVIDENCE = ["src/auth.py"]


def args(answer: object = "Login is in auth.py.", cited: object = None) -> str:
    return json.dumps(
        {"answer": answer, "cited_files": ["src/auth.py"] if cited is None else cited}
    )


def test_valid_answer_is_parsed(sample_repo: Path) -> None:
    answer = parse_final_answer(sample_repo, args(), EVIDENCE)

    assert answer == FinalAnswer(
        answer="Login is in auth.py.", cited_files=["src/auth.py"]
    )


def test_spec_requires_answer_and_cited_files() -> None:
    parameters = SUBMIT_ANSWER_SPEC["function"]["parameters"]

    assert SUBMIT_ANSWER_SPEC["function"]["name"] == "submit_answer"
    assert sorted(parameters["required"]) == ["answer", "cited_files"]


def test_arguments_that_are_not_json_are_rejected(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match="wrong format"):
        parse_final_answer(sample_repo, "Login is in auth.py", EVIDENCE)


def test_missing_cited_files_is_rejected(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match="cited_files: Field required"):
        parse_final_answer(sample_repo, '{"answer": "Login is in auth.py."}', EVIDENCE)


def test_empty_citation_list_is_rejected(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match="wrong format: cited_files"):
        parse_final_answer(sample_repo, args(cited=[]), EVIDENCE)


def test_empty_answer_is_rejected(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match="wrong format: answer"):
        parse_final_answer(sample_repo, args(answer=""), EVIDENCE)


def test_citations_as_a_string_are_rejected(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match="wrong format"):
        parse_final_answer(sample_repo, args(cited="src/auth.py"), EVIDENCE)


def test_citing_a_missing_file_is_rejected(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match=r"src/login\.py \(no such file\)"):
        parse_final_answer(
            sample_repo, args(cited=["src/auth.py", "src/login.py"]), EVIDENCE
        )


def test_citing_a_folder_is_rejected(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match=r"src \(no such file\)"):
        parse_final_answer(sample_repo, args(cited=["src"]), EVIDENCE)


def test_citing_a_file_outside_the_repo_is_rejected(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match="outside the repository"):
        parse_final_answer(sample_repo, args(cited=["../outside.txt"]), EVIDENCE)


def test_citing_a_file_that_was_not_read_is_rejected(sample_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match=r"not read: src/main\.py \(open"):
        parse_final_answer(
            sample_repo, args(cited=["src/auth.py", "src/main.py"]), EVIDENCE
        )


def test_another_spelling_of_a_read_file_is_accepted(sample_repo: Path) -> None:
    answer = parse_final_answer(sample_repo, args(cited=["./src/auth.py"]), EVIDENCE)

    assert answer.cited_files == ["./src/auth.py"]
