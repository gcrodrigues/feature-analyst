"""How a question is scored, and the published question set. No database."""

from pathlib import Path

import pytest

from feature_analyst.doc_index import DocIndexError, DocMatch
from feature_analyst.recall import Question, QuestionSet, check_expected, score

QUESTION = Question(question="q", file="a.md", section="A > B")


def match(file: str, section: str) -> DocMatch:
    return DocMatch(file, section, "text", 0.5)


def test_ranks_are_the_first_position_of_the_file_and_of_the_section() -> None:
    result = score(
        QUESTION, [match("x.md", "A > B"), match("a.md", "A"), match("a.md", "A > B")]
    )

    assert (result.file_rank, result.section_rank) == (2, 3)


def test_a_subsection_counts_but_a_title_with_the_same_start_does_not() -> None:
    assert score(QUESTION, [match("a.md", "A > B > C")]).section_rank == 1
    assert score(QUESTION, [match("a.md", "A > Bar")]).section_rank is None


def test_a_question_that_is_not_found_has_no_rank() -> None:
    result = score(QUESTION, [match("x.md", "X")])

    assert (result.file_rank, result.section_rank) == (None, None)


def test_an_expected_section_missing_from_the_index_is_an_error() -> None:
    check_expected([QUESTION], {("a.md", "A > B")})
    with pytest.raises(DocIndexError, match="a.md, 'A > B'"):
        check_expected([QUESTION], {("a.md", "A"), ("b.md", "A > B")})


def test_the_published_questions_are_twenty_and_have_no_repeats() -> None:
    path = Path(__file__).parent.parent / "evals" / "fastify-docs.json"
    questions = QuestionSet.model_validate_json(path.read_bytes()).questions

    assert len({q.question for q in questions}) == 20
