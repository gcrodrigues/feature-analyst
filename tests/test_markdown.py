"""Splitting documents: sections follow the headings and chunks stay inside them."""

from itertools import pairwise

import pytest

from feature_analyst.markdown import (
    INTRODUCTION,
    Chunk,
    Section,
    chunk_document,
    split_sections,
    split_text,
)


def titles(markdown: str) -> list[str]:
    return [section.title for section in split_sections(markdown)]


def test_a_section_is_named_by_the_headings_that_lead_to_it() -> None:
    markdown = "# Hooks\nintro\n## Request\na\n### onSend\nb\n## App\nc\n"

    assert split_sections(markdown) == [
        Section("Hooks", "intro"),
        Section("Hooks > Request", "a"),
        Section("Hooks > Request > onSend", "b"),
        Section("Hooks > App", "c"),
    ]


def test_headings_inside_code_blocks_are_not_sections() -> None:
    markdown = "# Install\n```sh\n# not a heading\nnpm i\n```\n~~~\n# nor this\n~~~\n"

    assert titles(markdown) == ["Install"]


def test_a_longer_fence_is_not_closed_by_a_shorter_one() -> None:
    markdown = "# A\n````md\n```\n# inside\n```\n````\n# B\ntext\n"

    assert titles(markdown) == ["A", "B"]


def test_headings_are_cleaned_of_links_anchors_and_backticks() -> None:
    markdown = '# <a id="x"></a>[`reply.send`](#send) **now** ##\ntext\n'

    assert titles(markdown) == ["reply.send now"]


def test_headings_with_no_text_are_left_out_but_stay_in_the_path() -> None:
    assert titles("# A\n\n## B\ntext\n") == ["A > B"]


def test_text_before_the_first_heading_is_kept() -> None:
    assert titles("hello\n# A\ntext\n") == [INTRODUCTION, "A"]


def test_an_html_banner_alone_is_not_a_section() -> None:
    assert titles('<h1 align="center">Fastify</h1>\n\n## Hooks\ntext\n') == ["Hooks"]


def test_short_text_is_one_piece() -> None:
    assert split_text("short", 100, 10) == ["short"]


def test_text_is_cut_at_a_blank_line_when_there_is_one() -> None:
    first, second = "a" * 60, "b" * 60

    assert split_text(f"{first}\n\n{second}", 100, 0) == [first, second]


def test_long_text_respects_the_limit_repeats_the_overlap_and_loses_nothing() -> None:
    words = [f"word{i}" for i in range(300)]

    pieces = split_text(" ".join(words), 200, 40)

    assert all(len(piece) <= 200 for piece in pieces)
    for previous, current in pairwise(pieces):
        assert current.split()[0] in previous.split()
    assert list(dict.fromkeys(" ".join(pieces).split())) == words


def test_text_without_spaces_is_still_cut() -> None:
    pieces = split_text("x" * 450, 200, 0)

    assert [len(piece) for piece in pieces] == [200, 200, 50]


@pytest.mark.parametrize("overlap", [-1, 50, 100])
def test_an_overlap_that_would_not_advance_is_refused(overlap: int) -> None:
    with pytest.raises(ValueError, match="overlap"):
        split_text("text", 100, overlap)


def test_chunks_carry_file_and_section_into_the_embedded_text() -> None:
    chunks = chunk_document("docs/a.md", "# A\none\n# B\ntwo\n", 100, 10)

    assert chunks == [Chunk("docs/a.md", "A", "one"), Chunk("docs/a.md", "B", "two")]
    assert chunks[0].text_to_embed() == "docs/a.md\nA\n\none"
