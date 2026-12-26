"""Split Markdown documents into sections, and sections into chunks to embed."""

import re
from dataclasses import dataclass

INTRODUCTION = "(introduction)"
"""Section name for the text that comes before the first heading."""

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_ANCHOR = re.compile(r"</?a\b[^>]*>", re.IGNORECASE)
# A page banner such as <h1 align="center">Name</h1>, or any other tag.
_HTML_NOISE = re.compile(r"<h([1-6])\b[^>]*>.*?</h\1>|<[^>]*>", re.DOTALL)


@dataclass(frozen=True)
class Section:
    title: str
    """The headings that lead to the section: "Hooks > Request Hooks > onRequest"."""
    text: str


@dataclass(frozen=True)
class Chunk:
    file: str
    section: str
    text: str

    def text_to_embed(self) -> str:
        """The chunk with its location, since many sections do not name their topic."""
        return f"{self.file}\n{self.section}\n\n{self.text}"


def _clean_heading(raw: str) -> str:
    """The heading as a reader sees it: no link targets, anchors or backticks."""
    text = _ANCHOR.sub("", _LINK.sub(r"\1", raw))
    return " ".join(text.replace("`", "").replace("**", "").split())


def split_sections(markdown: str) -> list[Section]:
    """One section per `#` heading, without the text of its subsections.

    Headings inside code blocks are ignored, because `# install` in a shell example is
    a comment. Sections with no text of their own are left out.
    """
    sections: list[Section] = []
    path: list[tuple[int, str]] = []  # the open headings, as (level, title)
    lines: list[str] = []
    fence: str | None = None  # the marker that opened the current code block

    def close_section() -> None:
        text = "\n".join(lines).strip()
        lines.clear()
        if _HTML_NOISE.sub("", text).strip():
            title = " > ".join(name for _, name in path) or INTRODUCTION
            sections.append(Section(title, text))

    for line in markdown.splitlines():
        marker = _FENCE.match(line)
        if marker:
            if fence is None:
                fence = marker[1]
            elif marker[1].startswith(fence) and not marker[2].strip():
                fence = None
        heading = None if fence else _HEADING.match(line)
        if heading is None:
            lines.append(line)
            continue
        close_section()
        level = len(heading[1])
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, _clean_heading(heading[2])))
    close_section()
    return sections


def split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Cut `text` into pieces of at most `max_chars`, each repeating up to `overlap`
    characters of the end of the previous one.

    Cuts happen at the last blank line of the second half of the piece, or else at the
    last line break, or else at the last space.
    """
    if overlap < 0 or max_chars < 1 or overlap * 2 >= max_chars:
        raise ValueError("overlap must be at least 0 and less than half of max_chars")
    pieces: list[str] = []
    start = 0
    while len(text) - start > max_chars:
        limit = start + max_chars
        middle = start + max_chars // 2
        end = limit
        for separator in ("\n\n", "\n", " "):
            found = text.rfind(separator, middle + 1, limit)
            if found != -1:
                end = found
                break
        pieces.append(text[start:end].strip())
        # Start the overlap at a word, not in the middle of one.
        next_start = end - overlap
        if overlap and not text[next_start - 1].isspace():
            while next_start < end and not text[next_start].isspace():
                next_start += 1
        start = next_start
    pieces.append(text[start:].strip())
    return [piece for piece in pieces if piece]


def chunk_document(
    file: str, markdown: str, max_chars: int, overlap: int
) -> list[Chunk]:
    """Chunks never cross a section, so each one has a single section to cite."""
    return [
        Chunk(file, section.title, piece)
        for section in split_sections(markdown)
        for piece in split_text(section.text, max_chars, overlap)
    ]
