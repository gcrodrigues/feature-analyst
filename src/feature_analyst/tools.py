"""Read-only tools the agent can call. All of them are confined to a root folder."""

from dataclasses import dataclass
from pathlib import Path

IGNORED_DIRS = {".git", "node_modules", ".venv", "__pycache__", "dist", "build"}


class ToolError(Exception):
    """Base error for tool failures."""


class PathOutsideRootError(ToolError):
    """Raised when a path resolves outside the allowed root."""


class SecretFileError(ToolError):
    """Raised when a path points to a file that may hold secrets."""


@dataclass(frozen=True)
class SearchMatch:
    path: str
    line: int
    text: str


def resolve_in_root(root: Path, path: str) -> Path:
    """Return the absolute path of `path` inside `root`, or raise PathOutsideRootError."""
    resolved_root = root.resolve()
    resolved_path = (resolved_root / path).resolve()
    if not resolved_path.is_relative_to(resolved_root):
        raise PathOutsideRootError(f"{path} is outside the target folder")
    return resolved_path


def is_secret(relative: Path) -> bool:
    """Whether a path goes through a `.env*` name, other than `.env.example`.

    Case is ignored because on macOS `.ENV` opens the same file as `.env`.
    """
    names = (part.lower() for part in relative.parts)
    return any(name.startswith(".env") and name != ".env.example" for name in names)


def _collect_files(root: Path, path: str) -> list[str]:
    """All files under `path`, sorted, as POSIX paths relative to `root`."""
    start = resolve_in_root(root, path)
    if not start.exists():
        raise ToolError(f"Path does not exist: {path}")
    if not start.is_dir():
        raise ToolError(f"Path is not a directory: {path}")
    resolved_root = root.resolve()
    files: list[str] = []
    for item in start.rglob("*"):
        relative = item.relative_to(resolved_root)
        if any(part in IGNORED_DIRS for part in relative.parts):
            continue
        target = item.resolve()
        if not target.is_relative_to(resolved_root):
            continue
        # Both names are checked: a link called "config" may point to ".env".
        if is_secret(relative) or is_secret(target.relative_to(resolved_root)):
            continue
        if item.is_file():
            files.append(relative.as_posix())
    return sorted(files)


def list_files(root: Path, path: str = ".", max_entries: int = 500) -> list[str]:
    """List files under `path`, recursively, as sorted POSIX paths relative to `root`."""
    return _collect_files(root, path)[:max_entries]


def read_file(
    root: Path,
    path: str,
    start_line: int = 1,
    line_count: int | None = None,
    max_chars: int = 20_000,
) -> str:
    """Return the text of a file, or `line_count` lines of it from `start_line`.

    Lines are numbered from 1, as in `search_code`. At most `max_chars` characters are
    returned, cut at the end of a line. When lines are left out, a notice says which
    ones are shown and where to continue.
    """
    file = resolve_in_root(root, path)
    if is_secret(Path(path)) or is_secret(file.relative_to(root.resolve())):
        raise SecretFileError(f"{path} may contain secrets and cannot be read")
    if not file.exists():
        raise ToolError(f"File does not exist: {path}")
    if not file.is_file():
        raise ToolError(f"Path is not a file: {path}")
    if start_line < 1 or (line_count is not None and line_count < 1):
        raise ToolError("start_line and line_count must be at least 1")
    try:
        text = file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"File is not text (binary?): {path}")

    lines = text.splitlines(keepends=True)
    total = len(lines)
    if start_line > max(total, 1):
        raise ToolError(f"start_line {start_line} is past the end: {total} lines")
    wanted = lines[start_line - 1 :][:line_count]

    shown: list[str] = []
    size = 0
    for line in wanted:
        if size + len(line) > max_chars:
            break
        shown.append(line)
        size += len(line)
    if wanted and not shown:
        # A single line over the limit, as in a minified file. Moving on to the next
        # line is the only way forward, so the notice must not repeat this one.
        body = wanted[0][:max_chars]
        note = (
            f"truncated: line {start_line} of {total} is too long, "
            f"showing {max_chars} of its {len(wanted[0])} characters"
        )
        last = start_line
    else:
        body = "".join(shown)
        last = start_line + len(shown) - 1
        note = f"showing lines {start_line}-{last} of {total}"
        if len(shown) < len(wanted):
            note = f"truncated: {note}"
        elif len(shown) == total:
            return body
    if last < total:
        note += f"; continue with start_line={last + 1}"
    return f"{body.rstrip()}\n\n[{note}]"


def search_code(
    root: Path, query: str, path: str = ".", max_results: int = 50
) -> list[SearchMatch]:
    """Find lines containing `query` (literal, case-insensitive) under `path`."""
    if not query.strip():
        raise ToolError("Search query is empty")
    resolved_root = root.resolve()
    needle = query.lower()
    matches: list[SearchMatch] = []
    for relative in _collect_files(root, path):
        file = resolved_root / relative
        try:
            lines = file.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(lines, start=1):
            if needle in line.lower():
                matches.append(
                    SearchMatch(path=relative, line=number, text=line.strip())
                )
                if len(matches) >= max_results:
                    return matches
    return matches
