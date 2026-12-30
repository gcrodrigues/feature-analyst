"""The read-only tools as the model sees them: JSON schemas plus a dispatcher.

The model asks for a tool by name with JSON-encoded arguments. `dispatch` validates
those arguments, runs the tool and always returns text for the model to read, plus the
files whose contents that text shows.
Failures come back as text starting with "Error:" instead of raising, so the model
can correct itself and the loop keeps going.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from feature_analyst.openrouter import Message
from feature_analyst.tools import (
    ToolError,
    list_files,
    read_file,
    resolve_in_root,
    search_code,
)

MAX_LISTED_FILES = 300
MAX_SEARCH_RESULTS = 50


@dataclass(frozen=True)
class ToolOutput:
    text: str
    files: tuple[str, ...] = ()
    """Files whose contents are in `text`, so the model can cite them."""
    sections: tuple[tuple[str, str], ...] = ()
    """(file, section) of the documentation passages in `text`, citable as sections."""
    cost: float | None = None
    """What the tool itself spent, when it calls a paid API."""


def normalize_path(root: Path, path: str) -> str:
    """One spelling per file: "./src/../a.py" and "a.py" both become "a.py"."""
    return resolve_in_root(root, path).relative_to(root.resolve()).as_posix()


class ListFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        default=".", description="Folder to list, relative to the repository root."
    )


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="File to read, relative to the repository root.")
    start_line: int = Field(
        default=1, ge=1, description="First line to return, counting from 1."
    )
    line_count: int | None = Field(
        default=None,
        ge=1,
        description="How many lines to return. Default: to the end of the file.",
    )


class SearchCodeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="Literal text to find. Case-insensitive, no regex.")
    path: str = Field(
        default=".", description="Folder to search in, relative to the repository root."
    )


def _run_list_files(root: Path, args: ListFilesArgs) -> ToolOutput:
    files = list_files(root, args.path, max_entries=MAX_LISTED_FILES + 1)
    if not files:
        return ToolOutput(f"No files under {args.path}.")
    text = "\n".join(files[:MAX_LISTED_FILES])
    if len(files) > MAX_LISTED_FILES:
        text += (
            f"\n[showing the first {MAX_LISTED_FILES} files; "
            "list a subfolder to see more]"
        )
    return ToolOutput(text)


def _run_read_file(root: Path, args: ReadFileArgs) -> ToolOutput:
    text = read_file(root, args.path, args.start_line, args.line_count)
    return ToolOutput(text, files=(normalize_path(root, args.path),))


def _run_search_code(root: Path, args: SearchCodeArgs) -> ToolOutput:
    matches = search_code(root, args.query, args.path, max_results=MAX_SEARCH_RESULTS)
    if not matches:
        return ToolOutput(f"No matches for {args.query!r} under {args.path}.")
    text = "\n".join(f"{m.path}:{m.line}: {m.text}" for m in matches)
    if len(matches) >= MAX_SEARCH_RESULTS:
        text += (
            f"\n[stopped at {MAX_SEARCH_RESULTS} matches; "
            "use a more specific query or path]"
        )
    files = dict.fromkeys(normalize_path(root, m.path) for m in matches)
    return ToolOutput(text, files=tuple(files))


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[Path, Any], ToolOutput]

    def spec(self) -> Message:
        """The tool in the format the chat completions API expects."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


AGENT_TOOLS = [
    AgentTool(
        name="list_files",
        description=(
            "List the files under a folder of the repository, recursively. "
            "Start with this to see how the project is organized."
        ),
        args_model=ListFilesArgs,
        run=_run_list_files,
    ),
    AgentTool(
        name="read_file",
        description=(
            "Read one file of the repository, or part of it. Long files are cut, and "
            "a note at the end says which start_line continues. To read around a "
            "search_code match, pass a start_line a little before its line number."
        ),
        args_model=ReadFileArgs,
        run=_run_read_file,
    ),
    AgentTool(
        name="search_code",
        description=(
            "Find lines that contain a piece of text. Returns path:line: text "
            "for each match."
        ),
        args_model=SearchCodeArgs,
        run=_run_search_code,
    ),
]

TOOL_SPECS = [tool.spec() for tool in AGENT_TOOLS]


def format_validation_error(exc: ValidationError) -> str:
    """One line per problem, without Pydantic's documentation links."""
    parts: list[str] = []
    for error in exc.errors(include_url=False):
        location = ".".join(str(part) for part in error["loc"]) or "arguments"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)


def dispatch(
    root: Path, name: str, arguments: str, tools: Sequence[AgentTool] = AGENT_TOOLS
) -> ToolOutput:
    """Run the tool the model asked for and return what to send back to it."""
    tool = next((tool for tool in tools if tool.name == name), None)
    if tool is None:
        available = ", ".join(tool.name for tool in tools)
        return ToolOutput(
            f"Error: unknown tool {name!r}. Available tools: {available}."
        )
    try:
        args = tool.args_model.model_validate_json(arguments or "{}")
    except ValidationError as exc:
        return ToolOutput(
            f"Error: invalid arguments for {name}: {format_validation_error(exc)}"
        )
    try:
        return tool.run(root, args)
    except ToolError as exc:
        return ToolOutput(f"Error: {exc}")
    except OSError as exc:
        return ToolOutput(f"Error: could not read from disk: {exc}")
