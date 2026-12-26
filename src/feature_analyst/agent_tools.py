"""The read-only tools as the model sees them: JSON schemas plus a dispatcher.

The model asks for a tool by name with JSON-encoded arguments. `dispatch` validates
those arguments, runs the tool and always returns a string for the model to read.
Failures come back as text starting with "Error:" instead of raising, so the model
can correct itself and the loop keeps going.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from feature_analyst.openrouter import Message
from feature_analyst.tools import ToolError, list_files, read_file, search_code

MAX_LISTED_FILES = 300
MAX_SEARCH_RESULTS = 50


class ListFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        default=".", description="Folder to list, relative to the repository root."
    )


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="File to read, relative to the repository root.")


class SearchCodeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="Literal text to find. Case-insensitive, no regex.")
    path: str = Field(
        default=".", description="Folder to search in, relative to the repository root."
    )


def _run_list_files(root: Path, args: ListFilesArgs) -> str:
    files = list_files(root, args.path, max_entries=MAX_LISTED_FILES + 1)
    if not files:
        return f"No files under {args.path}."
    text = "\n".join(files[:MAX_LISTED_FILES])
    if len(files) > MAX_LISTED_FILES:
        text += (
            f"\n[showing the first {MAX_LISTED_FILES} files; "
            "list a subfolder to see more]"
        )
    return text


def _run_read_file(root: Path, args: ReadFileArgs) -> str:
    return read_file(root, args.path)


def _run_search_code(root: Path, args: SearchCodeArgs) -> str:
    matches = search_code(root, args.query, args.path, max_results=MAX_SEARCH_RESULTS)
    if not matches:
        return f"No matches for {args.query!r} under {args.path}."
    text = "\n".join(f"{m.path}:{m.line}: {m.text}" for m in matches)
    if len(matches) >= MAX_SEARCH_RESULTS:
        text += (
            f"\n[stopped at {MAX_SEARCH_RESULTS} matches; "
            "use a more specific query or path]"
        )
    return text


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[Path, Any], str]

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
        description="Read the full text of one file of the repository.",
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

TOOLS_BY_NAME = {tool.name: tool for tool in AGENT_TOOLS}
TOOL_SPECS = [tool.spec() for tool in AGENT_TOOLS]


def format_validation_error(exc: ValidationError) -> str:
    """One line per problem, without Pydantic's documentation links."""
    parts: list[str] = []
    for error in exc.errors(include_url=False):
        location = ".".join(str(part) for part in error["loc"]) or "arguments"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)


def dispatch(root: Path, name: str, arguments: str) -> str:
    """Run the tool the model asked for and return the text to send back to it."""
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        available = ", ".join(TOOLS_BY_NAME)
        return f"Error: unknown tool {name!r}. Available tools: {available}."
    try:
        args = tool.args_model.model_validate_json(arguments or "{}")
    except ValidationError as exc:
        return f"Error: invalid arguments for {name}: {format_validation_error(exc)}"
    try:
        return tool.run(root, args)
    except ToolError as exc:
        return f"Error: {exc}"
    except OSError as exc:
        return f"Error: could not read from disk: {exc}"
