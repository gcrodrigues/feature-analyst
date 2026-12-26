"""Tool schemas and the dispatcher. Offline: no model involved."""

import json
from pathlib import Path

import pytest

from feature_analyst import agent_tools
from feature_analyst.agent_tools import TOOL_SPECS, dispatch


def test_specs_describe_the_three_tools_in_chat_completions_format() -> None:
    names = [spec["function"]["name"] for spec in TOOL_SPECS]

    assert names == ["list_files", "read_file", "search_code"]
    for spec in TOOL_SPECS:
        assert spec["type"] == "function"
        assert spec["function"]["description"]
        assert spec["function"]["parameters"]["type"] == "object"


def test_specs_mark_required_arguments_and_forbid_extra_ones() -> None:
    by_name = {spec["function"]["name"]: spec["function"] for spec in TOOL_SPECS}

    assert by_name["read_file"]["parameters"]["required"] == ["path"]
    assert by_name["search_code"]["parameters"]["required"] == ["query"]
    assert "required" not in by_name["list_files"]["parameters"]
    for function in by_name.values():
        assert function["parameters"]["additionalProperties"] is False


def test_specs_are_json_serializable() -> None:
    json.dumps(TOOL_SPECS)


def test_list_files_returns_one_path_per_line(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "list_files", "{}")

    assert result == "README.md\nsrc/auth.py\nsrc/main.py"


def test_list_files_on_empty_folder_says_so(sample_repo: Path) -> None:
    (sample_repo / "empty").mkdir()

    assert dispatch(sample_repo, "list_files", '{"path": "empty"}') == (
        "No files under empty."
    )


def test_list_files_notes_when_the_list_is_cut(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_tools, "MAX_LISTED_FILES", 2)

    result = dispatch(sample_repo, "list_files", "{}")

    assert result.splitlines()[:2] == ["README.md", "src/auth.py"]
    assert "showing the first 2 files" in result


def test_read_file_returns_the_text(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "read_file", '{"path": "src/auth.py"}')

    assert result.startswith("def login(user):")


def test_search_code_returns_path_line_and_text(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "search_code", '{"query": "login"}')

    assert (
        result
        == "src/auth.py:1: def login(user):\nsrc/main.py:1: from auth import login\nsrc/main.py:3: login('ana')"
    )


def test_search_code_without_matches_says_so(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "search_code", '{"query": "nothing here"}')

    assert result == "No matches for 'nothing here' under .."


def test_unknown_tool_returns_an_error_listing_the_tools(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "delete_everything", "{}")

    assert result.startswith("Error: unknown tool 'delete_everything'")
    assert "list_files, read_file, search_code" in result


def test_arguments_that_are_not_json_return_an_error(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "read_file", "{path: README.md")

    assert result.startswith("Error: invalid arguments for read_file:")


def test_missing_required_argument_returns_an_error(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "read_file", "{}")

    assert result == "Error: invalid arguments for read_file: path: Field required"


def test_wrong_argument_type_returns_an_error(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "read_file", '{"path": 42}')

    assert result.startswith("Error: invalid arguments for read_file: path:")


def test_unexpected_argument_returns_an_error(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "read_file", '{"path": "README.md", "mode": "w"}')

    assert result.startswith("Error: invalid arguments for read_file: mode:")


def test_empty_arguments_string_means_no_arguments(sample_repo: Path) -> None:
    assert dispatch(sample_repo, "list_files", "").startswith("README.md")


def test_tool_error_is_returned_as_text_not_raised(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "read_file", '{"path": "../outside.txt"}')

    assert result == "Error: ../outside.txt is outside the target folder"


def test_missing_file_is_returned_as_text(sample_repo: Path) -> None:
    result = dispatch(sample_repo, "read_file", '{"path": "nope.py"}')

    assert result == "Error: File does not exist: nope.py"


def test_os_error_is_returned_as_text(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deny(self: Path, encoding: str | None = None) -> str:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "read_text", deny)

    result = dispatch(sample_repo, "read_file", '{"path": "README.md"}')

    assert result.startswith("Error: could not read from disk:")
    assert "Permission denied" in result
