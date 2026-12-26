"""search_docs in the graph: offered, cited, saved and paid for. No database."""

from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from feature_analyst.agent import run_agent
from feature_analyst.agent_tools import AgentTool, ToolOutput
from feature_analyst.answer import InvalidAnswerError, parse_final_answer
from feature_analyst.doc_search import SearchDocsArgs
from feature_analyst.graph import merge_sections
from feature_analyst.openrouter import ChatResult
from feature_analyst.prompts import DOCS_PROMPT
from tests.fake_model import FakeModel, read, reply, tool_call

RESET = "Auth > Password reset"
SEEN = {"docs/auth.md": ["Auth", RESET]}


def docs_tool() -> AgentTool:
    def run(_root: Path, _args: SearchDocsArgs) -> ToolOutput:
        return ToolOutput(
            "A reset link expires.", sections=(("docs/auth.md", RESET),), cost=0.0005
        )

    return AgentTool("search_docs", "Search the docs.", SearchDocsArgs, run)


def search(call_id: str = "d") -> ChatResult:
    return reply(tool_call("search_docs", {"query": "reset link"}, call_id))


def submit(
    section: str = RESET, files: list[str] | None = None, call_id: str = "s"
) -> ChatResult:
    arguments: dict[str, object] = {
        "answer": "Thirty minutes.",
        "cited_files": files or [],
        "cited_sections": [{"file": "docs/auth.md", "section": section}],
    }
    return reply(tool_call("submit_answer", arguments, call_id))


def parse(root: Path, section: str, file: str = "docs/auth.md") -> tuple[str, str]:
    answer = section_arguments(file, section)
    cited = parse_final_answer(root, answer, [], SEEN).cited_sections[0]
    return cited.file, cited.section


def section_arguments(file: str, section: str) -> str:
    call = tool_call(
        "submit_answer",
        {
            "answer": "x",
            "cited_files": [],
            "cited_sections": [{"file": file, "section": section}],
        },
        "s",
    )
    return call.function.arguments


# In the graph


def test_an_answer_can_cite_only_a_documentation_section(docs_repo: Path) -> None:
    model = FakeModel(search(), submit())

    result = run_agent(docs_repo, "q", model, extra_tools=[docs_tool()])

    assert result.answer.cited_files == []
    assert [(c.file, c.section) for c in result.answer.cited_sections] == [
        ("docs/auth.md", RESET)
    ]
    # Two model calls of 0.001 plus the embedding of the query.
    assert result.cost == pytest.approx(0.0025)


def test_the_tool_and_its_instructions_are_offered_only_with_an_index(
    docs_repo: Path,
) -> None:
    with_docs, without = (
        FakeModel(search(), submit()),
        FakeModel(read(), _submit_file()),
    )

    run_agent(docs_repo, "q", with_docs, extra_tools=[docs_tool()])
    run_agent(docs_repo, "q", without)

    for model, offered in ((with_docs, True), (without, False)):
        messages, tools = model.calls[0]
        assert ("search_docs" in [t["function"]["name"] for t in tools]) is offered
        assert (DOCS_PROMPT in messages[0]["content"]) is offered


def _submit_file() -> ChatResult:
    arguments: dict[str, object] = {"answer": "x", "cited_files": ["src/auth.py"]}
    return reply(tool_call("submit_answer", arguments, "s"))


def test_a_section_that_was_not_returned_is_rejected_and_retried(
    docs_repo: Path,
) -> None:
    model = FakeModel(search(), submit("Auth", call_id="s1"), submit(call_id="s2"))

    result = run_agent(docs_repo, "q", model, extra_tools=[docs_tool()])

    rejection = model.calls[2][0][-1]["content"]
    assert "did not return: docs/auth.md, 'Auth'" in rejection
    assert f"in this file: {RESET}" in rejection
    assert result.model_calls == 3


def test_searching_and_submitting_in_the_same_reply_is_rejected(
    docs_repo: Path,
) -> None:
    together = search().message.tool_calls, submit().message.tool_calls
    calls = [call for group in together for call in group or []]
    model = FakeModel(reply(*calls), submit(call_id="s2"))

    result = run_agent(docs_repo, "q", model, extra_tools=[docs_tool()])

    assert result.model_calls == 2


def test_a_file_only_seen_through_search_docs_needs_a_section(docs_repo: Path) -> None:
    model = FakeModel(
        search(), submit(files=["docs/auth.md"], call_id="s1"), submit(call_id="s2")
    )

    run_agent(docs_repo, "q", model, extra_tools=[docs_tool()])

    assert "cite their sections" in model.calls[2][0][-1]["content"]


def test_sections_stay_citable_in_a_resumed_conversation(docs_repo: Path) -> None:
    saver = InMemorySaver()
    tools = [docs_tool()]
    run_agent(
        docs_repo,
        "one",
        FakeModel(search(), submit()),
        checkpointer=saver,
        thread_id="t",
        extra_tools=tools,
    )

    result = run_agent(
        docs_repo,
        "two",
        FakeModel(submit(call_id="s2")),
        checkpointer=saver,
        thread_id="t",
        resume=True,
        extra_tools=tools,
    )

    assert result.model_calls == 1


def test_merge_sections_adds_titles_without_repeats() -> None:
    assert merge_sections({"a": ["1"]}, {"a": ["1", "2"], "b": ["3"]}) == {
        "a": ["1", "2"],
        "b": ["3"],
    }


# The check itself


@pytest.mark.parametrize(
    "copied", ["auth >  password reset", "Auth > `Password reset`"]
)
def test_a_title_copied_with_small_changes_is_corrected(
    docs_repo: Path, copied: str
) -> None:
    assert parse(docs_repo, copied, "./docs/auth.md") == ("docs/auth.md", RESET)


def test_a_section_of_a_missing_file_is_rejected(docs_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match=r"docs/gone\.md \(no such file\)"):
        parse(docs_repo, RESET, "docs/gone.md")


def test_a_section_outside_the_repo_is_rejected(docs_repo: Path) -> None:
    with pytest.raises(InvalidAnswerError, match="outside the repository"):
        parse(docs_repo, RESET, "../outside.txt")


def test_a_section_removed_after_the_ingestion_is_rejected(docs_repo: Path) -> None:
    (docs_repo / "docs" / "auth.md").write_text("# Auth\ntext\n", encoding="utf-8")

    with pytest.raises(InvalidAnswerError, match="index is outdated"):
        parse(docs_repo, RESET)
