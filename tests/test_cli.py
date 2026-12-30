"""The command line, with the agent replaced by a stub (no network)."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from feature_analyst import cli, session
from feature_analyst.agent import AgentResult, IterationLimitError
from feature_analyst.answer import FinalAnswer, SectionCitation
from feature_analyst.openrouter import DEFAULT_MODEL, OpenRouterError
from tests.fake_model import SUBMIT, FakeModel, read, reply, tool_call

ANSWER = AgentResult(
    answer=FinalAnswer(answer="Login is in auth.py.", cited_files=["src/auth.py"]),
    model_calls=3,
    tool_calls=2,
    cost=0.0012,
)


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the real .env and the saved conversations out of the tests."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(cli, "DEFAULT_DB", tmp_path / "home" / "checkpoints.sqlite")


def stub_agent(
    monkeypatch: pytest.MonkeyPatch, result: AgentResult | Exception = ANSWER
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_run_agent(root: Path, question: str, **kwargs: Any) -> AgentResult:
        seen.update(root=root, question=question, **kwargs)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(cli, "run_agent", fake_run_agent)
    return seen


def test_prints_answer_and_cited_files(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = stub_agent(monkeypatch)

    code = cli.main(["--repo", str(sample_repo), "--quiet", "Where is login?"])

    out, err = capsys.readouterr()
    assert code == 0
    assert out == "Login is in auth.py.\n\nFiles:\n- src/auth.py\n"
    assert "3 model calls · 2 tool calls · cost $0.0012" in err
    assert seen["root"] == sample_repo
    assert seen["question"] == "Where is login?"
    assert seen["max_iterations"] == 15


def test_default_model_and_override(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stub_agent(monkeypatch)

    cli.main(["--repo", str(sample_repo), "q"])
    assert DEFAULT_MODEL in capsys.readouterr().err

    monkeypatch.setenv("OPENROUTER_MODEL", "env/model")
    cli.main(["--repo", str(sample_repo), "q"])
    assert "env/model" in capsys.readouterr().err

    cli.main(["--repo", str(sample_repo), "--model", "flag/model", "q"])
    assert "flag/model" in capsys.readouterr().err


def test_missing_repo_folder_exits_with_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["--repo", str(tmp_path / "nope"), "q"])

    assert code == 2
    assert "--repo is not a folder" in capsys.readouterr().err


def test_max_iterations_below_one_exits_with_2(
    sample_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["--repo", str(sample_repo), "--max-iterations", "0", "q"])

    assert code == 2
    assert "at least 1" in capsys.readouterr().err


def test_missing_api_key_exits_with_1(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")

    code = cli.main(["--repo", str(sample_repo), "q"])

    assert code == 1
    assert "OPENROUTER_API_KEY is not set" in capsys.readouterr().err


def test_agent_error_exits_with_1(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stub_agent(
        monkeypatch, IterationLimitError("No valid answer after 15 model calls.")
    )

    code = cli.main(["--repo", str(sample_repo), "q"])

    assert code == 1
    assert "error: No valid answer after 15 model calls." in capsys.readouterr().err


def fake_chat(monkeypatch: pytest.MonkeyPatch, model: FakeModel) -> None:
    """Run the real agent and database, faking only the call to OpenRouter."""

    def chat(_client: Any, _model: str, messages: Any, tools: Any) -> Any:
        return model(messages, tools)

    monkeypatch.setattr(session, "chat", chat)


def test_a_conversation_continues_in_another_run_by_its_id(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = FakeModel(read(), reply(tool_call("submit_answer", SUBMIT, "s1")))
    fake_chat(monkeypatch, first)
    assert cli.main(["--repo", str(sample_repo), "Where is login?"]) == 0
    thread_id = capsys.readouterr().err.split("--thread ")[1].strip()

    second = FakeModel(reply(tool_call("submit_answer", SUBMIT, "s2")))
    fake_chat(monkeypatch, second)
    code = cli.main(["--repo", str(sample_repo), "--thread", thread_id, "Sure?"])

    assert code == 0
    sent = [m["content"] for m in second.calls[0][0] if m["role"] == "user"]
    assert sent == ["Where is login?", "Sure?"]
    assert "1 model calls · 0 tool calls" in capsys.readouterr().err


def test_unknown_thread_exits_with_1(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_chat(monkeypatch, FakeModel())

    code = cli.main(["--repo", str(sample_repo), "--thread", "nope", "q"])

    assert code == 1
    assert "No saved conversation with id nope" in capsys.readouterr().err


def test_the_conversation_id_is_shown_when_the_run_fails(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = stub_agent(monkeypatch, OpenRouterError("OpenRouter returned 500: x"))

    assert cli.main(["--repo", str(sample_repo), "q"]) == 1

    assert f"conversation {seen['thread_id']}\n" in capsys.readouterr().err


def test_a_database_that_cannot_be_opened_exits_with_1(
    sample_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "bad.sqlite"
    db.write_text("this is not a database, just some text" * 50, encoding="utf-8")

    code = cli.main(["--repo", str(sample_repo), "--db", str(db), "q"])

    assert code == 1
    assert "error: " in capsys.readouterr().err


# --- cost of a failed run ---


def test_the_cost_is_shown_when_the_limit_is_reached(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_chat(monkeypatch, FakeModel(read(), read()))

    code = cli.main(["--repo", str(sample_repo), "--max-iterations", "2", "q"])

    err = capsys.readouterr().err
    assert code == 1
    assert "error: No valid answer after 2 model calls" in err
    assert f"{DEFAULT_MODEL} · 2 model calls · cost $0.0020\n" in err


def test_the_cost_before_an_api_failure_is_shown(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    replies = [read()]

    def chat(*_: Any) -> Any:
        if replies:
            return replies.pop()
        raise OpenRouterError("OpenRouter returned 500: down")

    monkeypatch.setattr(session, "chat", chat)

    assert cli.main(["--repo", str(sample_repo), "q"]) == 1

    err = capsys.readouterr().err
    assert "1 model calls · cost $0.0010 · 1 failed request, cost not reported" in err


def test_no_cost_is_shown_when_the_model_was_never_called(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_chat(monkeypatch, FakeModel())

    cli.main(["--repo", str(sample_repo), "--thread", "nope", "q"])

    assert "cost" not in capsys.readouterr().err


# --- documentation search ---


def test_an_unreachable_database_only_turns_search_docs_off(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:1/db")
    seen = stub_agent(monkeypatch)

    assert cli.main(["--repo", str(sample_repo), "q"]) == 0

    assert seen["extra_tools"] == []
    assert "search_docs is off" in capsys.readouterr().err


def test_a_repository_without_an_index_only_turns_search_docs_off(
    db_url: str,
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", db_url)
    seen = stub_agent(monkeypatch)

    assert cli.main(["--repo", str(sample_repo), "q"]) == 0

    assert seen["extra_tools"] == []
    assert "feature-analyst-ingest" in capsys.readouterr().err


def test_cited_sections_are_printed(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    citation = SectionCitation(file="docs/auth.md", section="Auth > Reset")
    answer = FinalAnswer(answer="Yes.", cited_files=[], cited_sections=[citation])
    stub_agent(monkeypatch, replace(ANSWER, answer=answer))

    cli.main(["--repo", str(sample_repo), "q"])

    out = capsys.readouterr().out
    assert out == "Yes.\n\nDocumentation:\n- docs/auth.md § Auth > Reset\n"
