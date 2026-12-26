"""The command line, with the agent replaced by a stub (no network)."""

from pathlib import Path
from typing import Any

import pytest

from feature_analyst import cli
from feature_analyst.agent import AgentResult, IterationLimitError
from feature_analyst.answer import FinalAnswer
from feature_analyst.openrouter import DEFAULT_MODEL

ANSWER = AgentResult(
    answer=FinalAnswer(answer="Login is in auth.py.", cited_files=["src/auth.py"]),
    model_calls=3,
    tool_calls=2,
    cost=0.0012,
)


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real .env out of the tests."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)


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
