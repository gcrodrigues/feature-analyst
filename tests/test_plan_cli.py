"""feature-analyst-plan and feature-analyst-compare, faking only the model."""

import json
from pathlib import Path
from typing import Any

import pytest

from feature_analyst import compare, plan_cli, session
from feature_analyst.openrouter import ChatResult, OpenRouterError
from tests.fake_model import read, submitted
from tests.plans import impact, one_file_plan, plan_data

FINDING = {"file": "src/auth.py", "excerpt": "def login(user):", "reason": "here"}
QUESTION = {"specialist": "code_explorer", "objective": "Where?", "expected": "x"}
PLAN_TEXT = "Change src/auth.py and create tests/test_auth.py."


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (plan_cli, compare):
        monkeypatch.setattr(module, "load_dotenv", lambda: False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)


def fake_openrouter(
    monkeypatch: pytest.MonkeyPatch,
    plan: dict[str, Any] | None = None,
    fail_on: str = "",
) -> None:
    """One model for every agent: it answers by the submission tool it is offered."""

    def chat(_client: Any, _model: str, messages: Any, tools: Any) -> ChatResult:
        tool = tools[-1]["function"]["name"]
        if tool == fail_on:
            raise OpenRouterError("OpenRouter returned 500: down")
        if tool in ("submit_findings", "submit_answer") and len(messages) == 2:
            return read()
        arguments: dict[str, dict[str, object]] = {
            "submit_questions": {"requests": [QUESTION]},
            "submit_findings": {"findings": [FINDING]},
            "submit_plan": plan or plan_data(),
            "submit_verdict": {"problems": [], "notes": ["Name the limit."]},
            "submit_answer": {"answer": PLAN_TEXT, "cited_files": ["src/auth.py"]},
        }
        return submitted(tool, arguments[tool])

    monkeypatch.setattr(session, "chat", chat)


def test_prints_the_report_the_plan_and_the_usage(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_openrouter(monkeypatch)

    code = plan_cli.main(["--repo", str(sample_repo), "Limit login"])

    out, err = capsys.readouterr()
    assert code == 0
    assert "- `src/auth.py` (modify): login has to count the attempts [1]" in out
    assert "1. Count attempts in login. (`src/auth.py`)" in out
    assert "[1] src/auth.py: here" in out
    assert "Approved.\n\nNotes:\n- Name the limit." in out
    assert "router: question 1 to code_explorer: Where?" in err
    assert "code_explorer (question 1) [1] read_file" in err
    assert [line.split()[:2] for line in err.splitlines()[-5:]] == [
        ["router", "1"],
        ["code_explorer", "2"],
        ["planner", "1"],
        ["critic", "1"],
        ["total", "5"],
    ]


def test_a_rejected_plan_is_printed_as_such_and_exits_with_3(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_openrouter(monkeypatch, one_file_plan(impact("src/session.py")))

    code = plan_cli.main(["--repo", str(sample_repo), "--quiet", "x"])

    out = capsys.readouterr().out
    assert code == 3
    assert "NOT approved. Still wrong:\n- impact: src/session.py does not exist" in out


def test_a_failure_shows_what_was_spent_before_it(
    sample_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_openrouter(monkeypatch, fail_on="submit_plan")

    code = plan_cli.main(["--repo", str(sample_repo), "--quiet", "x"])

    err = capsys.readouterr().err
    assert code == 1
    assert "error: OpenRouter returned 500: down" in err
    assert "$0.0030" in err


@pytest.mark.parametrize(
    "arguments", [["--repo", "/nope", "x"], ["--max-iterations", "0", "x"]]
)
def test_bad_options_exit_with_2(sample_repo: Path, arguments: list[str]) -> None:
    assert plan_cli.main(["--repo", str(sample_repo), *arguments]) == 2


# --- comparison ---


@pytest.fixture
def case_file(tmp_path: Path) -> Path:
    expected = [
        {"file": "src/auth.py", "reason": "login"},
        {"file": "src/main.py", "reason": "calls login"},
    ]
    case = {"source": "s", "commit": "c", "feature": "f", "expected_files": expected}
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case), encoding="utf-8")
    return path


@pytest.fixture
def with_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_plan_graph import fake_search_docs

    monkeypatch.setattr(
        compare, "search_docs_tools", lambda *_args: [fake_search_docs()]
    )


@pytest.mark.usefixtures("with_docs")
def test_compare_measures_both_systems_and_saves_the_texts(
    sample_repo: Path,
    case_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_openrouter(monkeypatch)

    code = compare.main(
        ["--repo", str(sample_repo), "--case", str(case_file), "--runs", "2"]
    )

    assert code == 0
    saved = json.loads((case_file.parent / "results" / "case.json").read_text())
    runs = saved["runs"]
    assert [(r["system"], r["run"]) for r in runs] == [
        ("single agent", 1),
        ("multi-agent", 1),
        ("single agent", 2),
        ("multi-agent", 2),
    ]
    assert [r["model_calls"] for r in runs[:2]] == [2, 5]
    for r in runs:
        assert r["expected_found"] == ["src/auth.py"]
        assert r["expected_missing"] == ["src/main.py"]
        assert r["missing_paths"] == ["tests/test_auth.py"]
    assert runs[0]["output"] == PLAN_TEXT
    assert runs[1]["details"]["approved"] is True
    assert "[2] answer accepted" in runs[0]["steps"]
    assert "critic: approved" in runs[1]["steps"]
    assert "1/2" in capsys.readouterr().out


@pytest.mark.usefixtures("with_docs")
def test_a_failed_run_is_a_result_and_the_other_runs_go_on(
    sample_repo: Path,
    case_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_openrouter(monkeypatch, fail_on="submit_verdict")

    code = compare.main(
        ["--repo", str(sample_repo), "--case", str(case_file), "--runs", "1"]
    )

    single, multi = json.loads(
        (case_file.parent / "results" / "case.json").read_text()
    )["runs"]
    assert code == 0
    assert single["error"] is None
    assert multi["error"] == "OpenRouterError: OpenRouter returned 500: down"
    assert multi["cost"] == pytest.approx(0.004)


@pytest.mark.usefixtures("with_docs")
def test_the_single_agent_also_has_calls_kept_for_submitting(
    sample_repo: Path, case_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that only stops reading when it has nothing else to call."""
    fake_openrouter(monkeypatch)
    submit = session.chat

    def keeps_reading(client: Any, model: str, messages: Any, tools: Any) -> ChatResult:
        return read() if len(tools) > 1 else submit(client, model, messages, tools)

    monkeypatch.setattr(session, "chat", keeps_reading)
    options = ["--runs", "1", "--max-iterations", "6"]

    compare.main(["--repo", str(sample_repo), "--case", str(case_file), *options])

    saved = json.loads((case_file.parent / "results" / "case.json").read_text())
    single = saved["runs"][0]
    assert single["error"] is None
    assert single["model_calls"] == 4


def test_compare_does_not_start_without_the_documentation_index(
    sample_repo: Path,
    case_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_openrouter(monkeypatch, fail_on="submit_answer")

    code = compare.main(["--repo", str(sample_repo), "--case", str(case_file)])

    assert code == 1
    assert "needs search_docs" in capsys.readouterr().err
