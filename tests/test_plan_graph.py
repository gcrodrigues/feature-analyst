"""The planning system: who sees what, who runs when, and what the critic stops."""

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from feature_analyst.agent import AgentError
from feature_analyst.agent_tools import AgentTool, ToolOutput
from feature_analyst.doc_search import SearchDocsArgs
from feature_analyst.openrouter import ChatFn, ChatResult, Message, OpenRouterError
from feature_analyst.plan_graph import NoFindingsError, Role, build_plan_graph
from feature_analyst.planning import run_planning
from tests.fake_model import FakeModel, read, submitted
from tests.plans import impact, one_file_plan, plan_data

FEATURE = "Limit the login attempts"


def question(specialist: str = "code_explorer", objective: str = "Where is login?"):
    return {
        "specialist": specialist,
        "objective": objective,
        "known": ["There is a login"],
        "expected": "The function that logs in",
    }


def route(*questions: dict[str, Any]) -> ChatResult:
    return submitted("submit_questions", {"requests": list(questions or [question()])})


def report(**changes: Any) -> ChatResult:
    finding = {
        "file": "src/auth.py",
        "excerpt": "def login(user):",
        "reason": "login is defined here",
    }
    return submitted("submit_findings", {"findings": [finding], **changes})


def draft(data: dict[str, Any] | None = None) -> ChatResult:
    return submitted("submit_plan", data or plan_data())


def verdict(*problems: str) -> ChatResult:
    return submitted("submit_verdict", {"problems": list(problems)})


INVENTED = one_file_plan(impact("src/session.py"))
"""A plan that changes a file that is not in the repository."""


def team(**models: ChatFn) -> dict[Role, ChatFn]:
    """The agents of a run that goes well, except for the ones given."""
    default: dict[Role, ChatFn] = {
        "router": FakeModel(route()),
        "code_explorer": FakeModel(read(), report()),
        "docs_researcher": FakeModel(),
        "planner": FakeModel(draft()),
        "critic": FakeModel(verdict()),
    }
    return {**default, **models}  # type: ignore[return-value]


def sent(model: ChatFn, call: int = 0) -> str:
    """Everything the model was sent in one call, as text."""
    assert isinstance(model, FakeModel)
    return json.dumps(model.calls[call][0], ensure_ascii=False)


def fake_search_docs() -> AgentTool:
    def run(_root: Path, _args: SearchDocsArgs) -> ToolOutput:
        section = ("docs/auth.md", "Auth > Password reset")
        return ToolOutput("A reset link expires", sections=(section,))

    return AgentTool("search_docs", "Search the docs.", SearchDocsArgs, run)


# The graph


def test_the_graph_has_exactly_the_documented_edges() -> None:
    edges = build_plan_graph().get_graph().edges

    assert {(e.source, e.target, e.conditional) for e in edges} == {
        ("__start__", "router", False),
        ("router", "specialist", True),
        ("specialist", "planner", False),
        ("planner", "check", False),
        ("check", "critic", True),
        ("check", "planner", True),
        ("check", "__end__", True),
        ("critic", "planner", True),
        ("critic", "__end__", True),
    }


def test_a_feature_request_becomes_an_approved_plan(sample_repo: Path) -> None:
    result = run_planning(sample_repo, FEATURE, team())

    assert result.approved
    assert result.drafts == 1
    assert [item.file for item in result.plan.impact] == [
        "src/auth.py",
        "tests/test_auth.py",
    ]
    assert result.findings[0].file == "src/auth.py"


# Context isolation


def test_the_planner_gets_the_findings_and_not_the_files_read(
    sample_repo: Path,
) -> None:
    agents = team()

    run_planning(sample_repo, FEATURE, agents)

    # The explorer read the whole file; only the excerpt it chose goes on.
    assert "check_password" in sent(agents["code_explorer"], 1)
    for role in ("planner", "critic"):
        text = sent(agents[role])
        assert "def login(user):" in text
        assert "login is defined here" in text
        assert "check_password" not in text
        assert "tool_calls" not in text


def test_a_specialist_gets_its_question_and_not_the_feature_request(
    sample_repo: Path,
) -> None:
    agents = team()

    run_planning(sample_repo, FEATURE, agents)

    text = sent(agents["code_explorer"])
    assert "Where is login?" in text
    assert "There is a login" in text
    assert "The function that logs in" in text
    assert FEATURE not in text


def test_two_runs_of_the_same_specialist_do_not_share_messages(
    sample_repo: Path,
) -> None:
    calls: list[list[Message]] = []

    def explorer(messages: list[Message], tools: list[Message]) -> ChatResult:
        calls.append(list(messages))
        return read() if len(messages) == 2 else report()

    agents = team(
        router=FakeModel(route(question(objective="AAA?"), question(objective="BBB?"))),
        code_explorer=explorer,
    )

    result = run_planning(sample_repo, FEATURE, agents)

    texts = [json.dumps(messages) for messages in calls]
    assert len(texts) == 4
    assert all(("AAA?" in text) != ("BBB?" in text) for text in texts)
    assert len(result.findings) == 2


# Router


def test_specialists_run_at_the_same_time(docs_repo: Path) -> None:
    # Each one waits for the other to start: one after the other, this would time out.
    both_started = threading.Barrier(2, timeout=5)

    def waiting(model: FakeModel) -> ChatFn:
        def chat_fn(messages: list[Message], tools: list[Message]) -> ChatResult:
            if not model.calls:
                both_started.wait()
            return model(messages, tools)

        return chat_fn

    docs_finding = {
        "file": "docs/auth.md",
        "section": "Auth > Password reset",
        "excerpt": "A reset link expires",
        "reason": "links expire",
    }
    agents = team(
        router=FakeModel(route(question(), question("docs_researcher", "Expiry?"))),
        code_explorer=waiting(FakeModel(read(), report())),
        docs_researcher=waiting(
            FakeModel(
                submitted("search_docs", {"query": "expiry"}),
                report(findings=[docs_finding]),
            )
        ),
    )

    result = run_planning(docs_repo, FEATURE, agents, [fake_search_docs()])

    # In the order of the questions, whoever finishes first.
    assert [f.file for f in result.findings] == ["src/auth.py", "docs/auth.md"]


def test_the_router_cannot_call_a_specialist_that_is_not_available(
    sample_repo: Path,
) -> None:
    model = FakeModel(route(question("docs_researcher")), route())

    result = run_planning(sample_repo, FEATURE, team(router=model))

    assert "- docs_researcher:" not in sent(model)
    assert "docs_researcher is not available" in model.calls[1][0][-1]["content"]
    assert [r.specialist for r in result.requests] == ["code_explorer"]


def test_the_router_sees_the_top_level_of_the_repository(sample_repo: Path) -> None:
    agents = team()

    run_planning(sample_repo, FEATURE, agents)

    assert "README.md, src/" in sent(agents["router"])


# Specialists


def test_each_specialist_has_only_its_tools(docs_repo: Path) -> None:
    explorer = FakeModel(read(), report())
    researcher = FakeModel(report(findings=[], not_found=["nothing"]))
    agents = team(
        router=FakeModel(route(question(), question("docs_researcher"))),
        code_explorer=explorer,
        docs_researcher=researcher,
    )

    run_planning(docs_repo, FEATURE, agents, [fake_search_docs()])

    def names(model: FakeModel) -> list[str]:
        return [tool["function"]["name"] for tool in model.calls[0][1]]

    assert names(explorer) == [
        "list_files",
        "read_file",
        "search_code",
        "submit_findings",
    ]
    assert names(researcher) == ["search_docs", "read_file", "submit_findings"]


def test_a_finding_that_is_not_in_the_file_goes_back_to_the_specialist(
    sample_repo: Path,
) -> None:
    invented = {"file": "src/auth.py", "excerpt": "def logout():", "reason": "x"}
    explorer = FakeModel(read(), report(findings=[invented]), report())

    result = run_planning(sample_repo, FEATURE, team(code_explorer=explorer))

    assert "excerpt is not in the file" in explorer.calls[2][0][-1]["content"]
    assert [f.excerpt for f in result.findings] == ["def login(user):"]


def test_the_last_calls_of_a_specialist_are_kept_for_submitting(
    sample_repo: Path,
) -> None:
    explorer = FakeModel(read(call_id="a"), read(call_id="b"), report())

    run_planning(sample_repo, FEATURE, team(code_explorer=explorer), max_iterations=5)

    offered = [[t["function"]["name"] for t in tools] for _, tools in explorer.calls]
    assert "read_file" in offered[1]
    assert offered[2] == ["submit_findings"]
    assert "No more investigation" in explorer.calls[2][0][-1]["content"]


def test_a_specialist_that_never_reports_is_a_gap_for_the_planner(
    sample_repo: Path,
) -> None:
    def explorer(messages: list[Message], tools: list[Message]) -> ChatResult:
        if "Stuck?" in json.dumps(messages):
            return read()
        return read() if len(messages) == 2 else report()

    agents = team(
        router=FakeModel(route(question(objective="Stuck?"), question())),
        code_explorer=explorer,
    )

    result = run_planning(sample_repo, FEATURE, agents, max_iterations=4)

    assert result.approved
    assert "limit of 4 model calls" in result.not_found[0]
    assert "limit of 4 model calls" in sent(agents["planner"])


def test_without_any_finding_there_is_no_plan(sample_repo: Path) -> None:
    explorer = FakeModel(report(findings=[], not_found=["there is no login"]))
    agents = team(code_explorer=explorer)

    with pytest.raises(NoFindingsError, match="there is no login"):
        run_planning(sample_repo, FEATURE, agents)

    assert isinstance(agents["planner"], FakeModel)
    assert agents["planner"].calls == []


def test_an_api_failure_in_a_specialist_ends_the_run(sample_repo: Path) -> None:
    def down(messages: list[Message], tools: list[Message]) -> ChatResult:
        raise OpenRouterError("OpenRouter returned 500: down")

    with pytest.raises(OpenRouterError, match="down"):
        run_planning(sample_repo, FEATURE, team(code_explorer=down))


# Critic


def test_a_plan_with_a_file_that_does_not_exist_is_rejected(
    sample_repo: Path,
) -> None:
    """The planner insists on an invented file: the plan is never approved, and the
    model of the critic is never asked."""
    planner = FakeModel(draft(INVENTED), draft(INVENTED), draft(INVENTED))
    critic = FakeModel(verdict())

    result = run_planning(sample_repo, FEATURE, team(planner=planner, critic=critic))

    assert not result.approved
    assert "src/session.py does not exist" in result.problems[0]
    assert result.drafts == 3
    assert critic.calls == []


def test_the_planner_can_fix_an_invented_file(sample_repo: Path) -> None:
    planner = FakeModel(draft(INVENTED), draft())

    result = run_planning(sample_repo, FEATURE, team(planner=planner))

    assert result.approved
    assert result.drafts == 2
    second = sent(planner, 1)
    assert "Your previous plan" in second
    assert "src/session.py does not exist" in second
    # A new conversation each time: the previous plan is input, not history.
    assert [m["role"] for m in planner.calls[1][0]] == ["system", "user"]


def test_a_problem_found_by_the_model_goes_back_to_the_planner(
    sample_repo: Path,
) -> None:
    planner = FakeModel(draft(), draft())
    critic = FakeModel(verdict("nothing resets the counter"), verdict())

    result = run_planning(sample_repo, FEATURE, team(planner=planner, critic=critic))

    assert result.approved
    assert result.drafts == 2
    assert "nothing resets the counter" in sent(planner, 1)


def test_the_planner_gets_at_most_two_revisions(sample_repo: Path) -> None:
    planner = FakeModel(*[draft() for _ in range(5)])
    critic = FakeModel(*[verdict(f"problem {n}") for n in range(1, 6)])

    result = run_planning(sample_repo, FEATURE, team(planner=planner, critic=critic))

    assert not result.approved
    assert result.problems == ["problem 3"]
    assert len(planner.calls) == 3
    assert len(critic.calls) == 3


def test_both_layers_share_the_same_two_revisions(sample_repo: Path) -> None:
    planner = FakeModel(draft(INVENTED), draft(), draft(INVENTED), draft())
    critic = FakeModel(verdict("incomplete"))

    result = run_planning(sample_repo, FEATURE, team(planner=planner, critic=critic))

    assert not result.approved
    assert len(planner.calls) == 3


def test_a_planner_that_never_follows_the_format_ends_the_run(
    sample_repo: Path,
) -> None:
    planner = FakeModel(*[draft(plan_data(impact=[])) for _ in range(3)])

    with pytest.raises(AgentError, match="No valid submit_plan after 3 attempts"):
        run_planning(sample_repo, FEATURE, team(planner=planner))
