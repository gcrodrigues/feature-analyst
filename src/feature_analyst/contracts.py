"""What agents say to each other. Nothing else crosses from one agent to another.

Every description below is sent to a model as part of a tool schema, so it is also an
instruction.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SpecialistName = Literal["code_explorer", "docs_researcher"]

MAX_REQUESTS = 4
MAX_FINDINGS = 15
MAX_EXCERPT_CHARS = 1_500


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Router -> specialist


class SpecialistRequest(Contract):
    specialist: SpecialistName = Field(description="Who should answer.")
    objective: str = Field(
        min_length=1,
        description=(
            "The question to answer, complete on its own: the specialist sees neither "
            "the feature request nor the other questions."
        ),
    )
    known: list[str] = Field(
        default=[],
        description=(
            "Facts from the feature request that the specialist needs. Do not include "
            "guesses about the code."
        ),
    )
    expected: str = Field(
        min_length=1,
        description="What the findings must show for the question to be answered.",
    )


class RoutingDecision(Contract):
    requests: list[SpecialistRequest] = Field(
        min_length=1,
        max_length=MAX_REQUESTS,
        description="One item per question. Questions run in parallel.",
    )


# Specialist -> planner


class Finding(Contract):
    file: str = Field(description="Path relative to the repository root.")
    section: str | None = Field(
        default=None,
        description=(
            "For a passage returned by search_docs: its section, copied exactly. "
            "Otherwise leave it out."
        ),
    )
    excerpt: str = Field(
        min_length=1,
        max_length=MAX_EXCERPT_CHARS,
        description=(
            "The lines that matter, copied exactly from the file, consecutive and "
            "without line numbers. Keep it short."
        ),
    )
    reason: str = Field(
        min_length=1, description="What this excerpt shows about the question."
    )


class SpecialistReport(Contract):
    findings: list[Finding] = Field(
        max_length=MAX_FINDINGS, description="The evidence, most important first."
    )
    not_found: list[str] = Field(
        default=[],
        description="What was asked and you could not find, one item each.",
    )

    @model_validator(mode="after")
    def _says_something(self) -> Self:
        if not self.findings and not self.not_found:
            raise ValueError("give at least one finding, or say what was not found")
        return self


# Planner -> critic, and the final result


class ImpactItem(Contract):
    file: str = Field(description="Path relative to the repository root.")
    action: Literal["modify", "create", "delete"] = Field(
        description="modify and delete need a file that exists; create, one that does not."
    )
    reason: str = Field(min_length=1, description="What changes in it and why.")
    evidence: list[int] = Field(
        description=(
            "Numbers of the findings that support this item. Required for modify and "
            "delete."
        )
    )


class PlanStep(Contract):
    description: str = Field(min_length=1, description="What to do in this step.")
    files: list[str] = Field(
        description="Files this step touches. All of them must be in the impact list."
    )


class FeaturePlan(Contract):
    summary: str = Field(
        min_length=1, description="The change and the approach, in a few sentences."
    )
    impact: list[ImpactItem] = Field(
        min_length=1, description="Every file that changes, one item per file."
    )
    risks: list[str] = Field(
        description="What can break or behave in a way the request does not expect."
    )
    steps: list[PlanStep] = Field(
        min_length=1, description="The implementation, in order, tests included."
    )
    open_questions: list[str] = Field(
        default=[],
        description="What the findings do not answer and someone has to check.",
    )


# Critic -> planner


class Verdict(Contract):
    """Approval is `problems` being empty, so the two can never contradict."""

    problems: list[str] = Field(
        description=(
            "What makes the plan wrong or incomplete, one item each, saying how to "
            "fix it. Empty approves the plan."
        )
    )
    notes: list[str] = Field(
        default=[],
        description="Remarks that do not block the plan, such as style or wording.",
    )
