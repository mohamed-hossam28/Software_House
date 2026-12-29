"""Typed boundary for the scripted specialist and its Orchestrator."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, revalidate_instances="always")


class Invocation(Envelope):
    invocation_id: Text
    project_id: Text
    revision: int = Field(gt=0)
    ticket_id: Text
    role: Text
    capability: Text
    permissions: list[Literal["read_prompt"]]
    dependencies: list[Text]
    context_refs: list[Text] = Field(min_length=1)
    budget_ref: Text
    remaining_tokens: int = Field(ge=0)
    prompt: Text


class Usage(Envelope):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class Artifact(Envelope):
    kind: Literal["requirements_summary"]
    summary: Text


class Result(Envelope):
    invocation_id: Text
    status: Literal["submitted", "blocked", "failed"]
    artifacts: list[Artifact]
    evidence: list[Text]
    problems: list[Text]
    usage: Usage
    suggested_action: Literal["review", "pause", "revise"]


@dataclass(frozen=True)
class Specialist:
    capabilities: frozenset[str]
    entry_point: Callable[[Invocation], Result]
    input_schema: type[Invocation]
    output_schema: type[Result]


def scripted_requirements(request: Invocation) -> Result:
    return Result(
        invocation_id=request.invocation_id,
        status="submitted",
        artifacts=[Artifact(kind="requirements_summary", summary=request.prompt)],
        evidence=request.context_refs,
        problems=[],
        usage=Usage(input_tokens=0, output_tokens=0),
        suggested_action="review",
    )


REQUIREMENTS = Specialist(frozenset({"summarize_request"}), scripted_requirements, Invocation, Result)
