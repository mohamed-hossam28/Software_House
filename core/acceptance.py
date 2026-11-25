"""
core/acceptance.py
──────────────────
Acceptance scenarios: the black-box tests of the running app the Test agent
writes from the requirements and the API contracts, never from the code.

One home for:
  - the agreed scenario shape (`AcceptanceScenario`, its `ScenarioStep`s), the
    requirements a scenario cannot test over HTTP (`NotTestableRequirement`)
    and the scenarios dropped after too many fixes (`DroppedScenario`);
  - the contract validator (`validate_scenario`): deterministic, it checks that
    every step's method and path match an API contract entry and that every
    expected field exists in that entry's response.

Agreed scenario shape:

    {"name": "...", "requirement": "FR-004",
     "steps": [{"call": "PATCH /todos/{todo_id}", "body": {"completed": true},
                "expect": {"status": 200, "fields": {"completed": true}},
                "save": {"todo_id": "id"}}]}

A `{name}` segment in a step's path is a value saved by an earlier step.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Literal, Optional

from pydantic import BaseModel, Field, field_validator

#: The HTTP methods a step may call.
HTTP_METHODS: tuple[str, ...] = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")

#: How many times a scenario is sent back to the Test agent before it is dropped.
MAX_SCENARIO_FIXES = 2

_CALL_RE = re.compile(rf"^({'|'.join(HTTP_METHODS)}) (/\S*)$")
_PARAM_RE = re.compile(r"^\{[^{}/]+\}$")


class StepExpectation(BaseModel):
    """What a step's response must be: its status, and a subset of its fields."""
    status: int = Field(ge=100, le=599)
    fields: dict[str, Any] = Field(default_factory=dict)


class ScenarioStep(BaseModel):
    """One HTTP call of a scenario: what it sends, what must come back, what it saves."""
    call: str                                              # "METHOD /path", e.g. "PATCH /todos/{todo_id}"
    body: Any = None                                       # JSON request body; None sends none
    expect: StepExpectation
    save: dict[str, str] = Field(default_factory=dict)     # saved name -> response field

    @field_validator("call", mode="before")
    @classmethod
    def _normalise_call(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        parts = value.split()
        if len(parts) != 2:
            raise ValueError(f"a step's call is 'METHOD /path', got {value!r}")
        call = f"{parts[0].upper()} {parts[1]}"
        if not _CALL_RE.match(call):
            raise ValueError(
                f"a step's call is 'METHOD /path' with METHOD one of {', '.join(HTTP_METHODS)}, got {value!r}"
            )
        return call

    @property
    def method(self) -> str:
        return self.call.split(" ", 1)[0]

    @property
    def path(self) -> str:
        return self.call.split(" ", 1)[1]


class AcceptanceScenario(BaseModel):
    """One black-box test of the running app, covering one requirement."""
    name: str = Field(min_length=1, pattern=r"\S")
    requirement: str = Field(min_length=1, pattern=r"\S")   # e.g. "FR-004"
    steps: list[ScenarioStep] = Field(min_length=1)


class NotTestableRequirement(BaseModel):
    """A requirement no HTTP call can test (e.g. "completed todos show strikethrough"), with why."""
    requirement: str = Field(min_length=1, pattern=r"\S")
    reason: str = Field(min_length=1, pattern=r"\S")


class DroppedScenario(BaseModel):
    """A scenario still wrong after MAX_SCENARIO_FIXES fixes: dropped, with why."""
    scenario: AcceptanceScenario
    reason: str = ""
    fixes: int = 0


class TestAgentOutput(BaseModel):
    """The Test agent's reply: its scenarios and the requirements it cannot test over HTTP."""
    __test__ = False  # not a pytest test class

    scenarios: list[AcceptanceScenario] = Field(default_factory=list)
    not_testable_by_api: list[NotTestableRequirement] = Field(default_factory=list)


# ── Contract validator ──────────────────────────────────────────────────────

class ScenarioViolation(BaseModel):
    """One way a scenario step disagrees with the API contract."""
    step: int                                               # 1-based step number
    kind: Literal["unknown_route", "unknown_field"]
    message: str


def _segments(path: str) -> list[str]:
    path = path.split("?", 1)[0].split("#", 1)[0]
    return [s for s in path.strip().split("/") if s]


def _match_score(step_segments: list[str], contract_path: str) -> Optional[int]:
    """How specifically *contract_path* matches the step's path (literal segments matched); None: no match."""
    contract_segments = _segments(contract_path)
    if len(contract_segments) != len(step_segments):
        return None
    score = 0
    for ours, theirs in zip(step_segments, contract_segments):
        if _PARAM_RE.match(theirs):
            continue                      # a contract parameter takes any value
        if _PARAM_RE.match(ours) or ours != theirs:
            return None                   # a saved value only fills a contract parameter
        score += 1
    return score


def match_contract(method: str, path: str, contracts: Iterable[Any]) -> Optional[Any]:
    """
    The API contract entry a call of *method* *path* reaches: the same method and
    a path whose literal segments match (the most specific one when several do,
    so `/todos/count` beats `/todos/{id}`). None when no entry matches.
    """
    step_segments = _segments(path)
    best, best_score = None, -1
    for contract in contracts:
        if str(contract.method).upper() != method.upper():
            continue
        score = _match_score(step_segments, contract.path)
        if score is not None and score > best_score:
            best, best_score = contract, score
    return best


def _field_root(field: str) -> str:
    """The top-level response field an expected field names: 'items.0.title' → 'items'."""
    return re.split(r"[.\[]", field, maxsplit=1)[0]


def validate_scenario(scenario: AcceptanceScenario, contracts: Iterable[Any]) -> list[ScenarioViolation]:
    """
    The contract validator: every way *scenario* disagrees with the API *contracts*.

    - unknown_route: no contract entry has the step's method and path;
    - unknown_field: a step expecting a success (2xx) status expects a field that
      is not in the matched entry's response. Fields of an error response are not
      checked: the contract describes only the success response.

    An empty list means the scenario may run.
    """
    contracts = list(contracts)
    violations: list[ScenarioViolation] = []
    for number, step in enumerate(scenario.steps, start=1):
        contract = match_contract(step.method, step.path, contracts)
        if contract is None:
            same_path = sorted({
                str(c.method).upper() for c in contracts
                if _match_score(_segments(step.path), c.path) is not None
            })
            hint = (
                f" (the contract has {', '.join(same_path)} for this path)" if same_path
                else " (no contract entry has this path)"
            )
            violations.append(ScenarioViolation(
                step=number, kind="unknown_route",
                message=f"step {number} calls `{step.call}`, which matches no API contract entry{hint}",
            ))
            continue
        if not 200 <= step.expect.status < 300:
            continue
        response = dict(contract.response_body or {})
        for field in step.expect.fields:
            if _field_root(field) not in response:
                known = ", ".join(response) or "none: the response has no body fields"
                violations.append(ScenarioViolation(
                    step=number, kind="unknown_field",
                    message=(
                        f"step {number} (`{step.call}`) expects field '{field}', which is not in the "
                        f"response of {str(contract.method).upper()} {contract.path} (response fields: {known})"
                    ),
                ))
    return violations


def render_violations(violations: Iterable[ScenarioViolation]) -> str:
    """The validator's violations as the failure a scenario fix receives."""
    lines = [f"- {v.message}" for v in violations]
    return "The contract validator rejected this scenario:\n" + "\n".join(lines)
