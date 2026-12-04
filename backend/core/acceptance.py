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
    every step's method and path match an API contract entry, that its expected
    status and fields fit that entry, that every `{name}` placeholder was saved
    by an earlier step, and that the scenario's requirement id is known.

Agreed scenario shape:

    {"name": "...", "requirement": "FR-004",
     "steps": [{"call": "PATCH /todos/{todo_id}", "body": {"completed": true},
                "expect": {"status": 200, "fields": {"completed": true}},
                "save": {"todo_id": "id"}}]}

A body or expected-field value `{"$repeat": "a", "times": 200}` is expanded
into the exact string ("a" 200 times) when the scenario is parsed, so a
scenario never has to spell out a long string by hand; long_string_lengths
lists the exact lengths of a scenario's long strings for whoever judges it.

A `{name}` segment in a step's path, or in a header value (e.g.
`{"Authorization": "Bearer {token}"}`), is a value saved by an earlier step. In a
body, only a string that is exactly `{name}` is checked as one (the runner
substitutes saved names anywhere in body strings and leaves other braces alone).
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Iterable, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator

if TYPE_CHECKING:  # core.state imports this module
    from backend.core.state import SRSData

#: The HTTP methods a step may call.
HTTP_METHODS: tuple[str, ...] = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")

#: How many times a scenario is sent back to the Test agent before it is dropped.
MAX_SCENARIO_FIXES = 2

_CALL_RE = re.compile(rf"^({'|'.join(HTTP_METHODS)}) (/\S*)$")
_PARAM_RE = re.compile(r"^\{[^{}/]+\}$")
_PLACEHOLDER_RE = re.compile(r"\{([^{}/]+)\}")

#: An error status every route may answer with: the framework's request validation error (FastAPI).
VALIDATION_ERROR_STATUS = 422


def requirement_ids(srs: "SRSData") -> dict[str, str]:
    """The requirements by id: functional FR-001..., then non-functional NFR-001..."""
    ids = {f"FR-{i:03d}": text for i, text in enumerate(srs.functional_requirements, start=1)}
    ids.update({f"NFR-{i:03d}": text for i, text in enumerate(srs.non_functional_requirements, start=1)})
    return ids


#: The key of a repeat value: {"$repeat": "<text>", "times": <count>}.
REPEAT_KEY = "$repeat"
#: Largest count a repeat value may ask for.
MAX_REPEAT = 100_000
#: Shortest string whose length long_string_lengths reports.
LONG_STRING = 20


def expand_repeats(value: Any) -> Any:
    """*value* with every well-formed repeat value replaced by its string.

    A repeat value is an object with exactly the keys "$repeat" (a string) and
    "times" (an integer from 0 to MAX_REPEAT); anything else is left alone.
    """
    if isinstance(value, dict):
        times = value.get("times")
        if (
            set(value) == {REPEAT_KEY, "times"}
            and isinstance(value[REPEAT_KEY], str)
            and isinstance(times, int) and not isinstance(times, bool)
            and 0 <= times <= MAX_REPEAT
        ):
            return value[REPEAT_KEY] * times
        return {k: expand_repeats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_repeats(v) for v in value]
    return value


class StepExpectation(BaseModel):
    """What a step's response must be: its status, and a subset of its fields."""
    status: int = Field(ge=100, le=599)
    fields: dict[str, Any] = Field(default_factory=dict)

    @field_validator("fields", mode="before")
    @classmethod
    def _expand_repeats(cls, value: Any) -> Any:
        return expand_repeats(value)


class ScenarioStep(BaseModel):
    """One HTTP call of a scenario: what it sends, what must come back, what it saves."""
    call: str                                              # "METHOD /path", e.g. "PATCH /todos/{todo_id}"
    body: Any = None                                       # JSON request body; None sends none
    headers: dict[str, str] = Field(default_factory=dict)  # request headers; values may hold {saved_name}
    expect: StepExpectation
    save: dict[str, str] = Field(default_factory=dict)     # saved name -> response field

    @field_validator("body", mode="before")
    @classmethod
    def _expand_repeats(cls, value: Any) -> Any:
        return expand_repeats(value)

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


def long_string_lengths(scenario: "AcceptanceScenario", minimum: int = LONG_STRING) -> list[str]:
    """One line per string of at least *minimum* characters in the scenario's
    bodies and expected fields, with its exact length:
    `step 1 body.title: 257 characters`."""
    lines: list[str] = []

    def walk(value: Any, where: str) -> None:
        if isinstance(value, str):
            if len(value) >= minimum:
                lines.append(f"{where}: {len(value)} characters")
        elif isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f"{where}.{key}")
        elif isinstance(value, list):
            for index, inner in enumerate(value):
                walk(inner, f"{where}.{index}")

    for number, step in enumerate(scenario.steps, start=1):
        walk(step.body, f"step {number} body")
        walk(step.expect.fields, f"step {number} expect.fields")
    return lines


class NotTestableRequirement(BaseModel):
    """A requirement no HTTP call can test (e.g. "completed todos show strikethrough"), with why."""
    requirement: str = Field(min_length=1, pattern=r"\S")
    reason: str = Field(min_length=1, pattern=r"\S")


class DroppedScenario(BaseModel):
    """
    A scenario dropped, with why: still wrong after MAX_SCENARIO_FIXES fixes, or
    not in the agreed shape at all (then `scenario` is the raw reply and fixes is 0).
    """
    scenario: Union[AcceptanceScenario, Any] = Field(union_mode="left_to_right")
    reason: str = ""
    fixes: int = 0


class TestAgentOutput(BaseModel):
    """The Test agent's reply: its scenarios and the requirements it cannot test over HTTP."""
    __test__ = False  # not a pytest test class

    scenarios: list[AcceptanceScenario] = Field(default_factory=list)
    not_testable_by_api: list[NotTestableRequirement] = Field(default_factory=list)
    #: Scenarios of the reply not in the agreed shape, dropped with their parse error.
    dropped: list[DroppedScenario] = Field(default_factory=list)


# ── Contract validator ──────────────────────────────────────────────────────

class ScenarioViolation(BaseModel):
    """One way a scenario step disagrees with the API contract."""
    step: int                                               # 1-based step number; 0: the whole scenario
    kind: Literal[
        "unknown_route", "unknown_field", "unsaved_placeholder", "unknown_requirement",
        "wrong_success_status", "undeclared_error_status",
    ]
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


def _whole_placeholders(body: Any) -> list[str]:
    """The names of body strings that are exactly `{name}`, at any depth."""
    if isinstance(body, str):
        whole = _PLACEHOLDER_RE.fullmatch(body)
        return [whole.group(1)] if whole else []
    if isinstance(body, dict):
        return [n for v in body.values() for n in _whole_placeholders(v)]
    if isinstance(body, list):
        return [n for v in body for n in _whole_placeholders(v)]
    return []


def validate_scenario(
    scenario: AcceptanceScenario,
    contracts: Iterable[Any],
    requirement_ids: Optional[Iterable[str]] = None,
) -> list[ScenarioViolation]:
    """
    The contract validator: every way *scenario* disagrees with the API *contracts*.

    - unknown_requirement (step 0): the scenario's requirement is not one of
      *requirement_ids* (not checked when no ids are given);
    - unsaved_placeholder: a `{name}` in the step's path or header values, or a
      body string that is exactly `{name}`, that no earlier step saves;
    - unknown_route: no contract entry has the step's method and path;
    - wrong_success_status: a 2xx expected status other than the entry's success_status;
    - undeclared_error_status: a 4xx/5xx expected status the entry's errors do not
      list (only checked when the entry lists errors; 422 is always allowed);
    - unknown_field: a step expecting a success (2xx) status expects a field that
      is not in the matched entry's response. Fields of an error response are not
      checked: the contract describes only the success response.

    An empty list means the scenario may run.
    """
    contracts = list(contracts)
    violations: list[ScenarioViolation] = []
    if requirement_ids is not None:
        known_ids = set(requirement_ids)
        if scenario.requirement not in known_ids:
            violations.append(ScenarioViolation(
                step=0, kind="unknown_requirement",
                message=(
                    f"the scenario covers requirement '{scenario.requirement}', which is not a known "
                    f"requirement id (known: {', '.join(sorted(known_ids)) or 'none'})"
                ),
            ))
    saved: set[str] = set()
    for number, step in enumerate(scenario.steps, start=1):
        used = _PLACEHOLDER_RE.findall(step.path)
        for value in step.headers.values():
            used += _PLACEHOLDER_RE.findall(value)
        used += _whole_placeholders(step.body)
        for name in dict.fromkeys(used):
            if name not in saved:
                violations.append(ScenarioViolation(
                    step=number, kind="unsaved_placeholder",
                    message=f"step {number} (`{step.call}`) uses {{{name}}}, which no earlier step saves",
                ))
        saved.update(step.save)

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
        route = f"{str(contract.method).upper()} {contract.path}"
        status = step.expect.status
        if status >= 400:
            declared = sorted({e.status for e in (getattr(contract, "errors", None) or [])})
            if declared and status not in declared and status != VALIDATION_ERROR_STATUS:
                violations.append(ScenarioViolation(
                    step=number, kind="undeclared_error_status",
                    message=(
                        f"step {number} (`{step.call}`) expects status {status}, which is not an error status "
                        f"of {route} (its errors: {', '.join(map(str, declared))}, or {VALIDATION_ERROR_STATUS})"
                    ),
                ))
            continue
        if not 200 <= status < 300:
            continue
        success = getattr(contract, "success_status", 200)
        if status != success:
            violations.append(ScenarioViolation(
                step=number, kind="wrong_success_status",
                message=f"step {number} (`{step.call}`) expects status {status}, but {route} succeeds with {success}",
            ))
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
