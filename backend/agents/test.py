"""
agents/test.py
──────────────
Test agent: writes black-box Acceptance scenarios for the app from what was
asked for (the requirements, the API contracts and the Entity Contract), never
from the code, so its scenarios cannot repeat the code's mistakes.

It runs in the parallel fan-out after the Planner, alongside the Coding agents.
It is not a Coding agent: it never gets the generated code or the Code
Manifest, and owns no File Manifest.

Two entry points:
  - `run` (the graph node): one call for every scenario plus the
    `not_testable_by_api` requirements; each scenario then goes through the
    contract validator, and a scenario it rejects goes to `fix_scenario`. One
    still invalid after MAX_SCENARIO_FIXES fixes is dropped and recorded.
  - `fix_scenario`: one scenario and its failure in, the fixed scenario out.

The results are stored in state and written to `output/acceptance-tests/`.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable, TypeVar

from backend.agents.base import BaseAgent
from backend.core.acceptance import (
    MAX_SCENARIO_FIXES,
    AcceptanceScenario,
    DroppedScenario,
    NotTestableRequirement,
    TestAgentOutput,
    long_string_lengths,
    render_violations,
    requirement_ids,
    validate_scenario,
)
from backend.core.entity_contract import render_entity_contract
from backend.core.state import ProjectState
from backend.core.workspace import Workspace

logger = logging.getLogger(__name__)

#: The acceptance-tests folder in the output, and the files written to it.
ACCEPTANCE_TESTS_DIR = "output/acceptance-tests"
SCENARIOS_FILE = f"{ACCEPTANCE_TESTS_DIR}/scenarios.json"
NOT_TESTABLE_FILE = f"{ACCEPTANCE_TESTS_DIR}/not_testable_by_api.json"
DROPPED_FILE = f"{ACCEPTANCE_TESTS_DIR}/dropped_scenarios.json"
#: Written only when the Test agent produced no reply at all: why.
ERROR_FILE = f"{ACCEPTANCE_TESTS_DIR}/error.json"

T = TypeVar("T")

SCENARIO_SHAPE = """{"name": "complete a todo", "requirement": "FR-004",
 "steps": [{"call": "POST /todos", "body": {"title": "milk"},
            "expect": {"status": 201, "fields": {"title": "milk"}},
            "save": {"todo_id": "id"}},
           {"call": "PATCH /todos/{todo_id}", "body": {"completed": true},
            "expect": {"status": 200, "fields": {"completed": true}}}]}"""

SYSTEM_PROMPT = f"""You are the Test agent. You write black-box Acceptance scenarios for a web app's HTTP API
from its requirements and API contract alone. You never see the code: test what was asked for.

An Acceptance scenario is a sequence of HTTP steps, in this exact JSON shape:
{SCENARIO_SHAPE}

Rules:
- "call" is "METHOD /path", with METHOD and path exactly as an API contract entry has them.
  A {{name}} path segment is a value saved by an earlier step of the same scenario.
- "body" is the JSON request body (omit it when the call sends none).
- Never type out a long string by hand: for a string of an exact length (e.g. a 200-character
  title for a length limit), write {{"$repeat": "a", "times": 200}} in "body" or "expect.fields";
  it becomes exactly that string.
- "headers" (optional) maps a request header to its value; a value may hold {{name}} saved
  values, e.g. {{"Authorization": "Bearer {{token}}"}}.
- "expect.status" is the exact status: the entry's success_status on success, or one of its
  error statuses for an error case.
- "expect.fields" is a subset of the response's fields with their expected values. On a
  success status, use only fields in the entry's response_body.
- "save" maps a name to a response field, to use as {{name}} in later steps.
- Every scenario names the one requirement id it covers (e.g. "FR-004").
- Scenarios create their own data. Never assume an empty database or data another scenario made.
- Cover every contract route and every contract error case. There is no cap on the number of scenarios.
- A requirement that cannot be tested over HTTP (e.g. how the page looks) goes in
  "not_testable_by_api" with a reason, instead of a scenario.
- Authentication: a scenario calling a route with "auth_required": true first gets credentials
  through the contract's own register/login routes, "save"s the token from the response, and
  sends it on each authenticated call, e.g. "headers": {{"Authorization": "Bearer {{token}}"}}.
  If the contract offers no way to authenticate, put the affected requirements in
  "not_testable_by_api" with that reason instead.
"""


def build_inputs(ps: ProjectState) -> str:
    """The Test agent's inputs: the requirements, the API contracts and the Entity Contract. Nothing else."""
    requirements = "\n".join(f"- {rid}: {text}" for rid, text in requirement_ids(ps.requirements).items())
    contracts = json.dumps(
        [c.model_dump(mode="json") for c in ps.architecture.api_contracts], indent=2,
    )
    return "\n\n".join([
        "## Requirements\n" + (requirements or "(none)"),
        "## API Contract\n```json\n" + contracts + "\n```",
        render_entity_contract(ps.architecture.entities),
    ])


def build_scenarios_request(ps: ProjectState) -> str:
    """The request for every scenario plus the not_testable_by_api requirements."""
    return (
        build_inputs(ps)
        + "\n\n---\nWrite the Acceptance scenarios. Respond with a single JSON object, no prose:\n"
        '{"scenarios": [<scenario>, ...], '
        '"not_testable_by_api": [{"requirement": "FR-006", "reason": "..."}, ...]}'
    )


def build_fix_request(ps: ProjectState, scenario: AcceptanceScenario, failure: str) -> str:
    """The request to fix one scenario, given why it failed."""
    lengths = long_string_lengths(scenario)
    length_note = (
        "\n\n## String lengths (exact)\n" + "\n".join(f"- {line}" for line in lengths)
        + '\nTo send a string of an exact length, write {"$repeat": "a", "times": N}.'
        if lengths else ""
    )
    return (
        build_inputs(ps)
        + "\n\n## Scenario to fix\n```json\n"
        + json.dumps(scenario_json(scenario), indent=2)
        + "\n```" + length_note + "\n\n## Why it failed\n" + failure
        + "\n\n---\nReturn the fixed scenario as a single JSON object in the same shape, no prose."
    )


def scenario_json(scenario: AcceptanceScenario) -> dict[str, Any]:
    """A scenario in the agreed shape, leaving out unset parts (no body, no saved values)."""
    return scenario.model_dump(mode="json", exclude_defaults=True)


def _entries(data: dict[str, Any], key: str) -> list[Any]:
    value = data.get(key) or []
    return value if isinstance(value, list) else [value]


def unique_names(scenarios: list[AcceptanceScenario]) -> list[AcceptanceScenario]:
    """*scenarios* with every name unique: a repeated name gets the first free
    " (2)", " (3)", ... suffix. Runtime verification keys scenarios by name."""
    used: set[str] = set()
    result: list[AcceptanceScenario] = []
    for scenario in scenarios:
        name, n = scenario.name, 1
        while name in used:
            n += 1
            name = f"{scenario.name} ({n})"
        used.add(name)
        result.append(scenario if name == scenario.name else scenario.model_copy(update={"name": name}))
    return result


def parse_test_reply(raw: str) -> TestAgentOutput:
    """
    The Test agent's reply in the agreed shape, parsed leniently: each scenario and
    each not_testable_by_api entry is validated on its own; valid ones are kept
    (repeated scenario names made unique), and a malformed scenario is recorded
    as dropped (its parse error, 0 fixes).
    Raises ValueError when the reply is not a JSON object, or when it has entries
    and none of them is valid.
    """
    try:
        data = BaseAgent.extract_json(raw)
    except Exception as exc:
        raise ValueError(f"malformed Test agent reply: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"malformed Test agent reply: not a JSON object, got {type(data).__name__}")

    output = TestAgentOutput()
    invalid = 0
    for item in _entries(data, "scenarios"):
        try:
            output.scenarios.append(AcceptanceScenario.model_validate(item))
        except Exception as exc:
            invalid += 1
            output.dropped.append(DroppedScenario(
                scenario=item, reason=f"not in the agreed scenario shape: {exc}", fixes=0,
            ))
    for item in _entries(data, "not_testable_by_api"):
        try:
            output.not_testable_by_api.append(NotTestableRequirement.model_validate(item))
        except Exception as exc:
            invalid += 1
            logger.warning("not_testable_by_api entry %r ignored: %s", item, exc)
    if invalid and not (output.scenarios or output.not_testable_by_api):
        reasons = "; ".join(d.reason for d in output.dropped) or "no valid not_testable_by_api entry"
        raise ValueError(f"malformed Test agent reply: nothing in it is valid ({reasons})")
    output.scenarios = unique_names(output.scenarios)
    return output


def parse_scenario_reply(raw: str) -> AcceptanceScenario:
    """A fixed scenario in the agreed shape. Raises ValueError when it is malformed."""
    try:
        return AcceptanceScenario.model_validate(BaseAgent.extract_json(raw))
    except Exception as exc:
        raise ValueError(f"malformed fixed scenario: {exc}") from exc


def _dropped_json(dropped: DroppedScenario) -> dict[str, Any]:
    scenario = dropped.scenario
    raw = scenario_json(scenario) if isinstance(scenario, AcceptanceScenario) else scenario
    return {**dropped.model_dump(mode="json", exclude={"scenario"}), "scenario": raw}


def write_acceptance_tests(
    ps: ProjectState, workspace: Workspace | None = None, error: str | None = None,
) -> str:
    """
    Write the scenarios, the not_testable_by_api requirements and the dropped
    scenarios to the acceptance-tests folder in *workspace*'s output, plus an
    error note when *error* is given (the Test agent produced nothing).
    Returns the folder's workspace path, or "" when writing failed. Never raises.
    """
    workspace = workspace or Workspace()
    files: dict[str, Any] = {
        SCENARIOS_FILE: [scenario_json(s) for s in ps.acceptance_scenarios],
        NOT_TESTABLE_FILE: [n.model_dump(mode="json") for n in ps.not_testable_by_api],
        DROPPED_FILE: [_dropped_json(d) for d in ps.dropped_scenarios],
    }
    if error:
        files[ERROR_FILE] = {"error": error}
    try:
        for rel, data in files.items():
            abs_path = workspace.abs_path(rel)
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            with open(abs_path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
        return ACCEPTANCE_TESTS_DIR
    except Exception as exc:  # pragma: no cover: writing must never break a run
        logger.warning("write_acceptance_tests failed: %s", exc)
        return ""


class TestAgent(BaseAgent):
    """Writes Acceptance scenarios from the requirements and contracts, checked by the contract validator."""
    __test__ = False  # not a pytest test class

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def _ask(self, ps: ProjectState, request: str, parse: Callable[[str], T]) -> T:
        """One reply to *request*, parsed by *parse*; a malformed reply is rejected and asked again."""
        for attempt in range(1, self.max_retries + 1):
            raw = self._call_with_system(self.system_prompt, request, agent_name=self.name, state=ps)
            try:
                return parse(raw)
            except ValueError as exc:
                logger.warning("[%s] reply %d/%d rejected: %s", self.name, attempt, self.max_retries, exc)
                if attempt == self.max_retries:
                    raise
                time.sleep(self.backoff * attempt)
        raise RuntimeError("Unreachable")

    def fix_scenario(self, ps: ProjectState, scenario: AcceptanceScenario, failure: str) -> AcceptanceScenario:
        """
        The fix entry point: *scenario* and why it failed (a contract-validator
        violation, or a failure record plus triage's reason) in, the fixed
        scenario out. A malformed reply is asked again, like the main call;
        raises ValueError when it is still malformed after every retry.
        """
        return self._ask(ps, build_fix_request(ps, scenario, failure), parse_scenario_reply)

    def validated(
        self, ps: ProjectState, scenario: AcceptanceScenario,
    ) -> tuple[AcceptanceScenario, DroppedScenario | None]:
        """
        *scenario* checked by the contract validator and fixed until it passes, at
        most MAX_SCENARIO_FIXES times. Returns the valid scenario and None, or the
        last version and its DroppedScenario when it is still invalid. A fix
        cannot change the scenario's name or requirement: both are kept.
        """
        contracts = ps.architecture.api_contracts
        known_ids = list(requirement_ids(ps.requirements)) or None   # no requirements: nothing to check
        violations = validate_scenario(scenario, contracts, known_ids)
        name, requirement = scenario.name, scenario.requirement
        fixes = 0
        while violations and fixes < MAX_SCENARIO_FIXES:
            fixes += 1
            failure = render_violations(violations)
            try:
                fixed = self.fix_scenario(ps, scenario, failure)
            except Exception as exc:
                logger.warning("[%s] fix %d of '%s' failed: %s", self.name, fixes, name, exc)
                continue
            scenario = fixed.model_copy(update={"name": name, "requirement": requirement})
            violations = validate_scenario(scenario, contracts, known_ids)
        if not violations:
            return scenario, None
        reason = render_violations(violations)
        logger.warning("[%s] dropped '%s' after %d fixes", self.name, scenario.name, fixes)
        return scenario, DroppedScenario(scenario=scenario, reason=reason, fixes=fixes)

    def _work(self, ps: ProjectState) -> None:
        try:
            output = self._ask(ps, build_scenarios_request(ps), parse_test_reply)
        except Exception as exc:
            logger.error("[%s] no Acceptance scenarios: %s", self.name, exc)
            ps.log_error(self.name, f"no Acceptance scenarios: {exc}")
            write_acceptance_tests(ps, self.workspace, error=f"no Acceptance scenarios: {exc}")
            return

        accepted: list[AcceptanceScenario] = []
        dropped: list[DroppedScenario] = list(output.dropped)
        for scenario in output.scenarios:
            scenario, drop = self.validated(ps, scenario)
            if drop is None:
                accepted.append(scenario)
            else:
                dropped.append(drop)

        accepted = unique_names(accepted)
        ps.acceptance_scenarios = accepted
        ps.not_testable_by_api = list(output.not_testable_by_api)
        ps.dropped_scenarios = dropped
        write_acceptance_tests(ps, self.workspace)
        logger.info(
            "[%s] %d scenarios accepted, %d dropped, %d requirements not testable by API",
            self.name, len(accepted), len(dropped), len(ps.not_testable_by_api),
        )
