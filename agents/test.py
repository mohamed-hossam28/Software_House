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

from agents.base import BaseAgent
from core.acceptance import (
    MAX_SCENARIO_FIXES,
    AcceptanceScenario,
    DroppedScenario,
    TestAgentOutput,
    render_violations,
    validate_scenario,
)
from core.entity_contract import render_entity_contract
from core.state import ProjectState, SRSData
from core.workspace import Workspace

logger = logging.getLogger(__name__)

#: The acceptance-tests folder in the output, and the files written to it.
ACCEPTANCE_TESTS_DIR = "output/acceptance-tests"
SCENARIOS_FILE = f"{ACCEPTANCE_TESTS_DIR}/scenarios.json"
NOT_TESTABLE_FILE = f"{ACCEPTANCE_TESTS_DIR}/not_testable_by_api.json"
DROPPED_FILE = f"{ACCEPTANCE_TESTS_DIR}/dropped_scenarios.json"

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
"""


def requirement_ids(srs: SRSData) -> dict[str, str]:
    """The requirements by id: functional FR-001..., then non-functional NFR-001..."""
    ids = {f"FR-{i:03d}": text for i, text in enumerate(srs.functional_requirements, start=1)}
    ids.update({f"NFR-{i:03d}": text for i, text in enumerate(srs.non_functional_requirements, start=1)})
    return ids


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
    return (
        build_inputs(ps)
        + "\n\n## Scenario to fix\n```json\n"
        + json.dumps(scenario_json(scenario), indent=2)
        + "\n```\n\n## Why it failed\n" + failure
        + "\n\n---\nReturn the fixed scenario as a single JSON object in the same shape, no prose."
    )


def scenario_json(scenario: AcceptanceScenario) -> dict[str, Any]:
    """A scenario in the agreed shape, leaving out unset parts (no body, no saved values)."""
    return scenario.model_dump(mode="json", exclude_defaults=True)


def parse_test_reply(raw: str) -> TestAgentOutput:
    """The Test agent's reply in the agreed shape. Raises ValueError when it is malformed."""
    try:
        return TestAgentOutput.model_validate(BaseAgent.extract_json(raw))
    except Exception as exc:
        raise ValueError(f"malformed Test agent reply: {exc}") from exc


def parse_scenario_reply(raw: str) -> AcceptanceScenario:
    """A fixed scenario in the agreed shape. Raises ValueError when it is malformed."""
    try:
        return AcceptanceScenario.model_validate(BaseAgent.extract_json(raw))
    except Exception as exc:
        raise ValueError(f"malformed fixed scenario: {exc}") from exc


def write_acceptance_tests(ps: ProjectState, workspace: Workspace | None = None) -> str:
    """
    Write the scenarios, the not_testable_by_api requirements and the dropped
    scenarios to the acceptance-tests folder in *workspace*'s output.
    Returns the folder's workspace path, or "" when writing failed. Never raises.
    """
    workspace = workspace or Workspace()
    files = {
        SCENARIOS_FILE: [scenario_json(s) for s in ps.acceptance_scenarios],
        NOT_TESTABLE_FILE: [n.model_dump(mode="json") for n in ps.not_testable_by_api],
        DROPPED_FILE: [
            {**d.model_dump(mode="json", exclude={"scenario"}), "scenario": scenario_json(d.scenario)}
            for d in ps.dropped_scenarios
        ],
    }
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
        scenario out. Raises ValueError when the reply is malformed.
        """
        raw = self._call_with_system(
            self.system_prompt, build_fix_request(ps, scenario, failure), agent_name=self.name, state=ps,
        )
        return parse_scenario_reply(raw)

    def validated(
        self, ps: ProjectState, scenario: AcceptanceScenario,
    ) -> tuple[AcceptanceScenario, DroppedScenario | None]:
        """
        *scenario* checked by the contract validator and fixed until it passes, at
        most MAX_SCENARIO_FIXES times. Returns the valid scenario and None, or the
        last version and its DroppedScenario when it is still invalid.
        """
        contracts = ps.architecture.api_contracts
        violations = validate_scenario(scenario, contracts)
        fixes = 0
        while violations and fixes < MAX_SCENARIO_FIXES:
            fixes += 1
            failure = render_violations(violations)
            try:
                scenario = self.fix_scenario(ps, scenario, failure)
            except Exception as exc:
                logger.warning("[%s] fix %d of '%s' failed: %s", self.name, fixes, scenario.name, exc)
                continue
            violations = validate_scenario(scenario, contracts)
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
            return

        accepted: list[AcceptanceScenario] = []
        dropped: list[DroppedScenario] = []
        for scenario in output.scenarios:
            scenario, drop = self.validated(ps, scenario)
            if drop is None:
                accepted.append(scenario)
            else:
                dropped.append(drop)

        ps.acceptance_scenarios = accepted
        ps.not_testable_by_api = list(output.not_testable_by_api)
        ps.dropped_scenarios = dropped
        write_acceptance_tests(ps, self.workspace)
        logger.info(
            "[%s] %d scenarios accepted, %d dropped, %d requirements not testable by API",
            self.name, len(accepted), len(dropped), len(ps.not_testable_by_api),
        )
