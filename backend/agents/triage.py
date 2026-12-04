"""
Failure triage: a cheap LLM call that judges one runtime failure — is the
generated code wrong, or the Acceptance scenario? — and the runtime repairer
that pairs it with Integration's repair-by-owner path.

Triage's input is the failure record, the contract entry, the requirement and
the scenario. Its reply is `{"verdict": "code" | "scenario", "reason": "...",
"file": "<optional path>"}`. Anything unclear or unparseable, and any failure of
the call itself, counts as `code`: triage never stalls the repair loop. A Smoke
check has no scenario, so its verdict is always `code`.
"""
from __future__ import annotations

import json
import logging

from backend.agents.base import BaseAgent
from backend.agents.integration import IntegrationAgent
from backend.agents.test import TestAgent
from backend.core.acceptance import AcceptanceScenario, long_string_lengths, requirement_ids
from backend.core.runtime.repair import RepairResult, RuntimeFailure, Triage, contract_entries_for
from backend.core.state import ProjectState, TriageVerdict

logger = logging.getLogger(__name__)

_TRIAGE_SYSTEM_PROMPT = (
    "You are the Failure triage step of a software pipeline's Runtime verification. "
    "A generated app was run and one check against it failed. Judge whether the CODE "
    "is wrong (it breaks the API contract or the requirement) or the SCENARIO is wrong "
    "(the test expects something the contract and the requirement do not say). The API "
    "contract is the source of truth. When a length matters, use the exact lengths "
    "listed under String lengths instead of counting. When unsure, answer code. Reply with a single JSON "
    'object: {"verdict": "code" | "scenario", "reason": "<one or two sentences>", '
    '"file": "<the generated file most likely at fault, or empty>"}.'
)


def parse_triage(raw: str) -> Triage:
    """Triage's reply as a Triage; anything but a clear `scenario` verdict counts as `code`."""
    try:
        data = BaseAgent.extract_json(raw)
    except Exception:
        return Triage(TriageVerdict.CODE, "triage reply was not JSON; counted as code")
    if not isinstance(data, dict):
        return Triage(TriageVerdict.CODE, "triage reply was not a JSON object; counted as code")
    reason = str(data.get("reason", "") or "").strip()
    file = str(data.get("file", "") or "").strip()
    verdict = str(data.get("verdict", "") or "").strip().lower()
    if verdict == TriageVerdict.SCENARIO.value:
        return Triage(TriageVerdict.SCENARIO, reason, file)
    if verdict != TriageVerdict.CODE.value:
        reason = f"unclear triage verdict {verdict!r}; counted as code. {reason}".strip()
    return Triage(TriageVerdict.CODE, reason, file)


def build_triage_request(ps: ProjectState, failure: RuntimeFailure) -> str:
    """The triage input: the failure record, the contract entry, the requirement and the scenario."""
    lines = ["## Failure record", failure.record(), "", "## API contract entry"]
    contracts = contract_entries_for(ps, failure)
    lines += [json.dumps(c.model_dump(mode="json"), indent=2) for c in contracts] or ["(no matching contract entry)"]
    if failure.scenario is not None:
        scenario = failure.scenario.scenario
        requirement = requirement_ids(ps.requirements).get(scenario.requirement, "(unknown requirement)")
        lines += ["", "## Requirement", f"{scenario.requirement}: {requirement}",
                  "", "## Scenario", json.dumps(scenario.model_dump(mode="json"), indent=2)]
        lengths = long_string_lengths(scenario)
        if lengths:
            lines += ["", "## String lengths (exact, counted by the pipeline: do not recount)",
                      *(f"- {line}" for line in lengths)]
    else:
        lines += ["", "## Scenario", "(none: this is a Smoke check, so the verdict is code)"]
    return "\n".join(lines)


class TriageAgent(BaseAgent):
    """Failure triage: one cheap LLM call per runtime failure."""

    @property
    def system_prompt(self) -> str:
        return _TRIAGE_SYSTEM_PROMPT

    def _work(self, ps: ProjectState) -> None:  # never a graph node of its own
        raise NotImplementedError("TriageAgent is called through judge()")

    def judge(self, ps: ProjectState, failure: RuntimeFailure) -> Triage:
        """Triage *failure*. Never raises: a failed call or a bad reply counts as `code`."""
        try:
            raw = self._call_with_system(
                _TRIAGE_SYSTEM_PROMPT, build_triage_request(ps, failure), agent_name="triage", state=ps,
            )
        except Exception as exc:
            logger.warning("[Triage] triage call failed for %s '%s': %s", failure.kind, failure.name, exc)
            return Triage(TriageVerdict.CODE, f"triage call failed ({exc}); counted as code")
        triage = parse_triage(raw)
        if failure.scenario is None and triage.verdict == TriageVerdict.SCENARIO:
            # A Smoke check has no scenario to be wrong.
            triage = Triage(TriageVerdict.CODE, triage.reason, triage.file)
        logger.info("[Triage] %s '%s': %s (%s)", failure.kind, failure.name, triage.verdict.value, triage.reason)
        return triage


class RuntimeRepairer:
    """The Repairer Runtime verification is handed: Failure triage through *triage*
    (None: no triage call, every failure counts as `code`), repair through
    Integration's repair-by-owner path in *integration*, and scenario fixes
    through the Test agent's fix entry point in *test* (None: a fix fails)."""

    def __init__(self, integration: IntegrationAgent, triage: TriageAgent | None = None,
                 test: TestAgent | None = None):
        self.integration = integration
        self.triage_agent = triage
        self.test_agent = test

    def triage(self, state: ProjectState, failure: RuntimeFailure) -> Triage:
        if self.triage_agent is None:
            return Triage(TriageVerdict.CODE, "no triage provider; counted as code")
        return self.triage_agent.judge(state, failure)

    def repair(self, state: ProjectState, filepath: str, problem: str) -> RepairResult:
        return self.integration.repair_runtime_failure(state, filepath, problem)

    def fix_scenario(self, state: ProjectState, scenario: AcceptanceScenario, failure: str) -> AcceptanceScenario:
        if self.test_agent is None:
            raise ValueError("no Test agent provider to fix the scenario")
        return self.test_agent.fix_scenario(state, scenario, failure)
