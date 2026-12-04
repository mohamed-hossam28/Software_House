"""
Scenarios triaged as wrong go back to the Test agent: when Failure triage says
the scenario is wrong, the Test agent fixes it (the code is never touched), the
fix is re-validated against the contract and re-run in the next round. A
scenario still judged wrong after 2 fixes is dropped and reported. Scenario
fixes share the 3-round runtime limit with code repairs.

Graph-level cases use scripted LLMs and the fake app runner; the fix counting
and the round limit are also driven directly through `verify_runtime`.
"""
import dataclasses
import json

import httpx
import pytest

from backend.core.acceptance import AcceptanceScenario
from backend.core.runtime import verify_runtime
from backend.core.runtime.repair import RepairResult, Triage
from backend.core.state import APIContract, ProjectState, ProjectStatus, RuntimeVerdict, TriageVerdict
from backend.providers.llm.scripted import ScriptedLLMProvider
from backend.tests.fixtures.fake_app_runner import FakeAppRunner
from backend.tests.test_runtime_repair import FIXED_ROUTES, LIST_TODOS, file_on_disk
from backend.tests.test_runtime_verification import (  # noqa: F401 — quick_startup is an autouse fixture
    providers_with_main,
    HEALTHY_MAIN,
    quick_startup,
    read_json,
    run,
)
from backend.tests.test_pipeline_graph import ROUTES
from backend.tests.fixtures.scripted_llm import STUB_REPLIES

#: Valid against the contract, but wrong: the app (correctly) lists no todos.
WRONG = {
    "name": "list todos", "requirement": "FR-001",
    "steps": [{"call": "GET /api/todos", "expect": {"status": 200, "fields": {"items": ["milk"]}}}],
}

SCENARIO = {"verdict": "scenario", "reason": "nothing created a todo, so the list is empty"}


@pytest.fixture(autouse=True)
def one_llm_attempt(monkeypatch):
    from backend.core.config import settings
    monkeypatch.setattr(settings, "default_retries", 1)


def providers_for(*, triage=(), fixes=()):
    """Correct code, WRONG as the only scenario, *triage* replies and *fixes* (the Test agent's fix replies)."""
    providers = providers_with_main(HEALTHY_MAIN)
    providers.backend.files[ROUTES] = {**STUB_REPLIES["backend"], "code": FIXED_ROUTES}
    reply = {"scenarios": [WRONG], "not_testable_by_api": []}
    return dataclasses.replace(
        providers,
        test=ScriptedLLMProvider("test", calls=[reply, *fixes]),
        triage=ScriptedLLMProvider("triage", calls=list(triage)),
        integration=ScriptedLLMProvider("integration", calls=[]),
    )


# ── Graph level ──────────────────────────────────────────────────────────────

def test_a_wrong_scenario_is_fixed_by_the_test_agent_and_passes_with_the_code_untouched(workspace, tmp_path):
    runner = FakeAppRunner()
    fixed = {**LIST_TODOS, "name": "renamed by the fix"}
    providers = providers_for(triage=[SCENARIO], fixes=[fixed])

    visited, final = run(workspace, providers, runner, "scenario-fix")

    assert visited[-4:] == ["integration", "runtime", "docs", "finalize"]
    assert final.runtime.verdict == RuntimeVerdict.PASSED
    assert final.status == ProjectStatus.COMPLETED
    assert [(r.scenario, r.status.value) for r in final.runtime.scenario_results] == [("list todos", "passed")]
    assert final.runtime.repaired_files == [] and providers.integration.requests == []
    assert file_on_disk(tmp_path, ROUTES).strip() == FIXED_ROUTES.strip()
    assert final.runtime.repair_rounds == 1

    [record] = final.runtime.triage
    assert (record.failure, record.verdict, record.targets) == ("scenario", TriageVerdict.SCENARIO, [])
    # The Test agent got the scenario, its failure record and triage's reason.
    fix_request = providers.test.requests[1].user_message
    assert '"milk"' in fix_request and "failed at step 1" in fix_request and SCENARIO["reason"] in fix_request

    # The fix replaced the scenario in state (its name kept) and in output/acceptance-tests/.
    [scenario] = final.acceptance_scenarios
    assert scenario.name == "list todos" and scenario.steps[0].expect.fields == {"items": []}
    written = json.loads((tmp_path / "output" / "acceptance-tests" / "scenarios.json").read_text(encoding="utf-8"))
    assert written[0]["steps"][0]["expect"]["fields"] == {"items": []}


def test_a_scenario_still_judged_wrong_after_two_fixes_is_dropped_and_reported(workspace, tmp_path):
    runner = FakeAppRunner()
    providers = providers_for(triage=[SCENARIO] * 3, fixes=[WRONG, WRONG])

    _, final = run(workspace, providers, runner, "scenario-drop")

    assert len(providers.triage.requests) == 3
    assert len(providers.test.requests) == 3                  # the scenarios, then 2 fixes
    assert final.runtime.repair_rounds == 2                   # the 2 fix rounds; dropping needs no re-run
    assert final.acceptance_scenarios == []
    assert final.runtime.scenario_results == []
    assert final.runtime.verdict == RuntimeVerdict.PASSED
    [dropped] = final.runtime.dropped_scenarios
    assert dropped.fixes == 2 and SCENARIO["reason"] in dropped.reason
    assert dropped.scenario.name == "list todos"

    report = read_json(tmp_path, "runtime_report.json")
    assert [(d["scenario"]["name"], d["fixes"]) for d in report["dropped_scenarios"]] == [("list todos", 2)]
    assert SCENARIO["reason"] in report["dropped_scenarios"][0]["reason"]
    written = json.loads(
        (tmp_path / "output" / "acceptance-tests" / "dropped_scenarios.json").read_text(encoding="utf-8"))
    assert [d["scenario"]["name"] for d in written] == ["list todos"]
    assert providers.integration.requests == []


# ── Driven through verify_runtime ─────────────────────────────────────────────

class _UpApp:
    """A runner whose app answers /health, its OpenAPI paths and GET /todos (an empty list)."""

    def __init__(self):
        def handler(request):
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/openapi.json":
                return httpx.Response(200, json={"paths": {"/health": {"get": {}}, "/todos": {"get": {}}}})
            return httpx.Response(200, json={"items": []})

        self._client = httpx.Client(base_url="http://app", transport=httpx.MockTransport(handler))
        self.restarts = 0

    def start(self, workspace, spec=None):
        return "http://app"

    def client(self):
        return self._client

    def restart(self):
        self.restarts += 1
        return "http://app"

    def logs(self, lines=200):
        return "log line"

    def stop(self):
        return None


def scenario(expected_items, call="GET /todos", name="list", requirement="FR-001"):
    return AcceptanceScenario(name=name, requirement=requirement, steps=[
        {"call": call, "expect": {"status": 200, "fields": {"items": expected_items}}}])


class _Repairer:
    """Triage always says `scenario`; each fix returns the next scripted scenario."""

    def __init__(self, *fixes):
        self.fixes = list(fixes)
        self.fix_requests: list[str] = []
        self.triaged = 0
        self.repaired = 0

    def triage(self, state, failure):
        self.triaged += 1
        return Triage(TriageVerdict.SCENARIO, "the scenario expects data it never created")

    def repair(self, state, filepath, problem):
        self.repaired += 1
        return RepairResult()

    def fix_scenario(self, state, scenario, failure):
        self.fix_requests.append(failure)
        fix = self.fixes.pop(0)
        if isinstance(fix, Exception):
            raise fix
        return fix


def state_with(*scenarios) -> ProjectState:
    ps = ProjectState(project_id="scenario-fix")
    ps.requirements.functional_requirements = ["List todos"]
    ps.architecture.api_contracts = [
        APIContract(method="GET", path="/health"),
        APIContract(method="GET", path="/todos", response_body={"items": "list"}),
    ]
    ps.acceptance_scenarios = list(scenarios)
    return ps


def verify(ps, workspace, repairer, runner=None, **kwargs):
    return verify_runtime(ps, workspace, runner or _UpApp(), mode="docker", startup_timeout=1,
                          repairer=repairer, **kwargs)


def test_a_fix_that_fails_contract_validation_counts_as_a_failed_fix(workspace):
    repairer = _Repairer(scenario([], call="GET /nowhere"), scenario([], call="GET /elsewhere"))
    ps = state_with(scenario(["milk"]))

    result = verify(ps, workspace, repairer)

    # Both fixes broke the contract: the scenario is dropped after its 2 fixes, never re-run.
    assert len(repairer.fix_requests) == 2
    assert "contract validator" in repairer.fix_requests[1] and "/nowhere" in repairer.fix_requests[1]
    [dropped] = result.dropped_scenarios
    assert dropped.fixes == 2 and dropped.scenario.name == "list"
    assert ps.acceptance_scenarios == [] and result.scenario_results == []
    assert repairer.repaired == 0


def test_an_invalid_fix_is_followed_by_another_fix_in_the_same_round(workspace):
    runner = _UpApp()
    repairer = _Repairer(scenario([], call="GET /nowhere"), scenario([], name="renamed"))
    ps = state_with(scenario(["milk"]))

    result = verify(ps, workspace, repairer, runner)

    assert result.verdict == RuntimeVerdict.PASSED
    assert result.repair_rounds == 1 and runner.restarts == 1
    assert [(s.name, s.steps[0].expect.fields) for s in ps.acceptance_scenarios] == [("list", {"items": []})]
    assert result.dropped_scenarios == []


def test_a_fix_that_raises_counts_as_a_failed_fix(workspace):
    repairer = _Repairer(ValueError("malformed fixed scenario"), scenario([]))
    ps = state_with(scenario(["milk"]))

    result = verify(ps, workspace, repairer)

    assert result.verdict == RuntimeVerdict.PASSED and len(repairer.fix_requests) == 2


def test_scenario_fixes_share_the_round_limit_with_code_repairs(workspace):
    runner = _UpApp()
    repairer = _Repairer(scenario(["eggs"]), scenario(["bread"]))
    ps = state_with(scenario(["milk"]))

    result = verify(ps, workspace, repairer, runner, max_rounds=1)

    assert repairer.triaged == 1 and len(repairer.fix_requests) == 1
    assert result.repair_rounds == 1 and runner.restarts == 1
    assert result.verdict == RuntimeVerdict.FAILED
    assert result.dropped_scenarios == []
    assert ps.acceptance_scenarios[0].steps[0].expect.fields == {"items": ["eggs"]}


def test_fixes_are_counted_per_scenario_across_rounds(workspace):
    repairer = _Repairer(scenario(["eggs"]), scenario(["bread"]))
    ps = state_with(scenario(["milk"]))

    result = verify(ps, workspace, repairer)

    # Round 1: fix 1; round 2: fix 2; round 3: still wrong after 2 fixes, so dropped.
    assert repairer.triaged == 3 and len(repairer.fix_requests) == 2
    assert result.repair_rounds == 2
    [dropped] = result.dropped_scenarios
    assert dropped.fixes == 2 and dropped.scenario.steps[0].expect.fields == {"items": ["bread"]}
    assert result.verdict == RuntimeVerdict.PASSED


def test_a_retry_after_a_rejected_fix_sends_the_rejected_fix_with_its_violations(workspace):
    repairer = _Repairer(scenario([], call="GET /nowhere"), scenario([]))
    sent: list[AcceptanceScenario] = []
    fix = repairer.fix_scenario
    repairer.fix_scenario = lambda state, s, failure: (sent.append(s), fix(state, s, failure))[1]
    ps = state_with(scenario(["milk"]))

    verify(ps, workspace, repairer)

    # The first request carries the original; the retry the rejected fix and why it was rejected.
    assert sent[0].steps[0].call == "GET /todos" and sent[0].steps[0].expect.fields == {"items": ["milk"]}
    assert sent[1].steps[0].call == "GET /nowhere"
    assert "/nowhere" in repairer.fix_requests[1]


# ── _repair_round directly ───────────────────────────────────────────────────

def _smoke_failure(check):
    from backend.core.state import SmokeCheckResult, SmokeCheckStatus
    return SmokeCheckResult(check=check, status=SmokeCheckStatus.FAILED, message=f"{check} failed")


def _scenario_failure(s):
    from backend.core.acceptance import StepExpectation
    from backend.core.state import ScenarioFailure, ScenarioRequest, ScenarioResponse, ScenarioResult, ScenarioStatus
    failure = ScenarioFailure(
        scenario=s, step=1, request=ScenarioRequest(method="GET", path="/todos"),
        expected=StepExpectation(status=200), actual=ScenarioResponse(status=200, body={"items": []}))
    return ScenarioResult(scenario=s.name, requirement=s.requirement, status=ScenarioStatus.FAILED,
                          failure=failure)


class _RecordingRepairer(_Repairer):
    def __init__(self, *fixes):
        super().__init__(*fixes)
        self.triaged_names: list[str] = []

    def triage(self, state, failure):
        self.triaged_names.append(failure.name)
        return super().triage(state, failure)


def test_a_scenario_verdict_on_a_smoke_check_counts_as_code_and_is_logged(caplog):
    import logging
    from backend.core.runtime.verification import _Run, _repair_round
    repairer = _RecordingRepairer()
    run = _Run(checks=[_smoke_failure("health")])

    with caplog.at_level(logging.WARNING, logger="backend.core.runtime.verification"):
        _repair_round(state_with(), repairer, run, 1)

    [record] = run.triage
    assert record.verdict == TriageVerdict.CODE
    assert repairer.fix_requests == []
    assert "health" in caplog.text and "code" in caplog.text


def test_scenario_failures_are_triaged_before_smoke_checks_take_the_triage_cap(monkeypatch):
    from backend.core.runtime import verification
    monkeypatch.setattr(verification, "MAX_TRIAGED_FAILURES", 2)
    a, b = scenario(["milk"], name="a"), scenario(["milk"], name="b")
    ps = state_with(a, b)
    repairer = _RecordingRepairer(scenario([]), scenario([]))
    run = verification._Run(checks=[_smoke_failure("contract_routes"), _smoke_failure("browser")],
                            scenarios=[_scenario_failure(a), _scenario_failure(b)])

    verification._repair_round(ps, repairer, run, 1)

    assert repairer.triaged_names == ["a", "b"]
    verdicts = {r.name: r.verdict for r in run.triage}
    assert verdicts == {"a": TriageVerdict.SCENARIO, "b": TriageVerdict.SCENARIO,
                        "contract_routes": TriageVerdict.CODE, "browser": TriageVerdict.CODE}
