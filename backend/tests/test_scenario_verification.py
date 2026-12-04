"""
Acceptance scenarios in Runtime verification: once the app is up and the Smoke
checks pass, the Test agent's scenarios run against the live app, and the
runtime report shows their results, coverage by requirement and by route, the
uncovered items and the not_testable_by_api requirements.

Graph-level cases use scripted LLMs and the fake app runner; coverage is also
driven directly through `verify_runtime`.
"""
import dataclasses

from backend.core.acceptance import AcceptanceScenario, DroppedScenario, NotTestableRequirement
from backend.core.runtime import verify_runtime
from backend.core.state import APIContract, APIErrorCase, ProjectState, ProjectStatus, RuntimeVerdict
from backend.providers.llm.scripted import ScriptedLLMProvider
from backend.tests.fixtures.fake_app_runner import FakeAppRunner
from backend.tests.test_runtime_verification import (  # noqa: F401 — quick_startup is an autouse fixture
    HEALTHY_MAIN,
    providers_with_main,
    quick_startup,
    read_json,
    run,
)

LIST_TODOS = {
    "name": "list todos", "requirement": "FR-001",
    "steps": [{"call": "GET /api/todos", "expect": {"status": 200, "fields": {"items": []}}}],
}

NOT_TESTABLE = [{"requirement": "NFR-001", "reason": "response time is not checked by a scenario"}]


def providers_with_scenarios(*scenarios, main=HEALTHY_MAIN):
    providers = providers_with_main(main)
    reply = {"scenarios": list(scenarios), "not_testable_by_api": NOT_TESTABLE}
    return dataclasses.replace(providers, test=ScriptedLLMProvider("test", calls=[reply]))


def test_all_scenarios_pass_so_the_verdict_is_passed_and_the_run_completes(workspace, tmp_path):
    runner = FakeAppRunner()
    providers = providers_with_scenarios(LIST_TODOS)

    visited, final = run(workspace, providers, runner, "scenarios-pass")

    assert visited[-4:] == ["integration", "runtime", "docs", "finalize"]
    assert [(r.scenario, r.status.value) for r in final.runtime.scenario_results] == [("list todos", "passed")]
    assert final.runtime.verdict == RuntimeVerdict.PASSED
    assert final.status == ProjectStatus.COMPLETED

    report = read_json(tmp_path, "runtime_report.json")
    assert report["scenarios_passed"] == 1 and report["scenarios_failed"] == 0
    assert report["scenario_results"][0]["scenario"] == "list todos"
    coverage = report["coverage"]
    assert [(r["requirement"], r["status"]) for r in coverage["requirements"]] == [
        ("FR-001", "covered"), ("NFR-001", "not_testable"),
    ]
    assert coverage["requirements"][0]["scenarios"] == [{"name": "list todos", "result": "passed"}]
    assert coverage["uncovered_requirements"] == []
    assert coverage["uncovered_routes"] == []
    assert coverage["routes"][0]["route"] == "GET /api/todos" and coverage["routes"][0]["covered"]
    assert coverage["not_testable_by_api"] == NOT_TESTABLE
    summary = read_json(tmp_path, "run_summary.json")
    assert summary["runtime_verification"]["scenarios_passed"] == 1


def test_a_failed_scenario_fails_the_verdict_with_its_failure_record_in_the_report(workspace, tmp_path):
    wrong = {"name": "create on list", "requirement": "FR-001",
             "steps": [{"call": "GET /api/todos", "expect": {"status": 200, "fields": {"items": ["milk"]}}}]}
    runner = FakeAppRunner()

    _, final = run(workspace, providers_with_scenarios(LIST_TODOS, wrong), runner, "scenarios-fail")

    assert [r.status.value for r in final.runtime.scenario_results] == ["passed", "failed"]
    assert final.runtime.verdict == RuntimeVerdict.FAILED
    assert final.status == ProjectStatus.COMPLETED_WITH_FAILURES
    assert any("create on list" in e["message"] for e in final.errors if e["agent"] == "runtime")
    assert runner.stops == 1

    failure = read_json(tmp_path, "runtime_report.json")["scenario_results"][1]["failure"]
    assert failure["scenario"]["name"] == "create on list"
    assert failure["step"] == 1
    assert failure["request"] == {"method": "GET", "path": "/api/todos", "body": None, "headers": {}}
    assert failure["expected"] == {"status": 200, "fields": {"items": ["milk"]}}
    assert failure["actual"]["status"] == 200 and failure["actual"]["body"] == {"items": []}
    assert "Application startup complete." in failure["log"]


def test_scenarios_do_not_run_when_the_health_check_failed(workspace):
    no_health = HEALTHY_MAIN.replace("app.include_router(router)\n", "")

    _, final = run(workspace, providers_with_scenarios(LIST_TODOS, main=no_health), FakeAppRunner(),
                   "scenarios-no-health")

    assert final.runtime.verdict == RuntimeVerdict.FAILED
    assert final.runtime.scenario_results == []
    assert final.runtime.coverage["requirements"][0]["scenarios"] == [{"name": "list todos", "result": "not_run"}]


# ── Coverage, driven through verify_runtime ───────────────────────────────────

class _UpApp:
    """A runner whose app answers /health and the scripted routes, without a workspace."""

    def __init__(self, handler):
        import httpx

        self._client = httpx.Client(base_url="http://app", transport=httpx.MockTransport(handler))

    def start(self, workspace, spec=None):
        return "http://app"

    def client(self):
        return self._client

    def restart(self):
        return "http://app"

    def logs(self, lines=200):
        return "log line"

    def stop(self):
        return None


def test_coverage_reports_routes_with_error_cases_uncovered_items_and_dropped_scenarios(workspace):
    import httpx

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/openapi.json":  # the contract routes Smoke check reads it
            return httpx.Response(200, json={"paths": {
                "/health": {"get": {}},
                "/todos": {"post": {}},
                "/todos/{todo_id}": {"get": {}, "delete": {}},
            }})
        if request.url.path == "/todos/999":
            return httpx.Response(404, json={"detail": "not found"})
        return httpx.Response(201, json={"id": 1})

    ps = ProjectState(project_id="coverage")
    ps.requirements.functional_requirements = ["Create todos", "Delete todos", "Strike through done todos"]
    ps.requirements.non_functional_requirements = ["Fast"]
    ps.architecture.api_contracts = [
        APIContract(method="GET", path="/health"),
        APIContract(method="POST", path="/todos", success_status=201,
                    errors=[APIErrorCase(status=422, condition="title missing")]),
        APIContract(method="GET", path="/todos/{todo_id}",
                    errors=[APIErrorCase(status=404, condition="no todo has that id")]),
        APIContract(method="DELETE", path="/todos/{todo_id}", success_status=204),
    ]
    ps.acceptance_scenarios = [
        AcceptanceScenario(name="create", requirement="FR-001", steps=[
            {"call": "POST /todos", "body": {"title": "milk"}, "expect": {"status": 201}},
        ]),
        AcceptanceScenario(name="missing todo", requirement="FR-001", steps=[
            {"call": "GET /todos/999", "expect": {"status": 404}},
        ]),
    ]
    ps.not_testable_by_api = [NotTestableRequirement(requirement="FR-003", reason="visual only")]
    dropped = DroppedScenario(scenario=AcceptanceScenario(name="delete", requirement="FR-002", steps=[
        {"call": "DELETE /todos/{todo_id}", "expect": {"status": 204}},
    ]), reason="unknown route", fixes=2)
    ps.dropped_scenarios = [dropped]

    result = verify_runtime(ps, workspace, _UpApp(handler), mode="docker", startup_timeout=1)

    assert result.verdict == RuntimeVerdict.PASSED
    assert result.dropped_scenarios == [dropped]
    coverage = result.coverage
    assert {r["requirement"]: r["status"] for r in coverage["requirements"]} == {
        "FR-001": "covered", "FR-002": "not_covered", "FR-003": "not_testable", "NFR-001": "not_covered",
    }
    assert coverage["uncovered_requirements"] == ["FR-002", "NFR-001"]
    routes = {r["route"]: r for r in coverage["routes"]}
    assert "GET /health" not in routes  # the health Smoke check covers it
    assert [(c["status"], c["kind"], c["covered"]) for c in routes["GET /todos/{todo_id}"]["cases"]] == [
        (200, "success", False), (404, "error", True),
    ]
    assert coverage["uncovered_routes"] == [
        "POST /todos -> 422", "GET /todos/{todo_id} -> 200", "DELETE /todos/{todo_id} -> 204",
    ]
    assert coverage["not_testable_by_api"] == [{"requirement": "FR-003", "reason": "visual only"}]


def test_a_route_case_is_proven_only_when_a_covering_scenario_passed():
    from backend.core.runtime.coverage import scenario_coverage
    from backend.core.state import ScenarioResult, ScenarioStatus

    ps = ProjectState(project_id="proven")
    ps.requirements.functional_requirements = ["Create todos"]
    ps.architecture.api_contracts = [
        APIContract(method="POST", path="/todos", success_status=201,
                    errors=[APIErrorCase(status=422, condition="title missing")]),
        APIContract(method="GET", path="/todos"),
    ]
    scenarios = [
        AcceptanceScenario(name="create", requirement="FR-001", steps=[
            {"call": "POST /todos", "body": {"title": "milk"}, "expect": {"status": 201}}]),
        AcceptanceScenario(name="reject", requirement="FR-001", steps=[
            {"call": "POST /todos", "body": {}, "expect": {"status": 422}}]),
    ]
    results = [
        ScenarioResult(scenario="create", requirement="FR-001", status=ScenarioStatus.PASSED),
        ScenarioResult(scenario="reject", requirement="FR-001", status=ScenarioStatus.FAILED),
    ]

    coverage = scenario_coverage(ps, scenarios, results)

    routes = {r["route"]: r for r in coverage["routes"]}
    assert [(c["status"], c["covered"], c["proven"]) for c in routes["POST /todos"]["cases"]] == [
        (201, True, True), (422, True, False),
    ]
    assert [(c["covered"], c["proven"]) for c in routes["GET /todos"]["cases"]] == [(False, False)]


def _create_todos_state(project_id: str) -> ProjectState:
    ps = ProjectState(project_id=project_id)
    ps.requirements.functional_requirements = ["Create todos"]
    ps.architecture.api_contracts = [APIContract(method="POST", path="/todos", success_status=201)]
    ps.acceptance_scenarios = [AcceptanceScenario(name="create", requirement="FR-001", steps=[
        {"call": "POST /todos", "body": {"title": "milk"}, "expect": {"status": 201}}])]
    return ps


def _todos_app(paths: dict):
    import httpx

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"paths": paths})
        return httpx.Response(201, json={"id": 1})

    return _UpApp(handler)


def test_api_scenarios_still_run_when_only_the_page_failed_to_load(workspace):
    # A broken page (here a module import that 404s) says nothing about the API:
    # the scenarios still run, so the report shows whether the backend works.
    from backend.core.runtime.browser import ProbeResult
    from backend.tests.fixtures.fake_browser_probe import FakeBrowserProbe

    broken_page = FakeBrowserProbe(ProbeResult(bad_responses=["404 GET http://app/js/api"]))
    result = verify_runtime(_create_todos_state("page-broken"), workspace, _todos_app({"/todos": {"post": {}}}),
                            mode="docker", startup_timeout=1, browser_probe=broken_page)

    assert [c.check for c in result.smoke_checks if c.status.value == "failed"] == ["browser"]
    assert [(r.scenario, r.status.value) for r in result.scenario_results] == [("create", "passed")]
    assert result.verdict == RuntimeVerdict.FAILED
    assert result.coverage["requirements"][0]["proven"] is True


def test_scenarios_do_not_run_when_a_contract_route_is_missing(workspace):
    from backend.tests.fixtures.fake_browser_probe import FakeBrowserProbe

    result = verify_runtime(_create_todos_state("route-missing"), workspace, _todos_app({}),
                            mode="docker", startup_timeout=1, browser_probe=FakeBrowserProbe())

    assert [c.check for c in result.smoke_checks if c.status.value == "failed"] == ["contract_routes"]
    assert result.scenario_results == []
    assert result.coverage["unproven_requirements"] == ["FR-001"]


def test_a_requirement_is_proven_only_when_one_of_its_scenarios_passed():
    # `covered` says a scenario exists; `proven` says one passed. A run whose
    # scenarios never ran has covered requirements and no proven ones.
    from backend.core.runtime.coverage import scenario_coverage
    from backend.core.state import ScenarioResult, ScenarioStatus

    ps = ProjectState(project_id="proven-reqs")
    ps.requirements.functional_requirements = ["Create todos", "List todos", "Delete todos", "Edit todos"]
    ps.architecture.api_contracts = [APIContract(method="POST", path="/todos", success_status=201)]
    step = {"call": "POST /todos", "body": {"title": "milk"}, "expect": {"status": 201}}
    scenarios = [AcceptanceScenario(name=n, requirement=r, steps=[step])
                 for n, r in (("passes", "FR-001"), ("fails", "FR-002"), ("never ran", "FR-003"))]
    results = [ScenarioResult(scenario="passes", requirement="FR-001", status=ScenarioStatus.PASSED),
               ScenarioResult(scenario="fails", requirement="FR-002", status=ScenarioStatus.FAILED)]

    coverage = scenario_coverage(ps, scenarios, results)

    assert {r["requirement"]: (r["status"], r["proven"]) for r in coverage["requirements"]} == {
        "FR-001": ("covered", True), "FR-002": ("covered", False),
        "FR-003": ("covered", False), "FR-004": ("not_covered", False),
    }
    assert coverage["unproven_requirements"] == ["FR-002", "FR-003"]


def test_a_coverage_error_is_recorded_in_the_report_instead_of_an_empty_coverage(workspace, monkeypatch):
    import httpx

    import backend.core.runtime.verification as verification

    def broken(*args, **kwargs):
        raise ValueError("coverage exploded")

    monkeypatch.setattr(verification, "scenario_coverage", broken)

    def handler(request):
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"paths": {}})
        return httpx.Response(200, json={"status": "ok"})

    result = verify_runtime(ProjectState(project_id="cov-error"), workspace, _UpApp(handler),
                            mode="docker", startup_timeout=1)

    assert result.coverage == {"coverage_error": "ValueError: coverage exploded"}
