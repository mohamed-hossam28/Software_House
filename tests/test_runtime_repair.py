"""
Failure triage and code repair in Runtime verification: each runtime failure
goes to triage, `code` failures to the owner repair path (Integration's
repair-by-owner loop), then the app restarts and is verified again, for at
most 3 rounds.

Graph-level cases use scripted LLMs and the fake app runner; the routing rules
and the triage reply are also driven directly.
"""
import dataclasses

import pytest

from agents.triage import TriageAgent, parse_triage
from core.acceptance import AcceptanceScenario, StepExpectation
from core.runtime import StartFailed
from core.runtime.browser import ProbeResult
from core.runtime.repair import RuntimeFailure, Triage, repair_targets, traceback_file
from core.state import (
    CodeManifest, FileManifest, ProjectState, ProjectStatus, RuntimeVerdict, ScenarioFailure,
    ScenarioRequest, ScenarioResponse, SmokeCheckFailure, SmokeCheckResult, SmokeCheckStatus,
    TriageVerdict,
)
from providers.llm.scripted import ScriptedLLMProvider
from tests.fixtures.fake_app_runner import FakeAppRunner
from tests.fixtures.scripted_llm import STUB_REPLIES
from tests.test_pipeline_graph import BACKEND_REPLIES, HEALTH_ROUTE, README, REQUIREMENTS_TXT, ROUTES
from tests.test_runtime_verification import (  # noqa: F401 — quick_startup is an autouse fixture
    CRASHING_MAIN,
    HEALTHY_MAIN,
    MAIN,
    providers_with_main,
    quick_startup,
    read_json,
    run,
)

#: GET /api/todos answers the wrong field, so the scenario expecting `items` fails.
BUGGY_ROUTES = (
    "from fastapi import APIRouter\n\nrouter = APIRouter()\n\n\n"
    "@router.get(\"/api/todos\")\ndef list_todos():\n    return {\"itemz\": []}\n" + HEALTH_ROUTE
)
FIXED_ROUTES = BUGGY_ROUTES.replace("itemz", "items")

LIST_TODOS = {
    "name": "list todos", "requirement": "FR-001",
    "steps": [{"call": "GET /api/todos", "expect": {"status": 200, "fields": {"items": []}}}],
}

CODE = {"verdict": "code", "reason": "the handler answers `itemz`, the contract says `items`"}


@pytest.fixture(autouse=True)
def one_llm_attempt(monkeypatch):
    """A call a script does not answer fails at once instead of being retried with back-off."""
    from core.config import settings
    monkeypatch.setattr(settings, "default_retries", 1)


def repair_reply(filepath, code):
    return {"filepath": filepath, "code": code}


def providers_for(*, routes=BUGGY_ROUTES, main=HEALTHY_MAIN, triage=(), repairs=()):
    """Scripted providers: the given routes and main, LIST_TODOS as the only scenario,
    *triage* replies for Failure triage and *repairs* for the repair calls."""
    providers = providers_with_main(main)
    providers.backend.files[ROUTES] = {**STUB_REPLIES["backend"], "code": routes}
    reply = {"scenarios": [LIST_TODOS], "not_testable_by_api": []}
    return dataclasses.replace(
        providers,
        test=ScriptedLLMProvider("test", calls=[reply]),
        triage=ScriptedLLMProvider("triage", calls=list(triage)),
        integration=ScriptedLLMProvider("integration", calls=list(repairs)),
    )


def file_on_disk(tmp_path, path):
    return (tmp_path / path).read_text(encoding="utf-8")


# ── Graph level ──────────────────────────────────────────────────────────────

def test_a_seeded_router_bug_is_triaged_as_code_repaired_by_its_owner_and_the_run_completes(workspace, tmp_path):
    runner = FakeAppRunner()
    providers = providers_for(triage=[CODE], repairs=[repair_reply(ROUTES, FIXED_ROUTES)])

    visited, final = run(workspace, providers, runner, "repair-router")

    assert visited[-4:] == ["integration", "runtime", "docs", "finalize"]
    assert final.runtime.verdict == RuntimeVerdict.REPAIRED
    assert final.status == ProjectStatus.COMPLETED
    assert final.runtime.repaired_files == [ROUTES]
    assert final.runtime.repair_rounds == 1
    assert [r.status.value for r in final.runtime.scenario_results] == ["passed"]
    assert (runner.starts, runner.restarts, runner.stops) == (1, 1, 1)
    assert "items" in file_on_disk(tmp_path, ROUTES) and "itemz" not in file_on_disk(tmp_path, ROUTES)
    assert "itemz" not in final.generated_code.backend[ROUTES]

    [record] = final.runtime.triage
    assert (record.failure, record.name, record.verdict, record.targets) == (
        "scenario", "list todos", TriageVerdict.CODE, [ROUTES])
    # Triage saw the failure record, the contract entry, the requirement and the scenario.
    [triage_request] = providers.triage.requests
    assert "GET /api/todos" in triage_request.user_message
    assert '"path": "/api/todos"' in triage_request.user_message
    assert "FR-001" in triage_request.user_message and "create, list and delete" in triage_request.user_message
    # The repair request carries the failure record and triage's reason.
    [repair_request] = providers.integration.requests
    assert ROUTES in repair_request.user_message
    assert "itemz" in repair_request.user_message and CODE["reason"] in repair_request.user_message

    report = read_json(tmp_path, "runtime_report.json")
    assert report["verdict"] == "repaired"
    assert report["repaired_files"] == [ROUTES]
    assert report["triage"][0]["verdict"] == "code"
    assert read_json(tmp_path, "run_summary.json")["status"] == "completed"


def test_a_startup_crash_sends_its_traceback_file_to_its_owner_before_any_scenario(workspace, tmp_path):
    runner = FakeAppRunner()
    providers = providers_for(routes=FIXED_ROUTES, main=CRASHING_MAIN,
                              triage=["not json at all"], repairs=[repair_reply(MAIN, HEALTHY_MAIN)])

    _, final = run(workspace, providers, runner, "repair-crash")

    [record] = final.runtime.triage
    assert (record.failure, record.name) == ("smoke", "health")
    assert record.verdict == TriageVerdict.CODE            # unparseable triage counts as code
    assert record.targets == [MAIN]
    assert final.code_manifest.owner_of(MAIN) == "backend"
    [repair_request] = providers.integration.requests
    assert "KeyError" in repair_request.user_message and "SH_TEST_SURELY_UNSET_DATABASE_URL" in repair_request.user_message
    assert final.runtime.verdict == RuntimeVerdict.REPAIRED
    assert final.runtime.repaired_files == [MAIN]
    assert final.status == ProjectStatus.COMPLETED


def test_an_unfixable_failure_fails_after_three_rounds_and_docs_and_finalize_still_run(workspace, tmp_path):
    runner = FakeAppRunner()
    providers = providers_for(triage=[CODE] * 3, repairs=[repair_reply(ROUTES, BUGGY_ROUTES)] * 4)

    visited, final = run(workspace, providers, runner, "repair-unfixable")

    assert visited[-4:] == ["integration", "runtime", "docs", "finalize"]
    assert final.runtime.verdict == RuntimeVerdict.FAILED
    assert final.runtime.repair_rounds == 3
    assert runner.restarts == 3 and runner.stops == 1
    assert len(providers.triage.requests) == 3 and len(providers.integration.requests) == 3
    assert [t.round for t in final.runtime.triage] == [1, 2, 3]
    assert final.runtime.repaired_files == [ROUTES]          # listed once, though repaired 3 times
    assert final.status == ProjectStatus.COMPLETED_WITH_FAILURES
    assert [r.files for r in providers.docs.requests] == [[README]]
    report = read_json(tmp_path, "runtime_report.json")
    assert report["repaired_files"] == [ROUTES] and report["repair_rounds"] == 3
    assert read_json(tmp_path, "run_summary.json")["status"] == "completed_with_failures"


def test_a_scenario_verdict_is_recorded_and_not_repaired(workspace):
    providers = providers_for(triage=[{"verdict": "scenario", "reason": "the contract says itemz"}])

    _, final = run(workspace, providers, FakeAppRunner(), "repair-scenario")

    [record] = final.runtime.triage
    assert record.verdict == TriageVerdict.SCENARIO and record.reason == "the contract says itemz"
    assert record.targets == []
    assert providers.integration.requests == []
    assert final.runtime.verdict == RuntimeVerdict.FAILED and final.runtime.repair_rounds == 0


def test_a_repair_that_leaves_a_static_error_is_repaired_again_before_the_restart(workspace, tmp_path):
    # Runs fine, but imports a module no file provides: a static error.
    broken = FIXED_ROUTES + "\n\ndef _later():\n    from app.models.missing import Nothing\n    return Nothing\n"
    providers = providers_for(triage=[CODE], repairs=[repair_reply(ROUTES, broken), repair_reply(ROUTES, FIXED_ROUTES)])
    runner = FakeAppRunner()

    _, final = run(workspace, providers, runner, "repair-static")

    assert len(providers.integration.requests) == 2
    assert "[python_imports]" in providers.integration.requests[1].user_message   # the static re-check's finding
    assert runner.restarts == 1
    assert final.runtime.verdict == RuntimeVerdict.REPAIRED
    assert "app.models.missing" not in file_on_disk(tmp_path, ROUTES)


class _InstallFailsOnce(FakeAppRunner):
    """The first start's dependency install fails, naming the requirements file."""

    def start(self, workspace, spec=None):
        super().start(workspace, spec)
        raise StartFailed("install", "dependency install failed (exit code 1)",
                          log="ERROR: No matching distribution found for fastapi==0.0.0",
                          files=[REQUIREMENTS_TXT])


def test_an_install_failure_goes_to_the_owner_of_the_requirements_file(workspace):
    fixed = "fastapi\nsqlalchemy\nuvicorn\n"
    providers = providers_for(routes=FIXED_ROUTES, triage=[CODE], repairs=[repair_reply(REQUIREMENTS_TXT, fixed)])

    _, final = run(workspace, providers, _InstallFailsOnce(), "repair-install")

    [record] = final.runtime.triage
    assert record.targets == [REQUIREMENTS_TXT]
    assert final.code_manifest.owner_of(REQUIREMENTS_TXT) == "backend"
    assert "No matching distribution" in providers.integration.requests[0].user_message
    assert final.runtime.verdict == RuntimeVerdict.REPAIRED
    assert final.runtime.repaired_files == [REQUIREMENTS_TXT]


class _ProbeFailsOnce:
    """The first page load has a JS error; later ones are clean."""

    def __init__(self):
        self.loads = 0

    def load(self, url):
        self.loads += 1
        return ProbeResult(js_errors=["TypeError: todos.map is not a function"]) if self.loads == 1 else ProbeResult()


def test_a_browser_check_failure_goes_to_the_frontend_agent(workspace):
    from graph.graph import build_graph
    from tests.test_pipeline_graph import run_pipeline

    entry = "output/frontend/assets/js/main.js"
    triage = {"verdict": "code", "reason": "main.js maps a non-list", "file": entry}
    providers = providers_for(routes=FIXED_ROUTES, triage=[triage],
                              repairs=[repair_reply(entry, "export const App = () => [];\n")])
    graph = build_graph(providers, workspace, app_runner=FakeAppRunner(), browser_probe=_ProbeFailsOnce())
    state = ProjectState(project_id="repair-browser", project_name="TodoRuntime")
    state.requirements.raw_prompt = "Build a todo app."

    _, final = run_pipeline(graph, state)

    [record] = final.runtime.triage
    assert (record.name, record.targets) == ("browser", [entry])
    assert final.code_manifest.owner_of(entry) == "frontend"
    assert "todos.map" in providers.integration.requests[0].user_message
    assert final.runtime.verdict == RuntimeVerdict.REPAIRED


# ── Routing rules ────────────────────────────────────────────────────────────

ROUTES_A = "output/backend/app/api/routes/todo.py"
ROUTES_B = "output/backend/app/api/routes/users.py"
MAIN_PY = "output/backend/main.py"
JS_MAIN = "output/frontend/assets/js/main.js"
JS_LIST = "output/frontend/assets/js/list.js"
REQS = "output/backend/requirements.txt"


def routed_state() -> ProjectState:
    ps = ProjectState(project_id="routing")
    ps.code_manifest = CodeManifest(files={
        ROUTES_A: FileManifest(task_id="t", filepath=ROUTES_A, agent="backend", purpose="Todo routes"),
        ROUTES_B: FileManifest(task_id="t", filepath=ROUTES_B, agent="backend", purpose="User routes"),
        MAIN_PY: FileManifest(task_id="t", filepath=MAIN_PY, agent="backend", purpose="Entry point"),
        REQS: FileManifest(task_id="t", filepath=REQS, agent="backend", purpose="Dependencies"),
        JS_MAIN: FileManifest(task_id="t", filepath=JS_MAIN, agent="frontend", purpose="Entry"),
        JS_LIST: FileManifest(task_id="t", filepath=JS_LIST, agent="frontend", purpose="List"),
    })
    ps.generated_code.backend = {
        ROUTES_A: "from fastapi import APIRouter\nrouter = APIRouter(prefix='/todos')\n\n"
                  "@router.patch('/{todo_id}')\ndef update(todo_id: int):\n    return {}\n",
        ROUTES_B: "from fastapi import APIRouter\nrouter = APIRouter()\n\n"
                  "@router.get('/users')\ndef users():\n    return []\n",
        MAIN_PY: "from fastapi import FastAPI\napp = FastAPI()\n",
        REQS: "fastapi\n",
    }
    ps.generated_code.frontend = {JS_MAIN: "", JS_LIST: ""}
    return ps


def scenario_failure(method="PATCH", path="/todos/5", log="") -> RuntimeFailure:
    scenario = AcceptanceScenario(name="toggle", requirement="FR-001",
                                  steps=[{"call": "PATCH /todos/{id}", "expect": {"status": 200}}])
    return RuntimeFailure(scenario=ScenarioFailure(
        scenario=scenario, step=1, request=ScenarioRequest(method=method, path=path),
        expected=StepExpectation(status=200), actual=ScenarioResponse(status=500), reasons=["status 500"],
        log=log,
    ))


def smoke_failure(check, **fields) -> RuntimeFailure:
    return RuntimeFailure(smoke=SmokeCheckResult(check=check, status=SmokeCheckStatus.FAILED, **fields))


TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/opt/venv/lib/python3.12/site-packages/uvicorn/main.py", line 10, in run\n'
    '  File "/workspace/output/backend/main.py", line 3, in <module>\n'
    '  File "/workspace/output/backend/app/api/routes/users.py", line 7, in users\n'
    '  File "/opt/venv/lib/python3.12/site-packages/fastapi/routing.py", line 99, in add\n'
    "fastapi.exceptions.FastAPIError: Invalid args for response field\n"
)


def test_the_traceback_file_is_the_deepest_frame_in_a_generated_file():
    files = [ROUTES_A, ROUTES_B, MAIN_PY]
    assert traceback_file(TRACEBACK, files) == ROUTES_B
    windows = 'File "C:\\tmp\\run\\output\\backend\\main.py", line 3, in <module>\n'
    assert traceback_file(windows, files) == MAIN_PY
    assert traceback_file("no traceback here", files) is None


def test_routing_rule_1_the_traceback_file_comes_first():
    assert repair_targets(routed_state(), scenario_failure(log=TRACEBACK), Triage()) == [ROUTES_B]


def test_routing_rule_2_the_routes_handler_file_from_the_route_map():
    assert repair_targets(routed_state(), scenario_failure(), Triage()) == [ROUTES_A]
    missing_route = smoke_failure("contract_routes", failures=[
        SmokeCheckFailure(method="GET", path="/users", reason="not published")])
    assert repair_targets(routed_state(), missing_route, Triage()) == [ROUTES_B]


def test_routing_rule_3_browser_failures_go_to_the_frontend_agents_files():
    browser = smoke_failure("browser", message="JS error")
    assert repair_targets(routed_state(), browser, Triage()) == sorted([JS_LIST, JS_MAIN])
    assert repair_targets(routed_state(), browser, Triage(file=JS_LIST)) == [JS_LIST]


def test_routing_rule_4_install_failures_go_to_the_requirements_file():
    install = smoke_failure("health", failure_kind="install", failure_files=[REQS], log="pip failed")
    assert repair_targets(routed_state(), install, Triage()) == [REQS]


def test_routing_falls_back_to_triages_file_then_the_planned_route_file():
    unknown_route = scenario_failure(method="GET", path="/nowhere")
    assert repair_targets(routed_state(), unknown_route, Triage(file=MAIN_PY)) == [MAIN_PY]
    assert repair_targets(routed_state(), unknown_route, Triage()) == [ROUTES_A]


# ── Triage reply ─────────────────────────────────────────────────────────────

def test_an_unparseable_or_unclear_triage_reply_counts_as_code():
    assert parse_triage("I think the code is fine?").verdict == TriageVerdict.CODE
    assert parse_triage('{"verdict": "maybe", "reason": "unsure"}').verdict == TriageVerdict.CODE
    assert parse_triage('["scenario"]').verdict == TriageVerdict.CODE
    answer = parse_triage('```json\n{"verdict": "scenario", "reason": "wrong status", "file": "x.py"}\n```')
    assert (answer.verdict, answer.reason, answer.file) == (TriageVerdict.SCENARIO, "wrong status", "x.py")


def test_a_smoke_check_failure_is_never_a_scenario_verdict_and_a_failed_call_is_code():
    ps = routed_state()
    agent = TriageAgent(provider=ScriptedLLMProvider("triage", calls=[{"verdict": "scenario", "reason": "r"}]),
                        retries=1)
    assert agent.judge(ps, smoke_failure("health", message="down")).verdict == TriageVerdict.CODE

    silent = TriageAgent(provider=ScriptedLLMProvider("triage"), retries=1)   # no scripted reply: the call fails
    assert silent.judge(ps, scenario_failure()).verdict == TriageVerdict.CODE
