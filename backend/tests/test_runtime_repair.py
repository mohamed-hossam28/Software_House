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

from backend.agents.triage import TriageAgent, parse_triage
from backend.core.acceptance import AcceptanceScenario, StepExpectation
from backend.core.runtime import StartFailed
from backend.core.runtime.browser import ProbeResult
from backend.core.runtime.repair import RuntimeFailure, Triage, repair_targets, traceback_file
from backend.core.state import (
    CodeManifest, FileManifest, ProjectState, ProjectStatus, RuntimeVerdict, ScenarioFailure,
    ScenarioRequest, ScenarioResponse, SmokeCheckFailure, SmokeCheckResult, SmokeCheckStatus,
    TriageVerdict,
)
from backend.providers.llm.scripted import ScriptedLLMProvider
from backend.tests.fixtures.fake_app_runner import FakeAppRunner
from backend.tests.fixtures.scripted_llm import STUB_REPLIES
from backend.tests.test_pipeline_graph import BACKEND_REPLIES, HEALTH_ROUTE, README, REQUIREMENTS_TXT, ROUTES
from backend.tests.test_runtime_verification import (  # noqa: F401 — quick_startup is an autouse fixture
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
    from backend.core.config import settings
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


def test_a_scenario_verdict_is_recorded_and_the_code_is_not_repaired(workspace):
    # The Test agent has no fix reply: both fixes fail, so the scenario is dropped (tests/test_runtime_scenario_fix.py).
    providers = providers_for(triage=[{"verdict": "scenario", "reason": "the contract says itemz"}])

    _, final = run(workspace, providers, FakeAppRunner(), "repair-scenario")

    [record] = final.runtime.triage
    assert record.verdict == TriageVerdict.SCENARIO and record.reason == "the contract says itemz"
    assert record.targets == []
    assert providers.integration.requests == [] and final.runtime.repaired_files == []
    assert final.runtime.repair_rounds == 0
    assert [(d.scenario.name, d.fixes) for d in final.runtime.dropped_scenarios] == [("list todos", 2)]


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
    from backend.graph.graph import build_graph
    from backend.tests.test_pipeline_graph import run_pipeline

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


# ── Review fixes (#61) ───────────────────────────────────────────────────────

CSS = "output/frontend/assets/css/style.css"
HTML = "output/frontend/index.html"


def frontend_state() -> ProjectState:
    ps = routed_state()
    for path in (CSS, HTML):
        ps.code_manifest.files[path] = FileManifest(task_id="t", filepath=path, agent="frontend", purpose="Page")
    ps.generated_code.frontend.update({CSS: "", HTML: ""})
    return ps


def test_a_container_traceback_frame_maps_exactly_and_frames_outside_the_output_mount_are_ignored():
    files = [ROUTES_A, ROUTES_B, MAIN_PY]
    # A package frame that merely ends like a generated file is not one.
    package = 'File "/opt/venv/lib/python3.12/site-packages/app/main.py", line 3, in <module>\n'
    assert traceback_file(package, ["output/app/main.py", "app/main.py"]) is None
    assert traceback_file('File "/workspace/other/output/backend/main.py", line 1\n', files) is None
    # The mount point is stripped and the rest compared exactly.
    assert traceback_file('File "/workspace/output/backend/main.py", line 3\n', files) == MAIN_PY
    assert traceback_file('File "/workspace/output/backend/app/main.py", line 3\n', files) is None
    # Planned paths written without the output/ prefix still match.
    assert traceback_file('File "/workspace/output/backend/main.py", line 3\n', ["backend/main.py"]) == MAIN_PY


def scenario_answered(status, path="/todos/5", log=TRACEBACK) -> RuntimeFailure:
    failure = scenario_failure(path=path, log=log)
    failure.scenario.actual = ScenarioResponse(status=status, body={"detail": "x"})
    return failure


def test_a_route_that_answered_without_a_server_error_goes_to_its_handler_not_an_old_traceback():
    assert repair_targets(routed_state(), scenario_answered(422), Triage()) == [ROUTES_A]
    assert repair_targets(routed_state(), scenario_answered(500), Triage()) == [ROUTES_B]
    assert repair_targets(routed_state(), scenario_answered(None), Triage()) == [ROUTES_B]   # no answer: crash
    missing = smoke_failure("contract_routes", log=TRACEBACK, failures=[
        SmokeCheckFailure(method="PATCH", path="/todos/{todo_id}", reason="not published")])
    assert repair_targets(routed_state(), missing, Triage()) == [ROUTES_A]
    # With no handler to prefer, the traceback still routes.
    assert repair_targets(routed_state(), scenario_answered(422, path="/nowhere"), Triage()) == [ROUTES_B]


def test_a_browser_failure_targets_the_file_it_names_else_the_frontends_scripts():
    ps = frontend_state()
    js_error = smoke_failure("browser", message=(
        "GET http://127.0.0.1:8000/ in headless Chromium: 1 problem(s)\n"
        "JS error: TypeError: x is undefined (http://127.0.0.1:8000/assets/js/list.js:3:7)"))
    assert repair_targets(ps, js_error, Triage()) == [JS_LIST]
    asset = smoke_failure("frontend_assets", failures=[
        SmokeCheckFailure(method="GET", path="/assets/css/style.css", status=404, reason="GET returned 404")])
    assert repair_targets(ps, asset, Triage()) == [CSS]
    # Nothing named: the script files only, never every HTML/CSS file.
    vague = smoke_failure("browser", message="JS error: something broke")
    assert repair_targets(ps, vague, Triage()) == sorted([JS_LIST, JS_MAIN])
    assert repair_targets(ps, vague, Triage(file="frontend/index.html")) == [HTML]


def browser_404(*paths: str) -> RuntimeFailure:
    lines = [f"GET http://127.0.0.1:8000/ in headless Chromium: {2 * len(paths)} problem(s)"]
    lines += [f"failed request: GET http://127.0.0.1:8000{p}: net::ERR_ABORTED" for p in paths]
    lines += [f"bad response: 404 GET http://127.0.0.1:8000{p}" for p in paths]
    return smoke_failure("browser", message="\n".join(lines))


def test_a_404_for_a_url_no_file_is_served_at_targets_the_files_that_import_it():
    # The run behind this: modules imported './api' (no extension), the browser
    # requested /js/api and got a 404, and repair kept fixing the entry module
    # triage named, which already imported correctly.
    ps = frontend_state()
    ps.generated_code.frontend.update({
        JS_MAIN: "import { list } from './list.js';\nlist();\n",
        JS_LIST: "import { get } from './api';\nexport const list = () => get();\n",
        HTML: '<script type="module" src="assets/js/main.js"></script>',
    })
    assert repair_targets(ps, browser_404("/assets/js/api"), Triage(file=JS_MAIN)) == [JS_LIST]


def test_every_file_whose_import_or_link_names_the_missing_url_is_a_target():
    ps = frontend_state()
    ps.generated_code.frontend.update({
        JS_MAIN: "import { fmt } from './format';\nimport('./lazy.js');\n",
        JS_LIST: "export { fmt } from '../js/format';\n",
        HTML: '<script src="/assets/js/format"></script>',
    })
    assert repair_targets(ps, browser_404("/assets/js/format"), Triage()) == sorted([HTML, JS_LIST, JS_MAIN])
    assert repair_targets(ps, browser_404("/assets/js/lazy.js"), Triage()) == [JS_MAIN]


def test_an_asset_404_for_an_unwritten_file_targets_the_page_that_links_it():
    ps = frontend_state()
    ps.generated_code.frontend[HTML] = '<script src="assets/js/gone.js"></script>'
    gone = smoke_failure("frontend_assets", failures=[SmokeCheckFailure(
        method="GET", path="/assets/js/gone.js", status=404,
        reason="GET /assets/js/gone.js returned 404; it is linked from /")])
    assert repair_targets(ps, gone, Triage()) == [HTML]


def test_triages_file_is_normalised_before_it_is_matched():
    unknown_route = scenario_failure(method="GET", path="/nowhere")
    for written in ("backend/main.py", "./backend/main.py", "output\\backend\\main.py", "/backend/main.py"):
        assert repair_targets(routed_state(), unknown_route, Triage(file=written)) == [MAIN_PY], written
    browser = smoke_failure("browser", message="JS error")
    assert repair_targets(routed_state(), browser, Triage(file="./frontend/assets/js/list.js")) == [JS_LIST]


# ── Repair round, driven through verify_runtime ──────────────────────────────

class _CrashingApp:
    """Never starts: every (re)start is a crash with a traceback in users.py."""

    def __init__(self):
        self.restarts = 0

    def start(self, workspace, spec=None):
        raise StartFailed("crash", "the app process exited", log=TRACEBACK)

    def restart(self):
        self.restarts += 1
        raise StartFailed("crash", "the app process exited", log=TRACEBACK)

    def logs(self, lines=200):
        return TRACEBACK

    def stop(self):
        return None


class _Repairer:
    def __init__(self, result=None, triage_error=None):
        self.result = result
        self.triage_error = triage_error
        self.triaged: list[str] = []
        self.repaired: list[str] = []

    def triage(self, state, failure):
        if self.triage_error is not None:
            raise self.triage_error
        self.triaged.append(failure.name)
        return Triage(reason="code")

    def repair(self, state, filepath, problem):
        self.repaired.append(filepath)
        return self.result


def test_a_repair_that_leaves_a_syntax_error_is_not_counted_and_does_not_restart(workspace):
    from backend.core.runtime.repair import RepairResult
    from backend.core.runtime.verification import verify_runtime

    runner = _CrashingApp()
    repairer = _Repairer(RepairResult(rewritten=True, syntax_error=True,
                                      survivors=["[python_syntax] invalid syntax (line 4)"]))

    result = verify_runtime(routed_state(), workspace, runner, mode="docker", startup_timeout=0.1,
                            repairer=repairer)

    assert repairer.repaired == [ROUTES_B]
    assert runner.restarts == 0 and result.repair_rounds == 0
    assert result.repaired_files == [] and result.verdict == RuntimeVerdict.FAILED
    [record] = result.triage
    assert record.survivors == {ROUTES_B: ["[python_syntax] invalid syntax (line 4)"]}


def test_a_repair_with_non_syntax_survivors_still_restarts_and_records_them(workspace):
    from backend.core.runtime.repair import RepairResult
    from backend.core.runtime.verification import verify_runtime

    runner = _CrashingApp()
    repairer = _Repairer(RepairResult(rewritten=True, survivors=["[python_imports] no module x"]))

    result = verify_runtime(routed_state(), workspace, runner, mode="docker", startup_timeout=0.1,
                            repairer=repairer, max_rounds=1)

    assert runner.restarts == 1 and result.repaired_files == [ROUTES_B]
    assert result.triage[0].survivors == {ROUTES_B: ["[python_imports] no module x"]}


def test_a_triage_or_routing_error_stops_repairing_and_keeps_the_last_passs_results(workspace):
    from backend.core.runtime.verification import verify_runtime

    repairer = _Repairer(triage_error=RuntimeError("triage blew up"))

    result = verify_runtime(routed_state(), workspace, _CrashingApp(), mode="docker", startup_timeout=0.1,
                            repairer=repairer)

    assert result.verdict == RuntimeVerdict.FAILED
    assert [c.check for c in result.smoke_checks] == ["health"]       # no "runtime" check over it
    assert result.smoke_checks[0].failure_kind == "crash"


def test_at_most_max_triaged_failures_get_a_triage_call_per_round():
    from backend.core.runtime.repair import MAX_TRIAGED_FAILURES
    from backend.core.runtime.verification import _repair_round, _Run
    from backend.core.state import ScenarioResult, ScenarioStatus

    failures = []
    for n in range(MAX_TRIAGED_FAILURES + 3):
        failure = scenario_failure().scenario
        failure.scenario = failure.scenario.model_copy(update={"name": f"s{n}"})
        failures.append(ScenarioResult(scenario=f"s{n}", requirement="FR-001",
                                       status=ScenarioStatus.FAILED, failure=failure))
    run_ = _Run(scenarios=failures)
    repairer = _Repairer()

    _repair_round(routed_state(), repairer, run_, 1)

    assert len(repairer.triaged) == MAX_TRIAGED_FAILURES
    assert len(run_.triage) == MAX_TRIAGED_FAILURES + 3
    assert all(r.verdict == TriageVerdict.CODE and r.targets == [ROUTES_A] for r in run_.triage)
    assert repairer.repaired == [ROUTES_A]                    # one repair call per target file
