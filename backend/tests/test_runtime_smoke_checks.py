"""
Smoke checks after health: contract routes against the app's published route
list (`/openapi.json`), and `/` plus every asset it links. Driven through
`verify_runtime` with the fake app runner serving small FastAPI apps written
into the test workspace.
"""
import pytest

from backend.core.runtime import verify_runtime
from backend.core.state import APIContract, ProjectState, RuntimeVerdict, SmokeCheckStatus
from backend.tests.fixtures.fake_app_runner import FakeAppRunner

MAIN = "output/backend/main.py"

#: An app with GET /health and the todo routes; `{extra}` adds more source.
APP = (
    "from pathlib import Path\n\n"
    "from fastapi import FastAPI\n"
    "from fastapi.staticfiles import StaticFiles\n\n"
    "app = FastAPI()\n\n\n"
    "@app.get('/health')\n"
    "def health():\n    return {'status': 'ok'}\n\n\n"
    "@app.get('/todos')\n"
    "def list_todos():\n    return []\n\n\n"
    "@app.patch('/todos/{todo_id}')\n"
    "def update_todo(todo_id: int):\n    return {}\n\n\n"
    "@app.get('/todos/{todo_id}')\n"
    "def get_todo(todo_id: int):\n    return {}\n\n\n"
    "{extra}"
)

#: Serves the frontend Layer root at `/`, as the FastAPI template does.
SERVE_FRONTEND = (
    "app.mount('/', StaticFiles(directory=Path(__file__).resolve().parent.parent / 'frontend', html=True))\n"
)

INDEX = (
    "<!doctype html><html><head>"
    "<link rel='stylesheet' href='style.css'>"
    "<link rel='icon' href='https://cdn.example.com/favicon.ico'>"
    "</head><body><a href='#top'>top</a>"
    "<script src='/assets/js/app.js?v=1'></script></body></html>"
)


def contract(*routes: str) -> ProjectState:
    state = ProjectState(project_id="smoke", project_name="Smoke")
    state.architecture.api_contracts = [
        APIContract(method=r.split()[0], path=r.split()[1]) for r in routes
    ]
    return state


def write_app(workspace, extra: str = "", frontend: dict[str, str] | None = None) -> None:
    workspace.write(MAIN, APP.replace("{extra}", extra))
    for path, code in (frontend or {}).items():
        workspace.write(f"output/frontend/{path}", code)


def verify(workspace, state):
    runner = FakeAppRunner()
    result = verify_runtime(state, workspace, runner, mode="docker", startup_timeout=0.3)
    assert runner.stops == 1
    return result


def check(result, name):
    [found] = [c for c in result.smoke_checks if c.check == name]
    return found


# ── Contract routes ──────────────────────────────────────────────────────────


def test_every_contract_route_in_the_route_list_passes(workspace):
    write_app(workspace)
    state = contract("GET /health", "GET /todos", "PATCH /todos/{id}", "GET /todos/{todo_id}/")

    result = verify(workspace, state)

    routes = check(result, "contract_routes")
    assert routes.status == SmokeCheckStatus.PASSED, routes.message
    assert routes.failures == []
    assert result.verdict == RuntimeVerdict.PASSED


def test_a_contract_route_missing_from_the_route_list_fails_naming_method_and_path(workspace):
    write_app(workspace)
    state = contract("GET /todos", "GET /todos/count", "DELETE /todos/{id}")

    result = verify(workspace, state)

    routes = check(result, "contract_routes")
    assert routes.status == SmokeCheckStatus.FAILED
    assert "GET /todos/count" in routes.message and "DELETE /todos/{id}" in routes.message
    assert [(f.method, f.path) for f in routes.failures] == [("GET", "/todos/count"), ("DELETE", "/todos/{id}")]
    assert "Application startup complete." in routes.log
    assert result.verdict == RuntimeVerdict.FAILED


def test_a_parameter_route_does_not_stand_in_for_a_literal_contract_path(workspace):
    """`GET /todos/{todo_id}` would answer `/todos/count`, but the route was never built."""
    write_app(workspace)

    routes = check(verify(workspace, contract("GET /todos/count")), "contract_routes")

    assert routes.status == SmokeCheckStatus.FAILED


def test_a_route_list_that_cannot_be_read_fails_the_check(workspace):
    workspace.write(MAIN, APP.replace("{extra}", "").replace("app = FastAPI()", "app = FastAPI(openapi_url=None)"))

    routes = check(verify(workspace, contract("GET /todos")), "contract_routes")

    assert routes.status == SmokeCheckStatus.FAILED
    assert "/openapi.json" in routes.message and "404" in routes.message


def test_without_contract_routes_the_check_is_skipped(workspace):
    write_app(workspace)

    result = verify(workspace, contract())

    assert check(result, "contract_routes").status == SmokeCheckStatus.SKIPPED
    assert result.verdict == RuntimeVerdict.PASSED


# ── Frontend assets ──────────────────────────────────────────────────────────


def test_index_and_every_linked_asset_returning_200_passes(workspace):
    write_app(workspace, SERVE_FRONTEND, {
        "index.html": INDEX, "style.css": "body{}", "assets/js/app.js": "console.log(1);",
    })

    assets = check(verify(workspace, contract("GET /todos")), "frontend_assets")

    assert assets.status == SmokeCheckStatus.PASSED, assets.message
    assert "2 linked assets" in assets.message


def test_a_linked_asset_that_does_not_return_200_fails_naming_the_asset(workspace):
    write_app(workspace, SERVE_FRONTEND, {"index.html": INDEX, "style.css": "body{}"})

    result = verify(workspace, contract("GET /todos"))

    assets = check(result, "frontend_assets")
    assert assets.status == SmokeCheckStatus.FAILED
    assert "/assets/js/app.js" in assets.message and "404" in assets.message
    [failure] = assets.failures
    assert (failure.method, failure.path, failure.status) == ("GET", "/assets/js/app.js?v=1", 404)
    assert result.verdict == RuntimeVerdict.FAILED


def test_root_not_serving_html_fails(workspace):
    write_app(workspace, "", {"index.html": INDEX})  # the app never serves the frontend

    assets = check(verify(workspace, contract("GET /todos")), "frontend_assets")

    assert assets.status == SmokeCheckStatus.FAILED
    assert "GET /" in assets.message
    [failure] = assets.failures
    assert (failure.method, failure.path, failure.status) == ("GET", "/", 404)


def test_root_answering_json_instead_of_html_fails(workspace):
    write_app(workspace, "@app.get('/')\ndef root():\n    return {'hello': 'world'}\n", {"index.html": INDEX})

    assets = check(verify(workspace, contract("GET /todos")), "frontend_assets")

    assert assets.status == SmokeCheckStatus.FAILED
    assert "HTML" in assets.message


def test_without_a_frontend_the_asset_check_is_skipped(workspace):
    write_app(workspace)

    result = verify(workspace, contract("GET /todos"))

    assert check(result, "frontend_assets").status == SmokeCheckStatus.SKIPPED
    assert result.verdict == RuntimeVerdict.PASSED


def test_the_checks_run_after_health_and_not_when_health_fails(workspace):
    workspace.write(MAIN, "from fastapi import FastAPI\n\napp = FastAPI()\n")

    result = verify(workspace, contract("GET /todos"))

    assert [c.check for c in result.smoke_checks] == ["health"]
    assert result.verdict == RuntimeVerdict.FAILED


@pytest.mark.parametrize("order", [("health", "contract_routes", "frontend_assets", "browser")])
def test_results_are_listed_in_order(workspace, order):
    write_app(workspace)

    result = verify(workspace, contract("GET /todos"))

    assert tuple(c.check for c in result.smoke_checks) == order


# ── Direct checks: health route, loaded assets, redirects, timeouts ─────────


def _mock_client(handler):
    import httpx

    return httpx.Client(base_url="http://app", transport=httpx.MockTransport(handler))


def test_get_health_is_left_out_of_the_contract_routes_comparison():
    import httpx

    from backend.core.runtime.smoke_checks import contract_routes_check

    def handler(request):  # /health is include_in_schema=False: not in the route list
        return httpx.Response(200, json={"paths": {"/todos": {"get": {}}}})

    result = contract_routes_check(_mock_client(handler), contract("GET /health", "GET /todos").architecture)

    assert result.status == SmokeCheckStatus.PASSED, result.message
    assert "1 contract routes" in result.message


def test_only_assets_the_page_loads_are_probed_and_redirects_to_200_pass():
    import httpx

    from backend.core.runtime.smoke_checks import frontend_assets_check

    page = (
        "<html><head>"
        "<link rel='stylesheet' href='/s.css'><link rel='canonical' href='/canonical'>"
        "<link rel='icon' href='/favicon.ico'><link rel='modulepreload' href='/m.js'>"
        "<link rel='manifest' href='/app.webmanifest'>"
        "</head><body><a href='/about'>about</a><img src='/i.png'>"
        "<video src='/v.mp4'></video><iframe src='/frame.html'></iframe>"
        "<script src='/old.js'></script></body></html>"
    )
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/":
            return httpx.Response(200, html=page)
        if request.url.path == "/old.js":
            return httpx.Response(302, headers={"location": "/new.js"})
        return httpx.Response(200, text="x")

    result = frontend_assets_check(_mock_client(handler))

    assert result.status == SmokeCheckStatus.PASSED, result.message
    assert "/about" not in seen and "/canonical" not in seen
    assert seen == ["/", "/s.css", "/favicon.ico", "/m.js", "/app.webmanifest", "/i.png", "/v.mp4",
                    "/frame.html", "/old.js", "/new.js"]


def test_the_checks_pass_no_per_request_timeout_to_the_test_client(workspace):
    import warnings

    from starlette.testclient import TestClient

    from backend.core.runtime.scenario_runner import run_scenarios
    from backend.core.runtime.smoke_checks import contract_routes_check, frontend_assets_check
    from backend.core.acceptance import AcceptanceScenario
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    app = FastAPI()
    app.get("/todos")(lambda: [])
    app.get("/", response_class=HTMLResponse)(lambda: "<html><script src='/todos'></script></html>")
    client = TestClient(app)
    scenario = AcceptanceScenario(name="list", requirement="FR-001",
                                  steps=[{"call": "GET /todos", "expect": {"status": 200}}])

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert contract_routes_check(client, contract("GET /todos").architecture).status == SmokeCheckStatus.PASSED
        assert frontend_assets_check(client).status == SmokeCheckStatus.PASSED
        [result] = run_scenarios([scenario], client)
    assert result.failure is None


def test_the_runtime_report_carries_each_smoke_checks_structured_failures():
    from backend.agents.utils import runtime_snapshot
    from backend.core.state import RuntimeResult, SmokeCheckFailure, SmokeCheckResult

    state = ProjectState(project_id="report")
    state.runtime = RuntimeResult(verdict=RuntimeVerdict.FAILED, smoke_checks=[SmokeCheckResult(
        check="health", status=SmokeCheckStatus.FAILED, message="install failed",
        failures=[SmokeCheckFailure(method="GET", path="/x", status=404, reason="missing")],
        failure_kind="install", failure_files=["output/backend/requirements.txt"],
    )])

    [snap] = runtime_snapshot(state)["smoke_checks"]

    assert snap["failures"] == [{"method": "GET", "path": "/x", "status": 404, "reason": "missing"}]
    assert snap["failure_kind"] == "install"
    assert snap["failure_files"] == ["output/backend/requirements.txt"]
