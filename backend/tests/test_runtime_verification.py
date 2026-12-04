"""
Runtime verification: the pipeline graph runs `integration → runtime → docs →
finalize`, starting the generated app through an app runner and running the
Smoke checks. Driven at the graph seam with scripted LLMs and the fake
app runner, which serves the generated FastAPI app in-process.
"""
import json

import pytest

from backend.core.config import settings
import backend.core as core
import backend.graph as graph
import backend.graph.nodes
from backend.core.state import ProjectState, ProjectStatus, RuntimeVerdict, StaticVerdict
from backend.graph.graph import build_graph
from backend.tests.fixtures.fake_app_runner import FakeAppRunner
from backend.tests.fixtures.fake_browser_probe import FakeBrowserProbe
from backend.tests.fixtures.scripted_llm import STUB_REPLIES
from backend.tests.test_pipeline_graph import BACKEND_REPLIES, README, run_pipeline, scripted_providers

MAIN = "output/backend/main.py"

#: A backend entrypoint that serves the routes, GET /health included, and the frontend at `/`.
HEALTHY_MAIN = (
    "from pathlib import Path\n\n"
    "from fastapi import FastAPI\n"
    "from fastapi.staticfiles import StaticFiles\n\n"
    "from app.api.routes.todo import router\n\n"
    "app = FastAPI()\n"
    "app.include_router(router)\n"
    "app.mount('/', StaticFiles(directory=Path(__file__).resolve().parent.parent / 'frontend', html=True))\n"
)

#: An entrypoint that crashes on import, as the last run's did on a missing DATABASE_URL.
CRASHING_MAIN = (
    "import os\n\n"
    "from fastapi import FastAPI\n\n"
    "DATABASE_URL = os.environ[\"SH_TEST_SURELY_UNSET_DATABASE_URL\"]\n"
    "app = FastAPI()\n"
)


def providers_with_main(main_source: str):
    return scripted_providers(backend_replies={
        **BACKEND_REPLIES, MAIN: {**STUB_REPLIES["backend"], "code": main_source},
    })


@pytest.fixture(autouse=True)
def quick_startup(monkeypatch):
    """An app that never comes up is given up on quickly."""
    monkeypatch.setattr(settings, "runtime_startup_timeout", 0.3)
    monkeypatch.setattr(settings, "runtime_verification", "docker")


def run(workspace, providers, runner=None, project_id="runtime"):
    graph = build_graph(providers, workspace, app_runner=runner, browser_probe=FakeBrowserProbe())
    state = ProjectState(project_id=project_id, project_name="TodoRuntime")
    state.requirements.raw_prompt = "Build a todo app that stores todos in SQLite."
    return run_pipeline(graph, state)


def read_json(tmp_path, name):
    return json.loads((tmp_path / "output" / name).read_text(encoding="utf-8"))


def test_a_healthy_app_passes_runtime_verification_and_the_run_completes(workspace, tmp_path):
    runner = FakeAppRunner()

    visited, final = run(workspace, providers_with_main(HEALTHY_MAIN), runner, "runtime-pass")

    assert visited[-4:] == ["integration", "runtime", "docs", "finalize"]
    assert final.static_checks.verdict == StaticVerdict.PASS
    assert final.runtime.verdict == RuntimeVerdict.PASSED
    assert [(c.check, c.status.value) for c in final.runtime.smoke_checks] == [
        ("health", "passed"), ("contract_routes", "passed"), ("frontend_assets", "passed"), ("browser", "passed"),
    ]
    assert final.status == ProjectStatus.COMPLETED
    assert (runner.starts, runner.stops) == (1, 1)

    report = read_json(tmp_path, "runtime_report.json")
    assert report["verdict"] == "passed"
    assert [c["check"] for c in report["smoke_checks"]] == ["health", "contract_routes", "frontend_assets", "browser"]
    summary = read_json(tmp_path, "run_summary.json")
    assert summary["status"] == "completed"
    assert summary["static_checks"]["verdict"] == "pass"
    assert summary["runtime_verification"]["verdict"] == "passed"
    assert summary["runtime_verification"]["report_path"] == "output/runtime_report.json"


def test_an_app_that_crashes_on_start_fails_with_its_log_and_docs_and_finalize_still_run(workspace, tmp_path):
    runner = FakeAppRunner()
    providers = providers_with_main(CRASHING_MAIN)

    visited, final = run(workspace, providers, runner, "runtime-crash")

    assert visited[-4:] == ["integration", "runtime", "docs", "finalize"]
    assert final.runtime.verdict == RuntimeVerdict.FAILED
    [health] = final.runtime.smoke_checks
    assert health.check == "health" and health.status.value == "failed"
    assert "/health" in health.message
    assert "KeyError" in health.log and "SH_TEST_SURELY_UNSET_DATABASE_URL" in health.log
    assert final.status == ProjectStatus.COMPLETED_WITH_FAILURES
    assert [r.files for r in providers.docs.requests] == [[README]]
    assert any(e["agent"] == "runtime" for e in final.errors)
    assert runner.stops == 1

    report = read_json(tmp_path, "runtime_report.json")
    assert report["verdict"] == "failed"
    assert "KeyError" in report["smoke_checks"][0]["log"]
    summary = read_json(tmp_path, "run_summary.json")
    assert summary["status"] == "completed_with_failures"
    assert summary["runtime_verification"]["verdict"] == "failed"


def test_an_app_without_a_health_route_fails(workspace):
    no_health = HEALTHY_MAIN.replace("app.include_router(router)\n", "")
    runner = FakeAppRunner()

    _, final = run(workspace, providers_with_main(no_health), runner, "runtime-404")

    assert final.runtime.verdict == RuntimeVerdict.FAILED
    assert "404" in final.runtime.smoke_checks[0].message
    assert final.status == ProjectStatus.COMPLETED_WITH_FAILURES


def test_a_runner_reporting_no_engine_skips_with_its_reason(workspace, tmp_path):
    runner = FakeAppRunner(unavailable="Docker engine is not running")

    _, final = run(workspace, providers_with_main(HEALTHY_MAIN), runner, "runtime-no-engine")

    assert final.runtime.verdict == RuntimeVerdict.SKIPPED
    assert final.runtime.skip_reason == "Docker engine is not running"
    assert final.status == ProjectStatus.COMPLETED
    summary = read_json(tmp_path, "run_summary.json")
    assert summary["runtime_verification"]["verdict"] == "skipped"
    assert summary["runtime_verification"]["skip_reason"] == "Docker engine is not running"


def test_runtime_verification_off_skips_without_starting_anything(workspace, monkeypatch):
    monkeypatch.setattr(settings, "runtime_verification", "off")
    runner = FakeAppRunner()

    _, final = run(workspace, providers_with_main(HEALTHY_MAIN), runner, "runtime-off")

    assert final.runtime.verdict == RuntimeVerdict.SKIPPED
    assert "RUNTIME_VERIFICATION=off" in final.runtime.skip_reason
    assert (runner.starts, runner.stops) == (0, 0)
    assert final.status == ProjectStatus.COMPLETED


def test_the_default_runner_is_docker_and_skips_when_the_engine_never_comes_up(workspace, monkeypatch):
    from backend.core.runtime import docker_runner
    from backend.core.runtime.docker_runner import CommandResult

    clock = {"now": 0.0}

    def advance(seconds):
        clock["now"] += seconds

    def engine_down(args, timeout=None):
        return CommandResult(1, "", "cannot connect to the Docker daemon")

    real = docker_runner.DockerAppRunner
    monkeypatch.setattr(docker_runner, "DockerAppRunner", lambda: real(
        docker=engine_down, clock=lambda: clock["now"], sleep=advance,
        start_engine=lambda: None, notify=lambda message: None))

    _, final = run(workspace, providers_with_main(HEALTHY_MAIN), None, "runtime-default")

    assert final.runtime.verdict == RuntimeVerdict.SKIPPED
    assert "Docker engine is not running" in final.runtime.skip_reason
    assert final.status == ProjectStatus.COMPLETED


def test_the_runner_is_stopped_when_the_node_fails_partway(workspace):
    runner = FakeAppRunner(fail_on_client=RuntimeError("client exploded"))

    visited, final = run(workspace, providers_with_main(HEALTHY_MAIN), runner, "runtime-partway")

    assert (runner.starts, runner.stops) == (1, 1)
    assert final.runtime.verdict == RuntimeVerdict.FAILED
    assert "client exploded" in final.runtime.smoke_checks[-1].message
    assert visited[-2:] == ["docs", "finalize"]
    assert final.status == ProjectStatus.COMPLETED_WITH_FAILURES


@pytest.mark.parametrize("value, expected", [
    ("docker", "docker"), ("DOCKER", "docker"), ("", "docker"), ("true", "docker"), ("1", "docker"),
    ("yes", "docker"), ("on", "docker"), ("off", "off"), ("OFF", "off"), ("false", "off"), ("0", "off"),
    ("no", "off"), ("none", "off"), (" Off ", "off"), (False, "off"), (True, "docker"),
])
def test_runtime_verification_setting_normalises_aliases(value, expected):
    from backend.core.config import Settings

    assert Settings(_env_file=None, RUNTIME_VERIFICATION=value).runtime_verification == expected


def test_runtime_verification_setting_defaults_to_docker():
    from backend.core.config import Settings

    assert Settings(_env_file=None).runtime_verification == "docker"


def test_an_unknown_runtime_verification_value_falls_back_to_docker_with_a_warning(caplog):
    from backend.core.config import Settings

    with caplog.at_level("WARNING"):
        assert Settings(_env_file=None, RUNTIME_VERIFICATION="subprocess").runtime_verification == "docker"
    assert "subprocess" in caplog.text


def test_a_runner_factory_that_raises_skips_and_the_run_continues(workspace, monkeypatch):
    import backend.core.runtime

    def broken_factory():
        raise RuntimeError("no runner for you")

    monkeypatch.setattr(core.runtime, "default_app_runner", broken_factory)

    visited, final = run(workspace, providers_with_main(HEALTHY_MAIN), None, "runtime-factory")

    assert visited[-4:] == ["integration", "runtime", "docs", "finalize"]
    assert final.runtime.verdict == RuntimeVerdict.SKIPPED
    assert "no runner for you" in final.runtime.skip_reason
    assert final.status == ProjectStatus.COMPLETED


def test_an_unexpected_error_in_the_node_records_a_failed_result_and_the_run_continues(workspace, monkeypatch):
    import backend.graph.nodes

    def broken_diff(before, after):
        raise RuntimeError("diff exploded")

    monkeypatch.setattr(graph.nodes, "diff_state", broken_diff)
    runner = FakeAppRunner()

    visited, final = run(workspace, providers_with_main(HEALTHY_MAIN), runner, "runtime-unexpected")

    assert visited[-2:] == ["docs", "finalize"]
    assert final.runtime.verdict == RuntimeVerdict.FAILED
    assert "diff exploded" in final.runtime.smoke_checks[-1].message
    assert any(e["agent"] == "runtime" and "diff exploded" in e["message"] for e in final.errors)


def test_a_run_that_already_failed_skips_without_starting_anything(workspace):
    from backend.graph.nodes import make_runtime_node

    runner = FakeAppRunner()
    state = ProjectState(project_id="runtime-failed", status=ProjectStatus.FAILED)

    update = make_runtime_node(workspace, runner, mode="docker")(state.model_dump(mode="json"))

    assert update["runtime"]["verdict"] == "skipped"
    assert update["runtime"]["skip_reason"] == "run already failed"
    assert (runner.starts, runner.stops) == (0, 0)
