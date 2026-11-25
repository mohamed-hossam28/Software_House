"""
The browser Smoke check: the app's page is loaded in headless Chromium on the
host and fails on any JS error, failed request or 4xx/5xx response. Driven with
a fake browser probe; one test drives real Playwright against a tiny local HTTP
server and is skipped when Playwright or its Chromium is not installed.
"""
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core.config import settings
from core.runtime.browser import BrowserUnavailable, PlaywrightProbe, ProbeResult
from core.runtime.smoke_checks import browser_check
from core.state import ProjectState, RuntimeVerdict, SmokeCheckStatus
from graph.graph import build_graph
from tests.fixtures.fake_app_runner import FakeAppRunner
from tests.fixtures.fake_browser_probe import FakeBrowserProbe
from tests.test_pipeline_graph import run_pipeline
from tests.test_runtime_verification import HEALTHY_MAIN, providers_with_main

BROKEN_PAGE = ProbeResult(
    js_errors=["TypeError: Cannot read properties of undefined (reading 'map') at app.js:12"],
    failed_requests=["GET http://app/missing.js: net::ERR_CONNECTION_REFUSED"],
    bad_responses=["404 GET http://app/style.css", "500 GET http://app/api/todos"],
)


# ── The check on its own ─────────────────────────────────────────────────────

def test_a_clean_page_passes_and_the_root_page_is_loaded():
    probe = FakeBrowserProbe()

    result = browser_check(probe, "http://app:8000")

    assert result.check == "browser" and result.status == SmokeCheckStatus.PASSED
    assert probe.loaded == ["http://app:8000/"]


def test_every_js_error_failed_request_and_bad_response_fails_the_check_and_is_recorded():
    result = browser_check(FakeBrowserProbe(BROKEN_PAGE), "http://app/")

    assert result.check == "browser" and result.status == SmokeCheckStatus.FAILED
    for problem in [*BROKEN_PAGE.js_errors, *BROKEN_PAGE.failed_requests, *BROKEN_PAGE.bad_responses]:
        assert problem in result.message
    assert "4 problem" in result.message


@pytest.mark.parametrize("page", [
    ProbeResult(js_errors=["ReferenceError: x is not defined"]),
    ProbeResult(failed_requests=["GET http://app/app.js: net::ERR_ABORTED"]),
    ProbeResult(bad_responses=["404 GET http://app/app.js"]),
])
def test_any_single_problem_fails_the_check(page):
    assert browser_check(FakeBrowserProbe(page), "http://app").status == SmokeCheckStatus.FAILED


def test_no_browser_on_the_host_skips_the_check_with_its_reason():
    result = browser_check(FakeBrowserProbe(unavailable="playwright is not installed"), "http://app")

    assert result.status == SmokeCheckStatus.SKIPPED
    assert result.message == "playwright is not installed"


def test_the_playwright_probe_is_unavailable_rather_than_failing_without_playwright(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_playwright(name, *args, **kwargs):
        if name.startswith("playwright"):
            raise ImportError("No module named 'playwright'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_playwright)

    with pytest.raises(BrowserUnavailable, match="playwright"):
        PlaywrightProbe().load("http://127.0.0.1:1/")


# ── In Runtime verification ──────────────────────────────────────────────────

@pytest.fixture
def docker_mode(monkeypatch):
    monkeypatch.setattr(settings, "runtime_startup_timeout", 0.3)
    monkeypatch.setattr(settings, "runtime_verification", "docker")


def run(workspace, main_source, probe, project_id):
    graph = build_graph(providers_with_main(main_source), workspace, app_runner=FakeAppRunner(), browser_probe=probe)
    state = ProjectState(project_id=project_id, project_name="TodoBrowser")
    state.requirements.raw_prompt = "Build a todo app that stores todos in SQLite."
    return run_pipeline(graph, state)


def test_a_page_with_errors_fails_runtime_verification_with_a_browser_failure_record(workspace, docker_mode):
    probe = FakeBrowserProbe(BROKEN_PAGE)

    _, final = run(workspace, HEALTHY_MAIN, probe, "browser-fail")

    assert probe.loaded == ["http://testserver/"]
    assert final.runtime.verdict == RuntimeVerdict.FAILED
    assert [(c.check, c.status.value) for c in final.runtime.smoke_checks if c.check in ("health", "browser")] == [
        ("health", "passed"), ("browser", "failed"),
    ]
    browser = final.runtime.smoke_checks[-1]
    assert "TypeError" in browser.message and "500 GET http://app/api/todos" in browser.message
    assert "Application startup complete." in browser.log
    assert any(e["agent"] == "runtime" and "browser" in e["message"] for e in final.errors)


def test_a_skipped_browser_check_does_not_fail_the_verdict(workspace, docker_mode):
    probe = FakeBrowserProbe(unavailable="Chromium is not installed for Playwright")

    _, final = run(workspace, HEALTHY_MAIN, probe, "browser-skip")

    assert final.runtime.verdict == RuntimeVerdict.PASSED
    browser = final.runtime.smoke_checks[-1]
    assert (browser.check, browser.status.value) == ("browser", "skipped")
    assert browser.message == "Chromium is not installed for Playwright"


def test_the_browser_check_does_not_run_when_the_app_never_came_up(workspace, docker_mode):
    probe = FakeBrowserProbe()
    no_health = HEALTHY_MAIN.replace("app.include_router(router)\n", "")

    _, final = run(workspace, no_health, probe, "browser-no-health")

    assert probe.loaded == []
    assert [c.check for c in final.runtime.smoke_checks] == ["health"]


# ── Real Playwright ──────────────────────────────────────────────────────────

CLEAN_HTML = "<!doctype html><html><head><title>ok</title></head><body><p>ok</p></body></html>"
BROKEN_HTML = (
    "<!doctype html><html><head><title>broken</title><script src=\"missing.js\"></script></head>"
    "<body><script>undefinedFunction();</script></body></html>"
)


@pytest.fixture
def local_site(tmp_path):
    """Serve *tmp_path* over HTTP on a free localhost port; yield its base URL."""
    (tmp_path / "index.html").write_text(CLEAN_HTML, encoding="utf-8")
    (tmp_path / "broken.html").write_text(BROKEN_HTML, encoding="utf-8")
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *args, **kwargs: None
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_real_playwright_passes_a_clean_page_and_fails_a_broken_one(local_site):
    pytest.importorskip("playwright.sync_api", reason="playwright is not installed")
    probe = PlaywrightProbe(timeout=15.0)
    try:
        clean = probe.load(f"{local_site}/")
    except BrowserUnavailable as exc:
        pytest.skip(exc.reason)

    assert clean == ProbeResult()
    broken = probe.load(f"{local_site}/broken.html")
    assert any("undefinedFunction" in e for e in broken.js_errors)
    assert any("404" in r and "missing.js" in r for r in broken.bad_responses)
    assert browser_check(probe, local_site).status == SmokeCheckStatus.PASSED
