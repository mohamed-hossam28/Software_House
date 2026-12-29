"""Same-origin UI and API contract through the deployed ASGI app."""

from threading import Event, Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import time
import socket
import shutil
from pathlib import Path

from fastapi.testclient import TestClient
from langgraph.graph import StateGraph, START, END
import pytest
import uvicorn

from backend.server import create_web_app
from backend.start import open_when_ready
from backend.tests.test_run_api import PreviewRunner, graph_factory, preview_graph_factory
from backend.core.state import ProjectState


def test_exported_pages_assets_and_api_share_origin(tmp_path):
    export = tmp_path / "export"
    (export / "runs").mkdir(parents=True)
    (export / "_next").mkdir()
    (export / "index.html").write_text("home", encoding="utf-8")
    (export / "runs" / "index.html").write_text("run page", encoding="utf-8")
    (export / "_next" / "app.js").write_text("app", encoding="utf-8")
    app = create_web_app(export, root=tmp_path / "data", graph_factory=graph_factory)
    with TestClient(app) as client:
        assert client.get("/").text == "home"
        assert client.get("/_next/app.js").text == "app"
        run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
        assert client.get(f"/runs/{run_id}", follow_redirects=True).text == "run page"
        assert client.get(f"/runs/{run_id}/").text == "run page"
        assert client.get(f"/api/runs/{run_id}").json()["run_id"] == run_id
        for _ in range(100):
            if client.get(f"/api/runs/{run_id}").json()["status"] == "waiting_for_clarification":
                break
            time.sleep(0.01)
        assert client.get(f"/api/runs/{run_id}").json()["status"] == "waiting_for_clarification"


def test_browser_opens_only_after_ready_http_response():
    opened = []
    stopped = Event()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    thread = Thread(target=open_when_ready, args=(url, stopped, opened.append))
    thread.start()
    assert opened == []
    serving = Thread(target=server.serve_forever)
    serving.start()
    thread.join(timeout=3)
    server.shutdown()
    serving.join(timeout=3)
    server.server_close()
    assert opened == [url]


def test_shutdown_keeps_checkpoint_open_until_active_worker_finishes(tmp_path):
    entered, release = Event(), Event()
    def slow_graph(workspace, checkpointer):
        graph = StateGraph(ProjectState)
        def work(state):
            entered.set()
            assert release.wait(5)
            return {}
        graph.add_node("requirements", work)
        graph.add_edge(START, "requirements")
        graph.add_edge("requirements", END)
        return graph.compile(checkpointer=checkpointer)

    app = create_web_app(tmp_path / "export", root=tmp_path / "data", graph_factory=slow_graph)
    manager = app.state.run_manager
    client = TestClient(app)
    run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
    assert entered.wait(5)
    manager.close()
    assert manager.db is not None
    release.set()
    for _ in range(100):
        if manager.db is None:
            break
        time.sleep(0.01)
    assert manager.db is None


def test_verified_run_opens_preview_and_shutdown_stops_it(tmp_path):
    export = tmp_path / "export"
    (export / "runs").mkdir(parents=True)
    (export / "index.html").write_text("home", encoding="utf-8")
    (export / "runs" / "index.html").write_text("run", encoding="utf-8")
    runner = PreviewRunner()
    opened = []
    app = create_web_app(export, root=tmp_path / "data", graph_factory=preview_graph_factory,
                         preview_runner_factory=lambda: runner, open_browser=opened.append)
    with TestClient(app) as client:
        run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
        for _ in range(100):
            detail = client.get(f"/api/runs/{run_id}").json()
            if detail["preview"] and detail["preview"]["status"] == "running":
                break
            time.sleep(0.01)
        assert detail["verification"]["status"] == "passed"
        assert detail["preview"]["url"] == runner.url
        assert client.get(f"/runs/{run_id}/").text == "run"
    assert opened == [runner.url]
    assert runner.stops == 1


@pytest.mark.parametrize("factory,width,outcome", [
    (graph_factory, 1440, "completed"),
    (None, 1440, "completed"),
    (None, 390, "cancelled"),
])
def test_exported_browser_prompt_resume_and_refresh(tmp_path, factory, width, outcome):
    from playwright.sync_api import Error, sync_playwright

    export = Path(__file__).resolve().parents[2] / "frontend" / "out"
    if not (export / "index.html").is_file():
        pytest.skip("Build frontend with npm run build first")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    app = create_web_app(export, root=tmp_path / "data", graph_factory=factory)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    serving = Thread(target=server.run)
    serving.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True, timeout=10000, executable_path=shutil.which("chromium"))
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    pytest.skip("Playwright Chromium unavailable; run python -m playwright install chromium")
                raise
            try:
                page = browser.new_page(viewport={"width": width, "height": 844})
                page.goto(f"http://127.0.0.1:{port}/")
                page.get_by_label("Describe the app").fill("Build a web app")
                page.get_by_role("button", name="Start build").click()
                prompt = page.get_by_text("Which platform?") if factory else page.get_by_role("button", name="Approve request")
                prompt.wait_for(timeout=10000)
                run_url = page.url
                assert "/runs/" in run_url
                page.reload()
                prompt.wait_for(timeout=10000)
                if factory:
                    page.get_by_label("Which platform?").fill("Web")
                    page.get_by_role("button", name="Submit answers").click()
                else:
                    assert page.get_by_text("Stopping the server loses unfinished progress.").is_visible()
                    assert page.get_by_text("Revision 1", exact=False).is_visible()
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    action = "Approve request" if outcome == "completed" else "Cancel build"
                    page.get_by_role("button", name=action).click()
                page.get_by_role("status", name="").filter(has_text=f"Build run status: {outcome}").wait_for(timeout=10000)
                if factory is None and outcome == "completed":
                    page.get_by_text("Requirements summary accepted").wait_for(timeout=10000)
                    assert page.get_by_text("Orchestrator review").is_visible()
                assert page.url == run_url
            finally:
                browser.close()
    finally:
        server.should_exit = True
        serving.join(timeout=10)
        assert not serving.is_alive()
