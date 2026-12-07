"""Build run HTTP contract with a real SQLite checkpoint and scripted graph."""

from threading import Event
import time

from fastapi.testclient import TestClient
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

from backend.core.state import ProjectState
from backend.run_api import create_app
from backend.core.state import RuntimeResult, RuntimeVerdict


def graph_factory(workspace, checkpointer):
    def ask(state):
        answer = interrupt({"round": 1, "questions": ["Which platform?"]})
        return {"current_agent": answer[0]}

    graph = StateGraph(ProjectState)
    graph.add_node("requirements", ask)
    graph.add_edge(START, "requirements")
    graph.add_edge("requirements", END)
    return graph.compile(checkpointer=checkpointer)


def test_duplicate_start_stale_answers_restart_and_cancel(tmp_path):
    client = TestClient(create_app(tmp_path, graph_factory))
    first = client.post("/api/runs", json={"prompt": "Build a web app"}).json()["run_id"]
    assert client.post("/api/runs", json={"prompt": "Another"}).json()["run_id"] == first
    for _ in range(100):
        detail = client.get(f"/api/runs/{first}").json()
        if detail["status"] == "waiting_for_clarification":
            break
        time.sleep(0.01)
    assert detail["status"] == "waiting_for_clarification"
    assert detail["clarification"]["questions"] == [{"id": "0", "prompt": "Which platform?"}]
    assert client.post(f"/api/runs/{first}/clarification", json={"round": 0, "answers": [{"id": "0", "answer": "Web"}]}).status_code == 409
    assert client.post(f"/api/runs/{first}/clarification", json={"round": 1, "answers": [{"id": "0", "answer": "  "}]}).status_code == 422

    restarted = TestClient(create_app(tmp_path, graph_factory))
    assert restarted.get(f"/api/runs/{first}").json()["clarification"] == detail["clarification"]
    assert restarted.post(f"/api/runs/{first}/cancel").json()["status"] == "cancelled"
    assert restarted.post("/api/runs", json={"prompt": "Next"}).json()["run_id"] != first


def test_answers_resume_once(tmp_path):
    client = TestClient(create_app(tmp_path, graph_factory))
    run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
    for _ in range(100):
        if client.get(f"/api/runs/{run_id}").json()["status"] == "waiting_for_clarification":
            break
        time.sleep(0.01)
    body = {"round": 1, "answers": [{"id": "0", "answer": "Web"}]}
    assert client.post(f"/api/runs/{run_id}/clarification", json=body).status_code == 200
    assert client.post(f"/api/runs/{run_id}/clarification", json=body).status_code == 409
    for _ in range(100):
        if client.get(f"/api/runs/{run_id}").json()["status"] == "completed":
            break
        time.sleep(0.01)
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "completed"


def test_generating_cancel_waits_for_node_boundary(tmp_path):
    entered = Event()
    release = Event()

    def slow_graph_factory(workspace, checkpointer):
        def generate(state):
            entered.set()
            assert release.wait(5)
            workspace.write("output/backend/partial.py", "value = 1\n")
            return {}

        graph = StateGraph(ProjectState)
        graph.add_node("backend", generate)
        graph.add_edge(START, "backend")
        graph.add_edge("backend", END)
        return graph.compile(checkpointer=checkpointer)

    runner, opened = PreviewRunner(), []
    client = TestClient(create_app(tmp_path, slow_graph_factory, preview_runner_factory=lambda: runner, open_browser=opened.append))
    run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
    assert entered.wait(5)
    detail = client.get(f"/api/runs/{run_id}").json()
    assert next(stage for stage in detail["stages"] if stage["name"] == "backend")["status"] == "running"
    assert client.post(f"/api/runs/{run_id}/cancel").json()["status"] == "cancelling"
    assert client.post("/api/runs", json={"prompt": "Next"}).json()["run_id"] == run_id
    release.set()
    for _ in range(100):
        if (client.get(f"/api/runs/{run_id}").json()["preview"] or {}).get("status") == "running":
            break
        time.sleep(0.01)
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "cancelled"
    assert (tmp_path / "workspaces" / run_id / "output" / "backend" / "partial.py").read_text() == "value = 1\n"
    assert runner.starts == 1
    assert opened == [runner.url]


def test_old_round_cannot_answer_new_clarification(tmp_path):
    def two_round_graph(workspace, checkpointer):
        graph = StateGraph(ProjectState)
        graph.add_node("requirements", lambda state: {"current_agent": interrupt({"round": 1, "questions": ["Platform?"]})[0]})
        graph.add_node("architecture", lambda state: {"current_agent": interrupt({"round": 2, "questions": ["Database?"]})[0]})
        graph.add_edge(START, "requirements")
        graph.add_edge("requirements", "architecture")
        graph.add_edge("architecture", END)
        return graph.compile(checkpointer=checkpointer)

    client = TestClient(create_app(tmp_path, two_round_graph))
    run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
    for _ in range(100):
        if client.get(f"/api/runs/{run_id}").json()["clarification"]:
            break
        time.sleep(0.01)
    first = {"round": 1, "answers": [{"id": "0", "answer": "Web"}]}
    assert client.post(f"/api/runs/{run_id}/clarification", json=first).status_code == 200
    for _ in range(100):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["clarification"] and detail["clarification"]["round"] == 2:
            break
        time.sleep(0.01)
    assert detail["clarification"]["round"] == 2
    assert client.post(f"/api/runs/{run_id}/clarification", json=first).status_code == 409


def test_restart_marks_abandoned_generation_interrupted_and_keeps_files(tmp_path):
    from backend import run_api

    app = create_app(tmp_path, graph_factory)
    run_id = "abandoned"
    output = tmp_path / "workspaces" / run_id / "output"
    output.mkdir(parents=True)
    (output / "partial.txt").write_text("saved", encoding="utf-8")
    manager = app.state.run_manager
    now = "2026-01-01T00:00:00+00:00"
    manager.db.execute("INSERT INTO runs (run_id,prompt,status,created_at,updated_at,owner_pid) VALUES (?,?,?,?,?,?)", (run_id, "Build", "running", now, now, 99999999))
    manager.db.commit()
    assert not run_api._process_alive(99999999)

    restarted = TestClient(create_app(tmp_path, graph_factory))
    assert restarted.get(f"/api/runs/{run_id}").json()["status"] == "interrupted"
    assert (output / "partial.txt").read_text(encoding="utf-8") == "saved"


class PreviewRunner:
    def __init__(self, url="http://127.0.0.1:9000", status=200, error=None):
        self.url, self.status, self.error = url, status, error
        self.starts = self.stops = 0

    def start(self, workspace, spec):
        self.starts += 1
        if self.error:
            raise self.error
        return self.url

    def client(self):
        from httpx import Response
        class Client:
            def get(inner, path):
                return Response(self.status)
        return Client()

    def stop(self):
        self.stops += 1


def preview_graph_factory(workspace, checkpointer):
    graph = StateGraph(ProjectState)
    graph.add_node("runtime", lambda state: {"runtime": RuntimeResult(verdict=RuntimeVerdict.PASSED)})
    graph.add_edge(START, "runtime")
    graph.add_edge("runtime", END)
    return graph.compile(checkpointer=checkpointer)


def verdict_graph_factory(verdict):
    def factory(workspace, checkpointer):
        workspace.write("output/backend/main.py", "# Generated app\n")
        graph = StateGraph(ProjectState)
        graph.add_node("runtime", lambda state: {"runtime": RuntimeResult(verdict=verdict)})
        graph.add_edge(START, "runtime")
        graph.add_edge("runtime", END)
        return graph.compile(checkpointer=checkpointer)
    return factory


def test_preview_pass_reopen_stop_and_output(tmp_path):
    runner = PreviewRunner()
    opened, folders = [], []
    app = create_app(tmp_path, preview_graph_factory, preview_runner_factory=lambda: runner,
                     open_browser=opened.append, open_folder=folders.append)
    client = TestClient(app)
    run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
    for _ in range(100):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["preview"] and detail["preview"]["status"] == "running":
            break
        time.sleep(0.01)
    assert detail["verification"]["status"] == "passed"
    assert detail["preview"]["status"] == "running"
    assert runner.starts == 1
    assert client.post(f"/api/runs/{run_id}/preview").json()["preview"]["url"] == runner.url
    assert opened == [runner.url, runner.url]
    assert runner.starts == 1
    path = tmp_path / "workspaces" / run_id / "output"
    assert client.post(f"/api/runs/{run_id}/output/open").json() == {"output_path": str(path)}
    assert folders == [path]
    assert path.is_dir()
    assert client.post("/api/preview/stop").json() == {"preview": None}
    assert runner.stops == 1
    assert client.get(f"/api/runs/{run_id}").json()["preview"] is None


def test_preview_skip_gate_and_partial_output(tmp_path):
    client = TestClient(create_app(tmp_path, graph_factory, open_folder=lambda path: None))
    run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
    assert client.post(f"/api/runs/{run_id}/preview").status_code == 409
    assert client.post(f"/api/runs/{run_id}/output/open").status_code == 200


def test_preview_failed_and_skipped_verification_can_start(tmp_path):
    for verdict in (RuntimeVerdict.FAILED, RuntimeVerdict.SKIPPED):
        app = create_app(tmp_path / verdict.value, verdict_graph_factory(verdict),
                         preview_runner_factory=lambda: PreviewRunner(), open_browser=lambda url: None)
        client = TestClient(app)
        run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
        for _ in range(100):
            detail = client.get(f"/api/runs/{run_id}").json()
            if (detail["preview"] or {}).get("status") == "running":
                break
            time.sleep(0.01)
        assert detail["verification"]["status"] == verdict.value
        assert detail["preview"]["status"] == "running"
        result = client.post(f"/api/runs/{run_id}/preview")
        assert result.status_code == 200
        assert result.json()["preview"]["status"] == "running"


def test_preview_start_error_is_separate_from_verification(tmp_path):
    runner = PreviewRunner(error=RuntimeError("Docker unavailable"))
    app = create_app(tmp_path, preview_graph_factory, preview_runner_factory=lambda: runner,
                     open_browser=lambda url: None)
    client = TestClient(app)
    run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
    for _ in range(100):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["preview"] and detail["preview"]["status"] == "failed":
            break
        time.sleep(0.01)
    assert detail["verification"]["status"] == "passed"
    assert detail["preview"]["error"] == "Docker unavailable"
    assert runner.stops == 1


def test_preview_readiness_failure_preserves_live_preview(tmp_path):
    runners = [PreviewRunner(), PreviewRunner(status=503)]
    opened = []
    app = create_app(tmp_path, preview_graph_factory, preview_runner_factory=lambda: runners.pop(0),
                     open_browser=opened.append)
    client = TestClient(app)
    first = client.post("/api/runs", json={"prompt": "First"}).json()["run_id"]
    for _ in range(100):
        if (client.get(f"/api/runs/{first}").json()["preview"] or {}).get("status") == "running":
            break
        time.sleep(0.01)
    second = client.post("/api/runs", json={"prompt": "Second"}).json()["run_id"]
    for _ in range(100):
        result = client.get(f"/api/runs/{second}").json()["preview"]
        if result and result["status"] == "failed":
            break
        time.sleep(0.01)
    assert result["status"] == "failed"
    assert "503" in result["error"]
    assert client.get(f"/api/runs/{first}").json()["preview"]["status"] == "running"
    assert len(opened) == 1
    app.state.run_manager.close()


def test_ready_replacement_stops_previous_preview(tmp_path):
    first_runner = PreviewRunner(url="http://127.0.0.1:9001")
    second_runner = PreviewRunner(url="http://127.0.0.1:9002")
    runners = iter((first_runner, second_runner))
    opened = []
    app = create_app(tmp_path, preview_graph_factory, preview_runner_factory=lambda: next(runners),
                     open_browser=opened.append)
    client = TestClient(app)
    first = client.post("/api/runs", json={"prompt": "First"}).json()["run_id"]
    for _ in range(100):
        if (client.get(f"/api/runs/{first}").json()["preview"] or {}).get("status") == "running":
            break
        time.sleep(0.01)
    second = client.post("/api/runs", json={"prompt": "Second"}).json()["run_id"]
    for _ in range(100):
        if (client.get(f"/api/runs/{second}").json()["preview"] or {}).get("status") == "running":
            break
        time.sleep(0.01)
    assert first_runner.stops == 1
    assert second_runner.stops == 0
    assert opened == [first_runner.url, second_runner.url]
    assert client.get(f"/api/runs/{first}").json()["preview"] is None
    app.state.run_manager.close()


def test_shutdown_stops_preview(tmp_path):
    runner = PreviewRunner()
    with TestClient(create_app(tmp_path, preview_graph_factory, preview_runner_factory=lambda: runner,
                               open_browser=lambda url: None)) as client:
        run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
        for _ in range(100):
            if (client.get(f"/api/runs/{run_id}").json()["preview"] or {}).get("status") == "running":
                break
            time.sleep(0.01)
        assert runner.stops == 0
    assert runner.stops == 1
