"""Build run HTTP contract with a real SQLite checkpoint and scripted graph."""

from threading import Event
import time

from fastapi.testclient import TestClient
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

from backend.core.state import ProjectState
from backend.run_api import create_app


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

    client = TestClient(create_app(tmp_path, slow_graph_factory))
    run_id = client.post("/api/runs", json={"prompt": "Build"}).json()["run_id"]
    assert entered.wait(5)
    assert client.post(f"/api/runs/{run_id}/cancel").json()["status"] == "cancelling"
    assert client.post("/api/runs", json={"prompt": "Next"}).json()["run_id"] == run_id
    release.set()
    for _ in range(100):
        if client.get(f"/api/runs/{run_id}").json()["status"] == "cancelled":
            break
        time.sleep(0.01)
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "cancelled"
    assert (tmp_path / "workspaces" / run_id / "output" / "backend" / "partial.py").read_text() == "value = 1\n"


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
