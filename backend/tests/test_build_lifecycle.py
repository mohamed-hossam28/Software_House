from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from backend.run_api import create_app


def start(client):
    response = client.post("/api/runs", json={"prompt": "Build a task tracker"})
    assert response.status_code == 200
    return response.json()


def test_approval_is_bound_to_one_review(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        run = start(client)
        path = f"/api/runs/{run['run_id']}"
        assert client.get(path).json() == run
        assert run["status"] == "waiting_for_user"
        assert [step["status"] for step in run["stages"]] == ["completed", "pending"]
        assert client.post("/api/runs", json={"prompt": "Other"}).status_code == 409
        answer = {"revision": run["revision"], "decision_id": run["decision_id"], "approved": True}
        for stale in ({"revision": 2}, {"decision_id": "old"}):
            assert client.post(path + "/resume", json=answer | stale).status_code == 409
        assert client.get(path).json() == run

        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(lambda _: client.post(path + "/resume", json=answer), range(2)))
        assert sorted(reply.status_code for reply in replies) == [200, 409]
        done = client.get(path).json()
        assert done["status"] == "completed"
        assert done["decision_id"] is None
        assert done["revision"] == run["revision"]
        assert [step["status"] for step in done["stages"]] == ["completed", "completed"]
        assert client.post(path + "/resume", json=answer).status_code == 409
        assert start(client)["run_id"] != run["run_id"]


def test_cancel_and_fresh_server_preserve_deliveries(tmp_path):
    files = [tmp_path / name for name in ("runs.sqlite3", "checkpoints.sqlite3", "workspaces/previous/output/app.py")]
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"existing")
    with TestClient(create_app(tmp_path)) as client:
        assert client.post("/api/runs", json={"prompt": "  "}).status_code == 422
        run = start(client)
        path = f"/api/runs/{run['run_id']}"
        assert client.post(path + "/cancel").json()["status"] == "cancelled"
        answer = {"revision": run["revision"], "decision_id": run["decision_id"], "approved": True}
        assert client.post(path + "/resume", json=answer).status_code == 409
        pending = start(client)
        path = f"/api/runs/{pending['run_id']}"
        assert client.post(path + "/resume", json=answer).status_code == 409
    with TestClient(create_app(tmp_path)) as fresh:
        assert fresh.get("/api/runs").json() == {"runs": []}
        assert fresh.get(path).status_code == 404
        assert fresh.post(path + "/resume", json=answer).status_code == 404
        start(fresh)
    assert all(file.read_bytes() == b"existing" for file in files)
