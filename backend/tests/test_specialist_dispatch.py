from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from backend.run_api import create_app
from backend.specialists import REQUIREMENTS, Invocation, scripted_requirements
from backend.tests.test_build_lifecycle import start


def approve(client, run):
    answer = {"decision_id": run["decision_id"], "revision": run["revision"], "approved": True}
    return client.post(f"/api/runs/{run['run_id']}/resume", json=answer)


def test_dispatch_once_and_checkpoint_review(tmp_path):
    calls = []

    def fake(request):
        calls.append(request)
        return scripted_requirements(request)

    store = InMemorySaver()
    registry = {"requirements": replace(REQUIREMENTS, entry_point=fake)}
    with TestClient(create_app(tmp_path, registry=registry, checkpointer=store)) as client:
        cancelled = start(client)
        client.post(f"/api/runs/{cancelled['run_id']}/cancel")
        run = start(client)
        assert not calls
        done = approve(client, run).json()
        assert done["status"] == "completed"
        assert approve(client, run).status_code == 409
        request, = calls
        assert request.project_id == run["run_id"]
        assert request.revision == run["revision"]
        assert request.permissions == ["read_prompt"]
        assert request.ticket_id and request.context_refs and request.budget_ref
        assert request.dependencies == []
        assert done["review"]["accepted"]
        assert done["result"]["invocation_id"] == request.invocation_id
        assert done["result"]["artifacts"][0]["summary"] == run["prompt"]
        config = {"configurable": {"thread_id": run["run_id"]}}
        assert store.get(config)["channel_values"]["review"] == done["review"]
        assert client.get(f"/api/runs/{run['run_id']}").json() == done


@pytest.mark.parametrize("bad", [
    {"invocation_id": "wrong"}, {"artifacts": [{"path": "../app.py", "content": "unsafe"}]},
    {"evidence": []}, {"problems": [42]}, {"usage": {"input_tokens": -1, "output_tokens": 0}},
    {"usage": {"input_tokens": 999999, "output_tokens": 0}}, {"suggested_action": "publish"},
    {"status": "blocked"}, {"problems": ["Missing information"]}, {"evidence": ["private"]},
    {"artifacts": []}, {"status": "invalid"}, {"next": "backend"},
])
def test_invalid_result_stops_without_publication(tmp_path, bad):
    def fake(request):
        return scripted_requirements(request).model_dump() | bad

    registry = {"requirements": replace(REQUIREMENTS, entry_point=fake)}
    with TestClient(create_app(tmp_path, registry=registry)) as client:
        done = approve(client, start(client)).json()
        assert done["status"] == "failed"
        assert not done["review"]["accepted"]
        assert done["result"] is None
        assert done["stages"][-1]["status"] == "failed"
        assert done["written_files"] == []
        assert not list(tmp_path.iterdir())
        assert start(client)["status"] == "waiting_for_user"


def test_unknown_role_fails_before_dispatch(tmp_path):
    with TestClient(create_app(tmp_path, registry={})) as client:
        done = approve(client, start(client)).json()
        assert done["status"] == "failed"
        assert done["review"]["reason"] == "Unknown specialist"
        assert done["result"] is None
        assert done["written_files"] == []


class RequiresDesign(Invocation):
    design_ref: str


@pytest.mark.parametrize("registration", [
    replace(REQUIREMENTS, capabilities=frozenset({"design"})),
    replace(REQUIREMENTS, input_schema=RequiresDesign),
])
def test_rejected_assignment_never_calls_specialist(tmp_path, registration):
    def unexpected(request):
        pytest.fail("Invalid assignment reached the specialist")

    registry = {"requirements": replace(registration, entry_point=unexpected)}
    with TestClient(create_app(tmp_path, registry=registry)) as client:
        done = approve(client, start(client)).json()
        assert done["status"] == "failed"
        assert done["result"] is None
        assert "Requirements dispatched" not in [stage["name"] for stage in done["stages"]]
