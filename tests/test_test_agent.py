"""
Test agent: writes Acceptance scenarios in the parallel fan-out after the
Planner, from the requirements, API contracts and Entity Contract only; the
contract validator sends a wrong scenario to the fix entry point, and one still
wrong after 2 fixes is dropped. Run through the real graph on scripted fakes.
"""
import json
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.test import DROPPED_FILE, NOT_TESTABLE_FILE, SCENARIOS_FILE, TestAgent, scenario_json
from core.state import APIContract, FileManifest, ProjectState
from graph.graph import build_graph
from providers.llm.scripted import ScriptedLLMProvider
from tests.test_pipeline_graph import COMPLETE_SRS, scripted_providers, run_pipeline

LIST_TODOS = {
    "name": "list todos", "requirement": "FR-001",
    "steps": [{"call": "GET /api/todos", "expect": {"status": 200, "fields": {"items": []}}}],
}
#: Calls a route the contract does not have.
WRONG_ROUTE = {
    "name": "list tasks", "requirement": "FR-001",
    "steps": [{"call": "GET /api/tasks", "expect": {"status": 200, "fields": {}}}],
}
#: Expects a field the contract's response does not have.
WRONG_FIELD = {
    "name": "count todos", "requirement": "FR-001",
    "steps": [{"call": "GET /api/todos", "expect": {"status": 200, "fields": {"total": 0}}}],
}
NOT_TESTABLE = [{"requirement": "NFR-001", "reason": "response time is not a pass/fail HTTP check"}]


def reply(*scenarios, not_testable=None) -> dict:
    return {"scenarios": list(scenarios), "not_testable_by_api": not_testable or []}


def run_with_test_agent(workspace, calls, project_id):
    test = ScriptedLLMProvider("test", calls=calls)
    providers = replace(scripted_providers(), test=test)
    state = ProjectState(project_id=project_id, project_name="TodoGraph")
    state.requirements.raw_prompt = "Build a todo app that stores todos in SQLite."
    visited, final = run_pipeline(build_graph(providers, workspace), state)
    return test, visited, final


def read_json(tmp_path, rel):
    return json.loads((tmp_path / rel).read_text(encoding="utf-8"))


def test_the_test_agent_runs_in_the_fan_out_and_its_scenarios_reach_integration(workspace, tmp_path):
    test, visited, final = run_with_test_agent(
        workspace, [reply(LIST_TODOS, not_testable=NOT_TESTABLE)], "test-agent-fan-out",
    )

    assert visited.index("planner") < visited.index("test") < visited.index("integration")
    assert len(test.requests) == 1
    assert not [e for e in final.errors if e["agent"] == "TestAgent"], final.errors

    assert [scenario_json(s) for s in final.acceptance_scenarios] == [LIST_TODOS]
    assert [n.model_dump() for n in final.not_testable_by_api] == NOT_TESTABLE
    assert final.dropped_scenarios == []

    assert read_json(tmp_path, SCENARIOS_FILE) == [LIST_TODOS]
    assert read_json(tmp_path, NOT_TESTABLE_FILE) == NOT_TESTABLE
    assert read_json(tmp_path, DROPPED_FILE) == []


def test_the_test_agents_prompt_has_the_requirements_and_contracts_but_no_code_or_code_manifest(workspace):
    test, _, final = run_with_test_agent(workspace, [reply(LIST_TODOS)], "test-agent-inputs")

    [request] = test.requests
    prompt = request.user_message
    assert "FR-001: " + COMPLETE_SRS["functional_requirements"][0] in prompt
    assert "/api/todos" in prompt and "/health" in prompt
    assert "Entity Contract" in prompt
    for path in final.code_manifest.files:
        assert path not in prompt
        assert path.split("/", 2)[-1] not in prompt, path
    assert "LLM_WROTE_THIS" not in prompt


def test_the_prompt_leaves_out_code_and_the_code_manifest_already_in_state(workspace):
    state = ProjectState(project_id="test-agent-no-code")
    state.requirements.functional_requirements = ["User can list todos"]
    state.architecture.api_contracts = [APIContract(method="GET", path="/api/todos", response_body={"items": "list"})]
    state.code_manifest.files["output/backend/app/api/routes/todo.py"] = FileManifest(
        agent="backend", task_id="be-001", filepath="output/backend/app/api/routes/todo.py", purpose="Todo routes",
    )
    state.generated_code.backend["output/backend/app/api/routes/todo.py"] = "SECRET_CODE = 1\n"
    test = ScriptedLLMProvider("test", calls=[reply(LIST_TODOS)])

    TestAgent(provider=test, backoff=0, workspace=workspace).run(state)

    prompt = test.requests[0].user_message
    assert "SECRET_CODE" not in prompt
    assert "routes/todo.py" not in prompt and "Todo routes" not in prompt


def test_a_scenario_the_contract_validator_rejects_goes_to_the_fix_entry_point(workspace, tmp_path):
    test, _, final = run_with_test_agent(
        workspace, [reply(WRONG_ROUTE), LIST_TODOS], "test-agent-fix",
    )

    assert len(test.requests) == 2
    fix = test.requests[1].user_message
    assert "GET /api/tasks" in fix
    assert "matches no API contract entry" in fix
    assert [s.name for s in final.acceptance_scenarios] == ["list todos"]
    assert final.dropped_scenarios == []
    assert read_json(tmp_path, SCENARIOS_FILE) == [LIST_TODOS]


def test_an_unknown_expected_field_goes_to_the_fix_entry_point(workspace):
    test, _, final = run_with_test_agent(workspace, [reply(WRONG_FIELD), LIST_TODOS], "test-agent-fix-field")

    assert "expects field 'total'" in test.requests[1].user_message
    assert [s.name for s in final.acceptance_scenarios] == ["list todos"]


def test_a_scenario_still_invalid_after_two_fixes_is_dropped_and_listed_as_dropped(workspace, tmp_path):
    test, _, final = run_with_test_agent(
        workspace, [reply(WRONG_ROUTE, LIST_TODOS), WRONG_ROUTE, WRONG_FIELD], "test-agent-drop",
    )

    assert len(test.requests) == 3  # the scenarios, then exactly 2 fixes
    assert [s.name for s in final.acceptance_scenarios] == ["list todos"]
    [dropped] = final.dropped_scenarios
    assert dropped.fixes == 2
    assert dropped.scenario.name == "count todos"
    assert "expects field 'total'" in dropped.reason

    [written] = read_json(tmp_path, DROPPED_FILE)
    assert written["scenario"] == WRONG_FIELD
    assert written["fixes"] == 2
    assert read_json(tmp_path, SCENARIOS_FILE) == [LIST_TODOS]


def test_malformed_output_is_rejected_and_asked_again(workspace):
    state = ProjectState(project_id="test-agent-malformed")
    state.architecture.api_contracts = [APIContract(method="GET", path="/api/todos", response_body={"items": "list"})]
    test = ScriptedLLMProvider("test", calls=[
        "I cannot write JSON today",
        {"scenarios": [{"name": "no steps", "requirement": "FR-001", "steps": []}]},
        reply(LIST_TODOS),
    ])

    changes = TestAgent(provider=test, backoff=0, retries=3, workspace=workspace).run(state)

    assert len(test.requests) == 3
    assert [s["name"] for s in changes["acceptance_scenarios"]] == ["list todos"]


def test_output_still_malformed_after_every_retry_records_an_error_and_no_scenarios(workspace):
    state = ProjectState(project_id="test-agent-malformed-out")
    test = ScriptedLLMProvider("test", calls=["nope", "still nope"])

    changes = TestAgent(provider=test, backoff=0, retries=2, workspace=workspace).run(state)

    assert "acceptance_scenarios" not in changes
    assert [e["agent"] for e in changes["errors"]] == ["TestAgent"]
