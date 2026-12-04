"""
The contract validator (core/acceptance.py): every Acceptance scenario step's
method and path must match an API contract entry, and every expected field
must exist in that entry's response. Also the agreed scenario shape.
"""
import os
import sys

import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.core.acceptance import AcceptanceScenario, validate_scenario
from backend.core.state import APIContract, APIErrorCase
import backend.agents as agents
import backend.agents.test

CONTRACTS = [
    APIContract(method="GET", path="/todos", response_body={"items": "list"}),
    APIContract(method="POST", path="/todos", request_body={"title": "str"},
                response_body={"id": "int", "title": "str", "completed": "bool"}, success_status=201),
    APIContract(method="GET", path="/todos/count", response_body={"count": "int"}),
    APIContract(method="PATCH", path="/todos/{id}", request_body={"completed": "bool"},
                response_body={"id": "int", "title": "str", "completed": "bool"},
                errors=[APIErrorCase(status=404, condition="no todo has that id")]),
    APIContract(method="DELETE", path="/todos/{id}", success_status=204),
]


def scenario(*steps) -> AcceptanceScenario:
    return AcceptanceScenario.model_validate({"name": "s", "requirement": "FR-001", "steps": list(steps)})


def step(call, status=200, fields=None, **extra) -> dict:
    return {"call": call, "expect": {"status": status, "fields": fields or {}}, **extra}


def test_a_scenario_matching_the_contract_has_no_violations():
    sc = scenario(
        step("POST /todos", 201, {"title": "milk", "completed": False}, body={"title": "milk"}, save={"todo_id": "id"}),
        step("PATCH /todos/{todo_id}", 200, {"completed": True}, body={"completed": True}),
        step("GET /todos/count", 200, {"count": 1}),
        step("GET /todos?completed=true", 200, {"items": []}),
        step("DELETE /todos/{todo_id}/", 204),
    )

    assert validate_scenario(sc, CONTRACTS) == []


def test_an_unknown_path_is_flagged_as_an_unknown_route():
    [violation] = validate_scenario(scenario(step("GET /tasks")), CONTRACTS)

    assert violation.kind == "unknown_route"
    assert violation.step == 1
    assert "GET /tasks" in violation.message


def test_a_known_path_with_an_unknown_method_is_flagged_as_an_unknown_route():
    [violation] = validate_scenario(scenario(step("PUT /todos/1")), CONTRACTS)

    assert violation.kind == "unknown_route"
    assert "PATCH" in violation.message and "DELETE" in violation.message


def test_an_expected_field_missing_from_the_response_is_flagged_as_an_unknown_field():
    sc = scenario(
        step("POST /todos", 201, {"title": "milk"}, body={"title": "milk"}, save={"todo_id": "id"}),
        step("PATCH /todos/{todo_id}", 200, {"done": True, "completed": True}),
    )

    [violation] = validate_scenario(sc, CONTRACTS)

    assert violation.kind == "unknown_field"
    assert violation.step == 2
    assert "'done'" in violation.message


def test_a_literal_segment_matches_the_most_specific_contract_entry():
    # /todos/count is its own route, not /todos/{id}: its count field is known.
    assert validate_scenario(scenario(step("GET /todos/count", 200, {"count": 0})), CONTRACTS) == []
    # A literal id still matches the by-id route.
    assert validate_scenario(scenario(step("PATCH /todos/999999", 404)), CONTRACTS) == []


def test_fields_of_an_error_response_are_not_checked_against_the_success_response():
    sc = scenario(step("PATCH /todos/999999", 404, {"detail": "Todo not found"}))

    assert validate_scenario(sc, CONTRACTS) == []


def test_a_nested_expected_field_is_checked_by_its_top_level_name():
    assert validate_scenario(scenario(step("GET /todos", 200, {"items.0.title": "milk"})), CONTRACTS) == []
    [violation] = validate_scenario(scenario(step("GET /todos", 200, {"todos.0": "milk"})), CONTRACTS)
    assert violation.kind == "unknown_field"


def test_every_violating_step_is_reported():
    sc = scenario(step("GET /tasks"), step("GET /todos/count", 200, {"total": 1}))

    assert [(v.step, v.kind) for v in validate_scenario(sc, CONTRACTS)] == [
        (1, "unknown_route"), (2, "unknown_field"),
    ]


@pytest.mark.parametrize("bad", [
    {"name": "s", "requirement": "FR-001", "steps": []},
    {"name": "s", "steps": [step("GET /todos")]},
    {"name": "s", "requirement": "FR-001", "steps": [{"call": "GET /todos"}]},
    {"name": "s", "requirement": "FR-001", "steps": [step("FETCH /todos")]},
    {"name": "s", "requirement": "FR-001", "steps": [step("GET todos")]},
    {"name": "s", "requirement": "FR-001", "steps": [{"call": "GET /todos", "expect": {"status": "ok"}}]},
    {"name": "s", "requirement": "FR-001", "steps": [step("GET /todos", save={"todo_id": 3})]},
])
def test_a_scenario_not_in_the_agreed_shape_is_rejected(bad):
    with pytest.raises(ValidationError):
        AcceptanceScenario.model_validate(bad)


def test_a_steps_call_is_normalised_to_method_and_path():
    sc = scenario(step("patch   /todos/{todo_id}"))

    assert sc.steps[0].call == "PATCH /todos/{todo_id}"
    assert (sc.steps[0].method, sc.steps[0].path) == ("PATCH", "/todos/{todo_id}")


AUTH_CONTRACTS = CONTRACTS + [
    APIContract(method="POST", path="/login", auth_required=False, request_body={"username": "str"},
                response_body={"token": "str"}),
    APIContract(method="GET", path="/me", response_body={"username": "str"}),
]


def test_a_path_placeholder_no_earlier_step_saves_is_flagged():
    sc = scenario(
        step("PATCH /todos/{todo_id}", 200, {"completed": True}),
        step("POST /todos", 201, save={"todo_id": "id"}),
    )

    [violation] = validate_scenario(sc, CONTRACTS)

    assert (violation.kind, violation.step) == ("unsaved_placeholder", 1)
    assert "{todo_id}" in violation.message


def test_a_step_may_send_headers_and_their_placeholders_must_be_saved_earlier():
    good = scenario(
        step("POST /login", 200, body={"username": "ann"}, save={"token": "token"}),
        step("GET /me", 200, {"username": "ann"}, headers={"Authorization": "Bearer {token}"}),
    )
    bad = scenario(step("GET /me", 200, headers={"Authorization": "Bearer {token}"}))

    assert good.steps[1].headers == {"Authorization": "Bearer {token}"}
    assert validate_scenario(good, AUTH_CONTRACTS) == []
    [violation] = validate_scenario(bad, AUTH_CONTRACTS)
    assert violation.kind == "unsaved_placeholder"
    assert "{token}" in violation.message


def test_a_requirement_id_that_is_not_a_known_requirement_is_flagged():
    sc = scenario(step("GET /todos"))

    [violation] = validate_scenario(sc, CONTRACTS, requirement_ids=["FR-002", "NFR-001"])

    assert violation.kind == "unknown_requirement"
    assert "FR-001" in violation.message
    assert validate_scenario(sc, CONTRACTS, requirement_ids=["FR-001"]) == []
    assert validate_scenario(sc, CONTRACTS) == []   # no ids given: not checked


def test_a_success_status_other_than_the_contracts_success_status_is_flagged():
    [violation] = validate_scenario(scenario(step("POST /todos", 200, body={"title": "milk"})), CONTRACTS)

    assert violation.kind == "wrong_success_status"
    assert "201" in violation.message


def test_an_error_status_the_contract_entry_does_not_list_is_flagged():
    [violation] = validate_scenario(scenario(step("PATCH /todos/999999", 409)), CONTRACTS)

    assert violation.kind == "undeclared_error_status"
    assert "409" in violation.message and "404" in violation.message


def test_a_validation_error_and_errors_of_an_entry_listing_none_are_always_allowed():
    assert validate_scenario(scenario(step("PATCH /todos/999999", 422)), CONTRACTS) == []
    assert validate_scenario(scenario(step("GET /todos/count", 500)), CONTRACTS) == []


def test_a_body_string_that_is_exactly_an_unsaved_placeholder_is_flagged():
    sc = scenario(
        step("PATCH /todos/1", 200, body={"completed": True, "parent": "{todo_id}"}),
    )

    [violation] = validate_scenario(sc, CONTRACTS)

    assert violation.kind == "unsaved_placeholder" and "{todo_id}" in violation.message


def test_braces_inside_a_longer_body_string_and_saved_whole_placeholders_are_not_flagged():
    sc = scenario(
        step("POST /todos", 201, body={"title": "a {literal} title"}, save={"todo_id": "id"}),
        step("PATCH /todos/{todo_id}", 200, body={"completed": True, "items": ["{todo_id}"]}),
    )

    assert validate_scenario(sc, CONTRACTS) == []


def test_requirement_ids_live_in_core_and_the_test_agent_reuses_them():
    import backend.agents.test
    from backend.core.acceptance import requirement_ids
    from backend.core.state import SRSData

    srs = SRSData(functional_requirements=["a", "b"], non_functional_requirements=["c"])

    assert requirement_ids(srs) == {"FR-001": "a", "FR-002": "b", "NFR-001": "c"}
    assert agents.test.requirement_ids is requirement_ids
