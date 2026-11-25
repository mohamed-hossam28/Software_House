"""
Scenario runner: runs Acceptance scenarios against the live app over httpx and
records each one's result, with a failure record for every failed scenario.
Driven through httpx.MockTransport, so every response is scripted.
"""
import json

import httpx

from core.acceptance import AcceptanceScenario
from core.runtime.scenario_runner import run_scenarios
from core.state import ScenarioStatus

BASE = "http://app"


def scenario(*steps, name="complete a todo", requirement="FR-004"):
    return AcceptanceScenario(name=name, requirement=requirement, steps=list(steps))


def client(handler):
    return httpx.Client(base_url=BASE, transport=httpx.MockTransport(handler))


def body_of(request: httpx.Request):
    return json.loads(request.content) if request.content else None


def run(scenarios, handler, logs=lambda: "", timeout=5.0):
    return run_scenarios(scenarios, client(handler), logs=logs, timeout=timeout)


def test_a_value_saved_in_one_step_is_substituted_into_later_paths_and_bodies():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, body_of(request)))
        if request.method == "POST":
            return httpx.Response(201, json={"id": 7, "title": "milk", "completed": False})
        return httpx.Response(200, json={"id": 7, "completed": True, "parent": 7})

    [result] = run([scenario(
        {"call": "POST /todos", "body": {"title": "milk"},
         "expect": {"status": 201, "fields": {"title": "milk"}}, "save": {"todo_id": "id"}},
        {"call": "PATCH /todos/{todo_id}", "body": {"completed": True, "parent": "{todo_id}", "note": "todo {todo_id}"},
         "expect": {"status": 200, "fields": {"completed": True}}},
    )], handler)

    assert result.status == ScenarioStatus.PASSED and result.failure is None
    assert result.steps_run == 2
    assert seen[1] == ("PATCH", "/todos/7", {"completed": True, "parent": 7, "note": "todo 7"})


def test_expected_fields_match_as_a_subset_and_extra_fields_never_fail():
    def handler(request):
        return httpx.Response(200, json={"id": 1, "title": "milk", "meta": {"a": 1, "b": 2}, "extra": [1]})

    [result] = run([scenario(
        {"call": "GET /todos/1", "expect": {"status": 200, "fields": {"title": "milk", "meta": {"a": 1}}}},
    )], handler)

    assert result.status == ScenarioStatus.PASSED


def test_a_missing_field_fails_the_step():
    [result] = run([scenario(
        {"call": "GET /todos/1", "expect": {"status": 200, "fields": {"completed": False}}},
    )], lambda r: httpx.Response(200, json={"id": 1}))

    assert result.status == ScenarioStatus.FAILED
    assert any("completed" in reason and "missing" in reason for reason in result.failure.reasons)


def test_a_different_field_value_fails_the_step_and_booleans_never_equal_numbers():
    [different, boolean] = run([
        scenario({"call": "GET /todos/1", "expect": {"status": 200, "fields": {"title": "milk"}}}, name="a"),
        scenario({"call": "GET /todos/1", "expect": {"status": 200, "fields": {"completed": True}}}, name="b"),
    ], lambda r: httpx.Response(200, json={"title": "eggs", "completed": 1}))

    assert different.status == ScenarioStatus.FAILED
    assert "title" in different.failure.reasons[0]
    assert boolean.status == ScenarioStatus.FAILED


def test_a_status_mismatch_fails_the_step_and_stops_the_scenario():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(500, json={"detail": "boom"})

    [result] = run([scenario(
        {"call": "DELETE /todos/1", "expect": {"status": 204}},
        {"call": "GET /todos/1", "expect": {"status": 404}},
    )], handler)

    assert result.status == ScenarioStatus.FAILED
    assert result.failure.step == 1 and result.steps_run == 1
    assert calls == ["/todos/1"]
    assert "500" in result.failure.reasons[0] and "204" in result.failure.reasons[0]


def test_a_request_timeout_fails_the_step_without_hanging_and_later_scenarios_still_run():
    timeouts = []

    def handler(request):
        timeouts.append(request.extensions["timeout"]["read"])
        if request.url.path == "/slow":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json={})

    slow, fast = run([
        scenario({"call": "GET /slow", "expect": {"status": 200}}, name="slow"),
        scenario({"call": "GET /fast", "expect": {"status": 200}}, name="fast"),
    ], handler, timeout=1.5)

    assert timeouts == [1.5, 1.5]
    assert slow.status == ScenarioStatus.FAILED
    assert slow.failure.actual.status is None
    assert "ReadTimeout" in slow.failure.actual.error
    assert fast.status == ScenarioStatus.PASSED


def test_the_failure_record_holds_scenario_step_request_expected_actual_and_log_lines():
    def handler(request):
        if request.method == "POST":
            return httpx.Response(201, json={"id": 3})
        return httpx.Response(500, text="Internal Server Error")

    the_scenario = scenario(
        {"call": "POST /todos", "body": {"title": "milk"}, "expect": {"status": 201}, "save": {"todo_id": "id"}},
        {"call": "PATCH /todos/{todo_id}", "body": {"completed": True},
         "expect": {"status": 200, "fields": {"completed": True}}},
    )
    [result] = run([the_scenario], handler, logs=lambda: "Traceback ...\nTypeError: update() got 2 args")

    failure = result.failure
    assert failure.scenario == the_scenario
    assert failure.step == 2
    assert failure.request.model_dump() == {"method": "PATCH", "path": "/todos/3", "body": {"completed": True}}
    assert failure.expected.status == 200 and failure.expected.fields == {"completed": True}
    assert failure.actual.status == 500 and failure.actual.body == "Internal Server Error"
    assert "TypeError" in failure.log
    json.dumps(result.model_dump(mode="json"))  # serializable for the report


def test_a_save_from_a_missing_field_or_an_unknown_saved_value_fails_the_step():
    [no_field, unknown] = run([
        scenario({"call": "POST /todos", "expect": {"status": 201}, "save": {"todo_id": "id"}}, name="a"),
        scenario({"call": "GET /todos/{nope}", "expect": {"status": 200}}, name="b"),
    ], lambda r: httpx.Response(201, json={"title": "x"}))

    assert no_field.status == ScenarioStatus.FAILED
    assert "todo_id" in no_field.failure.reasons[0]
    assert unknown.status == ScenarioStatus.FAILED
    assert "nope" in unknown.failure.reasons[0]
    assert unknown.failure.actual.status is None  # nothing was sent


def test_saved_values_do_not_leak_between_scenarios():
    def handler(request):
        return httpx.Response(201, json={"id": 9})

    first, second = run([
        scenario({"call": "POST /todos", "expect": {"status": 201}, "save": {"todo_id": "id"}}, name="a"),
        scenario({"call": "GET /todos/{todo_id}", "expect": {"status": 201}}, name="b"),
    ], handler)

    assert first.status == ScenarioStatus.PASSED
    assert second.status == ScenarioStatus.FAILED


class _StepWithHeaders:
    """A step carrying headers, as ScenarioStep does once it gains its optional `headers` field."""

    def __init__(self, step, headers):
        self._step, self.headers = step, headers

    def __getattr__(self, name):
        return getattr(self._step, name)


def test_step_headers_are_sent_with_saved_values_substituted():
    seen = []

    def handler(request):
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"token": "abc"})

    login, me = scenario(
        {"call": "POST /login", "expect": {"status": 200}, "save": {"token": "token"}},
        {"call": "GET /me", "expect": {"status": 200}},
    ).steps
    the_scenario = AcceptanceScenario.model_construct(
        name="who am I", requirement="FR-001",
        steps=[login, _StepWithHeaders(me, {"Authorization": "Bearer {token}"})],
    )

    [result] = run([the_scenario], handler)

    assert result.status == ScenarioStatus.PASSED
    assert seen == [None, "Bearer abc"]
