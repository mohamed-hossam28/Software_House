"""
Long strings in Acceptance scenarios: LLMs cannot count them, so

- the Test agent may write `{"$repeat": "a", "times": 200}`, which a scenario
  expands into the exact string when it is parsed;
- triage and the scenario fix request are told the exact length of every long
  string in the scenario, so neither has to count.

Seams: AcceptanceScenario parsing, core.acceptance.long_string_lengths,
agents.triage.build_triage_request, agents.test.build_fix_request.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.agents.test import SYSTEM_PROMPT, build_fix_request
from backend.agents.triage import build_triage_request
from backend.core.acceptance import AcceptanceScenario, StepExpectation, long_string_lengths
from backend.core.runtime.repair import RuntimeFailure
from backend.core.state import ProjectState, ScenarioFailure, ScenarioRequest, ScenarioResponse


def make_scenario(title, expect_title=None):
    fields = {"title": expect_title} if expect_title is not None else {}
    return AcceptanceScenario(name="long title", requirement="FR-012", steps=[
        {"call": "POST /todos", "body": {"title": title}, "expect": {"status": 201, "fields": fields}},
    ])


class TestRepeat:
    def test_repeat_expands_in_body_and_expected_fields(self):
        s = make_scenario({"$repeat": "a", "times": 200}, {"$repeat": "ab", "times": 3})
        assert s.steps[0].body == {"title": "a" * 200}
        assert s.steps[0].expect.fields == {"title": "ababab"}

    def test_repeat_expands_when_nested(self):
        s = AcceptanceScenario(name="n", requirement="FR-001", steps=[{
            "call": "POST /todos", "expect": {"status": 201},
            "body": {"items": [{"note": {"$repeat": "x", "times": 4}}]},
        }])
        assert s.steps[0].body == {"items": [{"note": "xxxx"}]}

    def test_malformed_repeat_is_left_alone(self):
        bad = {"$repeat": "a", "times": "lots"}
        assert make_scenario(bad).steps[0].body == {"title": bad}
        extra = {"$repeat": "a", "times": 2, "other": 1}
        assert make_scenario(extra).steps[0].body == {"title": extra}

    def test_test_agent_is_told_about_repeat(self):
        assert '"$repeat"' in SYSTEM_PROMPT


class TestLengths:
    def test_long_strings_are_listed_with_exact_lengths(self):
        lines = long_string_lengths(make_scenario("a" * 257))
        assert lines == ["step 1 body.title: 257 characters"]

    def test_expected_fields_are_listed_and_short_strings_are_not(self):
        lines = long_string_lengths(make_scenario("short", "b" * 40))
        assert lines == ["step 1 expect.fields.title: 40 characters"]

    def test_triage_request_states_the_lengths(self):
        ps = ProjectState(project_id="t", project_name="t")
        scenario = make_scenario("a" * 257)
        failure = RuntimeFailure(scenario=ScenarioFailure(
            scenario=scenario, step=1, request=ScenarioRequest(method="POST", path="/todos"),
            expected=StepExpectation(status=201), actual=ScenarioResponse(status=422),
            reasons=["status 422, expected 201"],
        ))
        request = build_triage_request(ps, failure)
        assert "## String lengths" in request
        assert "step 1 body.title: 257 characters" in request

    def test_fix_request_states_the_lengths(self):
        ps = ProjectState(project_id="t", project_name="t")
        request = build_fix_request(ps, make_scenario("a" * 210), "422 for a 200-char title")
        assert "step 1 body.title: 210 characters" in request
