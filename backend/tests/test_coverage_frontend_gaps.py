"""
Coverage of a requirement the UI cannot reach: when every scenario of a
requirement calls a contract route the frontend never calls, the API passing
does not mean a user can do it. Such a requirement is `api_only`, naming the
missing frontend calls, instead of `covered`.

Run proj_3615854086 reported "Mark a todo item as completed" as covered because
PATCH /todos/{id} passed its scenarios, while the UI had no checkbox and never
called PATCH.

Seam: core.runtime.coverage.scenario_coverage(ps, scenarios). A frontend gap is
a `frontend_coverage` finding still open after Integration (a dismissed one is
not) that the current frontend files still show.
"""
from backend.core.acceptance import AcceptanceScenario
from backend.core.runtime.coverage import scenario_coverage
from backend.core.state import (
    APIContract, CodeManifest, DismissedFinding, FileManifest, ProjectState, StaticFinding,
)
from backend.core.static_checks.frontend_coverage_checker import check_frontend_coverage

APP_JS = "output/frontend/app.js"

NO_PATCH_JS = """
async function load() { return (await fetch('/todos')).json(); }
async function add(title) { return fetch('/todos', {method: 'POST', body: JSON.stringify({title})}); }
"""

WITH_PATCH_JS = NO_PATCH_JS + """
async function toggle(id, completed) {
  return fetch('/todos/' + id, {method: 'PATCH', body: JSON.stringify({completed})});
}
"""

CREATE = AcceptanceScenario(name="create", requirement="FR-001", steps=[
    {"call": "POST /todos", "body": {"title": "milk"}, "expect": {"status": 201}, "save": {"todo_id": "id"}},
])
CREATE_THEN_COMPLETE = AcceptanceScenario(name="complete", requirement="FR-002", steps=[
    {"call": "POST /todos", "body": {"title": "milk"}, "expect": {"status": 201}, "save": {"todo_id": "id"}},
    {"call": "PATCH /todos/{todo_id}", "body": {"completed": True}, "expect": {"status": 200}},
])
PATCH_BLANK_TITLE = AcceptanceScenario(name="patch blank title", requirement="FR-003", steps=[
    {"call": "POST /todos", "body": {"title": "milk"}, "expect": {"status": 201}, "save": {"todo_id": "id"}},
    {"call": "PATCH /todos/{todo_id}", "body": {"title": " "}, "expect": {"status": 422}},
])
CREATE_BLANK_TITLE = AcceptanceScenario(name="create blank title", requirement="FR-003", steps=[
    {"call": "POST /todos", "body": {"title": " "}, "expect": {"status": 422}},
])
SCENARIOS = [CREATE, CREATE_THEN_COMPLETE, PATCH_BLANK_TITLE, CREATE_BLANK_TITLE]


def make_state(js: str, *, run_static_checks: bool = True) -> ProjectState:
    ps = ProjectState(project_id="frontend-gaps")
    ps.requirements.functional_requirements = [
        "Create a todo", "Mark a todo as completed", "Validate the title",
    ]
    ps.architecture.api_contracts = [
        APIContract(method="GET", path="/todos", used_by_frontend=True),
        APIContract(method="POST", path="/todos", success_status=201, used_by_frontend=True),
        APIContract(method="PATCH", path="/todos/{id}", used_by_frontend=True),
    ]
    ps.code_manifest = CodeManifest()
    ps.code_manifest.files[APP_JS] = FileManifest(
        agent="frontend", task_id="fe-003", filepath=APP_JS, purpose="UI logic",
    )
    ps.generated_code.frontend = {APP_JS: js}
    if run_static_checks:   # what Integration left open
        ps.static_checks.findings = check_frontend_coverage(
            ps.generated_code.all_files(), ps.code_manifest, ps.architecture,
        )
    return ps


def statuses(coverage):
    return {r["requirement"]: r["status"] for r in coverage["requirements"]}


def test_a_requirement_only_reachable_through_a_missing_frontend_call_is_api_only():
    coverage = scenario_coverage(make_state(NO_PATCH_JS), SCENARIOS)

    assert statuses(coverage)["FR-002"] == "api_only"
    fr002 = next(r for r in coverage["requirements"] if r["requirement"] == "FR-002")
    assert fr002["frontend_missing"] == ["PATCH /todos/{id}"]
    assert coverage["api_only_requirements"] == ["FR-002"]


def test_a_requirement_with_one_scenario_the_ui_can_do_stays_covered():
    # FR-003: the PATCH validation scenario needs the missing call, the create one does not.
    coverage = scenario_coverage(make_state(NO_PATCH_JS), SCENARIOS)
    assert statuses(coverage) == {"FR-001": "covered", "FR-002": "api_only", "FR-003": "covered", }
    assert "frontend_missing" not in next(r for r in coverage["requirements"] if r["requirement"] == "FR-001")


def test_an_api_only_requirement_is_not_listed_as_uncovered():
    coverage = scenario_coverage(make_state(NO_PATCH_JS), SCENARIOS)
    assert coverage["uncovered_requirements"] == []


def test_a_frontend_that_makes_the_call_leaves_every_requirement_covered():
    coverage = scenario_coverage(make_state(WITH_PATCH_JS), SCENARIOS)
    assert set(statuses(coverage).values()) == {"covered"}
    assert coverage["api_only_requirements"] == []


def test_a_dismissed_finding_is_not_a_frontend_gap():
    # Integration accepted a quoted call as proof, so the finding is no longer open.
    ps = make_state(NO_PATCH_JS)
    ps.static_checks.dismissed = [DismissedFinding(finding=f, reason="call made through a helper")
                                  for f in ps.static_checks.findings]
    ps.static_checks.findings = []
    assert statuses(scenario_coverage(ps, SCENARIOS))["FR-002"] == "covered"


def test_a_finding_fixed_after_integration_is_not_a_frontend_gap():
    # A Runtime repair added the PATCH call after Integration left the finding open.
    ps = make_state(NO_PATCH_JS)
    ps.generated_code.frontend = {APP_JS: WITH_PATCH_JS}
    assert statuses(scenario_coverage(ps, SCENARIOS))["FR-002"] == "covered"


def test_other_static_findings_do_not_make_a_requirement_api_only():
    ps = make_state(WITH_PATCH_JS, run_static_checks=False)
    ps.static_checks.findings = [StaticFinding(file=APP_JS, check="js_syntax", message="Unexpected token")]
    assert statuses(scenario_coverage(ps, SCENARIOS))["FR-002"] == "covered"
