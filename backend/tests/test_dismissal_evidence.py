"""
Evidence-backed dismissals: a finding is set aside as a false positive only
when the repair reply quotes the code that proves the checker wrong.

Seams:
- core.static_checks.dismissal.dismissal_problem(finding, evidence, content):
  "" when the quote is accepted, else the rejection reason.
- IntegrationAgent.run(state) with a scripted repair provider (end to end).
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.agents.integration import IntegrationAgent
from backend.agents.utils import static_checks_snapshot
from backend.core.state import APIContract, ArchData, StaticFinding, StaticVerdict
from backend.core.static_checks.dismissal import dismissal_problem
from backend.core.static_checks.frontend_coverage_checker import check_frontend_coverage

from backend.tests.test_repair_loop import FakeRepairProvider, add_manifest, make_state

APP = "output/frontend/app.js"

# GET is read; POST goes through a URL the checker cannot resolve statically
# (a function's return value), so coverage reports POST /api/todos.
MISREAD_JS = """function todosUrl() { return '/api/todos'; }
async function load() {
  return (await fetch('/api/todos')).json();
}
async function add(title) {
  return fetch(todosUrl(), {
    method: 'POST',
    body: JSON.stringify({ title: title }),
  });
}
"""
POST_QUOTE = "fetch(todosUrl(), {\n    method: 'POST',"
GET_QUOTE = "fetch('/api/todos')"

CONTRACTS = [
    APIContract(method="GET", path="/api/todos", description="list", used_by_frontend=True),
    APIContract(method="POST", path="/api/todos", description="create", used_by_frontend=True),
]


def coverage_findings(js: str = MISREAD_JS) -> list[StaticFinding]:
    return check_frontend_coverage({APP: js}, None, ArchData(api_contracts=CONTRACTS))


BACKEND = "output/backend/main.py"
BACKEND_PY = """from fastapi import FastAPI

app = FastAPI()


@app.get("/api/todos")
def list_todos():
    return []


@app.post("/api/todos")
def create_todo():
    return {}
"""


def misread_state():
    ps = make_state(files={APP: MISREAD_JS, BACKEND: BACKEND_PY})
    add_manifest(ps, APP, exports=[], agent="frontend")
    ps.architecture = ArchData(api_contracts=CONTRACTS)
    return ps


def dismissal_reply(evidence: str | None, reason: str = "the POST call is on this line") -> str:
    entry = {"finding": 1, "reason": reason}
    if evidence is not None:
        entry["evidence"] = evidence
    return json.dumps({"filepath": APP, "false_positives": [entry]})


class TestCoverageFindingEvidence:
    def test_finding_is_an_observation_with_the_calls_the_checker_read(self):
        [finding] = coverage_findings()
        assert finding.message.startswith("No frontend call to POST /api/todos")
        assert "GET /api/todos" in finding.evidence and "line 3" in finding.evidence

    def test_evidence_says_when_no_calls_were_read(self):
        findings = coverage_findings("const x = 1;\n")
        assert findings and all("no frontend HTTP calls" in f.evidence for f in findings)


class TestGenericEvidenceRule:
    FINDING = StaticFinding(file="a.py", check="python_imports", line=1, message="m")
    CONTENT = "from db.models import TodoItem\n\nclass TodoList:\n    pass\n"

    def test_quote_found_in_the_file_is_accepted(self):
        assert dismissal_problem(self.FINDING, "from db.models import TodoItem", self.CONTENT) == ""

    def test_quote_matches_across_lines_ignoring_whitespace(self):
        assert dismissal_problem(self.FINDING, "class TodoList:  pass", self.CONTENT) == ""

    def test_missing_quote_is_rejected(self):
        assert "evidence" in dismissal_problem(self.FINDING, "", self.CONTENT)
        assert "evidence" in dismissal_problem(self.FINDING, None, self.CONTENT)

    def test_quote_not_in_the_file_is_rejected(self):
        assert "not found" in dismissal_problem(self.FINDING, "import TodoItem as T", self.CONTENT)

    def test_trivially_short_quote_is_rejected(self):
        assert dismissal_problem(self.FINDING, "pass", self.CONTENT) != ""


class TestCoverageEvidenceRule:
    def test_quote_of_the_misread_call_is_accepted(self):
        [finding] = coverage_findings()
        assert dismissal_problem(finding, POST_QUOTE, MISREAD_JS) == ""

    def test_quote_of_a_call_with_another_method_is_rejected(self):
        [finding] = coverage_findings()
        assert "POST" in dismissal_problem(finding, GET_QUOTE, MISREAD_JS)

    def test_quote_without_the_path_is_rejected(self):
        [finding] = coverage_findings()
        js = MISREAD_JS + "fetch(url, { method: 'POST' });\n"
        assert "todos" in dismissal_problem(finding, "fetch(url, { method: 'POST' })", js)

    def test_quote_that_is_not_a_call_is_rejected(self):
        [finding] = coverage_findings()
        assert dismissal_problem(finding, "method: 'POST', /* todos */", MISREAD_JS + "/* method: 'POST', /* todos */\n") != ""

    def test_get_needs_no_method_word_when_no_other_method_is_named(self):
        # fetch defaults to GET, so a bare fetch of the path is evidence for GET.
        get = next(f for f in coverage_findings("const x = 1;\n") if "GET" in f.message)
        assert dismissal_problem(get, "fetch(todosUrl())", "fetch(todosUrl());\n") == ""


class TestDismissalInTheRepairLoop:
    def test_quoted_false_positive_is_dismissed_and_the_file_left_alone(self, workspace):
        ps = misread_state()
        provider = FakeRepairProvider([dismissal_reply(POST_QUOTE)])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert provider.calls == 1
        assert checks["verdict"] == StaticVerdict.PASS.value
        assert ps.generated_code.frontend[APP] == MISREAD_JS, "a dismissal changes no code"
        [dismissed] = checks["dismissed"]
        assert dismissed["evidence"] == POST_QUOTE

    def test_dismissal_without_evidence_is_rejected(self, workspace):
        ps = misread_state()
        provider = FakeRepairProvider([dismissal_reply(None), dismissal_reply(None)])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert provider.calls == 2, "the finding stays open and is retried"
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert checks["dismissed"] == []

    def test_dismissal_quoting_code_not_in_the_file_is_rejected(self, workspace):
        ps = misread_state()
        fake = "fetch('/api/todos', { method: 'POST' })"
        provider = FakeRepairProvider([dismissal_reply(fake), dismissal_reply(fake)])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert diff["static_checks"]["verdict"] == StaticVerdict.FAILED.value
        assert diff["static_checks"]["dismissed"] == []

    def test_dismissal_quoting_the_wrong_call_is_rejected(self, workspace, caplog):
        ps = misread_state()
        provider = FakeRepairProvider([dismissal_reply(GET_QUOTE), dismissal_reply(GET_QUOTE)])

        with caplog.at_level("WARNING", logger="backend.agents.integration"):
            diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert diff["static_checks"]["dismissed"] == []
        assert any("rejected" in r.getMessage() for r in caplog.records)

    def test_whole_file_false_positive_dismisses_nothing(self, workspace):
        ps = misread_state()
        whole = json.dumps({"filepath": APP, "false_positive": True, "reason": "checker is wrong"})
        provider = FakeRepairProvider([whole, whole])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert diff["static_checks"]["verdict"] == StaticVerdict.FAILED.value
        assert diff["static_checks"]["dismissed"] == []

    def test_prompt_shows_checker_evidence_and_asks_for_a_quote(self, workspace):
        ps = misread_state()
        provider = FakeRepairProvider([dismissal_reply(POST_QUOTE)])
        IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        system, user = provider.prompts[0]
        assert "Checker saw:" in user and "GET /api/todos" in user
        assert '"evidence"' in system and '"evidence"' in user
        assert "rejected" in (system + user).lower()

    def test_report_carries_finding_and_dismissal_evidence(self, workspace):
        ps = misread_state()
        provider = FakeRepairProvider([dismissal_reply(POST_QUOTE)])
        IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        report = static_checks_snapshot(ps)
        [dismissed] = report["dismissed"]
        assert dismissed["evidence"] == POST_QUOTE
        assert "GET /api/todos" in dismissed["finding"]["evidence"]
