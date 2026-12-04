"""
Frontend coverage check: every `used_by_frontend` contract route has a frontend call.

Seam: core.static_checks.run_all_checks(files, manifest, architecture), filtered
to the "frontend_coverage" check.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.core.state import APIContract, ArchData, CodeManifest, FileManifest, FindingSeverity
from backend.core.static_checks import run_all_checks

APP_JS = "output/frontend/app.js"
API_JS = "output/frontend/api.js"

TODO_CONTRACTS = [
    ("GET", "/api/todos", True),
    ("POST", "/api/todos", True),
    ("PATCH", "/api/todos/{id}", True),
    ("GET", "/health", False),
]


def make_architecture(contracts) -> ArchData:
    return ArchData(api_contracts=[
        APIContract(method=m, path=p, description="synthetic", used_by_frontend=used)
        for m, p, used in contracts
    ])


def make_manifest(*paths: str, agent: str = "frontend", purpose: str = "UI") -> CodeManifest:
    manifest = CodeManifest()
    for path in paths:
        manifest.files[path] = FileManifest(
            agent=agent, task_id=f"task-{path}", filepath=path, purpose=purpose,
        )
    return manifest


def coverage(files, manifest=None, contracts=TODO_CONTRACTS):
    manifest = manifest if manifest is not None else make_manifest(*files)
    return [
        f for f in run_all_checks(files, manifest, make_architecture(contracts))
        if f.check == "frontend_coverage"
    ]


# Last run's shape: list rendered, add form and checkboxes present, no POST/PATCH call.
GET_ONLY_JS = """
const API_BASE = '';
async function loadTodos() {
  const res = await fetch(`${API_BASE}/api/todos`);
  return res.json();
}
document.querySelector('#add-form').addEventListener('submit', (e) => e.preventDefault());
"""

FULL_JS = """
const API_BASE = '';
async function loadTodos() {
  return (await fetch(`${API_BASE}/api/todos`)).json();
}
async function addTodo(title) {
  return fetch(`${API_BASE}/api/todos`, {method: 'POST', body: JSON.stringify({title})});
}
async function toggleTodo(id, completed) {
  return fetch(`${API_BASE}/api/todos/${id}`, {method: 'PATCH', body: JSON.stringify({completed})});
}
"""


class TestMissingCalls:
    def test_missing_post_and_patch_are_flagged_naming_method_and_path(self):
        findings = coverage({APP_JS: GET_ONLY_JS})
        messages = sorted(f.message for f in findings)
        assert len(findings) == 2
        assert all(f.severity == FindingSeverity.ERROR for f in findings)
        assert any("PATCH /api/todos/{id}" in m for m in messages)
        assert any("POST /api/todos" in m for m in messages)

    def test_present_calls_pass(self):
        assert coverage({APP_JS: FULL_JS}) == []

    def test_routes_not_used_by_frontend_are_not_required(self):
        # /health is never called and is not marked used_by_frontend.
        findings = coverage({APP_JS: FULL_JS})
        assert not any("/health" in f.message for f in findings)

    def test_method_must_match_not_just_path(self):
        js = "fetch('/api/todos'); fetch('/api/todos/1', {method: 'PUT'});"
        findings = coverage({APP_JS: js})
        assert len(findings) == 2
        assert any("POST /api/todos" in f.message for f in findings)
        assert any("PATCH /api/todos/{id}" in f.message for f in findings)

    def test_no_frontend_js_at_all_reports_every_used_route(self):
        manifest = make_manifest("output/frontend/index.html")
        findings = coverage({"output/frontend/index.html": "<html></html>"}, manifest)
        assert len(findings) == 3


class TestRequestHelperCalls:
    def test_calls_through_request_helper_count(self):
        api = """
        export class Api {
          async request(path, options = {}) {
            return fetch(`${API_BASE}${path}`, options);
          }
          list() { return this.request('/todos'); }
          add(title) { return this.request('/todos', {method: 'POST', body: title}); }
          toggle(id) { return this.request(`/todos/${id}`, {method: 'PATCH'}); }
        }
        const API_BASE = '';
        """
        contracts = [
            ("GET", "/todos", True), ("POST", "/todos", True), ("PATCH", "/todos/{id}", True),
        ]
        assert coverage({API_JS: api}, contracts=contracts) == []


class TestRepairOwnership:
    def test_findings_target_planned_frontend_api_file(self):
        files = {APP_JS: GET_ONLY_JS, API_JS: "export const x = 1;"}
        manifest = make_manifest(APP_JS)
        manifest.files[API_JS] = FileManifest(
            agent="frontend", task_id="t-api", filepath=API_JS,
            purpose="API client wrapping fetch",
        )
        manifest.files["output/backend/main.py"] = FileManifest(
            agent="backend", task_id="t-be", filepath="output/backend/main.py",
            purpose="API routes",
        )
        findings = coverage(files, manifest)
        assert findings
        assert all(f.file == API_JS for f in findings)
        assert all(manifest.owner_of(f.file) == "frontend" for f in findings)

    def test_findings_fall_back_to_frontend_entry_script(self):
        findings = coverage({APP_JS: GET_ONLY_JS})
        assert findings
        assert all(f.file == APP_JS for f in findings)

    def test_backend_files_are_never_targets(self):
        manifest = make_manifest("output/backend/api.js", agent="backend", purpose="API client")
        manifest.files[APP_JS] = FileManifest(
            agent="frontend", task_id="t", filepath=APP_JS, purpose="UI",
        )
        findings = coverage({APP_JS: GET_ONLY_JS}, manifest)
        assert findings and all(f.file == APP_JS for f in findings)

    def test_run_without_a_frontend_is_not_checked(self):
        manifest = make_manifest("output/backend/main.py", agent="backend")
        assert coverage({"output/backend/main.py": "x = 1\n"}, manifest) == []


BASE_CONST_JS = """
const API_BASE = '/api';
async function loadTodos() { return (await fetch(`${API_BASE}/todos`)).json(); }
async function addTodo(title) {
  return fetch(`${API_BASE}/todos`, {method: 'POST', body: JSON.stringify({title})});
}
async function toggleTodo(id, completed) {
  return fetch(API_BASE + '/todos/' + id, {method: 'PATCH', body: JSON.stringify({completed})});
}
"""


class TestBaseUrlCalls:
    def test_base_const_template_and_concatenation_cover_full_paths(self):
        assert coverage({APP_JS: BASE_CONST_JS}) == []

    def test_url_const_covers_route(self):
        js = (
            "const URL = '/api/todos';\n"
            "fetch(URL); fetch(URL, {method: 'POST'});\n"
            "function t(id) { return fetch(`${URL}/${id}`, {method: 'PATCH'}); }\n"
        )
        assert coverage({APP_JS: js}) == []

    def test_request_helper_prefixing_base_const_covers_route(self):
        js = """
        const API_BASE = '/api';
        async function request(path, options = {}) {
          return fetch(`${API_BASE}${path}`, options);
        }
        request('/todos');
        request('/todos', {method: 'POST'});
        function t(id) { return request(`/todos/${id}`, {method: 'PATCH'}); }
        """
        assert coverage({APP_JS: js}) == []

    def test_unresolved_base_prefix_covers_by_path_suffix(self):
        js = (
            "fetch(`${window.API_BASE}/todos`);\n"
            "fetch(window.API_BASE + '/todos', {method: 'POST'});\n"
            "function t(id) { return fetch(window.API_BASE + '/todos/' + id, {method: 'PATCH'}); }\n"
        )
        assert coverage({APP_JS: js}) == []

    def test_suffix_fallback_still_requires_same_method(self):
        js = "fetch(`${window.API_BASE}/todos`);\n"
        findings = coverage({APP_JS: js})
        assert sorted(f.message.split(" was found")[0] for f in findings) == [
            "No frontend call to PATCH /api/todos/{id}",
            "No frontend call to POST /api/todos",
        ]

    def test_suffix_fallback_needs_a_literal_segment(self):
        # `${base}/${id}` is only a slot: it must not cover /api/todos/{id}.
        js = (
            "fetch(`${window.API_BASE}/todos`);\n"
            "fetch(`${window.API_BASE}/todos`, {method: 'POST'});\n"
            "function t(id) { return fetch(`${window.API_BASE}/${id}`, {method: 'PATCH'}); }\n"
        )
        findings = coverage({APP_JS: js})
        assert len(findings) == 1 and "PATCH /api/todos/{id}" in findings[0].message


PLAIN_TODO_CONTRACTS = [
    ("GET", "/todos", True),
    ("POST", "/todos", True),
    ("PATCH", "/todos/{id}", True),
    ("DELETE", "/todos/{id}", True),
]

# Run proj_3425973935's shape: an IIFE with `var`s, a runtime base URL, a URL
# variable built from it, and a helper that builds its fetch options locally.
IIFE_HELPER_JS = """
(function () {
  'use strict';
  var API_BASE = (window.APP_CONFIG && window.APP_CONFIG.API_BASE) || '';
  var TODOS_URL = API_BASE + '/todos';

  async function request(method, url, body) {
    var options = { method: method, headers: { Accept: 'application/json' } };
    if (body !== undefined) options.body = JSON.stringify(body);
    var res = await fetch(url, options);
    return res.status === 204 ? null : res.json();
  }

  async function loadTodos() { return request('GET', TODOS_URL); }
  async function createTodo(title) { return request('POST', TODOS_URL, { title: title }); }
  async function patchTodo(id, changes) {
    return request('PATCH', `${API_BASE}/todos/${id}`, changes);
  }
  async function deleteTodo(id) { return request('DELETE', `${API_BASE}/todos/${id}`); }
})();
"""


class TestLocalValues:
    def test_iife_helper_with_local_options_and_url_variable_covers_all_routes(self):
        assert coverage({APP_JS: IIFE_HELPER_JS}, contracts=PLAIN_TODO_CONTRACTS) == []

    def test_helper_method_read_through_local_options_object(self):
        # Without the PATCH call, only PATCH is missing: DELETE is not read as GET.
        js = IIFE_HELPER_JS.replace("request('PATCH'", "request('GET'")
        findings = coverage({APP_JS: js}, contracts=PLAIN_TODO_CONTRACTS)
        assert len(findings) == 1 and "PATCH /todos/{id}" in findings[0].message

    def test_url_variable_with_runtime_base_still_requires_same_method(self):
        js = (
            "(function () {\n"
            "  var base = window.BASE || '';\n"
            "  var url = base + '/todos';\n"
            "  fetch(url);\n"
            "})();\n"
        )
        findings = coverage({APP_JS: js})
        assert sorted(f.message.split(" was found")[0] for f in findings) == [
            "No frontend call to PATCH /api/todos/{id}",
            "No frontend call to POST /api/todos",
        ]

    def test_conflicting_variable_values_are_not_guessed(self):
        js = (
            "function a() { var url = '/todos'; return url; }\n"
            "function b() { var url = '/other'; return fetch(url, {method: 'POST'}); }\n"
            "fetch('/api/todos');\n"
            "fetch('/api/todos/1', {method: 'PATCH'});\n"
        )
        findings = coverage({APP_JS: js})
        assert len(findings) == 1 and "POST /api/todos" in findings[0].message


class TestTargetSelection:
    def test_keywords_match_whole_words_only(self):
        manifest = make_manifest(APP_JS)
        rapid = "output/frontend/rapid.js"
        manifest.files[rapid] = FileManifest(
            agent="frontend", task_id="t-r", filepath=rapid,
            purpose="Capital-letter rapid keyboard shortcuts",
        )
        findings = coverage({APP_JS: GET_ONLY_JS, rapid: "const k = 1;"}, manifest)
        assert findings and all(f.file == APP_JS for f in findings)

    def test_api_word_in_camel_case_file_name_is_a_target(self):
        manifest = make_manifest(APP_JS)
        client = "output/frontend/todoApi.js"
        manifest.files[client] = FileManifest(
            agent="frontend", task_id="t-c", filepath=client, purpose="Todo helpers",
        )
        findings = coverage({APP_JS: GET_ONLY_JS, client: "const k = 1;"}, manifest)
        assert findings and all(f.file == client for f in findings)

    def test_message_points_at_script_owning_the_ui_handler(self):
        findings = coverage({APP_JS: GET_ONLY_JS})
        assert findings and all("UI handler" in f.message for f in findings)

    def test_planned_frontend_without_script_targets_index_html(self):
        css, html = "output/frontend/a.css", "output/frontend/index.html"
        manifest = make_manifest(css, html)
        findings = coverage({css: "", html: "<html></html>"}, manifest)
        assert len(findings) == 3 and all(f.file == html for f in findings)

    def test_planned_frontend_without_script_or_html_targets_first_planned_file(self):
        css, other = "output/frontend/a.css", "output/frontend/b.css"
        manifest = make_manifest(other, css)
        findings = coverage({css: "", other: ""}, manifest)
        assert len(findings) == 3 and all(f.file == css for f in findings)


# Run of 2026-11-29's shape: the helper merges its options parameter into
# defaults with Object.assign (and `options || {}`), so call sites set the method.
ASSIGN_HELPER_JS = """
(function () {
  var TODOS_URL = (window.APP_CONFIG && window.APP_CONFIG.API_BASE || '') + '/todos';
  async function request(url, options) {
    var opts = Object.assign({ headers: { 'Accept': 'application/json' } }, options || {});
    return fetch(url, opts);
  }
  request(TODOS_URL, { method: 'GET' });
  request(TODOS_URL, { method: 'POST', body: '{}' });
  request(TODOS_URL + '/' + encodeURIComponent(1), {
    method: 'PATCH',
  });
  request(TODOS_URL + '/' + encodeURIComponent(2), { method: 'DELETE' });
})();
"""


class TestMergedOptions:
    def test_object_assign_options_helper_covers_all_routes(self):
        assert coverage({APP_JS: ASSIGN_HELPER_JS}, contracts=PLAIN_TODO_CONTRACTS) == []

    def test_spread_with_fallback_options_helper_reads_the_method(self):
        js = ASSIGN_HELPER_JS.replace(
            "Object.assign({ headers: { 'Accept': 'application/json' } }, options || {})",
            "{ headers: {}, ...(options || {}) }",
        )
        assert coverage({APP_JS: js}, contracts=PLAIN_TODO_CONTRACTS) == []

    def test_merged_options_still_require_the_method(self):
        js = ASSIGN_HELPER_JS.replace("method: 'PATCH'", "method: 'PUT'")
        findings = coverage({APP_JS: js}, contracts=PLAIN_TODO_CONTRACTS)
        assert len(findings) == 1 and "PATCH /todos/{id}" in findings[0].message


class TestPageRoute:
    """The route that serves the page is loaded by the browser, not fetched by a script.

    Run proj_3615854086 failed its static checks on "No frontend call to GET /",
    a call no frontend can make.
    """

    def test_get_root_marked_used_by_frontend_is_not_required(self):
        contracts = [("GET", "/", True), *TODO_CONTRACTS]
        messages = [f.message for f in coverage({APP_JS: FULL_JS}, contracts=contracts)]
        assert messages == []

    def test_get_index_html_marked_used_by_frontend_is_not_required(self):
        contracts = [("GET", "/index.html", True), *TODO_CONTRACTS]
        assert coverage({APP_JS: FULL_JS}, contracts=contracts) == []

    def test_other_routes_are_still_required(self):
        contracts = [("GET", "/", True), *TODO_CONTRACTS]
        messages = [f.message for f in coverage({APP_JS: GET_ONLY_JS}, contracts=contracts)]
        assert len(messages) == 2 and not any("GET / " in m for m in messages)
