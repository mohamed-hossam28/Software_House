import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from backend.core.state import APIContract, ArchData, FindingSeverity, ProjectState
from backend.core.static_checks import run_all_checks
from backend.core.static_checks.js_checker import check_javascript


def make_architecture(contracts: list[tuple[str, str]] | None) -> ArchData:
    arch = ArchData()
    arch.api_contracts = [
        APIContract(method=m, path=p, description="synthetic")
        for m, p in (contracts or [])
    ]
    return arch


APP = {
    "output/frontend/app.js": "const x = 1;\n",
    "output/backend/api/todo.py": "x = 1\n",
}


class TestJsSyntax:
    def test_syntax_error_is_error_finding_with_line(self):
        files = dict(APP)
        files["output/frontend/app.js"] = "function broken( {}\nconst ok = 2;\n"
        findings = check_javascript(files, None, make_architecture([]))
        assert len(findings) == 1
        f = findings[0]
        assert f.severity == FindingSeverity.ERROR
        assert f.check == "js_syntax"
        assert f.file == "output/frontend/app.js"
        # esprima reports the token that breaks the parse ("const" on line 2)
        assert f.line == 2
        assert f.message

    def test_valid_module_file_is_clean(self):
        files = {"output/frontend/app.js": 'import x from "./y.js";\nexport const v = 1;\n',
                 "output/frontend/y.js": "export default 1;\n"}
        assert check_javascript(files, None, make_architecture([])) == []

    def test_valid_script_file_is_clean(self):
        files = {"output/frontend/app.js": "const v = 1;\n"}
        assert check_javascript(files, None, make_architecture([])) == []

    def test_non_js_files_skipped(self):
        files = {"output/frontend/app.css": ".a { color: red }"}
        assert check_javascript(files, None, make_architecture([])) == []


class TestModernSyntax:
    """esprima stops at ES2017; ES2020+ operators browsers run must not read as syntax errors."""

    def test_nullish_coalescing_optional_chaining_and_logical_assignment_are_clean(self):
        files = {"output/frontend/app.js": (
            "export const pick = (x) => x?.a?.[0] ?? x?.f?.() ?? 0;\n"
            "let y = null;\ny ??= 1;\ny ||= 2;\ny &&= 3;\n"
            "const label = `${y?.name ?? 'none'}`;\n"
        )}
        assert check_javascript(files, None, make_architecture([])) == []

    def test_operators_inside_strings_regexes_and_comments_are_left_alone(self):
        files = {"output/frontend/app.js": (
            "const q = 'a ?? b';\nconst r = /x?.y/;\n// c?.d\nconst ok = true ? .5 : 1;\n"
        )}
        assert check_javascript(files, None, make_architecture([])) == []

    def test_urls_are_still_matched_in_a_file_using_them(self):
        files = {"output/frontend/app.js": (
            "const base = window.API_BASE ?? '';\n"
            "fetch('/api/v1/ghosts').then((r) => r?.json());\n"
        )}
        findings = check_javascript(files, None, make_architecture([("GET", "/api/v1/todos")]))
        assert [(f.check, f.line) for f in findings] == [("js_urls", 2)]

    def test_a_real_syntax_error_is_still_reported(self):
        files = {"output/frontend/app.js": "const a = b ?? ;\n"}
        [finding] = check_javascript(files, None, make_architecture([]))
        assert (finding.check, finding.line) == ("js_syntax", 1)


def manifest_of(*paths: str):
    from backend.core.state import CodeManifest, FileManifest
    return CodeManifest(files={p: FileManifest(task_id="t", filepath=p, agent="frontend", purpose="")
                               for p in paths})


class TestJsImports:
    """The browser fetches a relative import specifier as a URL exactly as written."""

    API = "export const get = () => 1;\n"

    def test_an_extensionless_import_is_an_error_naming_the_specifier_to_use(self):
        files = {"output/frontend/js/app.js": "import { get } from './api';\nget();\n",
                 "output/frontend/js/api.js": self.API}
        [f] = check_javascript(files, None, make_architecture([]))
        assert (f.check, f.file, f.line, f.severity) == (
            "js_imports", "output/frontend/js/app.js", 1, FindingSeverity.ERROR)
        assert "'/js/api'" in f.message and "'./api.js'" in f.message

    @pytest.mark.parametrize("app_path,specifier", [
        ("output/frontend/js/app.js", "./api.js"),
        ("output/frontend/js/views/list.js", "../api.js"),
        ("output/frontend/js/app.js", "/js/api.js"),
    ])
    def test_an_import_naming_a_written_file_is_clean(self, app_path, specifier):
        files = {app_path: f"import {{ get }} from '{specifier}';\nget();\n",
                 "output/frontend/js/api.js": self.API}
        assert check_javascript(files, None, make_architecture([])) == []

    def test_an_import_of_a_file_nobody_wrote_or_planned_is_an_error(self):
        files = {"output/frontend/js/app.js": "import { get } from './ghost.js';\nget();\n"}
        [f] = check_javascript(files, manifest_of("output/frontend/js/app.js"), make_architecture([]))
        assert f.check == "js_imports" and "output/frontend/js/ghost.js" in f.message

    def test_a_planned_file_not_yet_written_is_left_to_the_missing_file_check(self):
        files = {"output/frontend/js/app.js": "import { fmt } from './format.js';\nfmt();\n"}
        manifest = manifest_of("output/frontend/js/app.js", "output/frontend/js/format.js")
        assert check_javascript(files, manifest, make_architecture([])) == []

    def test_an_extensionless_import_of_a_planned_file_is_still_an_error(self):
        files = {"output/frontend/js/app.js": "import { fmt } from './format';\nfmt();\n"}
        manifest = manifest_of("output/frontend/js/app.js", "output/frontend/js/format.js")
        [f] = check_javascript(files, manifest, make_architecture([]))
        assert f.check == "js_imports" and "'./format.js'" in f.message

    def test_re_exports_and_side_effect_imports_are_checked(self):
        files = {"output/frontend/js/index.js": (
            "import './polyfill';\nexport { get } from './api';\nexport * from './api.js';\n"),
            "output/frontend/js/api.js": self.API,
            "output/frontend/js/polyfill.js": "window.x = 1;\n"}
        findings = check_javascript(files, None, make_architecture([]))
        assert [(f.check, f.line) for f in findings] == [("js_imports", 1), ("js_imports", 2)]

    def test_bare_and_full_url_specifiers_are_not_checked(self):
        files = {"output/frontend/js/app.js": (
            "import x from 'lodash';\nimport y from 'https://cdn.example.com/y.js';\nx(y);\n")}
        assert check_javascript(files, None, make_architecture([])) == []


class TestUrlExtraction:
    def test_fetch_matching_contract_is_clean(self):
        files = {
            "output/frontend/app.js":
                'fetch("/api/v1/todos").then(r => r.json());\n'
        }
        arch = make_architecture([("GET", "/api/v1/todos")])
        assert check_javascript(files, None, arch) == []

    def test_axios_verb_matching_contract_is_clean(self):
        files = {
            "output/frontend/app.js":
                'axios.post("/api/v1/todos", { text: "x" });\n'
        }
        arch = make_architecture([("POST", "/api/v1/todos")])
        assert check_javascript(files, None, arch) == []

    def test_axios_config_object_matching_contract_is_clean(self):
        files = {
            "output/frontend/app.js":
                'axios({ url: "/api/v1/todos/3", method: "DELETE" });\n'
        }
        arch = make_architecture([("DELETE", "/api/v1/todos/{id}")])
        assert check_javascript(files, None, arch) == []

    def test_unknown_endpoint_is_error(self):
        files = {
            "output/frontend/app.js":
                'fetch("/api/v1/ghosts").then(r => r.json());\n'
        }
        arch = make_architecture([("GET", "/api/v1/todos")])
        findings = check_javascript(files, None, arch)
        assert len(findings) == 1
        f = findings[0]
        assert f.severity == FindingSeverity.ERROR
        assert f.check == "js_urls"
        assert "ghosts" in f.message

    def test_method_mismatch_is_error(self):
        files = {
            "output/frontend/app.js":
                'axios.post("/api/v1/todos", {});\n'
        }
        arch = make_architecture([("GET", "/api/v1/todos")])
        findings = check_javascript(files, None, arch)
        assert len(findings) == 1
        assert findings[0].severity == FindingSeverity.ERROR
        assert findings[0].check == "js_urls"


class TestNoFalsePositives:
    def test_template_param_matches_brace_contract(self):
        files = {
            "output/frontend/app.js":
                'fetch(`/api/v1/todos/${id}/items/${itemId}`).then(r => r.json());\n'
        }
        arch = make_architecture([("GET", "/api/v1/todos/{id}/items/{item_id}")])
        assert check_javascript(files, None, arch) == []

    def test_trailing_slash_and_query_stripped(self):
        files = {
            "output/frontend/app.js":
                'fetch("/api/v1/todos/?full=1").then(r => r.json());\n'
        }
        arch = make_architecture([("GET", "/api/v1/todos")])
        assert check_javascript(files, None, arch) == []

    def test_base_url_concatenation_resolves(self):
        files = {
            "output/frontend/app.js":
                'const BASE = "https://api.example.com";\n'
                'fetch(BASE + "/api/v1/todos").then(r => r.json());\n'
        }
        arch = make_architecture([("GET", "/api/v1/todos")])
        assert check_javascript(files, None, arch) == []

    def test_env_prefix_template_resolves(self):
        files = {
            "output/frontend/app.js":
                'fetch(`${import.meta.env.VITE_API_URL}/api/v1/todos/${id}`).then(r => r.json());\n'
        }
        arch = make_architecture([("GET", "/api/v1/todos/{id}")])
        assert check_javascript(files, None, arch) == []

    def test_full_url_literal_resolves_to_path(self):
        files = {
            "output/frontend/app.js":
                'fetch("https://api.example.com/api/v1/todos").then(r => r.json());\n'
        }
        arch = make_architecture([("GET", "/api/v1/todos")])
        assert check_javascript(files, None, arch) == []

    def test_leading_path_param_template_not_mistaken_for_base_url(self):
        files = {
            "output/frontend/app.js":
                'fetch(`/${userId}/todos`).then(r => r.json());\n'
        }
        arch = make_architecture([("GET", "/{user_id}/todos")])
        assert check_javascript(files, None, arch) == []

    def test_ambiguous_leading_interpolation_still_flags_unknown_endpoint(self):
        files = {
            "output/frontend/app.js":
                'fetch(`${base}/ghosts`).then(r => r.json());\n'
        }
        arch = make_architecture([("GET", "/{id}/todos")])
        findings = check_javascript(files, None, arch)
        assert len(findings) == 1
        assert findings[0].severity == FindingSeverity.ERROR
        assert findings[0].check == "js_urls"

    def test_no_contracts_skips_url_check(self):
        files = {
            "output/frontend/app.js":
                'fetch("/api/v1/anything").then(r => r.json());\n'
        }
        assert check_javascript(files, None, make_architecture([])) == []
        assert check_javascript(files, None, None) == []

    def test_unresolvable_url_skipped_without_finding(self):
        files = {
            "output/frontend/app.js":
                'function go(url) { fetch(url).then(r => r.json()); }\n'
        }
        arch = make_architecture([("GET", "/api/v1/todos")])
        assert check_javascript(files, None, arch) == []


class TestPipelineVerdict:
    def test_js_finding_drives_failed_verdict_through_integration_agent(self, workspace):
        from backend.agents.integration import IntegrationAgent
        from backend.providers.llm.base import BaseLLMProvider

        class _RefusingProvider(BaseLLMProvider):
            """Never repairs — the js_urls error must survive both rounds."""

            @property
            def provider_name(self) -> str:
                return "refuse"

            def complete(self, *args, **kwargs):
                raise RuntimeError("refused")

        state = ProjectState()
        state.generated_code.frontend = {
            "output/frontend/app.js": 'fetch("/api/v1/ghosts").then(r => r.json());\n'
        }
        state.architecture = make_architecture([("GET", "/api/v1/todos")])

        diff = IntegrationAgent(provider=_RefusingProvider(), retries=1, backoff=0.01, workspace=workspace).run(state)

        assert diff["static_checks"]["verdict"] == "failed"
        assert any(
            f["check"] == "js_urls" for f in diff["static_checks"]["findings"]
        )


class TestRunAllChecksIntegration:
    def test_run_all_checks_includes_js_findings(self):
        files = {
            "output/frontend/app.js": "function broken( {}\n",
            "output/backend/api/todo.py": "x = 1\n",
        }
        findings = run_all_checks(files, None, architecture=make_architecture([]))
        assert any(f.check == "js_syntax" for f in findings)

    def test_clean_js_and_backend_zero_findings(self):
        # since ticket #6 the two-way check also requires the backend to
        # implement the contract, so the backend file must register the route
        files = {
            "output/frontend/app.js": 'fetch("/api/v1/todos").then(r => r.json());\n',
            "output/backend/api/todo.py": '@app.get("/api/v1/todos")\ndef f(): ...\n',
        }
        findings = run_all_checks(
            files, None,
            architecture=make_architecture([("GET", "/api/v1/todos")]),
        )
        assert findings == []


def _url_findings(files, contracts=()):
    findings = check_javascript(files, None, make_architecture(list(contracts)))
    return [f for f in findings if f.check == "js_urls"]


class TestRequestHelperScope:
    def test_helper_body_forwarding_its_parameter_is_not_a_direct_call(self):
        files = {
            "output/backend/api/todo.py": '@app.get("/todos")\ndef f(): ...\n',
            "output/frontend/api.js": (
                "async function request(path, options = {}) {\n"
                "  const res = await fetch(`/api${path}`, options);\n"
                "  return res.json();\n"
                "}\n"
                "request('/todos');\n"
            ),
        }
        assert _url_findings(files) == []

    def test_member_call_on_unrelated_receiver_is_not_a_helper_call(self):
        files = {
            "output/backend/api/todo.py": '@app.get("/todos")\ndef f(): ...\n',
            "output/frontend/app.js": (
                "const api = {\n"
                "  get(path) { return fetch(path); },\n"
                "};\n"
                "function request(path) { return fetch(path); }\n"
                "const cache = new Map();\n"
                "cache.get('/not-a-route');\n"
                "client.request('/also-not-a-route');\n"
                "api.get('/todos');\n"
                "request('/todos');\n"
            ),
        }
        assert _url_findings(files) == []

    def test_helper_still_matched_on_its_own_object_and_bare_name(self):
        files = {
            "output/backend/api/todo.py": '@app.get("/todos")\ndef f(): ...\n',
            "output/frontend/app.js": (
                "const api = {\n"
                "  get(path) { return fetch(path); },\n"
                "};\n"
                "function request(path) { return fetch(path); }\n"
                "api.get('/ghosts');\n"
                "request('/phantoms');\n"
            ),
        }
        messages = sorted(f.message for f in _url_findings(files))
        assert len(messages) == 2
        assert "GET /ghosts" in messages[0]
        assert "GET /phantoms" in messages[1]

    def test_class_helper_matched_through_an_instance(self):
        files = {
            "output/backend/api/todo.py": '@app.get("/todos")\ndef f(): ...\n',
            "output/frontend/app.js": (
                "class Client {\n"
                "  request(path) { return fetch(path); }\n"
                "}\n"
                "const client = new Client();\n"
                "client.request('/ghosts');\n"
            ),
        }
        findings = _url_findings(files)
        assert len(findings) == 1
        assert "GET /ghosts" in findings[0].message


def _candidates(js: str) -> list[list[str]]:
    from backend.core.static_checks.js_checker import extract_frontend_calls
    return [call.candidates for call in extract_frontend_calls({"output/frontend/app.js": js})]


class TestBaseUrlConstants:
    def test_template_with_top_level_base_const_resolves_to_full_path(self):
        cands = _candidates("const API_BASE = '/api';\nfetch(`${API_BASE}/todos`);\n")
        assert cands and cands[0][0] == "/api/todos"

    def test_concatenated_parameter_after_slash_is_a_slot(self):
        cands = _candidates(
            "const API_BASE = '/api';\n"
            "function t(id) { return fetch(API_BASE + '/todos/' + id, {method: 'PATCH'}); }\n"
        )
        assert cands and cands[0][0] == "/api/todos/{}"

    def test_unresolved_base_concatenation_keeps_parameter_slot(self):
        cands = _candidates("fetch(window.API_BASE + '/todos/' + id);\n")
        assert cands == [["/todos/{}"]]

    def test_url_const_resolves(self):
        cands = _candidates("const URL = '/api/todos';\nfetch(URL, {method: 'POST'});\n")
        assert cands and cands[0][0] == "/api/todos"

    def test_template_const_built_from_other_const_resolves(self):
        cands = _candidates(
            "const API_BASE = '/api';\nconst TODOS = `${API_BASE}/todos`;\nfetch(TODOS);\n"
        )
        assert cands and cands[0][0] == "/api/todos"

    def test_request_helper_prefix_const_is_applied(self):
        cands = _candidates(
            "const API_BASE = '/api';\n"
            "async function request(path, options = {}) {\n"
            "  return fetch(`${API_BASE}${path}`, options);\n"
            "}\n"
            "request('/todos');\n"
        )
        assert len(cands) == 1 and "/api/todos" in cands[0]

    def test_base_const_calls_match_full_contract_paths(self):
        files = {"output/frontend/app.js": (
            "const API_BASE = '/api';\n"
            "fetch(`${API_BASE}/todos`);\n"
            "fetch(`${API_BASE}/todos`, {method: 'POST'});\n"
            "function t(id) { return fetch(API_BASE + '/todos/' + id, {method: 'PATCH'}); }\n"
        )}
        contracts = [("GET", "/api/todos"), ("POST", "/api/todos"), ("PATCH", "/api/todos/{id}")]
        assert _url_findings(files, contracts) == []

    def test_wrong_path_after_resolved_base_is_still_flagged(self):
        files = {"output/frontend/app.js": "const API_BASE = '/api';\nfetch(`${API_BASE}/ghosts`);\n"}
        findings = _url_findings(files, [("GET", "/api/todos")])
        assert len(findings) == 1
        assert "/api/ghosts" in findings[0].message

    def test_unresolved_base_matches_contract_by_suffix(self):
        files = {"output/frontend/app.js": "fetch(`${window.API_BASE}/todos`);\n"}
        assert _url_findings(files, [("GET", "/api/todos")]) == []

    def test_resolved_base_with_unknown_path_is_skipped(self):
        files = {"output/frontend/app.js": (
            "const API_BASE = '/api';\n"
            "function go(endpoint) { return fetch(API_BASE + endpoint); }\n"
            "function go2(endpoint) { return fetch(`${API_BASE}${endpoint}`); }\n"
        )}
        assert _url_findings(files, [("GET", "/api/todos")]) == []
