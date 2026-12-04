"""
Repair loop tests for the Integration Agent (ticket #7).

Seam: agents.integration.IntegrationAgent.run(state) -> dict, fed a fake
state with deliberately broken code and a scripted fake LLM provider.
External behavior only: verdicts, findings, error mirroring, rounds,
repaired files, and repair token/call metrics.
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from backend.providers.llm.base import BaseLLMProvider, LLMResponse
from backend.core.state import (
    ArchData,
    APIContract,
    CodeManifest,
    FileManifest,
    ProjectState,
    StaticFinding,
    StaticVerdict,
)
from backend.agents.integration import IntegrationAgent


BROKEN_PY = "def broken(:\n    pass\n"
FIXED_PY = "def broken():\n    pass"   # repair writes strip trailing whitespace

# Persisting-but-parseable error: the import name never exists in models.py,
# so every "repair" that echoes the same code keeps failing python_imports
# while still passing the safe-write corruption guard.
BAD_IMPORT = (
    "output/backend/api/todo.py",
    "from db.models import TodoItem\n\nclass TodoList:\n    pass\n",
)
GOOD_IMPORT = (
    "output/backend/api/todo.py",
    "from db.models import User\n\nclass TodoList:\n    pass\n",
)


class FakeRepairProvider(BaseLLMProvider):
    """Scripted provider: returns canned responses in order, records prompts."""

    def __init__(self, responses, tokens_per_call: int = 70):
        self._responses = list(responses)
        self.tokens_per_call = tokens_per_call
        self.calls = 0
        self.prompts: list[tuple[str, str]] = []

    @property
    def provider_name(self) -> str:
        return "fake-repair"

    def complete(
        self,
        system_prompt: str,
        user_message: str,
        model: str = "",
        max_tokens: int = 8192,
        temperature: float = 0.2,
        stream: bool = False,
        chunk_callback=None,
    ) -> LLMResponse:
        self.calls += 1
        self.prompts.append((system_prompt, user_message))
        if not self._responses:
            raise AssertionError("unexpected extra LLM call")
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return LLMResponse(
            text=response,
            input_tokens=self.tokens_per_call // 2,
            output_tokens=self.tokens_per_call // 2,
        )


def repair_reply(filepath: str, code: str) -> str:
    """LLM reply shape the repair loop must parse: a JSON object with 'code'."""
    return json.dumps({"filepath": filepath, "code": code})


def make_state(files: dict[str, str] | None = None) -> ProjectState:
    ps = ProjectState(project_id="t", project_name="t")
    for path, code in (files or {}).items():
        if "/frontend/" in f"/{path}":
            ps.generated_code.frontend[path] = code
        elif "/database/" in f"/{path}":
            ps.generated_code.database[path] = code
        else:
            ps.generated_code.backend[path] = code
    return ps


def make_import_state() -> ProjectState:
    """Project whose todo.py imports a name models.py does not export."""
    return make_state(files={
        "output/backend/api/todo.py": BAD_IMPORT[1],
        "output/backend/db/models.py": "class User:\n    pass\n",
    })


class TestRepairLoop:
    def test_repaired_file_fixed_within_two_rounds(self, workspace):
        ps = make_state(files={"output/backend/main.py": BROKEN_PY})
        provider = FakeRepairProvider([repair_reply("output/backend/main.py", FIXED_PY)])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["rounds"] == 1
        assert checks["repaired_files"] == ["output/backend/main.py"]
        assert not any(
            f["severity"] == "error" and f["file"] == "output/backend/main.py"
            for f in checks["findings"]
        )
        # a repaired file leaves no survivors in the state error list
        assert "errors" not in diff
        # the repaired content replaced the broken one in the generated code
        assert ps.generated_code.backend["output/backend/main.py"] == FIXED_PY
        assert provider.calls == 1

    def test_repair_retry_succeeds_on_second_round(self, workspace):
        ps = make_import_state()
        path, _ = BAD_IMPORT
        # round 1 returns still-broken code, round 2 returns the fix
        provider = FakeRepairProvider([
            repair_reply(path, BAD_IMPORT[1]),
            repair_reply(path, GOOD_IMPORT[1]),
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["rounds"] == 2
        assert checks["repaired_files"] == [path]
        assert provider.calls == 2

    def test_unrepairable_file_stops_after_two_rounds_and_fails(self, workspace):
        ps = make_import_state()
        path, _ = BAD_IMPORT
        # always returns the same broken code — never fixable
        provider = FakeRepairProvider([
            repair_reply(path, BAD_IMPORT[1]),
            repair_reply(path, BAD_IMPORT[1]),
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert checks["rounds"] == 2
        assert checks["repaired_files"] == []
        assert provider.calls == 2, "repair must stop after 2 rounds per file"
        # survivors are logged with file/line/message
        assert diff["errors"], "surviving errors must flow into the error list"
        assert all(e["agent"] == "IntegrationAgent" for e in diff["errors"])
        assert any("python_imports" in e["message"] and "todo.py" in e["message"]
                   for e in diff["errors"])
        # the error finding itself stays in findings
        assert any(
            f["check"] == "python_imports" and f["file"] == path
            for f in checks["findings"]
        )

    def test_multiple_surviving_findings_are_not_duplicated(self, workspace):
        path = "output/backend/api/todo.py"
        ps = make_state(files={
            path: (
                "from db.models import TodoItem\n"
                "from db.models import BoardItem\n"
            ),
            "output/backend/db/models.py": "class User:\n    pass\n",
        })
        provider = FakeRepairProvider([
            repair_reply(path, ps.generated_code.backend[path]),
            repair_reply(path, ps.generated_code.backend[path]),
        ])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        survivors = [
            f for f in diff["static_checks"]["findings"]
            if f["file"] == path and f["severity"] == "error"
        ]
        assert len(survivors) == 2
        assert {f["line"] for f in survivors} == {1, 2}

    def test_final_check_refreshes_cross_file_survivors(self, workspace):
        api_path = "output/backend/api/todo.py"
        model_path = "output/backend/db/models.py"
        api_code = "from db.models import TodoItem\n"
        ps = make_state(files={
            api_path: api_code,
            model_path: BROKEN_PY,
        })
        add_manifest(ps, api_path, exports=[])
        add_manifest(ps, model_path, exports=["TodoItem"])
        provider = FakeRepairProvider([
            # The API file cannot become clean while its dependency is broken.
            repair_reply(api_path, api_code),
            repair_reply(api_path, api_code),
            # Repairing the model later also resolves the API file's survivor.
            repair_reply(model_path, "class TodoItem:\n    pass\n"),
        ])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert diff["static_checks"]["verdict"] == StaticVerdict.REPAIRED.value
        assert diff["static_checks"]["findings"] == []
        assert diff["static_checks"]["repaired_files"] == [model_path]
        assert diff["static_checks"]["rounds"] == 3
        assert "errors" not in diff

    def test_final_error_removes_file_from_repaired_files(self, workspace):
        api_path = "output/backend/api/todo.py"
        model_path = "output/backend/db/models.py"
        ps = make_state(files={
            api_path: BROKEN_PY,
            model_path: (
                "from db.phantom import Missing\n"
                "class Thing:\n"
                "    pass\n"
            ),
        })
        add_manifest(ps, api_path, exports=[])
        add_manifest(ps, model_path, exports=["Thing"])
        provider = FakeRepairProvider([
            # The API is clean at this point because models.py exports Thing.
            repair_reply(api_path, "from db.models import Thing\n"),
            # Fixing models.py removes Thing and makes the API fail again.
            repair_reply(model_path, "class Other:\n    pass\n"),
        ])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert diff["static_checks"]["verdict"] == StaticVerdict.FAILED.value
        assert diff["static_checks"]["repaired_files"] == [model_path]
        assert any(
            f["file"] == api_path and f["check"] == "python_imports"
            for f in diff["static_checks"]["findings"]
        )

    def test_manifest_owner_removes_stale_non_owner_bucket_copy(self, workspace):
        path = "output/shared/module.py"
        ps = make_state(files={path: BROKEN_PY})
        add_manifest(ps, path, exports=["broken"], agent="database")
        provider = FakeRepairProvider([repair_reply(path, FIXED_PY)])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert diff["static_checks"]["verdict"] == StaticVerdict.REPAIRED.value
        assert path not in ps.generated_code.backend
        assert ps.generated_code.database[path] == FIXED_PY

    def test_broken_html_asset_link_is_repaired_into_the_frontend_owner(self, workspace):
        index = "output/frontend/index.html"
        broken = '<html><head><link rel="stylesheet" href="/static/style.css"></head></html>'
        fixed = '<html><head><link rel="stylesheet" href="style.css"></head></html>'
        ps = make_state(files={index: broken, "output/frontend/style.css": "body { margin: 0; }"})
        add_manifest(ps, index, exports=[], agent="frontend")
        provider = FakeRepairProvider([repair_reply(index, fixed)])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["repaired_files"] == [index]
        assert "/static/style.css" in provider.prompts[0][1]
        assert ps.generated_code.frontend[index] == fixed

    def test_final_check_crash_is_always_reported(self, monkeypatch, workspace):
        calls = 0

        def checker(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return [StaticFinding(
                    file="",
                    check="static_checks",
                    severity="error",
                    message="initial failure",
                )]
            raise RuntimeError("final validation exploded")

        monkeypatch.setattr("backend.agents.integration.run_all_checks", checker)
        diff = IntegrationAgent(provider=FakeRepairProvider([]), retries=1, workspace=workspace).run(
            make_state()
        )

        assert diff["static_checks"]["verdict"] == StaticVerdict.FAILED.value
        assert any(
            "Final static checks failed: final validation exploded" in f["message"]
            for f in diff["static_checks"]["findings"]
        )

    def test_warning_only_findings_never_trigger_repair(self, monkeypatch, workspace):
        """Findings below error severity must not consume repair rounds."""
        def checker(*args, **kwargs):
            return [StaticFinding(
                file="output/backend/api/todo.py",
                check="sql_columns",
                severity="warn",
                line=1,
                message="synthetic warning",
            )]

        monkeypatch.setattr("backend.agents.integration.run_all_checks", checker)
        ps = make_state(files={"output/backend/api/todo.py": "x = 1\n"})
        provider = FakeRepairProvider([])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert diff["static_checks"]["verdict"] == StaticVerdict.PASS.value
        assert diff["static_checks"]["rounds"] == 0
        assert diff["static_checks"]["repaired_files"] == []
        assert provider.calls == 0, "warn-only findings must not call the LLM"

    def test_undeclared_dependency_triggers_repair(self, workspace):
        # third_party is now an error: the importing file is repaired
        ps = make_state(files={
            "output/backend/api/todo.py": "import requests\n\nr = requests\n",
            "output/requirements.txt": "fastapi==0.110.0\n",
        })
        provider = FakeRepairProvider([
            repair_reply("output/backend/api/todo.py", "x = 1\n")
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["repaired_files"] == ["output/backend/api/todo.py"]
        assert provider.calls == 1
        assert not any(f["check"] == "third_party" for f in checks["findings"])

    def test_missing_contract_routes_are_repaired_into_target_file(self, workspace):
        # route errors attribute to the manifest-planned entry file and the
        # repair round writes the missing route into it
        ps = make_state(files={
            "output/backend/main.py": (
                "from fastapi import FastAPI\n\napp = FastAPI()\n\n"
                '@app.get("/health")\ndef health(): ...\n'
            ),
        })
        add_manifest(ps, "output/backend/main.py", exports=["app"], written=True)
        ps.architecture = ArchData(api_contracts=[
            APIContract(method="GET", path="/health", description="health"),
            APIContract(method="POST", path="/api/v1/todos", description="create todo"),
        ])
        fixed = (
            "from fastapi import FastAPI\n\napp = FastAPI()\n\n"
            '@app.get("/health")\ndef health(): ...\n\n'
            '@app.post("/api/v1/todos")\ndef create_todo(): ...\n'
        )
        provider = FakeRepairProvider([repair_reply("output/backend/main.py", fixed)])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["repaired_files"] == ["output/backend/main.py"]
        assert provider.calls == 1
        assert not any(f["check"] == "backend_routes" for f in checks["findings"])

    def test_route_error_without_planned_route_file_fails_without_repair(self, workspace):
        # no backend .py in the manifest → the gap cannot be attributed to any
        # file, so it fails honestly instead of guessing a repair target
        ps = make_state(files={
            "output/backend/main.py": (
                "from fastapi import FastAPI\n\napp = FastAPI()\n\n"
                '@app.get("/health")\ndef health(): ...\n'
            ),
        })
        ps.architecture = ArchData(api_contracts=[
            APIContract(method="POST", path="/api/v1/todos", description="create todo"),
        ])
        provider = FakeRepairProvider([])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert checks["rounds"] == 0
        assert provider.calls == 0, "file-less findings cannot be repaired"
        assert any(
            f["check"] == "backend_routes" and f["file"] == ""
            for f in checks["findings"]
        )
        assert "errors" in diff

    def test_repair_llm_usage_counts_in_shared_metrics(self, workspace):
        ps = make_state(files={"output/backend/main.py": BROKEN_PY})
        provider = FakeRepairProvider(
            [repair_reply("output/backend/main.py", FIXED_PY)], tokens_per_call=120
        )
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert diff["metrics"]["total_llm_calls"] == 1
        assert diff["metrics"]["total_tokens_used"] == 120

    def test_unusable_reply_still_consumes_full_round_allowance(self, workspace):
        ps = make_state(files={"output/backend/main.py": BROKEN_PY})
        # both replies are unusable (empty code) — the file still gets 2 rounds
        provider = FakeRepairProvider([
            repair_reply("output/backend/main.py", ""),
            repair_reply("output/backend/main.py", ""),
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert checks["rounds"] == 2
        assert checks["repaired_files"] == []
        assert provider.calls == 2

    def test_corruption_refused_write_consumes_a_round(self, workspace):
        ps = make_state(files={"output/backend/main.py": BROKEN_PY})
        # every reply re-pastes the unparseable file — the safe-write guard
        # refuses both writes, each refusal costs one round
        provider = FakeRepairProvider([
            repair_reply("output/backend/main.py", BROKEN_PY),
            repair_reply("output/backend/main.py", BROKEN_PY),
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert checks["rounds"] == 2
        # the broken original content is untouched in the bucket
        assert ps.generated_code.backend["output/backend/main.py"] == BROKEN_PY


JS_BAD = (
    "async function load() {\n"
    "  const res = await fetch('/api/v1/nope');\n"
    "  return res.json();\n"
    "}\n"
)
JS_GOOD = (
    "async function load() {\n"
    "  const res = await fetch('/api/v1/boards');\n"
    "  return res.json();\n"
    "}\n"
)


def add_manifest(
    ps: ProjectState,
    path: str,
    exports: list[str],
    written: bool = False,
    contract: dict[str, dict[str, str]] | None = None,
    agent: str = "backend",
) -> None:
    ps.code_manifest.files[path] = FileManifest(
        agent=agent,
        task_id=f"task-{path}",
        filepath=path,
        purpose="synthetic",
        exports=exports,
        contract=contract or {},
        written=written,
    )


class TestRepairPromptAndTargets:
    def test_prompt_holds_content_findings_and_api_contract(self, workspace):
        path = "output/frontend/js/app.js"
        ps = make_state(files={path: JS_BAD})
        ps.architecture = ArchData(api_contracts=[
            APIContract(method="GET", path="/api/v1/boards", description="list boards",
                        response_body={"name": "str"}),
        ])
        provider = FakeRepairProvider([repair_reply(path, JS_GOOD)])
        IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert provider.calls == 1
        _, user = provider.prompts[0]
        assert path in user
        assert "fetch('/api/v1/nope')" in user, "the failing file content must be in the prompt"
        assert "[js_urls] line 2" in user, "findings must appear with line numbers"
        assert "GET /api/v1/boards" in user, "HTTP findings get the API contract excerpt"
        assert "name: str" in user, "contract request/response fields are included"

    def test_prompt_holds_manifest_field_contract(self, workspace):
        path = "output/backend/api/query.py"
        ps = make_state(files={
            path: "QUERY = 'SELECT id FROM todos'\n",
            "output/database/schema.sql": "CREATE TABLE users (id INTEGER, name TEXT);\n",
            "output/database/models.py": "class User:\n    id: int\n    name: str\n",
        })
        ps.architecture = ArchData(tech_stack={"database": "PostgreSQL"})
        add_manifest(ps, path, exports=["QUERY"])
        add_manifest(
            ps,
            "output/database/models.py",
            exports=["User"],
            contract={"User": {"id": "int", "name": "str"}},
            agent="database",
        )
        provider = FakeRepairProvider([
            repair_reply(path, "QUERY = 'SELECT id FROM users'\n")
        ])
        IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        _, user = provider.prompts[0]
        assert "[sql_tables] line 1" in user
        assert "SCHEMA FIELD CONTRACT" in user
        assert "`User` fields: id: int, name: str" in user

    def test_missing_written_file_is_regenerated(self, workspace):
        # Deliberately use no conventional layer segment: placement must come
        # from the manifest owner, not path inference.
        path = "output/shared/models.py"
        ps = make_state(files={})
        add_manifest(
            ps, path, exports=["TodoItem"], written=True, agent="database"
        )
        # regenerated with the owner's coding prompt, so the reply is the owner's schema
        provider = FakeRepairProvider([
            json.dumps({"migration_code": "class TodoItem:\n    name: str\n"})
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["repaired_files"] == [path]
        assert not any(f["check"] == "manifest_written" for f in checks["findings"])
        assert "errors" not in diff
        # regenerated content landed in the owning bucket
        assert ps.generated_code.database[path] == "class TodoItem:\n    name: str"

    def test_regeneration_request_shows_files_that_use_the_missing_file(self, workspace):
        # The router was written against an earlier, refused schemas.py: the
        # regenerated file must see how the router uses it, or fields drift.
        router = "output/backend/routers/todos.py"
        router_code = (
            "from schemas import TodoCreate\n\n\n"
            "def create(payload: TodoCreate):\n    return payload.completed\n"
        )
        ps = make_state(files={router: router_code})
        add_manifest(ps, router, exports=["create"], written=True)
        add_manifest(ps, "output/backend/schemas.py", exports=["TodoCreate"], written=True)
        add_manifest(ps, "output/backend/unrelated.py", exports=["x"], written=True)
        provider = FakeRepairProvider([
            json.dumps({"code": "class TodoCreate:\n    title: str\n    completed: bool\n"}),
            json.dumps({"code": "x = 1\n"}),
        ])
        IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        # missing files regenerate in Code Manifest order: schemas.py, then unrelated.py
        schemas_request, unrelated_request = (u for _, u in provider.prompts[:2])
        assert f"### {router}" in schemas_request
        assert "payload.completed" in schemas_request
        assert "Existing files that already use this file" not in unrelated_request


class TestPersistenceRepair:
    """In-memory/bypass findings flow through the same repair loop (ticket #15)."""

    PATH = "output/backend/services/todo.py"
    IN_MEMORY = "todos = []\n\n\ndef add(item):\n    todos.append(item)\n"
    PERSISTED = (
        "from db.session import SessionLocal\n\n\n"
        "def add(item):\n    db = SessionLocal()\n    db.add(item)\n    db.commit()\n"
    )

    def _state(self) -> ProjectState:
        from backend.core.state import build_persistence_contract

        ps = make_state(files={self.PATH: self.IN_MEMORY})
        ps.code_manifest = CodeManifest(files={self.PATH: FileManifest(
            agent="backend", task_id="be-1", filepath=self.PATH, purpose="todo service",
            exports=["add"], written=True)})
        ps.architecture = ArchData(persistence_contract=build_persistence_contract("SQLite 3"))
        return ps

    def test_in_memory_file_is_repaired_with_the_persistence_contract_in_the_prompt(self, workspace):
        from backend.core.state import render_persistence_contract

        ps = self._state()
        provider = FakeRepairProvider([repair_reply(self.PATH, self.PERSISTED)])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        _, prompt = provider.prompts[0]
        assert "[in_memory_state] line 1" in prompt
        assert render_persistence_contract(ps.architecture.persistence_contract) in prompt
        assert diff["static_checks"]["verdict"] == StaticVerdict.REPAIRED.value
        assert diff["static_checks"]["repaired_files"] == [self.PATH]

    def test_unrepaired_in_memory_state_survives_as_error_after_two_rounds(self, workspace):
        ps = self._state()
        provider = FakeRepairProvider([repair_reply(self.PATH, self.IN_MEMORY)] * 2)
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert provider.calls == 2
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert [(f["file"], f["check"], f["severity"]) for f in checks["findings"]] == [
            (self.PATH, "in_memory_state", "error")
        ]


class TestMissingFileRecovery:
    """Planned files that were never written are regenerated with the owner's coding prompt (#39)."""

    MODELS = "output/backend/db/models.py"
    ROUTER = "output/backend/routers/todos.py"
    ROUTER_CODE = "from db.models import TodoItem\n\n\ndef new_item(name: str) -> TodoItem:\n    return TodoItem(name)\n"
    TRUNCATED = "class TodoItem(:\n    name: str\n"
    GOOD = "class TodoItem:\n    name: str\n"

    def _state(self) -> ProjectState:
        ps = make_state(files={self.ROUTER: self.ROUTER_CODE})
        add_manifest(ps, self.MODELS, exports=["TodoItem"])
        add_manifest(ps, self.ROUTER, exports=["new_item"], written=True)
        ps.code_manifest.files[self.ROUTER].imports_from = {self.MODELS: ["TodoItem"]}
        return ps

    @staticmethod
    def coding_reply(code: str) -> str:
        return json.dumps({"code": code, "classes": [], "functions": []})

    def test_refused_file_is_regenerated_and_run_ends_repaired(self, workspace):
        ps = self._state()
        provider = FakeRepairProvider([
            self.coding_reply(self.TRUNCATED),   # refused by the safe-write guard
            self.coding_reply(self.GOOD),
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["rounds"] == 2
        assert self.MODELS in checks["repaired_files"]
        assert not any(f["severity"] == "error" for f in checks["findings"])
        assert provider.calls == 2
        # the file is on disk, and the importer was never edited
        on_disk = workspace.abs_path(self.MODELS).read_text(encoding="utf-8")
        assert on_disk.strip() == self.GOOD.strip()
        assert ps.generated_code.backend[self.ROUTER] == self.ROUTER_CODE
        assert ps.code_manifest.files[self.MODELS].written
        # both attempts used the owner's coding prompt; the retry carries the refusal reason
        first, second = (user for _, user in provider.prompts)
        assert first.startswith("<<<coding-request>>>\nfile: " + self.MODELS)
        assert "Integration Agent's static checks" not in first
        assert "does not parse as Python" in second
        # the refusal is cleared once written
        assert ps.write_refusals == {}

    def test_a_file_regenerated_then_repaired_is_listed_once(self, workspace):
        ps = self._state()
        provider = FakeRepairProvider([
            self.coding_reply("from db.missing import Thing\n\n\n" + self.GOOD),  # regenerated, bad import
            repair_reply(self.MODELS, self.GOOD),
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert provider.calls == 2
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["repaired_files"] == [self.MODELS]

    def test_file_refused_twice_fails_naming_file_and_owner(self, workspace):
        ps = self._state()
        provider = FakeRepairProvider([
            self.coding_reply(self.TRUNCATED),
            self.coding_reply(self.TRUNCATED),
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert checks["rounds"] == 2
        assert provider.calls == 2, "the importer must not be repaired around the missing file"
        assert ps.generated_code.backend[self.ROUTER] == self.ROUTER_CODE
        assert any(
            self.MODELS in e["message"] and "backend" in e["message"]
            for e in diff["errors"]
        )
        assert self.MODELS in ps.write_refusals

    def test_importer_of_a_missing_file_still_gets_its_other_errors_repaired(self, workspace):
        ps = self._state()
        broken = "from db.models import TodoItem\nfrom db.ghost import Phantom\n"
        fixed = "from db.models import TodoItem\n"
        ps.generated_code.backend[self.ROUTER] = broken
        provider = FakeRepairProvider([
            self.coding_reply(self.TRUNCATED),
            self.coding_reply(self.TRUNCATED),
            repair_reply(self.ROUTER, fixed),
        ])
        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert provider.calls == 3, "the importer's own error is repaired"
        repair_prompt = provider.prompts[2][1]
        assert "db.ghost" in repair_prompt
        # the missing module's import finding is never sent: repair must keep the dependency
        assert "'db.models'" not in repair_prompt.split("## Current file content")[0]
        assert ps.generated_code.backend[self.ROUTER] == fixed.strip()
        assert diff["static_checks"]["rounds"] == 3
        assert diff["static_checks"]["verdict"] == StaticVerdict.FAILED.value

    def test_missing_file_without_a_coding_profile_says_so(self, workspace):
        ps = self._state()
        ps.code_manifest.files[self.MODELS].agent = "mystery"
        diff = IntegrationAgent(provider=FakeRepairProvider([]), retries=1, workspace=workspace).run(ps)

        messages = [f["message"] for f in diff["static_checks"]["findings"] if f["check"] == "missing_file"]
        assert len(messages) == 1
        assert "no coding profile" in messages[0]
        assert "attempt" not in messages[0]
        assert diff["static_checks"]["rounds"] == 0


#: A quote present in every import fixture below, so dismissals carry valid evidence.
IMPORT_EVIDENCE = "from db.models import TodoItem"


def false_positive_reply(
    filepath: str,
    reasons: dict[int, str],
    code: str | None = None,
    evidence: str = IMPORT_EVIDENCE,
) -> str:
    """Repair reply declaring numbered findings false positives, optionally with code."""
    reply: dict = {
        "filepath": filepath,
        "false_positives": [
            {"finding": n, "reason": r, "evidence": evidence} for n, r in reasons.items()
        ],
    }
    if code is not None:
        reply["code"] = code
    return json.dumps(reply)


class TestFalsePositiveRepairReply:
    """A repair reply may dismiss a finding as a false positive instead of changing the code."""

    REASON = "TodoItem is re-exported at runtime; the checker cannot see it"

    def test_false_positive_leaves_the_file_unchanged_and_is_recorded_as_dismissed(self, workspace):
        ps = make_import_state()
        path, original = BAD_IMPORT
        provider = FakeRepairProvider([false_positive_reply(path, {1: self.REASON})])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert provider.calls == 1
        assert ps.generated_code.backend[path] == original, "a dismissed finding changes no code"
        assert not os.path.exists(workspace.abs_path(path)), "nothing is written"
        assert checks["repaired_files"] == [], "a dismissal is not a repair"
        assert checks["verdict"] == StaticVerdict.PASS.value
        assert not any(f["severity"] == "error" for f in checks["findings"])
        assert "errors" not in diff
        assert len(checks["dismissed"]) == 1
        dismissed = checks["dismissed"][0]
        assert dismissed["reason"] == self.REASON
        assert dismissed["finding"]["file"] == path
        assert dismissed["finding"]["check"] == "python_imports"
        assert "TodoItem" in dismissed["finding"]["message"]

    def test_whole_reply_false_positive_dismisses_nothing(self, workspace):
        # A whole-file declaration names no finding and quotes no evidence.
        ps = make_import_state()
        path, original = BAD_IMPORT
        whole = json.dumps({"filepath": path, "false_positive": True, "reason": self.REASON})
        provider = FakeRepairProvider([whole, whole])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert ps.generated_code.backend[path] == original
        assert checks["repaired_files"] == []
        assert checks["dismissed"] == []
        assert checks["verdict"] == StaticVerdict.FAILED.value

    def test_false_positive_without_reason_is_not_dismissed(self, workspace):
        ps = make_import_state()
        path, _ = BAD_IMPORT
        provider = FakeRepairProvider([
            false_positive_reply(path, {1: ""}),
            false_positive_reply(path, {1: "  "}),
        ])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert checks["dismissed"] == []
        assert provider.calls == 2

    def test_one_finding_dismissed_and_another_repaired(self, workspace):
        path = "output/backend/api/todo.py"
        ps = make_state(files={
            path: "from db.models import TodoItem\nfrom db.models import BoardItem\n",
            "output/backend/db/models.py": "class User:\n    pass\n",
        })
        provider = FakeRepairProvider([
            false_positive_reply(path, {1: self.REASON}, code="from db.models import TodoItem\n"),
        ])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert provider.calls == 1
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["repaired_files"] == [path]
        assert [d["finding"]["line"] for d in checks["dismissed"]] == [1]
        assert not any(f["severity"] == "error" for f in checks["findings"])

    def test_dismissed_findings_reach_the_run_summary_and_report(self, workspace, tmp_path):
        from backend.agents.utils import format_static_checks_summary, write_run_summary, write_static_checks_report

        ps = make_import_state()
        path, _ = BAD_IMPORT
        provider = FakeRepairProvider([false_positive_reply(path, {1: self.REASON})])
        IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        write_static_checks_report(ps, workspace=workspace)
        write_run_summary(ps, workspace=workspace)
        summary = json.loads((tmp_path / "output" / "run_summary.json").read_text())
        report = json.loads((tmp_path / "output" / "static_checks_report.json").read_text())

        for checks in (summary["static_checks"], report):
            assert checks["dismissed"][0]["reason"] == self.REASON
            assert checks["dismissed"][0]["finding"]["file"] == path
        assert summary["static_checks"]["dismissed_count"] == 1
        assert report["counts"]["dismissed"] == 1
        assert "dismissed: 1" in format_static_checks_summary(ps)


class TestDismissalIdentity:
    """A dismissal covers exactly the findings it names, not look-alikes."""

    REASON = "TodoItem is re-exported at runtime; the checker cannot see it"
    PATH = "output/backend/api/todo.py"
    TWIN_IMPORTS = "from db.models import TodoItem\nx = 1\nfrom db.models import TodoItem\n"

    def _twin_state(self) -> ProjectState:
        return make_state(files={
            self.PATH: self.TWIN_IMPORTS,
            "output/backend/db/models.py": "class User:\n    pass\n",
        })

    def test_all_errors_dismissed_passes_and_run_completes(self, workspace):
        from backend.core.state import ProjectStatus, final_status

        ps = make_import_state()
        path, _ = BAD_IMPORT
        provider = FakeRepairProvider([false_positive_reply(path, {1: self.REASON})])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        verdict = diff["static_checks"]["verdict"]
        assert verdict == StaticVerdict.PASS.value
        assert final_status(verdict) == ProjectStatus.COMPLETED

    def test_same_message_on_another_line_stays_open(self, workspace):
        ps = self._twin_state()
        provider = FakeRepairProvider([
            false_positive_reply(self.PATH, {1: self.REASON}),
            json.dumps({"filepath": self.PATH}),
        ])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert provider.calls == 2, "the undismissed twin is retried"
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert [d["finding"]["line"] for d in checks["dismissed"]] == [1]
        open_lines = [f["line"] for f in checks["findings"] if f["severity"] == "error"]
        assert open_lines == [3]

    def test_rewritten_file_dismisses_at_most_as_many_as_were_dismissed(self, workspace):
        ps = self._twin_state()
        moved = "x = 1\nfrom db.models import TodoItem\nfrom db.models import TodoItem\n"
        provider = FakeRepairProvider([
            false_positive_reply(self.PATH, {1: self.REASON}, code=moved),
            json.dumps({"filepath": self.PATH}),
        ])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert provider.calls == 2
        assert checks["verdict"] == StaticVerdict.FAILED.value
        assert len(checks["dismissed"]) == 1
        errors = [f for f in checks["findings"] if f["severity"] == "error"]
        assert len(errors) == 1, "one of the two look-alike findings stays open"

    def test_dismissal_only_reply_consumes_a_round_and_retries_the_rest(self, workspace):
        path = self.PATH
        ps = make_state(files={
            path: "from db.models import TodoItem\nfrom db.models import BoardItem\n",
            "output/backend/db/models.py": "class User:\n    pass\n",
        })
        provider = FakeRepairProvider([
            false_positive_reply(path, {1: self.REASON}),
            repair_reply(path, "from db.models import TodoItem\nfrom db.models import User\n"),
        ])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert provider.calls == 2
        assert checks["rounds"] == 2
        retry_findings = provider.prompts[1][1].split("## Findings")[1]
        assert "BoardItem" in retry_findings
        assert "'TodoItem'" not in retry_findings, "the dismissed finding is not retried"
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["repaired_files"] == [path]
        assert not any(f["severity"] == "error" for f in checks["findings"])

    def test_dismissal_of_a_finding_the_rewrite_removed_is_dropped(self, workspace):
        path = self.PATH
        ps = make_state(files={
            path: "from db.models import TodoItem\nfrom db.models import BoardItem\n",
            "output/backend/db/models.py": "class User:\n    pass\n",
        })
        provider = FakeRepairProvider([
            false_positive_reply(path, {1: self.REASON}, code="from db.models import User\n"),
        ])

        diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        checks = diff["static_checks"]
        assert checks["verdict"] == StaticVerdict.REPAIRED.value
        assert checks["dismissed"] == [], "the rewrite removed the finding; nothing was dismissed"

    def test_whole_file_false_positive_logs_its_rejection(self, workspace, caplog):
        ps = self._twin_state()
        whole = json.dumps({"filepath": self.PATH, "false_positive": True, "reason": self.REASON})
        provider = FakeRepairProvider([whole, whole])

        with caplog.at_level("WARNING", logger="backend.agents.integration"):
            diff = IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        assert diff["static_checks"]["dismissed"] == []
        assert any(
            r.levelname == "WARNING" and self.PATH in r.getMessage() and "rejected" in r.getMessage()
            for r in caplog.records
        )


class TestRepairPromptBans:
    def test_repair_prompt_offers_false_positive_and_bans_workarounds(self, workspace):
        ps = make_import_state()
        path, _ = BAD_IMPORT
        provider = FakeRepairProvider([repair_reply(path, GOOD_IMPORT[1])])
        IntegrationAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        system, user = provider.prompts[0]
        prompt = (system + "\n" + user).lower()
        assert "false_positives" in prompt, "the reply format offers a false-positive answer"
        assert "1. [python_imports] line 1" in user, "findings are numbered for dismissal"
        assert "guess" in prompt and "method name" in prompt
        assert "at runtime" in prompt and "identifier" in prompt
        assert "broad exception" in prompt
