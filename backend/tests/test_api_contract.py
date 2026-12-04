"""
The API contract: each route's success status, its error cases and whether the
frontend uses it, plus the GET /health route the pipeline guarantees.
"""
import json

import pytest
from pydantic import ValidationError

from backend.agents.architecture import ArchitectureAgent
from backend.agents.backend import BackendAgent
from backend.agents.schemas.architecture import APIContractsSchema
from backend.core.state import APIContract, ArchData, FileManifest, ProjectState, SRSData, Task
from backend.providers.llm.base import BaseLLMProvider, LLMResponse
from backend.providers.llm.scripted import ScriptedLLMProvider

GET_TODO = {
    "method": "GET", "path": "/todos/{todo_id}", "auth_required": False,
    "description": "Get one todo", "owner_component": "TodoService",
    "request_body": {}, "response_body": {"id": "int", "title": "str"},
    "success_status": 200,
    "errors": [{"status": 404, "condition": "no todo has that id"}],
    "used_by_frontend": True,
}
HEALTH = {
    "method": "GET", "path": "/health", "auth_required": False,
    "description": "Health check", "request_body": {}, "response_body": {"status": "str"},
    "success_status": 200, "errors": [], "used_by_frontend": False,
}


# ── Schema ───────────────────────────────────────────────────────────────────

def test_contract_carries_success_status_errors_and_frontend_use():
    contract = APIContract(
        method="POST", path="/todos", success_status=201,
        errors=[{"status": 422, "condition": "the title is blank"}],
        used_by_frontend=True,
    )

    assert contract.success_status == 201
    assert contract.errors[0].status == 422
    assert contract.errors[0].condition == "the title is blank"
    assert contract.used_by_frontend is True


def test_contract_defaults_to_200_with_no_errors_and_no_frontend_use():
    contract = APIContract(method="GET", path="/todos")

    assert (contract.success_status, contract.errors, contract.used_by_frontend) == (200, [], False)


@pytest.mark.parametrize("status", [99, 600, 404])
def test_success_status_must_be_a_success_code(status):
    with pytest.raises(ValidationError):
        APIContract(method="GET", path="/todos", success_status=status)


@pytest.mark.parametrize("error", [{"status": 200, "condition": "ok"}, {"status": 404, "condition": "  "}])
def test_an_error_case_needs_an_error_status_and_a_condition(error):
    with pytest.raises(ValidationError):
        APIContract(method="GET", path="/todos", errors=[error])


def test_architecture_schema_validates_the_new_fields():
    parsed = APIContractsSchema.model_validate({"api_contracts": [GET_TODO]})
    assert parsed.api_contracts[0].errors[0]["status"] == 404

    # Lenient: a bad field must not fail the whole sub-call; the architect sanitises it.
    bad = dict(GET_TODO, success_status=301, errors=[{"status": "not a status", "condition": "x"}])
    assert len(APIContractsSchema.model_validate({"api_contracts": [bad]}).api_contracts) == 1


# ── Architecture step ────────────────────────────────────────────────────────

class ContractsLLM(BaseLLMProvider):
    """Answers every architecture sub-call with the same body; records system prompts."""

    def __init__(self, contracts: list[dict]):
        self.body = {
            "tech_stack": {}, "system_components": ["TodoService"], "security_requirements": [],
            "database_schema_overview": "todos", "entities": [], "api_contracts": contracts,
        }
        self.system_prompts: list[str] = []

    @property
    def provider_name(self) -> str:
        return "mock-contracts"

    def complete(self, system_prompt, user_message, model, max_tokens=8192, temperature=0.2, **kwargs):
        self.system_prompts.append(system_prompt)
        return LLMResponse(text=json.dumps(self.body), model="mock", provider=self.provider_name)


def _architect(contracts: list[dict]) -> tuple[ArchData, list[str]]:
    state = ProjectState(project_id="contract-run", project_name="Contract Run")
    state.requirements = SRSData(raw_prompt="A todo app.", functional_requirements=["Manage todos"])
    llm = ContractsLLM(contracts)
    diff = ArchitectureAgent(provider=llm).run(state)
    return ArchData(**diff["architecture"]), llm.system_prompts


def test_architecture_keeps_each_routes_status_errors_and_frontend_use():
    arch, _ = _architect([GET_TODO, HEALTH])

    todo = next(c for c in arch.api_contracts if c.path == "/todos/{todo_id}")
    assert todo.success_status == 200
    assert [(e.status, e.condition) for e in todo.errors] == [(404, "no todo has that id")]
    assert todo.used_by_frontend is True


def test_contract_without_health_gets_get_health_added():
    arch, _ = _architect([GET_TODO])

    routes = [(c.method, c.path) for c in arch.api_contracts]
    assert routes == [("GET", "/todos/{todo_id}"), ("GET", "/health")]
    health = arch.api_contracts[-1]
    assert health.success_status == 200
    assert health.auth_required is False
    assert health.used_by_frontend is False


def test_contract_with_health_is_unchanged():
    arch, _ = _architect([HEALTH, GET_TODO])

    assert [(c.method, c.path) for c in arch.api_contracts] == [("GET", "/health"), ("GET", "/todos/{todo_id}")]
    assert arch.api_contracts[0].description == "Health check"


def test_no_contracts_get_no_health_route_so_the_failure_stays_visible():
    arch, _ = _architect([])

    assert arch.api_contracts == []


def test_bad_success_status_and_error_case_are_sanitised_not_fatal():
    reply = dict(GET_TODO, success_status=301, errors=[
        {"status": 200, "condition": "it worked"},
        {"status": 404, "condition": "no todo has that id"},
    ])

    arch, _ = _architect([reply, HEALTH])

    todo = next(c for c in arch.api_contracts if c.path == "/todos/{todo_id}")
    assert todo.success_status == 200
    assert [(e.status, e.condition) for e in todo.errors] == [(404, "no todo has that id")]
    assert [(c.method, c.path) for c in arch.api_contracts] == [("GET", "/todos/{todo_id}"), ("GET", "/health")]


@pytest.mark.parametrize("raw, expected", [
    (True, True), ("true", True), ("TRUE", True), ("1", True), ("Yes", True),
    (False, False), ("false", False), ("False", False), ("0", False), ("no", False), (None, False),
])
def test_used_by_frontend_reads_strings_by_meaning(raw, expected):
    arch, _ = _architect([dict(GET_TODO, used_by_frontend=raw)])

    todo = next(c for c in arch.api_contracts if c.path == "/todos/{todo_id}")
    assert todo.used_by_frontend is expected


def test_contracts_prompt_asks_for_the_new_fields_and_forbids_a_static_asset_route():
    _, prompts = _architect([GET_TODO])

    contracts_prompt = next(p for p in prompts if "api_contracts" in p)
    for field in ("success_status", "errors", "used_by_frontend"):
        assert field in contracts_prompt
    assert "/static" in contracts_prompt


# ── Backend prompt ───────────────────────────────────────────────────────────

ROUTES_FILE = "output/backend/app/api/routes/todo.py"


def test_backend_request_carries_each_routes_success_status_and_error_cases(workspace):
    state = ProjectState(project_id="backend-contract", project_name="Backend Contract")
    state.architecture = ArchData(
        tech_stack={"backend": "FastAPI (Python 3.12)", "database": "SQLite 3"},
        api_contracts=[
            APIContract(method="POST", path="/todos", description="Create a todo", success_status=201,
                        errors=[{"status": 422, "condition": "the title is blank"}]),
            APIContract(method="DELETE", path="/todos/{todo_id}", description="Delete a todo",
                        success_status=204, errors=[{"status": 404, "condition": "no todo has that id"}]),
        ],
    )
    state.tasks.tasks.append(Task(id="be-001", agent="backend", title="Todo routes",
                                  description="Todo routes", priority=1))
    state.code_manifest.files[ROUTES_FILE] = FileManifest(
        agent="backend", task_id="be-001", filepath=ROUTES_FILE, purpose="Todo routes",
        exports=["router", "create_todo", "delete_todo"],
    )
    fake = ScriptedLLMProvider("backend", files={
        ROUTES_FILE: {"code": "router = None\n", "classes": [], "functions": []},
    })

    BackendAgent(provider=fake, retries=1, workspace=workspace).run(state)

    request = fake.requests[0]
    assert "success_status" in request.system_prompt and "errors" in request.system_prompt
    assert "Success status: 201" in request.user_message
    assert "422 when the title is blank" in request.user_message
    assert "Success status: 204" in request.user_message
    assert "404 when no todo has that id" in request.user_message
