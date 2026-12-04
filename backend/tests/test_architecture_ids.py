"""
Ids are always UUIDs: the Entity Contract and the API contracts must agree on
every id field's type, so the architecture forces it in both.

Run proj_3425973935's shape: the schema call made `Todo.id` a uuid while the
API call, which never saw the schema, made it an int; the backend followed the
schema and triage blamed it for breaking the contract.

Seams: core.entity_contract.uuid_entity_ids / uuid_contract_ids, and
ArchitectureAgent.run(state) with a recording fake LLM.
"""
import json

from backend.agents.architecture import API_CONTRACTS_SYSTEM, DB_SCHEMA_SYSTEM, ArchitectureAgent
from backend.core.entity_contract import Entity, is_id_field, uuid_contract_ids, uuid_entity_ids
from backend.core.state import APIContract, ArchData, ProjectState, SRSData
from backend.providers.llm.base import BaseLLMProvider, LLMResponse


def todo_entity(**overrides) -> Entity:
    fields = [
        {"name": "id", "type": "int", "primary_key": True},
        {"name": "title", "type": "str", "max_length": 200},
        {"name": "user_id", "type": "int"},
        {"name": "position", "type": "int"},
    ]
    return Entity(**{"name": "Todo", "table": "todos", "fields": fields, **overrides})


class TestIdFieldNames:
    def test_id_like_names(self):
        for name in ("id", "ID", "user_id", "todoId", "parentID"):
            assert is_id_field(name), name
        for name in ("title", "idea", "paid", "valid", "identity", "position"):
            assert not is_id_field(name), name


class TestEntityIds:
    def test_primary_key_and_foreign_keys_become_uuid(self):
        [todo] = uuid_entity_ids([todo_entity()])
        types = {f.name: f.type for f in todo.fields}
        assert types == {"id": "uuid", "title": "str", "user_id": "uuid", "position": "int"}

    def test_primary_key_with_another_name_becomes_uuid(self):
        entity = Entity(name="Tag", table="tags", fields=[
            {"name": "tag_key", "type": "str", "primary_key": True, "max_length": 40},
        ])
        [tag] = uuid_entity_ids([entity])
        assert tag.fields[0].type == "uuid" and tag.fields[0].max_length is None


class TestContractIds:
    def test_id_fields_in_request_and_response_bodies_become_uuid(self):
        contract = APIContract(
            method="GET", path="/todos/{id}", description="get",
            request_body={"user_id": "integer", "title": "str"},
            response_body={"id": "int", "title": "str", "todoId": "number", "done": "bool"},
        )
        [fixed] = uuid_contract_ids([contract])
        assert fixed.request_body == {"user_id": "uuid", "title": "str"}
        assert fixed.response_body == {"id": "uuid", "title": "str", "todoId": "uuid", "done": "bool"}


class RecordingLLM(BaseLLMProvider):
    """Answers every architecture sub-call with one body whose ids are ints; records prompts."""

    BODY = {
        "tech_stack": {},
        "system_components": ["TodoService"],
        "security_requirements": [],
        "database_schema_overview": "todos",
        "entities": [todo_entity().model_dump()],
        "api_contracts": [{
            "method": "GET", "path": "/todos/{id}", "auth_required": False,
            "description": "get one", "request_body": {},
            "response_body": {"id": "int", "title": "str"},
            "success_status": 200, "errors": [{"status": 404, "condition": "no todo"}],
        }],
    }

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    @property
    def provider_name(self) -> str:
        return "mock-architecture"

    def complete(self, system_prompt, user_message, model, max_tokens=8192, temperature=0.2, **kwargs):
        self.calls.append((system_prompt, user_message))
        return LLMResponse(text=json.dumps(self.BODY), model="mock", provider=self.provider_name)


def run_architecture() -> tuple[ArchData, RecordingLLM]:
    state = ProjectState(project_id="ids", project_name="Ids")
    state.requirements = SRSData(raw_prompt="A simple todo app.", functional_requirements=["Manage todos"])
    llm = RecordingLLM()
    diff = ArchitectureAgent(provider=llm).run(state)
    return ArchData(**diff["architecture"]), llm


class TestArchitectureRun:
    def test_entity_and_contract_ids_agree_as_uuid(self):
        arch, _ = run_architecture()
        [todo] = arch.entities
        assert {f.name: f.type for f in todo.fields}["id"] == "uuid"
        contract = next(c for c in arch.api_contracts if c.path == "/todos/{id}")
        assert contract.response_body["id"] == "uuid"

    def test_api_call_sees_the_entity_contract(self):
        _, llm = run_architecture()
        api_prompt = next(user for system, user in llm.calls if system == API_CONTRACTS_SYSTEM)
        assert "## Entity Contract" in api_prompt
        assert "`id`: uuid" in api_prompt

    def test_prompts_require_uuid_ids(self):
        assert "uuid" in DB_SCHEMA_SYSTEM.lower() and "primary key" in DB_SCHEMA_SYSTEM.lower()
        assert "uuid" in API_CONTRACTS_SYSTEM.lower()
