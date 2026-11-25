"""The backend Coding agent writes application code only: the Test agent owns the test suite."""
from core.state import ArchData, build_persistence_contract
from agents.backend import BACKEND_PROFILE


def _prompt() -> str:
    return BACKEND_PROFILE.system_prompt(ArchData(
        tech_stack={"backend": "FastAPI (Python 3.12)", "database": "SQLite 3"},
        persistence_contract=build_persistence_contract("SQLite 3"),
    ))


def test_system_prompt_forbids_writing_tests_and_names_the_test_agent_as_owner():
    prompt = _prompt()

    assert "Do NOT write tests" in prompt
    assert "Test agent" in prompt
