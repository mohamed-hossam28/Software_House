"""The backend agent's system prompt: it serves the frontend at / (it writes the
entrypoint) and writes application code only, since the Test agent owns the test suite."""
from backend.core.state import ArchData, build_persistence_contract
from backend.agents.backend import BACKEND_PROFILE


def _prompt() -> str:
    return BACKEND_PROFILE.system_prompt(ArchData(
        tech_stack={"backend": "FastAPI (Python 3.12)", "database": "SQLite 3"},
        persistence_contract=build_persistence_contract("SQLite 3"),
    ))


def test_system_prompt_requires_serving_frontend_at_root():
    prompt = BACKEND_PROFILE.system_prompt(ArchData(tech_stack={"backend": "FastAPI"}))

    assert 'app.mount("/", StaticFiles(' in prompt
    assert "html=True" in prompt
    assert "after every API route" in prompt


def test_system_prompt_forbids_writing_tests_and_names_the_test_agent_as_owner():
    prompt = _prompt()

    assert "Do NOT write tests" in prompt
    assert "Test agent" in prompt
