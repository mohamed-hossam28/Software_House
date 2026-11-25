"""The backend agent's system prompt carries the frontend serving convention (it writes the entrypoint)."""
from core.state import ArchData
from agents.backend import BACKEND_PROFILE


def test_system_prompt_requires_serving_frontend_at_root():
    prompt = BACKEND_PROFILE.system_prompt(ArchData(tech_stack={"backend": "FastAPI"}))

    assert 'app.mount("/", StaticFiles(' in prompt
    assert "html=True" in prompt
    assert "after every API route" in prompt
