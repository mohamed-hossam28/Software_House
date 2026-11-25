"""
LLM per agent: each agent's provider and model, resolved from `.env`-style
settings (`<AGENT>_PROVIDER` / `<AGENT>_MODEL`, falling back to
`DEFAULT_PROVIDER` / `DEFAULT_MODEL` and each provider's own default model).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from core.config import AGENTS, Settings, default_model_for

AGENT_NAMES = (
    "requirements", "architecture", "planner", "database", "backend",
    "frontend", "test", "integration", "triage", "docs",
)


@pytest.fixture
def env(monkeypatch):
    """A clean environment: no agent or default LLM settings, no .env file."""
    for name in ("DEFAULT_PROVIDER", "DEFAULY_PROVIDER", "DEFAULT_MODEL",
                 "CODING_PROVIDER", "CODING_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for agent in AGENT_NAMES:
        monkeypatch.delenv(f"{agent.upper()}_PROVIDER", raising=False)
        monkeypatch.delenv(f"{agent.upper()}_MODEL", raising=False)

    def load(**variables: str) -> Settings:
        for name, value in variables.items():
            monkeypatch.setenv(name, value)
        return Settings(_env_file=None)

    return load


def test_all_ten_agents_are_configurable():
    assert set(AGENTS) == set(AGENT_NAMES)


@pytest.mark.parametrize("agent", AGENT_NAMES)
def test_each_agent_reads_its_own_provider_and_model(env, agent):
    settings = env(**{
        "DEFAULT_PROVIDER": "open_router",
        f"{agent.upper()}_PROVIDER": "anthropic",
        f"{agent.upper()}_MODEL": "claude-opus-x",
    })

    llm = settings.agent_llm(agent)

    assert (llm.provider, llm.model) == ("anthropic", "claude-opus-x")
    others = [a for a in AGENT_NAMES if a != agent]
    assert all(settings.agent_llm(a).provider == "open_router" for a in others)


def test_agent_provider_without_model_gets_that_providers_default_never_default_model(env):
    settings = env(
        DEFAULT_PROVIDER="claude_code", DEFAULT_MODEL="sonnet",
        BACKEND_PROVIDER="opencode",
    )

    llm = settings.agent_llm("backend")

    assert llm.provider == "opencode"
    assert llm.model == default_model_for("opencode") == "opencode/deepseek-v4.1-flash-free"


def test_empty_agent_settings_use_default_provider_and_default_model(env):
    settings = env(
        DEFAULT_PROVIDER="claude_code", DEFAULT_MODEL="opus",
        FRONTEND_PROVIDER="", FRONTEND_MODEL="",
    )

    llm = settings.agent_llm("frontend")

    assert (llm.provider, llm.model) == ("claude_code", "opus")


def test_no_agent_provider_and_no_default_model_uses_the_default_providers_model(env):
    settings = env(DEFAULT_PROVIDER="apinex")

    assert settings.agent_llm("planner").model == "free/glm-5.3-flash"


def test_unknown_agent_provider_fails_clearly(env):
    settings = env(TRIAGE_PROVIDER="not_a_provider")

    with pytest.raises(ValueError, match=r"TRIAGE_PROVIDER.*not_a_provider"):
        settings.agent_llm("triage")


def test_unknown_default_provider_fails_clearly(env):
    settings = env(DEFAULT_PROVIDER="not_a_provider")

    with pytest.raises(ValueError, match=r"DEFAULT_PROVIDER.*not_a_provider"):
        settings.agent_llm("docs")


def test_unknown_agent_name_fails(env):
    with pytest.raises(ValueError, match="unknown agent"):
        env().agent_llm("marketing")


def test_coding_tier_settings_are_gone(env):
    settings = env(CODING_PROVIDER="opencode", CODING_MODEL="m/x", DEFAULT_PROVIDER="open_router")

    assert settings.agent_llm("backend").provider == "open_router"
    assert not hasattr(settings, "coding_provider_name")
    assert not hasattr(settings, "coding_model_name")


def test_agent_providers_from_settings_carry_each_agents_provider_and_model(env, monkeypatch):
    import graph.graph as graph_module
    settings = env(
        DEFAULT_PROVIDER="claude_code", DEFAULT_MODEL="sonnet",
        BACKEND_PROVIDER="opencode", DOCS_PROVIDER="anthropic", DOCS_MODEL="claude-x",
    )
    monkeypatch.setattr(graph_module, "settings", settings)

    providers = graph_module.AgentProviders.from_settings()

    assert providers.backend == "opencode"
    assert providers.model_for("backend") == "opencode/deepseek-v4.1-flash-free"
    assert (providers.docs, providers.model_for("docs")) == ("anthropic", "claude-x")
    assert (providers.requirements, providers.model_for("requirements")) == ("claude_code", "sonnet")
