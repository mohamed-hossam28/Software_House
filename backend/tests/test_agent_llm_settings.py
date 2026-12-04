"""
LLM per agent: each agent's provider and model, resolved from `.env`-style
settings (`<AGENT>_PROVIDER` / `<AGENT>_MODEL`, falling back to
`DEFAULT_PROVIDER` / `DEFAULT_MODEL` and each provider's own default model).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from backend.core.config import AGENTS, Settings, default_model_for
from backend.providers.llm.base import BaseLLMProvider, LLMResponse
from backend.providers.llm.llmFactory import LLMFactory
import backend.agents as agents
import backend.core as core
import backend.graph as graph
import backend.agents.base
import backend.graph.nodes

AGENT_NAMES = (
    "requirements", "architecture", "planner", "database", "backend",
    "frontend", "test", "integration", "triage", "docs",
)


@pytest.fixture
def env(monkeypatch):
    """A clean environment: no agent or default LLM settings, no .env file."""
    for name in ("DEFAULT_PROVIDER", "DEFAULY_PROVIDER", "DEFAULT_MODEL",
                 "CODING_PROVIDER", "CODING_MODEL",
                 "ANTHROPIC_API_KEY", "anthropic_api_key",
                 "OPEN_ROUTER_API_KEY", "OPENAI_API_KEY", "open_router_api"):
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


def test_agent_providers_from_settings_carry_each_agents_provider_and_model(env, monkeypatch):
    import backend.graph.graph as graph_module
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


# ── Startup validation ───────────────────────────────────────────────────────

def test_valid_llm_settings_pass_startup_validation(env):
    env(DEFAULT_PROVIDER="open_router", BACKEND_PROVIDER="anthropic").validate_llm_settings()


@pytest.mark.parametrize("variables, setting", [
    ({"DEFAULT_PROVIDER": "open_rotuer"}, "DEFAULT_PROVIDER"),
    ({"DEFAULT_PROVIDER": "open_router", "FRONTEND_PROVIDER": "antropic"}, "FRONTEND_PROVIDER"),
])
def test_startup_validation_names_the_bad_setting_in_one_line(env, variables, setting):
    settings = env(**variables)

    with pytest.raises(ValueError) as excinfo:
        settings.validate_llm_settings()

    message = str(excinfo.value)
    assert setting in message
    assert len(message.splitlines()) == 1


def test_an_unknown_default_provider_does_not_break_importing_the_agents(tmp_path):
    import subprocess
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    environment = {**os.environ, "DEFAULT_PROVIDER": "open_rotuer", "PYTHONPATH": root}

    result = subprocess.run(
        [sys.executable, "-c", "import backend.agents.base, backend.agents.Requirements, backend.agents.planner"],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
    )

    assert result.returncode == 0, result.stderr


# ── API key per provider ─────────────────────────────────────────────────────

def test_api_key_for_reads_the_named_providers_key_not_the_default_providers(env):
    settings = env(
        DEFAULT_PROVIDER="open_router", BACKEND_PROVIDER="anthropic",
        OPEN_ROUTER_API_KEY="router-key", ANTHROPIC_API_KEY="anthropic-key",
    )

    assert settings.api_key_for(settings.agent_llm("backend").provider) == "anthropic-key"
    assert settings.api_key_for("openrouter") == "router-key"
    assert settings.api_key == "router-key"
    assert settings.api_key_for("claude_code") is None


def test_a_non_default_provider_gets_its_key_from_settings(env, monkeypatch):
    import anthropic
    import backend.core.config
    captured = {}
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: captured.update(kwargs))
    settings = env(DEFAULT_PROVIDER="open_router", BACKEND_PROVIDER="anthropic")
    settings.anthropic_api = "anthropic-key-from-dotenv"  # .env value: not in os.environ
    monkeypatch.setattr(core.config, "settings", settings)

    LLMFactory.get(settings.agent_llm("backend").provider)

    assert captured["api_key"] == "anthropic-key-from-dotenv"


def test_a_non_default_openai_compatible_provider_gets_its_key_from_settings(env, monkeypatch):
    import backend.core.config
    captured = {}
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: captured.update(kwargs))
    for name in ("NARA_API_KEY", "nara_api"):
        monkeypatch.delenv(name, raising=False)
    settings = env(DEFAULT_PROVIDER="open_router")
    settings.nara_api = "nara-key-from-dotenv"
    monkeypatch.setattr(core.config, "settings", settings)

    LLMFactory.get("nara")

    assert captured["api_key"] == "nara-key-from-dotenv"


# ── Provider default models ──────────────────────────────────────────────────

@pytest.mark.parametrize("provider", sorted(LLMFactory.available()))
def test_every_registered_provider_has_a_default_model(provider):
    assert default_model_for(provider)


@pytest.mark.parametrize("provider", ["open_router", "orca_router", "token_router", "nara", "apinex", "agent_router"])
def test_openai_compatible_providers_default_to_the_configured_default_model(provider, monkeypatch):
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: None)

    assert LLMFactory.get(provider, api_key="k").default_model == default_model_for(provider)


# ── AgentProviders.model_for ─────────────────────────────────────────────────

class _FakeProvider(BaseLLMProvider):
    """A provider with its own default model; records the model each call sent."""
    default_model = "fake-default"

    def __init__(self):
        self.models_used: list[str] = []

    @property
    def provider_name(self) -> str:
        return "fake"

    def complete(self, system_prompt, user_message, model="", **kwargs) -> LLMResponse:
        model = model or self.default_model
        self.models_used.append(model)
        return LLMResponse(text="ok", model=model, provider="fake")


def _providers(**overrides):
    import backend.graph.graph as graph_module
    agents = ("requirements", "architecture", "planner", "database",
              "backend", "frontend", "test", "integration", "docs")
    values = {agent: "open_router" for agent in agents}
    values.update(overrides)
    return graph_module.AgentProviders(**values)


def test_model_for_an_explicit_provider_name_is_that_providers_default(env, monkeypatch):
    import backend.graph.graph as graph_module
    monkeypatch.setattr(graph_module, "settings", env(
        DEFAULT_PROVIDER="claude_code", DEFAULT_MODEL="opus",
        BACKEND_PROVIDER="anthropic", BACKEND_MODEL="claude-x",
    ))

    providers = _providers(backend="opencode", docs="claude_code")

    assert providers.model_for("backend") == default_model_for("opencode")
    assert providers.model_for("docs") == default_model_for("claude_code")


def test_model_for_an_explicit_provider_instance_leaves_the_providers_own_default(env, monkeypatch):
    import backend.graph.graph as graph_module
    monkeypatch.setattr(graph_module, "settings", env(DEFAULT_PROVIDER="claude_code", DEFAULT_MODEL="opus"))

    providers = _providers(planner=_FakeProvider())

    assert providers.model_for("planner") is None


def test_model_for_prefers_an_explicit_model(env, monkeypatch):
    providers = _providers(planner=_FakeProvider(), models={"planner": "m-1", "backend": "m-2"})

    assert (providers.model_for("planner"), providers.model_for("backend")) == ("m-1", "m-2")


def test_a_node_on_a_provider_instance_without_a_model_uses_the_providers_own_default(env, monkeypatch):
    import backend.agents.base
    import backend.graph.nodes
    settings = env(DEFAULT_PROVIDER="claude_code", DEFAULT_MODEL="opus")
    monkeypatch.setattr(agents.base, "settings", settings)
    monkeypatch.setattr(graph.nodes, "settings", settings)
    built = []

    class _Built(Exception):
        pass

    def build(**kwargs):
        built.append(graph.nodes.ArchitectureAgent.__wrapped__(**kwargs))
        raise _Built

    build.__wrapped__ = graph.nodes.ArchitectureAgent
    monkeypatch.setattr(graph.nodes, "ArchitectureAgent", build)
    provider = _FakeProvider()

    with pytest.raises(_Built):
        graph.nodes.make_architecture_node(provider)({})
    built[0].llm_call("hi", system_prompt="sys")

    assert provider.models_used == ["fake-default"]
