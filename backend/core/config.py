from dataclasses import dataclass
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, AliasChoices, field_validator
from typing import Literal, Optional
import logging
import os

#: RUNTIME_VERIFICATION values that mean `off` / `docker` (compared lower-cased and stripped).
_RUNTIME_OFF = frozenset({"off", "false", "0", "no", "none"})
_RUNTIME_DOCKER = frozenset({"docker", "on", "true", "1", "yes", ""})

#: Every agent that can be given its own LLM provider and model in `.env`
#: (`<AGENT>_PROVIDER` / `<AGENT>_MODEL`).
AGENTS: tuple[str, ...] = (
    "requirements", "architecture", "planner", "database", "backend",
    "frontend", "test", "integration", "triage", "docs",
)

#: Each LLM provider's own default model, by provider name (aliases included).
#: A model name is only ever sent to the provider it was chosen for.
#: The single source of truth: provider classes take their defaults from here.
PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.0-flash",
    "anthropic": "claude-sonnet-4-6",
    "claude_code": "sonnet",
    "codex": "gpt-6-luna",
    "opencode": "opencode/deepseek-v4.1-flash-free",
    "antigravity": "gemini-4-hydrogen-medium",
    "open_router": "openai/gpt-oss-120b:free",
    "openrouter": "openai/gpt-oss-120b:free",
    "orca_router": "qwen/qwen3.8-27b-free",
    "token_router": "deepseek/deepseek-v4-pro-0813-free",
    "nara": "deepseek-3.2",
    "apinex": "free/glm-5.3-flash",
    "agent_router": "gpt-5.6-sol",
    "agentrouter": "gpt-5.6-sol",
}


def _normalize_provider(provider: str) -> str:
    return provider.lower().strip()


def default_model_for(provider: str) -> str:
    """The provider's own default model. Raises ValueError for an unknown provider."""
    name = _normalize_provider(provider)
    if name not in PROVIDER_DEFAULT_MODELS:
        known = ", ".join(sorted(PROVIDER_DEFAULT_MODELS))
        raise ValueError(f"Unknown LLM provider: '{provider}'. Known providers: {known}")
    return PROVIDER_DEFAULT_MODELS[name]


@dataclass(frozen=True)
class AgentLLM:
    """The LLM one agent uses: a provider name and a model meant for that provider."""
    provider: str
    model: str


def _blank_to_none(value: Optional[str]) -> Optional[str]:
    return value.strip() if value and value.strip() else None

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API Keys with fallbacks/aliases
    open_router_api: Optional[str] = Field(None, validation_alias=AliasChoices("open_router_api", "OPEN_ROUTER_API_KEY", "OPENAI_API_KEY"))
    
    orca_router_api: Optional[str] = Field(None, validation_alias=AliasChoices("orca_router_api", "orca_router_api_key", "ORCA_ROUTER_API"))
    
    token_router_api: Optional[str] = Field(None, validation_alias=AliasChoices("token_router_api", "token_router_api_key", "TOKEN_ROUTER_API"))
    
    gemini_api: Optional[str] = Field(None, validation_alias=AliasChoices("gemini_api", "gemini_api_key", "GEMINI_API_KEY"))
    
    qrok_api: Optional[str] = Field(None, validation_alias=AliasChoices("qrok_api", "QROK_API"))
    groq_api: Optional[str] = Field(None, validation_alias=AliasChoices("groq_api_key", "GROQ_API_KEY", "qrok_api"))
    
    anthropic_api: Optional[str] = Field(None, validation_alias=AliasChoices("anthropic_api_key", "ANTHROPIC_API_KEY"))
    nvidia_api: Optional[str] = Field(None, validation_alias=AliasChoices("nvidia_api_key", "NVIDIA_API_KEY", "nvidia_api", "NVIDIA_API"))
    nara_api: Optional[str] = Field(None, validation_alias=AliasChoices("nara_api", "nara_api_key", "NARA_API_KEY"))
    apinex_api: Optional[str] = Field(None, validation_alias=AliasChoices("apinex_api", "apinex_api_key", "APINEX_API_KEY"))
    agent_router_api: Optional[str] = Field(None, validation_alias=AliasChoices("agent_router_api", "AGENT_ROUTER_API_KEY", "AGENTROUTER_API_KEY"))

    # Provider and model settings
    # Support both DEFAULY_PROVIDER (as requested) and standard DEFAULT_PROVIDER
    default_provider: str = Field("open_router", validation_alias=AliasChoices("DEFAULY_PROVIDER", "default_provider", "DEFAULT_PROVIDER"))
    default_model: Optional[str] = Field(None, validation_alias=AliasChoices("default_model", "DEFAULT_MODEL"))

    # LLM per agent: `<AGENT>_PROVIDER` / `<AGENT>_MODEL` (see agent_llm). Empty = unset.
    requirements_provider: Optional[str] = None
    requirements_model: Optional[str] = None
    architecture_provider: Optional[str] = None
    architecture_model: Optional[str] = None
    planner_provider: Optional[str] = None
    planner_model: Optional[str] = None
    database_provider: Optional[str] = None
    database_model: Optional[str] = None
    backend_provider: Optional[str] = None
    backend_model: Optional[str] = None
    frontend_provider: Optional[str] = None
    frontend_model: Optional[str] = None
    test_provider: Optional[str] = None
    test_model: Optional[str] = None
    integration_provider: Optional[str] = None
    integration_model: Optional[str] = None
    triage_provider: Optional[str] = None
    triage_model: Optional[str] = None
    docs_provider: Optional[str] = None
    docs_model: Optional[str] = None

    # Runtime verification: `docker` runs the generated app in a container, `off` skips it.
    runtime_verification: Literal["docker", "off"] = Field(
        "docker", validation_alias=AliasChoices("RUNTIME_VERIFICATION", "runtime_verification"))
    # Seconds the started app has to answer GET /health (the health Smoke check).
    runtime_startup_timeout: float = Field(
        60.0, validation_alias=AliasChoices("RUNTIME_STARTUP_TIMEOUT", "runtime_startup_timeout"))
    # Seconds the app's dependency install may take inside the container.
    runtime_install_timeout: float = Field(
        300.0, validation_alias=AliasChoices("RUNTIME_INSTALL_TIMEOUT", "runtime_install_timeout"))
    # CPU and memory limits of the Runtime verification container.
    runtime_docker_cpus: float = Field(
        2.0, validation_alias=AliasChoices("RUNTIME_DOCKER_CPUS", "runtime_docker_cpus"))
    runtime_docker_memory: str = Field(
        "2g", validation_alias=AliasChoices("RUNTIME_DOCKER_MEMORY", "runtime_docker_memory"))

    @field_validator("runtime_verification", mode="before")
    @classmethod
    def _normalize_runtime_verification(cls, value):
        """Map aliases to `docker`/`off`; an unknown value warns and runs `docker`, never crashing the app."""
        text = "" if value is None else str(value).strip().lower()
        if text in _RUNTIME_OFF:
            return "off"
        if text in _RUNTIME_DOCKER:
            return "docker"
        logging.getLogger(__name__).warning(
            "Unknown RUNTIME_VERIFICATION=%r; expected 'docker' or 'off'. Using 'docker'.", value)
        return "docker"

    default_max_tokens: Optional[int] = Field(None, validation_alias=AliasChoices("DEFAULT_MAX_TOKENS", "default_max_tokens"))
    default_retries: Optional[int]    = Field(None, validation_alias=AliasChoices("DEFAULT_RETRIES", "default_retries"))
    default_backoff: Optional[float]  = Field(None, validation_alias=AliasChoices("DEFAULT_BACKOFF", "default_backoff"))

    # Per-agent max token settings matching .env keys
    default_req_max_tokens: Optional[int]         = Field(None, validation_alias=AliasChoices("DEFAULT_Req_MAX_TOKENS", "DEFAULT_REQ_MAX_TOKENS", "default_req_max_tokens"))
    default_arch_max_tokens: Optional[int]        = Field(None, validation_alias=AliasChoices("DEFAULT_Arch_MAX_TOKENS", "DEFAULT_ARCH_MAX_TOKENS", "default_arch_max_tokens"))
    default_planner_max_tokens: Optional[int]     = Field(None, validation_alias=AliasChoices("DEFAULT_Planner_MAX_TOKENS", "DEFAULT_PLANNER_MAX_TOKENS", "default_planner_max_tokens"))
    default_db_max_tokens: Optional[int]          = Field(None, validation_alias=AliasChoices("DEFAULT_DB_MAX_TOKENS", "DEFAULT_DB_MAX_TOKENS", "default_db_max_tokens"))
    default_be_max_tokens: Optional[int]          = Field(None, validation_alias=AliasChoices("DEFAULT_BE_MAX_TOKENS", "DEFAULT_BE_MAX_TOKENS", "default_be_max_tokens"))
    default_fe_max_tokens: Optional[int]          = Field(None, validation_alias=AliasChoices("DEFAULT_FE_MAX_TOKENS", "DEFAULT_FE_MAX_TOKENS", "default_fe_max_tokens"))

    @property
    def req_max_tokens(self) -> int:
        return self.default_req_max_tokens or self.default_max_tokens or 2000

    @property
    def arch_max_tokens(self) -> int:
        return self.default_arch_max_tokens or self.default_max_tokens or 3000

    @property
    def planner_max_tokens(self) -> int:
        return self.default_planner_max_tokens or self.default_max_tokens or 5000

    @property
    def db_max_tokens(self) -> int:
        return self.default_db_max_tokens or self.default_max_tokens or 2000

    @property
    def be_max_tokens(self) -> int:
        return self.default_be_max_tokens or self.default_max_tokens or 3000

    @property
    def fe_max_tokens(self) -> int:
        return self.default_fe_max_tokens or self.default_max_tokens or 3000

    @property
    def model_name(self) -> str:
        """The default model: DEFAULT_MODEL, or else DEFAULT_PROVIDER's own default model."""
        model = _blank_to_none(self.default_model)
        if model:
            return model
        try:
            return default_model_for(self.default_provider)
        except ValueError as exc:
            raise ValueError(f"DEFAULT_PROVIDER='{self.default_provider}': {exc}") from None

    def validate_llm_settings(self) -> None:
        """
        Check every agent's provider setting (and DEFAULT_PROVIDER) once, at
        startup. Raises ValueError with a one-line message naming the bad setting.
        """
        _ = self.model_name
        for agent in AGENTS:
            self.agent_llm(agent)

    def agent_llm(self, agent: str) -> AgentLLM:
        """
        The provider and model *agent* uses:

        1. the agent's `<AGENT>_PROVIDER`, with its `<AGENT>_MODEL` or else that
           provider's own default model (never DEFAULT_MODEL);
        2. otherwise DEFAULT_PROVIDER with DEFAULT_MODEL, or else that provider's
           default model.

        Raises ValueError for an unknown agent or provider name.
        """
        if agent not in AGENTS:
            raise ValueError(f"unknown agent '{agent}'. Agents: {', '.join(AGENTS)}")
        provider = _blank_to_none(getattr(self, f"{agent}_provider"))
        if provider is not None:
            setting, model = f"{agent.upper()}_PROVIDER", _blank_to_none(getattr(self, f"{agent}_model"))
        else:
            setting, provider, model = "DEFAULT_PROVIDER", self.default_provider, _blank_to_none(self.default_model)
        try:
            provider_default = default_model_for(provider)
        except ValueError as exc:
            raise ValueError(f"{setting}='{provider}' for the {agent} agent: {exc}") from None
        return AgentLLM(provider=_normalize_provider(provider), model=model or provider_default)

    @property
    def api_key(self) -> Optional[str]:
        """DEFAULT_PROVIDER's API key."""
        return self.api_key_for(self.default_provider)

    def api_key_for(self, provider: str) -> Optional[str]:
        """*provider*'s API key from settings (`.env` or environment), or None."""
        attribute = _API_KEY_SETTINGS.get(_normalize_provider(provider))
        return getattr(self, attribute) if attribute else None


#: The settings field holding each provider's API key, by provider name (aliases included).
_API_KEY_SETTINGS: dict[str, str] = {
    "gemini": "gemini_api",
    "anthropic": "anthropic_api",
    "open_router": "open_router_api",
    "openrouter": "open_router_api",
    "orca_router": "orca_router_api",
    "token_router": "token_router_api",
    "groq": "groq_api",
    "qrok": "groq_api",
    "nara": "nara_api",
    "apinex": "apinex_api",
    "agent_router": "agent_router_api",
    "agentrouter": "agent_router_api",
}


settings = Settings()
