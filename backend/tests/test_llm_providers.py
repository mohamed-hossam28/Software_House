import json
import subprocess
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from backend.core.config import settings
from backend.providers.llm.llmFactory import LLMFactory
from backend.providers.llm.openai_compatible import PROVIDER_SPECS, OpenAICompatibleProvider


@pytest.fixture
def capture_openai(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: captured.update(kwargs))
    return captured


class TestFactoryRegistry:
    def test_all_names_registered(self):
        assert set(LLMFactory.available()) == {
            "anthropic", "gemini",
            "open_router", "orca_router", "token_router", "nara", "apinex",
            "agent_router", "claude_code", "codex", "opencode", "antigravity",
        }

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            LLMFactory.get("does_not_exist")


class TestCodexProvider:
    @pytest.mark.parametrize("model", ["", "gpt-5.4"])
    def test_completion_uses_a_saved_session(self, monkeypatch, model):
        monkeypatch.setenv("CODEX_BIN", "codex-test")
        events = [
            {"type": "thread.started", "thread_id": "example"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Working"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Done"}},
            {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 4}},
        ]

        def run(cmd, **kwargs):
            assert cmd[:2] == ["codex-test", "exec"]
            assert "--ephemeral" not in cmd
            assert cmd[cmd.index("--sandbox") + 1] == "read-only"
            assert kwargs["stdin"] == "System instructions\n\nUser request:\nBuild a page"
            assert os.path.isdir(kwargs["cwd"])
            assert cmd[-3:] == ["--model", model or "gpt-6-luna", "-"]
            return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, events)), "")

        monkeypatch.setattr("backend.providers.llm.codex.run_cli", run)
        chunks = []
        response = LLMFactory.get("codex").complete(
            "System instructions", "Build a page", model=model,
            stream=True, chunk_callback=chunks.append,
        )
        assert response.text == "Done"
        assert response.provider == "codex"
        assert response.total_tokens == 14
        assert chunks == ["Done"]

    def test_failed_turn_raises_provider_error(self, monkeypatch):
        from backend.providers.llm.codex import CodexError

        monkeypatch.setenv("CODEX_BIN", "codex-test")
        failure = json.dumps({"type": "turn.failed", "error": {"message": "Sign-in required"}})
        monkeypatch.setattr(
            "backend.providers.llm.codex.run_cli",
            lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, failure, ""),
        )
        with pytest.raises(CodexError, match="Sign-in required"):
            LLMFactory.get("codex").complete("system", "request")


class TestProviderConstruction:
    def test_per_provider_base_url(self, capture_openai, monkeypatch):
        expected = {
            "open_router": "https://openrouter.ai/api/v1",
            "orca_router": "https://api.orcarouter.ai/v1",
            "token_router": "https://api.tokenrouter.com/v1",
            "nara": "https://router.bynara.id/v1",
            "apinex": "https://api.apinex.bond/v1",
            "agent_router": "https://agentrouter.org/v1",
        }
        monkeypatch.delenv("APINEX_API_KEY", raising=False)
        monkeypatch.delenv("AGENT_ROUTER_API_KEY", raising=False)
        for name, base_url in expected.items():
            provider = LLMFactory.get(name, api_key="explicit-key")
            assert provider.provider_name == name
            assert capture_openai["base_url"] == base_url
            assert capture_openai["api_key"] == "explicit-key"
            assert capture_openai["timeout"] == 180.0

    def test_settings_api_key_used_when_default_provider_matches(self, capture_openai, monkeypatch):
        monkeypatch.delenv("APINEX_API_KEY", raising=False)
        monkeypatch.setattr(settings, "default_provider", "apinex", raising=False)
        monkeypatch.setattr(settings, "apinex_api", "settings-key", raising=False)
        LLMFactory.get("apinex")
        assert capture_openai["api_key"] == "settings-key"

    def test_env_key_fallback_chain(self, capture_openai, monkeypatch):
        monkeypatch.setattr(settings, "default_provider", "open_router", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("apinex_api", raising=False)
        monkeypatch.setattr(settings, "apinex_api", None, raising=False)
        monkeypatch.setenv("APINEX_API_KEY", "env-key")
        LLMFactory.get("apinex")
        assert capture_openai["api_key"] == "env-key"

    def test_settings_key_beats_env_key(self, capture_openai, monkeypatch):
        monkeypatch.delenv("APINEX_API_KEY", raising=False)
        monkeypatch.setattr(settings, "default_provider", "apinex", raising=False)
        monkeypatch.setattr(settings, "apinex_api", "settings-key", raising=False)
        monkeypatch.setenv("apinex_api", "env-key")
        LLMFactory.get("apinex")
        assert capture_openai["api_key"] == "settings-key"

    def test_openrouter_alias_matches_settings(self, capture_openai, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("open_router_api", raising=False)
        monkeypatch.setattr(settings, "default_provider", "openrouter", raising=False)
        monkeypatch.setattr(settings, "open_router_api", "alias-key", raising=False)
        LLMFactory.get("open_router")
        assert capture_openai["api_key"] == "alias-key"


class TestConfigIntegration:
    def test_model_name_fallback_for_apinex(self, monkeypatch):
        monkeypatch.setattr(settings, "default_model", None, raising=False)
        monkeypatch.setattr(settings, "default_provider", "apinex", raising=False)
        assert settings.model_name == "free/glm-5.3-flash"

    def test_api_key_property_for_apinex(self, monkeypatch):
        monkeypatch.setattr(settings, "default_provider", "apinex", raising=False)
        monkeypatch.setattr(settings, "apinex_api", "prop-key", raising=False)
        assert settings.api_key == "prop-key"

    def test_no_nvidia_endpoint_registered(self):
        assert "glm" not in PROVIDER_SPECS
        assert "glm" not in LLMFactory.available()


class TestClaudeCodeProvider:
    def _fake_run(self, monkeypatch, stdout, returncode=0, stderr=""):
        import subprocess
        calls = {}

        def run(cmd, **kwargs):
            calls["cmd"], calls["kwargs"] = cmd, kwargs
            with open(cmd[cmd.index("--system-prompt-file") + 1], encoding="utf-8") as f:
                calls["system_prompt"] = f.read()
            return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

        monkeypatch.setattr("backend.providers.llm.cli_runner.subprocess.run", run)
        monkeypatch.setenv("CLAUDE_CODE_BIN", "claude")
        return calls

    def test_maps_result_and_usage(self, monkeypatch):
        import json
        calls = self._fake_run(monkeypatch, json.dumps({
            "is_error": False, "subtype": "success", "result": "hello",
            "usage": {"input_tokens": 2, "cache_creation_input_tokens": 10,
                      "cache_read_input_tokens": 5, "output_tokens": 3},
            "modelUsage": {"claude-sonnet-5-5": {}},
        }))
        resp = LLMFactory.get("claude_code").complete("sys", "user msg", model="sonnet")
        assert (resp.text, resp.input_tokens, resp.output_tokens) == ("hello", 17, 3)
        assert resp.model == "claude-sonnet-5-5" and resp.provider == "claude_code"
        assert calls["kwargs"]["input"] == "user msg"
        assert calls["system_prompt"] == "sys"
        assert calls["cmd"][calls["cmd"].index("--tools") + 1] == ""

    def test_error_result_raises(self, monkeypatch):
        import json
        from backend.providers.llm.claude_code import ClaudeCodeError
        self._fake_run(monkeypatch, json.dumps({"is_error": True, "subtype": "error", "result": "limit"}), 1)
        with pytest.raises(ClaudeCodeError, match="limit"):
            LLMFactory.get("claude_code").complete("s", "u", model="sonnet")

    def test_non_json_output_raises(self, monkeypatch):
        from backend.providers.llm.claude_code import ClaudeCodeError
        self._fake_run(monkeypatch, "", 1, "not logged in")
        with pytest.raises(ClaudeCodeError, match="not logged in"):
            LLMFactory.get("claude_code").complete("s", "u", model="sonnet")


class TestOpenCodeProvider:
    EVENTS = "\n".join([
        '{"type":"step_start","part":{"type":"step-start"}}',
        '{"type":"text","part":{"type":"text","text":"{\\"ok\\": "}}',
        '{"type":"text","part":{"type":"text","text":"true}"}}',
        '{"type":"step_finish","part":{"tokens":{"input":10,"output":3,"reasoning":2,"cache":{"read":5,"write":0}}}}',
    ])

    def _fake_run(self, monkeypatch, stdout, returncode=0, stderr=""):
        import subprocess
        calls = {}

        def run(cmd, **kwargs):
            calls["cmd"], calls["kwargs"] = cmd, kwargs
            return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

        monkeypatch.setattr("backend.providers.llm.cli_runner.subprocess.run", run)
        return calls

    def test_wsl_command_and_reply(self, monkeypatch):
        monkeypatch.setenv("OPENCODE_WSL_DISTRO", "Ubuntu")
        monkeypatch.delenv("OPENCODE_BIN", raising=False)
        calls = self._fake_run(monkeypatch, self.EVENTS)
        resp = LLMFactory.get("opencode").complete("be terse", "say ok", model="opencode/deepseek-v4.1-flash-free")

        assert resp.text == '{"ok": true}'
        assert (resp.input_tokens, resp.output_tokens) == (15, 5)
        cmd = calls["cmd"]
        assert cmd[:3] == ["wsl.exe", "-d", "Ubuntu"]
        assert "~/.opencode/bin/opencode" in cmd
        assert cmd[cmd.index("-m") + 1] == "opencode/deepseek-v4.1-flash-free"
        assert "--auto" not in cmd
        stdin = calls["kwargs"]["input"]
        assert stdin.startswith("<system>\nbe terse") and stdin.endswith("say ok")

    def test_native_runs_in_temp_dir(self, monkeypatch):
        monkeypatch.setenv("OPENCODE_WSL_DISTRO", "")
        monkeypatch.setenv("OPENCODE_BIN", "/usr/bin/opencode")
        calls = self._fake_run(monkeypatch, self.EVENTS)
        LLMFactory.get("opencode").complete("s", "u", model="m/x")
        assert calls["cmd"][0] == "/usr/bin/opencode"
        assert "opencode_llm_" in calls["kwargs"]["cwd"]

    def test_error_event_raises(self, monkeypatch):
        from backend.providers.llm.opencode import OpenCodeError
        monkeypatch.setenv("OPENCODE_WSL_DISTRO", "Ubuntu")
        self._fake_run(monkeypatch, '{"type":"error","error":{"message":"rate limited"}}', 1)
        with pytest.raises(OpenCodeError, match="rate limited"):
            LLMFactory.get("opencode").complete("s", "u", model="m/x")

    def test_no_text_raises(self, monkeypatch):
        from backend.providers.llm.opencode import OpenCodeError
        monkeypatch.setenv("OPENCODE_WSL_DISTRO", "Ubuntu")
        self._fake_run(monkeypatch, "", 1, "not logged in")
        with pytest.raises(OpenCodeError, match="not logged in"):
            LLMFactory.get("opencode").complete("s", "u", model="m/x")

    def test_default_model_setting(self, monkeypatch):
        monkeypatch.setattr(settings, "default_provider", "opencode", raising=False)
        monkeypatch.setattr(settings, "default_model", None, raising=False)
        assert settings.model_name == "opencode/deepseek-v4.1-flash-free"


class TestAntigravitySettings:
    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch):
        for key in (
            "DEFAULT_PROVIDER", "DEFAULY_PROVIDER", "DEFAULT_MODEL",
            "REQUIREMENTS_PROVIDER", "REQUIREMENTS_MODEL",
            "BACKEND_PROVIDER", "BACKEND_MODEL",
            "DOCS_PROVIDER", "DOCS_MODEL",
        ):
            monkeypatch.delenv(key, raising=False)

    def test_default_hydrogen_model_and_precedence(self, monkeypatch):
        from backend.core.config import Settings, default_model_for

        assert default_model_for("antigravity") == "gemini-4-hydrogen-medium"

        monkeypatch.setenv("DEFAULT_PROVIDER", "antigravity")
        global_default = Settings(_env_file=None)
        global_default.validate_llm_settings()
        assert global_default.model_name == "gemini-4-hydrogen-medium"
        assert global_default.api_key_for("antigravity") is None
        assert (global_default.agent_llm("requirements").provider, global_default.agent_llm("requirements").model) == (
            "antigravity", "gemini-4-hydrogen-medium",
        )

        monkeypatch.setenv("DEFAULT_MODEL", "gemini-4-neon-high")
        global_override = Settings(_env_file=None)
        assert global_override.model_name == "gemini-4-neon-high"
        assert (global_override.agent_llm("requirements").provider, global_override.agent_llm("requirements").model) == (
            "antigravity", "gemini-4-neon-high",
        )

        monkeypatch.setenv("DEFAULT_PROVIDER", "open_router")
        monkeypatch.setenv("BACKEND_PROVIDER", "antigravity")
        monkeypatch.setenv("DOCS_PROVIDER", "antigravity")
        monkeypatch.setenv("DOCS_MODEL", "gemini-4-carbon-high")
        per_agent = Settings(_env_file=None)
        per_agent.validate_llm_settings()
        assert (per_agent.agent_llm("backend").provider, per_agent.agent_llm("backend").model) == (
            "antigravity", "gemini-4-hydrogen-medium",
        )
        assert (per_agent.agent_llm("docs").provider, per_agent.agent_llm("docs").model) == (
            "antigravity", "gemini-4-carbon-high",
        )

    def test_agent_providers_and_agent_respect_antigravity_precedence(self, monkeypatch):
        import backend.graph.graph as graph_module
        from backend.agents.Requirements import RequirementsAgent
        from backend.core.config import Settings

        monkeypatch.setenv("DEFAULT_PROVIDER", "open_router")
        monkeypatch.setenv("DEFAULT_MODEL", "openai/gpt-oss-120b:free")
        monkeypatch.setenv("BACKEND_PROVIDER", "antigravity")
        monkeypatch.setenv("REQUIREMENTS_PROVIDER", "antigravity")
        monkeypatch.setenv("REQUIREMENTS_MODEL", "gemini-4-neon-high")
        monkeypatch.setenv("ANTIGRAVITY_BIN", "agy-test")

        custom_settings = Settings(_env_file=None)
        monkeypatch.setattr(graph_module, "settings", custom_settings)
        providers = graph_module.AgentProviders.from_settings()

        assert providers.backend == "antigravity"
        assert providers.model_for("backend") == "gemini-4-hydrogen-medium"
        assert providers.requirements == "antigravity"
        assert providers.model_for("requirements") == "gemini-4-neon-high"

        seen = {}

        def fake_run(cmd, **kwargs):
            seen["cmd"] = cmd
            return subprocess.CompletedProcess(
                cmd, 0,
                json.dumps({"status": "SUCCESS", "response": "ok", "usage": {"input_tokens": 2, "output_tokens": 1}}),
                "",
            )

        monkeypatch.setattr("backend.providers.llm.cli_runner.subprocess.run", fake_run)
        agent = RequirementsAgent(provider=providers.requirements, model=providers.model_for("requirements"))
        resp = agent.llm_call("ping")
        assert resp.text == "ok"
        assert resp.model == "gemini-4-neon-high"
        assert seen["cmd"][seen["cmd"].index("--model") + 1] == "gemini-4-neon-high"


class TestAntigravityProvider:
    def _fake_run(self, monkeypatch, stdout, returncode=0, stderr=""):
        calls = {}

        def run(cmd, **kwargs):
            calls["cmd"], calls["kwargs"] = cmd, kwargs
            calls["cwd_existed"] = os.path.isdir(kwargs["cwd"])
            calls["cwd_empty"] = os.listdir(kwargs["cwd"]) == []
            return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

        monkeypatch.setattr("backend.providers.llm.cli_runner.subprocess.run", run)
        monkeypatch.setenv("ANTIGRAVITY_BIN", "agy-test")
        return calls

    @pytest.mark.parametrize("model", ["", "gemini-4-neon-high"])
    def test_completion_runs_isolated_and_maps_response_and_usage(self, monkeypatch, model):
        monkeypatch.setenv("ANTIGRAVITY_TIMEOUT", "120")
        calls = self._fake_run(monkeypatch, json.dumps({
            "conversation_id": "conv-123",
            "status": "SUCCESS",
            "response": "Hello from Hydrogen",
            "duration_seconds": 1.2,
            "num_turns": 1,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 25,
                "thinking_tokens": 10,
                "cache_read_tokens": 40,
                "total_tokens": 125,
            },
        }))

        chunks = []
        resp = LLMFactory.get("antigravity").complete(
            "Be concise.", "Say hello", model=model,
            stream=True, chunk_callback=chunks.append,
        )

        cmd = calls["cmd"]
        assert cmd[:2] == ["agy-test", "-p"]
        assert cmd[cmd.index("--output-format") + 1] == "json"
        assert cmd[cmd.index("--input-format") + 1] == "text"
        assert cmd[cmd.index("--model") + 1] == (model or "gemini-4-hydrogen-medium")
        assert "--disable-slash-commands" in cmd
        assert "--sandbox" in cmd
        assert "--dangerously-skip-permissions" not in cmd

        assert calls["cwd_existed"]
        assert calls["cwd_empty"]
        assert "antigravity_llm_" in calls["kwargs"]["cwd"]
        assert calls["kwargs"]["timeout"] == 120.0
        stdin = calls["kwargs"]["input"]
        assert "Be concise." in stdin
        assert "Answer with text only. Do not use any tools, files or commands." in stdin
        assert stdin.endswith("Say hello")

        assert resp.text == "Hello from Hydrogen"
        assert (resp.input_tokens, resp.output_tokens, resp.total_tokens) == (100, 25, 125)
        assert resp.model == (model or "gemini-4-hydrogen-medium")
        assert resp.provider == "antigravity"
        assert chunks == ["Hello from Hydrogen"]

    def test_missing_usage_defaults_to_zero(self, monkeypatch):
        self._fake_run(monkeypatch, json.dumps({
            "status": "SUCCESS",
            "response": "ok",
        }))
        resp = LLMFactory.get("antigravity").complete("", "ping")
        assert resp.text == "ok"
        assert (resp.input_tokens, resp.output_tokens, resp.total_tokens) == (0, 0, 0)

    def test_missing_executable_on_path_raises(self, monkeypatch):
        from backend.providers.llm.antigravity import AntigravityError
        monkeypatch.delenv("ANTIGRAVITY_BIN", raising=False)
        monkeypatch.setattr("backend.providers.llm.antigravity.shutil.which", lambda name: None)
        with pytest.raises(AntigravityError, match="not found on PATH"):
            LLMFactory.get("antigravity")

    def test_missing_configured_executable_at_run_raises(self, monkeypatch):
        from backend.providers.llm.antigravity import AntigravityError
        monkeypatch.setenv("ANTIGRAVITY_BIN", "/nonexistent/agy")

        def fail_start(cmd, **kwargs):
            raise FileNotFoundError(2, "No such file or directory", cmd[0])

        monkeypatch.setattr("backend.providers.llm.cli_runner.subprocess.run", fail_start)
        with pytest.raises(AntigravityError, match="could not start"):
            LLMFactory.get("antigravity").complete("s", "u")

    def test_timeout_raises_provider_error(self, monkeypatch):
        from backend.providers.llm.antigravity import AntigravityError
        monkeypatch.setenv("ANTIGRAVITY_BIN", "agy-test")
        monkeypatch.setenv("ANTIGRAVITY_TIMEOUT", "12")

        def fail_timeout(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

        monkeypatch.setattr("backend.providers.llm.cli_runner.subprocess.run", fail_timeout)
        with pytest.raises(AntigravityError, match="timed out after 12.0s"):
            LLMFactory.get("antigravity").complete("s", "u")

    def test_failed_authentication_raises(self, monkeypatch):
        from backend.providers.llm.antigravity import AntigravityError
        self._fake_run(monkeypatch, "", 1, "authentication required: run agy to sign in")
        with pytest.raises(AntigravityError, match="authentication required"):
            LLMFactory.get("antigravity").complete("s", "u")

    def test_unsupported_model_raises_without_switching(self, monkeypatch):
        from backend.providers.llm.antigravity import AntigravityError
        call_count = 0

        def run(cmd, **kwargs):
            nonlocal call_count
            call_count += 1
            return subprocess.CompletedProcess(
                cmd,
                1,
                json.dumps({
                    "conversation_id": "",
                    "status": "ERROR",
                    "response": "",
                    "error": 'invalid model selection (--model "does-not-exist"): unknown model',
                }),
                "",
            )

        monkeypatch.setattr("backend.providers.llm.cli_runner.subprocess.run", run)
        monkeypatch.setenv("ANTIGRAVITY_BIN", "agy-test")
        with pytest.raises(AntigravityError, match="invalid model selection"):
            LLMFactory.get("antigravity").complete("s", "u", model="does-not-exist")
        assert call_count == 1

    @pytest.mark.parametrize("status", ["CANCELED", "INTERRUPTED", "INVALID", "WAITING", "RUNNING"])
    def test_non_success_status_raises(self, monkeypatch, status):
        from backend.providers.llm.antigravity import AntigravityError
        self._fake_run(monkeypatch, json.dumps({
            "status": status,
            "response": "",
            "error": f"ended in {status}",
        }), 0)
        with pytest.raises(AntigravityError, match=status):
            LLMFactory.get("antigravity").complete("s", "u")

    @pytest.mark.parametrize("stdout", [
        "not json",
        "[]",
        json.dumps({"response": "missing status"}),
        json.dumps({"status": "SUCCESS"}),
        json.dumps({"status": "SUCCESS", "response": ""}),
        json.dumps({"status": "SUCCESS", "response": 123}),
        json.dumps({"status": "SUCCESS", "response": "ok", "usage": "bad"}),
        json.dumps({"status": "SUCCESS", "response": "ok", "usage": {"input_tokens": "NaN"}}),
    ])
    def test_malformed_output_raises(self, monkeypatch, stdout):
        from backend.providers.llm.antigravity import AntigravityError
        self._fake_run(monkeypatch, stdout, 0)
        with pytest.raises(AntigravityError, match="malformed"):
            LLMFactory.get("antigravity").complete("s", "u")

    def test_invalid_timeout_raises_provider_error(self, monkeypatch):
        from backend.providers.llm.antigravity import AntigravityError
        monkeypatch.setenv("ANTIGRAVITY_BIN", "agy-test")
        monkeypatch.setenv("ANTIGRAVITY_TIMEOUT", "abc")
        with pytest.raises(AntigravityError, match="ANTIGRAVITY_TIMEOUT"):
            LLMFactory.get("antigravity")

    def test_non_string_error_payload_formats_cleanly(self, monkeypatch):
        from backend.providers.llm.antigravity import AntigravityError
        self._fake_run(monkeypatch, json.dumps({
            "status": "ERROR",
            "error": {"code": "AUTH_FAILED", "msg": "token expired"},
        }), 1)
        with pytest.raises(AntigravityError, match="AUTH_FAILED"):
            LLMFactory.get("antigravity").complete("s", "u")
