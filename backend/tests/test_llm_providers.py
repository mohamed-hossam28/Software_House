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
            "agent_router", "claude_code", "codex", "opencode",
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
