"""Completion provider backed by saved local Codex CLI sessions."""

import json
import os
import shutil
import tempfile
from typing import Callable, Optional

from backend.core.config import PROVIDER_DEFAULT_MODELS
from backend.providers.llm.base import BaseLLMProvider, LLMResponse
from backend.providers.llm.cli_runner import CLIProviderError, run_cli


class CodexError(CLIProviderError):
    pass


class CodexProvider(BaseLLMProvider):
    def __init__(self, api_key: str | None = None, timeout: float | None = None):
        self.executable = os.environ.get("CODEX_BIN") or shutil.which("codex")
        if not self.executable:
            raise CodexError("Codex CLI not found on PATH. Install it or set CODEX_BIN.")
        self.timeout = timeout or float(os.environ.get("CODEX_TIMEOUT", "900"))

    @property
    def provider_name(self) -> str:
        return "codex"

    def complete(
        self,
        system_prompt: str,
        user_message: str,
        model: str = "",
        max_tokens: int = 8192,
        temperature: float = 0.2,
        stream: bool = False,
        chunk_callback: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        model = model or PROVIDER_DEFAULT_MODELS[self.provider_name]
        cmd = [
            self.executable, "exec", "--json", "--skip-git-repo-check",
            "--ignore-user-config", "--sandbox", "read-only",
            "-c", 'approval_policy="never"',
        ]
        cmd.extend(["--model", model, "-"])

        # Codex exec accepts a single prompt. Its CLI controls sampling and output limits.
        prompt = f"{system_prompt}\n\nUser request:\n{user_message}" if system_prompt else user_message
        with tempfile.TemporaryDirectory(prefix="codex_llm_") as workdir:
            proc = run_cli(cmd, stdin=prompt, timeout=self.timeout,
                           name="codex exec", cwd=workdir)

        answer = ""
        usage = None
        failure = ""
        try:
            for line in proc.stdout.splitlines():
                if not line.strip():
                    continue
                event = json.loads(line)
                kind = event.get("type")
                if kind == "item.completed" and event["item"]["type"] == "agent_message":
                    answer = event["item"]["text"]
                elif kind == "turn.completed":
                    usage = event["usage"]
                elif kind == "turn.failed":
                    failure = event["error"]["message"]
        except (json.JSONDecodeError, AttributeError, KeyError, TypeError) as exc:
            raise CodexError("codex exec returned invalid JSON events") from exc

        if proc.returncode != 0 or failure or usage is None or not answer.strip():
            detail = (failure or proc.stderr or "No completed turn with a final message.").strip()
            raise CodexError(f"codex exec failed ({proc.returncode}): {detail[-2000:]}")

        if stream and chunk_callback:
            chunk_callback(answer)
        return LLMResponse(
            text=answer,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            model=model,
            provider=self.provider_name,
        )
