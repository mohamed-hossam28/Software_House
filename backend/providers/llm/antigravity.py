"""LLM provider backed by the local Antigravity CLI (`agy -p`).

Runs each completion as a single-turn headless `agy -p` call using the CLI's
cached local authentication (no API key required in Software House). Calls run
inside an empty temporary directory with terminal sandboxing and slash commands
disabled so prompts stay isolated from the project workspace.
"""

import json
import math
import os
import shutil
import subprocess
import tempfile
from typing import Callable, Optional

from backend.core.config import PROVIDER_DEFAULT_MODELS
from backend.providers.llm.base import BaseLLMProvider, LLMResponse
from backend.providers.llm.cli_runner import CLIProviderError, run_cli

DEFAULT_TIMEOUT = 900.0
_TEXT_ONLY = "Answer with text only. Do not use any tools, files or commands."


class AntigravityError(CLIProviderError):
    """Error raised when the Antigravity CLI fails or returns unusable output."""


class AntigravityProvider(BaseLLMProvider):
    """Completion provider backed by non-interactive `agy -p` invocations."""

    def __init__(self, api_key: str | None = None, timeout: float | None = None):
        # api_key is accepted for factory compatibility and ignored: the CLI
        # authenticates with its own local login.
        self.executable = os.environ.get("ANTIGRAVITY_BIN") or shutil.which("agy")
        if not self.executable:
            raise AntigravityError(
                "Antigravity CLI ('agy') not found on PATH. Install it or set ANTIGRAVITY_BIN."
            )
        raw_timeout = timeout if timeout is not None else os.environ.get("ANTIGRAVITY_TIMEOUT") or DEFAULT_TIMEOUT
        try:
            self.timeout = float(raw_timeout)
        except (TypeError, ValueError) as exc:
            raise AntigravityError(f"Invalid ANTIGRAVITY_TIMEOUT value: {raw_timeout!r}") from exc
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise AntigravityError(f"Invalid ANTIGRAVITY_TIMEOUT value: {raw_timeout!r}")

    @property
    def provider_name(self) -> str:
        return "antigravity"

    def build_command(self, model: str) -> list[str]:
        """Build the non-interactive `agy -p` command with workspace isolation flags."""
        return [
            self.executable,
            "-p",
            "--output-format", "json",
            "--input-format", "text",
            "--model", model,
            "--disable-slash-commands",
            "--sandbox",
        ]

    @staticmethod
    def build_message(system_prompt: str, user_message: str) -> str:
        """Combine system instructions and user message for stdin delivery."""
        system = f"{system_prompt.strip()}\n\n{_TEXT_ONLY}" if system_prompt and system_prompt.strip() else _TEXT_ONLY
        return f"<system>\n{system}\n</system>\n\n{user_message}"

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
        # max_tokens and temperature are managed by the CLI and ignored here.
        model = model or PROVIDER_DEFAULT_MODELS[self.provider_name]
        stdin = self.build_message(system_prompt, user_message)

        with tempfile.TemporaryDirectory(prefix="antigravity_llm_") as workdir:
            try:
                proc = run_cli(
                    self.build_command(model),
                    stdin=stdin,
                    timeout=self.timeout,
                    name="agy -p",
                    cwd=workdir,
                )
            except CLIProviderError as exc:
                raise AntigravityError(str(exc)) from exc

        text, input_tokens, output_tokens = self.parse_output(proc)
        if stream and chunk_callback and text:
            chunk_callback(text)

        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model,
            provider=self.provider_name,
        )

    @staticmethod
    def parse_output(proc: subprocess.CompletedProcess) -> tuple[str, int, int]:
        """Validate and extract `(text, input_tokens, output_tokens)` from `agy -p` JSON."""
        try:
            payload = json.loads(proc.stdout)
        except (json.JSONDecodeError, TypeError) as exc:
            detail = (proc.stderr or proc.stdout or "").strip()[:2000]
            if proc.returncode != 0:
                raise AntigravityError(
                    f"agy -p exited {proc.returncode} without JSON output: {detail}"
                ) from exc
            raise AntigravityError(
                f"agy -p returned malformed JSON output: {detail}"
            ) from exc

        if not isinstance(payload, dict):
            raise AntigravityError(
                f"agy -p exited {proc.returncode} with malformed JSON output: expected object"
            )

        status = payload.get("status")
        has_status = isinstance(status, str) and bool(status)
        if proc.returncode != 0 or payload.get("error") or (has_status and status != "SUCCESS"):
            status_label = status if has_status else f"exit {proc.returncode}"
            raise AntigravityError(f"agy -p failed ({status_label}): {_format_error_detail(payload, proc)}")

        if not has_status:
            raise AntigravityError("agy -p returned malformed JSON output: missing 'status'")

        text = payload.get("response")
        if not isinstance(text, str) or not text.strip():
            raise AntigravityError("agy -p returned malformed JSON output: missing or empty 'response'")

        usage = payload.get("usage")
        if usage is None:
            usage = {}
        elif not isinstance(usage, dict):
            raise AntigravityError("agy -p returned malformed JSON output: invalid 'usage'")

        try:
            input_tokens = _parse_token_count(usage.get("input_tokens"))
            output_tokens = _parse_token_count(usage.get("output_tokens"))
        except (TypeError, ValueError) as exc:
            raise AntigravityError("agy -p returned malformed JSON output: invalid 'usage'") from exc

        return text, input_tokens, output_tokens


def _format_error_detail(payload: dict, proc: subprocess.CompletedProcess) -> str:
    raw = payload.get("error") or proc.stderr or payload.get("response") or ""
    text = raw if isinstance(raw, str) else json.dumps(raw)
    return text.strip()[:2000]


def _parse_token_count(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"Invalid token count: {value!r}")
    return int(value)
