"""LLM provider backed by the opencode CLI (`opencode run`), natively or inside WSL.

Each completion is one headless `opencode run --format json` call on opencode's
own login and model config, so no API key is needed here. opencode has no
system-prompt flag, so the system prompt leads the message. It runs in a fresh
empty temp directory without `--auto`, so it has no project files to touch and
no permission is auto-approved.

Settings (environment):
  OPENCODE_WSL_DISTRO  WSL distro to run in (default "Ubuntu" on Windows);
                       set it empty to run a native opencode binary
  OPENCODE_BIN         binary path; "~/" expands to the home directory inside
                       WSL (default "~/.opencode/bin/opencode" in WSL, else
                       "opencode" from PATH)
  OPENCODE_TIMEOUT     seconds per call (default 900)
"""

import json
import os
import shutil
import tempfile
from typing import Callable, Optional

from backend.core.config import PROVIDER_DEFAULT_MODELS
from backend.providers.llm.base import BaseLLMProvider, LLMResponse
from backend.providers.llm.cli_runner import CLIProviderError, run_cli

DEFAULT_MODEL = PROVIDER_DEFAULT_MODELS["opencode"]
DEFAULT_TIMEOUT = 900.0
DEFAULT_WSL_BIN = "~/.opencode/bin/opencode"

#: Runs inside WSL: make an empty temp dir, run the binary ($0) there with
#: the remaining args, then remove the dir and keep the binary's exit code.
_WSL_SCRIPT = (
    'd=$(mktemp -d) && cd "$d" || exit 1; '
    'b="$0"; case "$b" in "~/"*) b="$HOME/${b#"~/"}";; esac; '
    '"$b" "$@"; s=$?; cd /; rm -rf "$d"; exit $s'
)

_TEXT_ONLY = "Answer with text only. Do not use any tools, files or commands."


class OpenCodeError(CLIProviderError):
    pass


class OpenCodeProvider(BaseLLMProvider):

    def __init__(self, api_key: str | None = None, timeout: float | None = None):
        # api_key is accepted for factory compatibility and ignored: opencode
        # authenticates with its own config.
        default_distro = "Ubuntu" if os.name == "nt" else ""
        self.distro = os.environ.get("OPENCODE_WSL_DISTRO", default_distro).strip()
        if self.distro:
            self.binary = os.environ.get("OPENCODE_BIN") or DEFAULT_WSL_BIN
        else:
            self.binary = os.environ.get("OPENCODE_BIN") or shutil.which("opencode")
            if not self.binary:
                raise OpenCodeError(
                    "opencode not found on PATH. Install it, set OPENCODE_BIN, "
                    "or set OPENCODE_WSL_DISTRO to run it inside WSL."
                )
        self.timeout = timeout or float(os.environ.get("OPENCODE_TIMEOUT", DEFAULT_TIMEOUT))

    @property
    def provider_name(self) -> str:
        return "opencode"

    def build_command(self, model: str) -> list[str]:
        args = ["run", "--format", "json", "--archived", "-m", model]
        if self.distro:
            return ["wsl.exe", "-d", self.distro, "-e", "sh", "-c", _WSL_SCRIPT, self.binary, *args]
        return [self.binary, *args]

    @staticmethod
    def build_message(system_prompt: str, user_message: str) -> str:
        system = f"{system_prompt.strip()}\n\n{_TEXT_ONLY}" if system_prompt else _TEXT_ONLY
        return f"<system>\n{system}\n</system>\n\n{user_message}"

    def complete(
        self,
        system_prompt: str,
        user_message:  str,
        model:         str   = DEFAULT_MODEL,
        max_tokens:    int   = 8192,
        temperature:   float = 0.2,
        stream:        bool  = False,
        chunk_callback: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        # max_tokens and temperature have no CLI equivalent and are ignored.
        model = model or DEFAULT_MODEL
        stdin = self.build_message(system_prompt, user_message)
        if self.distro:
            proc = run_cli(self.build_command(model), stdin, self.timeout, "opencode run")
        else:
            with tempfile.TemporaryDirectory(prefix="opencode_llm_") as workdir:
                proc = run_cli(self.build_command(model), stdin, self.timeout, "opencode run", cwd=workdir)

        text, input_tokens, output_tokens = self.parse_events(proc)
        if stream and chunk_callback and text:
            chunk_callback(text)
        return LLMResponse(
            text          = text,
            input_tokens  = input_tokens,
            output_tokens = output_tokens,
            model         = model,
            provider      = self.provider_name,
        )

    @staticmethod
    def parse_events(proc) -> tuple[str, int, int]:
        """Join the text parts of the JSON event stream and sum step token usage."""
        texts: list[str] = []
        input_tokens = output_tokens = 0
        for line in (proc.stdout or "").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            part = event.get("part") or {}
            if event.get("type") == "error":
                detail = event.get("error") or part or event
                raise OpenCodeError(f"opencode run failed: {json.dumps(detail)[:2000]}")
            if event.get("type") == "text" and part.get("text"):
                texts.append(part["text"])
            elif event.get("type") == "step_finish":
                tokens = part.get("tokens") or {}
                cache = tokens.get("cache") or {}
                input_tokens += tokens.get("input", 0) + cache.get("read", 0) + cache.get("write", 0)
                output_tokens += tokens.get("output", 0) + tokens.get("reasoning", 0)
        text = "".join(texts)
        if not text:
            detail = (proc.stderr or proc.stdout or "").strip()[:2000]
            raise OpenCodeError(f"opencode run exited {proc.returncode} with no reply text: {detail}")
        return text, input_tokens, output_tokens
