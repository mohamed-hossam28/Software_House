"""Shared subprocess plumbing for LLM providers that drive a local CLI.

The prompt goes in on stdin so long prompts never hit the OS command-line
length limit; output is captured as UTF-8 text.
"""

import subprocess


class CLIProviderError(RuntimeError):
    pass


def run_cli(
    cmd: list[str],
    stdin: str,
    timeout: float,
    name: str,
    cwd: str | None = None,
) -> subprocess.CompletedProcess:
    """Run *cmd* with *stdin*; raise CLIProviderError when it cannot start or times out."""
    try:
        return subprocess.run(
            cmd,
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise CLIProviderError(f"{name} timed out after {timeout}s") from e
    except OSError as e:
        raise CLIProviderError(f"{name} could not start: {e}") from e
