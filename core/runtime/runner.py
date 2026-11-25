"""
The app runner seam: how Runtime verification starts the generated app.

An app runner starts the app from the workspace's output folders and hands back
its base URL and an HTTP client bound to it; it can restart the app, read its
recent log, and stop it. Runtime verification always stops it, including on
errors.

A runner that cannot run anything at all (no container engine, no template for
the stack) raises `RunnerUnavailable` from `start`, and Runtime verification is
skipped with that reason. Any other failure to start is the app's failure.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import httpx

from core.workspace import Workspace

#: Skip reason while the Docker app runner does not exist yet.
DOCKER_RUNNER_MISSING = "Docker app runner not available yet"


class RunnerUnavailable(RuntimeError):
    """The runner cannot run the app at all; Runtime verification is skipped with this reason."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@runtime_checkable
class AppRunner(Protocol):
    """Starts, restarts, reads and stops the generated app."""

    def start(self, workspace: Workspace) -> str:
        """Start the app from *workspace*'s output folders; return its base URL.

        Raises RunnerUnavailable when the runner cannot run anything at all.
        """
        ...

    def client(self) -> httpx.Client:
        """An HTTP client whose base URL is the started app's."""
        ...

    def restart(self) -> str:
        """Restart the app from the current files (after a repair); return its base URL."""
        ...

    def logs(self, lines: int = 200) -> str:
        """The app's most recent log lines (tracebacks included)."""
        ...

    def stop(self) -> None:
        """Stop the app and release everything it holds. Safe to call more than once,
        and after a failed or never-completed start."""
        ...


class UnavailableAppRunner:
    """A runner that can never start anything: every start is skipped with *reason*."""

    def __init__(self, reason: str):
        self.reason = reason

    def start(self, workspace: Workspace) -> str:
        raise RunnerUnavailable(self.reason)

    def client(self) -> httpx.Client:
        raise RunnerUnavailable(self.reason)

    def restart(self) -> str:
        raise RunnerUnavailable(self.reason)

    def logs(self, lines: int = 200) -> str:
        return ""

    def stop(self) -> None:
        return None


def default_app_runner() -> AppRunner:
    """The production runner for RUNTIME_VERIFICATION=docker.

    The Docker app runner arrives in a later ticket; until then every run is
    skipped with a clear reason instead of failing.
    """
    return UnavailableAppRunner(DOCKER_RUNNER_MISSING)
