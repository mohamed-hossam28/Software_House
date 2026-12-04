"""
The app runner seam: how Runtime verification starts the generated app.

An app runner starts the app from the workspace's output folders and hands back
its base URL and an HTTP client bound to it; it can restart the app, read its
recent log, and stop it. Runtime verification always stops it, including on
errors.

A runner that cannot run anything at all (no container engine, no template for
the stack) raises `RunnerUnavailable` from `start`, and Runtime verification is
skipped with that reason. An app whose dependencies fail to install, or that
crashes while starting, raises `StartFailed` with its kind and log. Any other
failure to start is the app's failure too.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import httpx

from backend.core.workspace import BACKEND_ROOT, Workspace

if TYPE_CHECKING:
    from backend.core.state import ProjectState

#: Seconds a dependency install may take before it counts as an install failure.
DEFAULT_INSTALL_TIMEOUT = 300.0

#: The kinds of `StartFailed`: the dependency install failed, or the app crashed starting.
StartFailureKind = Literal["install", "crash"]


@dataclass(frozen=True)
class RunSpec:
    """What a runner needs to know about the run to start its app.

    Built from the run's state by `RunSpec.from_state`; every field has a default
    so tests can build one by hand.
    """
    #: The architecture's tech stack, e.g. {"backend": "FastAPI (Python 3.12)"}.
    tech_stack: dict[str, str] = field(default_factory=dict)
    #: The Persistence Contract's database (a DB_ORM_MAP key, e.g. "SQLite"); "" when unknown.
    database: str = ""
    #: The env var the generated app reads its database URL from.
    db_url_env_var: str = "DATABASE_URL"
    #: The Persistence Contract's placeholder database URL.
    default_db_url: str = ""
    #: The backend Layer root the app is started from (`main:app`).
    backend_root: str = BACKEND_ROOT
    #: Seconds the dependency install may take.
    install_timeout: float = DEFAULT_INSTALL_TIMEOUT

    @classmethod
    def from_state(cls, state: "ProjectState", install_timeout: float | None = None) -> "RunSpec":
        """The run spec for *state*'s run; the install timeout defaults to the setting."""
        if install_timeout is None:
            from backend.core.config import settings
            install_timeout = settings.runtime_install_timeout
        contract = state.architecture.persistence_contract
        return cls(
            tech_stack=dict(state.architecture.tech_stack),
            database=contract.database,
            db_url_env_var=contract.db_url_env_var,
            default_db_url=contract.default_url,
            install_timeout=install_timeout,
        )


class RunnerUnavailable(RuntimeError):
    """The runner cannot run the app at all; Runtime verification is skipped with this reason."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class StartFailed(RuntimeError):
    """The app could not be started: its dependency install failed, or it crashed starting.

    *kind* says which, so repair can route it: an `install` failure goes to the
    owner of the requirements file(s) in *files*, a `crash` to the file named in
    the traceback in *log*. *log* is the install output or the app's log.
    """

    def __init__(self, kind: StartFailureKind, message: str, log: str = "", files: list[str] | None = None):
        super().__init__(message)
        self.kind = kind
        self.log = log
        self.files = list(files or [])


@runtime_checkable
class AppRunner(Protocol):
    """Starts, restarts, reads and stops the generated app."""

    def start(self, workspace: Workspace, spec: RunSpec) -> str:
        """Start the app from *workspace*'s output folders as *spec* describes; return its base URL.

        Raises RunnerUnavailable when the runner cannot run anything at all, and
        StartFailed when the app's install fails or the app crashes starting.
        """
        ...

    def client(self) -> httpx.Client:
        """An HTTP client whose base URL is the started app's."""
        ...

    def restart(self) -> str:
        """Restart the app from the current files (after a repair); return its base URL.

        The base URL may change, so callers must fetch `client()` again afterwards.
        Raises StartFailed like `start`.
        """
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

    def start(self, workspace: Workspace, spec: RunSpec | None = None) -> str:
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
    """The production runner: the Docker app runner when RUNTIME_VERIFICATION=docker.

    There is deliberately no subprocess fallback (ADR 0001); with the setting off
    nothing is ever started.
    """
    from backend.core.config import settings

    if settings.runtime_verification == "docker":
        from backend.core.runtime.docker_runner import DockerAppRunner
        return DockerAppRunner()
    return UnavailableAppRunner(f"RUNTIME_VERIFICATION={settings.runtime_verification}")
