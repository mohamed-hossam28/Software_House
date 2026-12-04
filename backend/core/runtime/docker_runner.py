"""
The Docker app runner: runs the generated app inside a container (ADR 0001).

There is deliberately no subprocess fallback: without a Docker engine, Runtime
verification is skipped with a reason, and the generated code never runs on
the host.

One container per Runtime verification:
  - built from a fixed template per stack (`docker_templates`); a stack with no
    template, or a database the container cannot provide, is skipped;
  - the workspace's `output/` folder mounted read-only, the app run as a
    non-root user with CPU and memory limits, its port published on a random
    free localhost port;
  - a writable venv volume (per container) and a persistent pip cache volume;
  - on every (re)start the app process is stopped, the data folder wiped, the
    dependencies installed (about a 5-minute timeout), and `main:app` started
    from the backend Layer root, all inside the same container;
  - removed by `stop()`, which is idempotent, and at interpreter exit as a
    safety net.

The `docker` CLI is driven through an injectable command executor, and the
clock, sleep and Docker Desktop launcher are injectable too, so the runner's
logic is unit-tested without Docker and without waiting.
"""
from __future__ import annotations

import atexit
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import httpx

from backend.core.runtime.docker_templates import (
    APP_PORT,
    CONTAINER_OUTPUT,
    PIP_CACHE_DIR,
    SUPPORTED_DATABASE_URLS,
    TEMPLATES,
    VENV_DIR,
    StackTemplate,
    template_for,
)
from backend.core.runtime.runner import RunnerUnavailable, RunSpec, StartFailed
from backend.core.workspace import OUTPUT_DIR, Workspace, workspace_path

logger = logging.getLogger(__name__)

#: Seconds to wait for the engine after launching Docker Desktop before the notice.
ENGINE_NOTICE_AFTER = 60.0
#: Seconds to keep waiting after the notice before Runtime verification is skipped.
ENGINE_GRACE_AFTER_NOTICE = 120.0
#: Seconds between engine checks while waiting.
ENGINE_POLL_INTERVAL = 2.0
#: Seconds one `docker info` engine check may take, kept short so the waits above hold.
ENGINE_PROBE_TIMEOUT = 5.0

#: Seconds `start`/`restart` wait for the app to accept connections (or crash).
#: The health Smoke check does the real `/health` polling afterwards.
APP_STARTUP_TIMEOUT = 60.0
APP_POLL_INTERVAL = 0.5
#: Seconds a missing PID file right after launch is not yet a crash: `docker exec -d`
#: returns before the start script has written it.
APP_PID_GRACE = 2.0

#: Seconds an image build may take.
BUILD_TIMEOUT = 900.0
#: Seconds an ordinary docker command may take.
COMMAND_TIMEOUT = 60.0

#: Persistent pip cache volume, shared by every run.
PIP_CACHE_VOLUME = "software-house-pip-cache"
#: Label on every container the runner creates.
LABEL = "software-house.runtime=1"

#: The environment variable the database URL is given in when the contract's is unsafe.
DEFAULT_DB_URL_ENV_VAR = "DATABASE_URL"
#: Names the LLM-written Persistence Contract may never set in the container.
RESERVED_ENV_VARS = frozenset({
    "PATH", "HOME", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV",
    "APP_DIR", "INSTALL_TIMEOUT", "USER", "SHELL",
})
_ENV_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

DOCKER_DESKTOP_WINDOWS = r"C:\Program Files\Docker\Docker\Docker Desktop.exe"

START_SCRIPT = "/opt/runtime/runtime.sh"

#: Folders never searched for requirements files.
_SKIP_DIRS = {"node_modules", ".venv", "venv", "__pycache__", ".git"}


@dataclass
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def output(self) -> str:
        return (self.stdout + ("\n" if self.stdout and self.stderr else "") + self.stderr).strip()


class DockerCommand(Protocol):
    """Runs `docker <args>`. Raises FileNotFoundError when there is no docker CLI
    and subprocess.TimeoutExpired when *timeout* passes."""

    def __call__(self, args: list[str], timeout: float | None = None) -> CommandResult: ...


def run_docker(args: list[str], timeout: float | None = None) -> CommandResult:
    """The real executor: the `docker` CLI through subprocess."""
    completed = subprocess.run(
        ["docker", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )
    return CommandResult(completed.returncode, completed.stdout or "", completed.stderr or "")


def launch_docker_desktop(platform: str = sys.platform) -> None:
    """Try to start Docker Desktop: Windows and macOS only; Linux runs no Desktop."""
    try:
        if platform == "win32":
            if os.path.exists(DOCKER_DESKTOP_WINDOWS):
                subprocess.Popen([DOCKER_DESKTOP_WINDOWS], close_fds=True)
        elif platform == "darwin":
            subprocess.Popen(["open", "-a", "Docker"], close_fds=True)
    except OSError as exc:
        logger.warning("[Runtime] Could not start Docker Desktop: %s", exc)


def highlighted_notice(message: str) -> None:
    """A notice the user cannot miss: a banner on the console and a log warning."""
    bar = "=" * 72
    print(f"\n\033[1;33m{bar}\n{message}\n{bar}\033[0m\n", file=sys.stderr, flush=True)
    logger.warning("[Runtime] %s", message)


# ── Safety net: containers left behind at interpreter exit ───────────────────

_LIVE_RUNNERS: set["DockerAppRunner"] = set()


def _stop_live_runners() -> None:
    for runner in list(_LIVE_RUNNERS):
        try:
            runner.stop()
        except Exception:  # noqa: BLE001 — best effort at exit
            pass


atexit.register(_stop_live_runners)


class DockerAppRunner:
    """The production app runner: the generated app in a Docker container."""

    def __init__(
        self,
        *,
        docker: DockerCommand = run_docker,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        start_engine: Callable[[], None] = launch_docker_desktop,
        notify: Callable[[str], None] = highlighted_notice,
        probe: Callable[[str], bool] | None = None,
        cpus: float | None = None,
        memory: str | None = None,
        engine_notice_after: float = ENGINE_NOTICE_AFTER,
        engine_grace_after_notice: float = ENGINE_GRACE_AFTER_NOTICE,
        engine_poll_interval: float = ENGINE_POLL_INTERVAL,
        app_startup_timeout: float = APP_STARTUP_TIMEOUT,
        app_poll_interval: float = APP_POLL_INTERVAL,
        app_pid_grace: float = APP_PID_GRACE,
    ):
        if cpus is None or memory is None:
            from backend.core.config import settings
            cpus = settings.runtime_docker_cpus if cpus is None else cpus
            memory = settings.runtime_docker_memory if memory is None else memory
        self._docker = docker
        self._clock = clock
        self._sleep = sleep
        self._start_engine = start_engine
        self._notify = notify
        self._probe = probe or _accepts_connections
        self.cpus = cpus
        self.memory = memory
        self.engine_notice_after = engine_notice_after
        self.engine_grace_after_notice = engine_grace_after_notice
        self.engine_poll_interval = engine_poll_interval
        self.app_startup_timeout = app_startup_timeout
        self.app_poll_interval = app_poll_interval
        self.app_pid_grace = app_pid_grace

        self.container: str | None = None
        self.venv_volume: str | None = None
        self.base_url: str | None = None
        self._spec: RunSpec | None = None
        self._requirements: list[str] = []      # workspace paths
        self._client: httpx.Client | None = None
        self._last_log = ""

    # ── AppRunner ────────────────────────────────────────────────────────────

    def start(self, workspace: Workspace, spec: RunSpec | None = None) -> str:
        spec = spec or RunSpec()
        self._spec = spec
        template, env = self._resolve(workspace, spec)
        self._ensure_engine()
        self._sweep_leftovers()
        self._build(template)
        self._requirements = _requirements_files(workspace, spec.backend_root)
        self._create_container(workspace, template, env)
        return self._launch_app()

    def client(self) -> httpx.Client:
        if self.base_url is None:
            raise RuntimeError("the app is not started")
        if self._client is None or str(self._client.base_url).rstrip("/") != self.base_url:
            self._close_client()
            self._client = httpx.Client(base_url=self.base_url, timeout=30.0)
        return self._client

    def restart(self) -> str:
        if self.container is None:
            raise RuntimeError("the app is not started")
        return self._launch_app()

    def logs(self, lines: int = 200) -> str:
        if self.container is None:
            return self._last_log
        try:
            result = self._docker(["exec", self.container, START_SCRIPT, "logs", str(lines)], timeout=COMMAND_TIMEOUT)
        except Exception as exc:  # noqa: BLE001
            return self._last_log or f"(could not read the app log: {exc})"
        if result.returncode == 0:
            self._last_log = result.stdout
            return result.stdout
        return self._last_log or result.output

    def stop(self) -> None:
        """Remove the container and its venv volume. Each is forgotten (and the runner
        leaves the exit safety net) only once its removal succeeded, so an interrupted
        or failed removal is retried by a later `stop()` or at interpreter exit."""
        self.base_url = None
        try:
            self._close_client()
            if self.container is not None:
                self.logs()  # keep the last log readable after removal
        finally:
            if self.container is not None and self._remove(["rm", "-f", "-v", self.container]):
                self.container = None
            if self.container is None and self.venv_volume is not None \
                    and self._remove(["volume", "rm", "-f", self.venv_volume]):
                self.venv_volume = None
            if self.container is None and self.venv_volume is None:
                _LIVE_RUNNERS.discard(self)

    def _remove(self, args: list[str]) -> bool:
        """Run a `docker rm`-style command; True once the object is gone. Never raises
        an Exception (an interrupt still propagates, leaving the state for a retry)."""
        try:
            result = self._docker(args, timeout=COMMAND_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 — removal must never raise
            logger.warning("[Runtime] docker %s failed: %s", " ".join(args), exc)
            return False
        if result.returncode == 0 or "no such" in result.output.lower():
            return True
        logger.warning("[Runtime] docker %s failed: %s", " ".join(args), result.output)
        return False

    def _sweep_leftovers(self) -> None:
        """Best effort: remove runtime containers (and their venv volumes) that no
        live runner in this process owns, e.g. left behind by a killed run."""
        owned = {runner.container for runner in list(_LIVE_RUNNERS)}
        try:
            result = self._docker(["ps", "-a", "--filter", f"label={LABEL}", "--format", "{{.Names}}"],
                                  timeout=COMMAND_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 — a sweep must never block a start
            logger.warning("[Runtime] Could not list leftover runtime containers: %s", exc)
            return
        if result.returncode != 0:
            return
        for name in result.stdout.split():
            if name in owned:
                continue
            logger.info("[Runtime] Removing the leftover runtime container %s", name)
            if self._remove(["rm", "-f", "-v", name]):
                self._remove(["volume", "rm", "-f", f"{name}-venv"])

    # ── Stack ────────────────────────────────────────────────────────────────

    def _resolve(self, workspace: Workspace, spec: RunSpec) -> tuple[StackTemplate, dict[str, str]]:
        """The template and container environment for *spec*, or RunnerUnavailable."""
        backend = workspace.abs_path(spec.backend_root)
        main = backend / "main.py"
        has_fastapi_main = main.is_file() and "fastapi" in main.read_text(encoding="utf-8", errors="replace").lower()
        backend_stack = spec.tech_stack.get("backend", "")
        template = template_for(backend_stack, has_fastapi_main)
        if template is None:
            supported = ", ".join(t.label for t in TEMPLATES)
            raise RunnerUnavailable(
                f"no Docker template for the backend stack {backend_stack or '(unknown, no FastAPI main.py)'!r}; "
                f"supported: {supported}")
        if not main.is_file():
            raise RunnerUnavailable(f"no {workspace_path(spec.backend_root).rstrip('/')}/main.py to start")

        env: dict[str, str] = {}
        if spec.database:
            url = SUPPORTED_DATABASE_URLS.get(spec.database.strip().lower())
            if url is None:
                raise RunnerUnavailable(
                    f"no Docker template for the database {spec.database!r} yet; "
                    f"supported: {', '.join(sorted(SUPPORTED_DATABASE_URLS))}")
            env[_safe_db_url_env_var(spec.db_url_env_var)] = url
        return template, env

    # ── Engine ───────────────────────────────────────────────────────────────

    def _engine_up(self) -> bool:
        try:
            return self._docker(["info", "--format", "{{.ServerVersion}}"],
                                timeout=ENGINE_PROBE_TIMEOUT).returncode == 0
        except FileNotFoundError:
            raise RunnerUnavailable("the docker CLI is not installed") from None
        except subprocess.TimeoutExpired:
            return False

    def _ensure_engine(self) -> None:
        """Return once the engine is up; otherwise start Docker Desktop, notify at
        60 s, wait 120 s more, then raise RunnerUnavailable."""
        if self._engine_up():
            return
        logger.info("[Runtime] Docker engine is not running; trying to start Docker Desktop")
        self._start_engine()
        if self._wait_for_engine(self.engine_notice_after):
            return
        self._notify(
            f"Docker is still not running after {self.engine_notice_after:g} s. Start Docker Desktop now: "
            f"Runtime verification waits {self.engine_grace_after_notice:g} s more, then is skipped.")
        if self._wait_for_engine(self.engine_grace_after_notice):
            return
        raise RunnerUnavailable(
            f"Docker engine is not running (waited {self.engine_notice_after + self.engine_grace_after_notice:g} s)")

    def _wait_for_engine(self, seconds: float) -> bool:
        deadline = self._clock() + seconds
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                return False
            self._sleep(min(self.engine_poll_interval, remaining))
            if self._engine_up():
                return True

    # ── Image and container ──────────────────────────────────────────────────

    def _docker_or_skip(self, args: list[str], what: str, timeout: float = COMMAND_TIMEOUT) -> CommandResult:
        """`docker <args>`; a timeout is a Docker-side failure: RunnerUnavailable."""
        try:
            return self._docker(args, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RunnerUnavailable(f"{what} timed out after {timeout:g} s") from None

    def _build(self, template: StackTemplate) -> None:
        tag = template.image_tag
        if self._docker_or_skip(["image", "inspect", tag], "checking for the runtime image").returncode == 0:
            return
        logger.info("[Runtime] Building the %s runtime image %s", template.label, tag)
        with tempfile.TemporaryDirectory(prefix="sh-runtime-") as context:
            for name, text in (("Dockerfile", template.dockerfile), ("runtime.sh", template.start_script)):
                Path(context, name).write_text(text, encoding="utf-8", newline="\n")
            result = self._docker_or_skip(["build", "-t", tag, context],
                                          f"building the {template.label} runtime image", timeout=BUILD_TIMEOUT)
        if result.returncode != 0:
            raise RunnerUnavailable(
                f"could not build the {template.label} runtime image: {_tail(result.output, 20)}")

    def _create_container(self, workspace: Workspace, template: StackTemplate, env: dict[str, str]) -> None:
        name = f"software-house-runtime-{uuid.uuid4().hex[:12]}"
        self.venv_volume = f"{name}-venv"
        self.container = name
        _LIVE_RUNNERS.add(self)
        assert self._spec is not None
        env = {**env, "APP_DIR": _container_path(self._spec.backend_root),
               "INSTALL_TIMEOUT": str(int(self._spec.install_timeout))}
        args = docker_run_args(
            name=name, image=template.image_tag, output_dir=str(workspace.output_dir.resolve()),
            venv_volume=self.venv_volume, cpus=self.cpus, memory=self.memory, env=env,
        )
        result = self._docker_or_skip(args, "creating the runtime container")
        if result.returncode != 0:
            raise RunnerUnavailable(f"could not create the runtime container: {_tail(result.output, 20)}")
        port = self._docker_or_skip(["port", name, f"{APP_PORT}/tcp"], "reading the runtime container's port")
        if port.returncode != 0 or ":" not in port.stdout:
            raise RunnerUnavailable(f"could not read the runtime container's port: {port.output}")
        host_port = port.stdout.strip().splitlines()[0].rsplit(":", 1)[1]
        self.base_url = f"http://127.0.0.1:{host_port}"
        logger.info("[Runtime] Container %s serves on %s", name, self.base_url)

    # ── App process ──────────────────────────────────────────────────────────

    def _launch_app(self) -> str:
        """Stop the app, wipe the data folder, install the dependencies, start the
        app, and wait until it accepts connections. Raises StartFailed."""
        assert self.container is not None and self.base_url is not None and self._spec is not None
        self._close_client()
        self._exec(["stop"], timeout=COMMAND_TIMEOUT, check=True)
        self._install()
        self._exec(["run"], timeout=COMMAND_TIMEOUT, check=True, detach=True)
        self._wait_for_app()
        return self.base_url

    def _install(self) -> None:
        assert self._spec is not None
        files = [_container_path(path) for path in self._requirements]
        try:
            result = self._exec(["install", *files], timeout=self._spec.install_timeout + 30)
        except subprocess.TimeoutExpired:
            log = self.logs()
            raise StartFailed("install", f"dependency install timed out after {self._spec.install_timeout:g}s",
                              log=log, files=self._requirements) from None
        if result.returncode != 0:
            self._last_log = result.output
            reason = (f"timed out after {self._spec.install_timeout:g}s" if result.returncode == 124
                      else f"exit code {result.returncode}")
            raise StartFailed(
                "install",
                f"dependency install failed ({reason}) for {', '.join(self._requirements) or 'the template'}",
                log=result.output, files=self._requirements)

    def _wait_for_app(self) -> None:
        """Until the app accepts connections; a dead app process raises StartFailed
        with its log. On timeout it returns: the health Smoke check reports it.

        `alive` exits 2 while there is no PID file yet: right after the detached
        launch that is tolerated for `app_pid_grace` seconds, then it is a crash."""
        launched = self._clock()
        deadline = launched + self.app_startup_timeout
        while True:
            alive = self._exec(["alive"], timeout=COMMAND_TIMEOUT).returncode
            if alive == 2 and self._clock() - launched < self.app_pid_grace:
                pass  # the start script has not written its PID file yet
            elif alive != 0:
                log = self.logs()
                raise StartFailed("crash", "the app process exited while starting", log=log)
            elif self._probe(self.base_url):
                return
            remaining = deadline - self._clock()
            if remaining <= 0:
                logger.warning("[Runtime] The app did not accept connections within %gs", self.app_startup_timeout)
                return
            self._sleep(min(self.app_poll_interval, remaining))

    def _exec(self, script_args: list[str], *, timeout: float, check: bool = False,
              detach: bool = False) -> CommandResult:
        args = ["exec", *(["-d"] if detach else []), self.container, START_SCRIPT, *script_args]
        result = self._docker(args, timeout=timeout)
        if check and result.returncode != 0:
            raise RuntimeError(f"`{START_SCRIPT} {script_args[0]}` failed in the container: {result.output}")
        return result

    def _close_client(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            finally:
                self._client = None


def docker_run_args(
    *, name: str, image: str, output_dir: str, venv_volume: str, cpus: float, memory: str,
    env: dict[str, str],
) -> list[str]:
    """`docker run` arguments: read-only code, non-root, limited, random localhost port."""
    args = [
        "run", "-d", "--name", name, "--label", LABEL, "--init",
        "--user", "10001:10001",
        "--cpus", f"{cpus:g}", "--memory", memory, "--pids-limit", "512",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--mount", f"type=bind,{_csv_field('source=' + output_dir)},target={CONTAINER_OUTPUT},readonly",
        "--mount", f"type=volume,source={venv_volume},target={VENV_DIR}",
        "--mount", f"type=volume,source={PIP_CACHE_VOLUME},target={PIP_CACHE_DIR}",
        "-p", f"127.0.0.1::{APP_PORT}",
    ]
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    return [*args, image]


def _csv_field(field: str) -> str:
    """One field of Docker's comma-separated --mount value, CSV-quoted when it must be."""
    if any(c in field for c in ',"\r\n'):
        return '"' + field.replace('"', '""') + '"'
    return field


def _safe_db_url_env_var(name: str | None) -> str:
    """The contract's database URL variable, or DATABASE_URL when it is not a plain,
    non-reserved environment variable name (the contract is LLM-written)."""
    if name and _ENV_VAR_NAME.fullmatch(name) and name.upper() not in RESERVED_ENV_VARS:
        return name
    if name:
        logger.warning("[Runtime] Unsafe database URL variable %r in the Persistence Contract; using %s",
                       name, DEFAULT_DB_URL_ENV_VAR)
    return DEFAULT_DB_URL_ENV_VAR


def _requirements_files(workspace: Workspace, backend_root: str) -> list[str]:
    """Workspace paths of every requirements file under the backend Layer root, its own first."""
    root = workspace.abs_path(backend_root)
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        found += [Path(dirpath, f) for f in sorted(filenames)
                  if f.startswith("requirements") and f.endswith(".txt")]
    paths = [workspace_path(p.relative_to(workspace.root).as_posix()) for p in found]
    return sorted(paths, key=lambda p: (p.count("/"), p))


def _container_path(path: str) -> str:
    """Container path of a workspace path: 'output/backend/x' -> '/workspace/output/backend/x'."""
    rel = workspace_path(path)[len(OUTPUT_DIR):].rstrip("/")
    return f"{CONTAINER_OUTPUT}{rel}"


def _accepts_connections(base_url: str) -> bool:
    """True once anything answers HTTP at *base_url* (any status)."""
    try:
        httpx.get(f"{base_url}/health", timeout=2.0)
        return True
    except httpx.HTTPError:
        return False


def _tail(text: str, lines: int) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])
