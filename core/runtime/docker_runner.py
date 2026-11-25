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
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import httpx

from core.runtime.docker_templates import (
    APP_PORT,
    CONTAINER_OUTPUT,
    PIP_CACHE_DIR,
    SUPPORTED_DATABASE_URLS,
    TEMPLATES,
    VENV_DIR,
    StackTemplate,
    template_for,
)
from core.runtime.runner import RunnerUnavailable, RunSpec, StartFailed
from core.workspace import OUTPUT_DIR, Workspace, workspace_path

logger = logging.getLogger(__name__)

#: Seconds to wait for the engine after launching Docker Desktop before the notice.
ENGINE_NOTICE_AFTER = 60.0
#: Seconds to keep waiting after the notice before Runtime verification is skipped.
ENGINE_GRACE_AFTER_NOTICE = 120.0
#: Seconds between engine checks while waiting.
ENGINE_POLL_INTERVAL = 2.0

#: Seconds `start`/`restart` wait for the app to accept connections (or crash).
#: The health Smoke check does the real `/health` polling afterwards.
APP_STARTUP_TIMEOUT = 60.0
APP_POLL_INTERVAL = 0.5

#: Seconds an image build may take.
BUILD_TIMEOUT = 900.0
#: Seconds an ordinary docker command may take.
COMMAND_TIMEOUT = 60.0

#: Persistent pip cache volume, shared by every run.
PIP_CACHE_VOLUME = "software-house-pip-cache"
#: Label on every container the runner creates.
LABEL = "software-house.runtime=1"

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
    ):
        if cpus is None or memory is None:
            from core.config import settings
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
        self._close_client()
        container, volume = self.container, self.venv_volume
        if container is not None:
            self.logs()  # keep the last log readable after removal
        self.container = self.venv_volume = self.base_url = None
        _LIVE_RUNNERS.discard(self)
        for args in ([["rm", "-f", "-v", container]] if container else []) + \
                    ([["volume", "rm", "-f", volume]] if volume else []):
            try:
                self._docker(args, timeout=COMMAND_TIMEOUT)
            except Exception as exc:  # noqa: BLE001 — removal must never raise
                logger.warning("[Runtime] docker %s failed: %s", " ".join(args), exc)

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
            env[spec.db_url_env_var or "DATABASE_URL"] = url
        return template, env

    # ── Engine ───────────────────────────────────────────────────────────────

    def _engine_up(self) -> bool:
        try:
            return self._docker(["info", "--format", "{{.ServerVersion}}"], timeout=COMMAND_TIMEOUT).returncode == 0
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

    def _build(self, template: StackTemplate) -> None:
        tag = template.image_tag
        if self._docker(["image", "inspect", tag], timeout=COMMAND_TIMEOUT).returncode == 0:
            return
        logger.info("[Runtime] Building the %s runtime image %s", template.label, tag)
        with tempfile.TemporaryDirectory(prefix="sh-runtime-") as context:
            for name, text in (("Dockerfile", template.dockerfile), ("runtime.sh", template.start_script)):
                Path(context, name).write_text(text, encoding="utf-8", newline="\n")
            try:
                result = self._docker(["build", "-t", tag, context], timeout=BUILD_TIMEOUT)
            except subprocess.TimeoutExpired:
                raise RunnerUnavailable(f"building the {template.label} runtime image timed out") from None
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
        result = self._docker(args, timeout=COMMAND_TIMEOUT)
        if result.returncode != 0:
            raise RunnerUnavailable(f"could not create the runtime container: {_tail(result.output, 20)}")
        port = self._docker(["port", name, f"{APP_PORT}/tcp"], timeout=COMMAND_TIMEOUT)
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
        with its log. On timeout it returns: the health Smoke check reports it."""
        deadline = self._clock() + self.app_startup_timeout
        while True:
            if self._exec(["alive"], timeout=COMMAND_TIMEOUT).returncode != 0:
                log = self.logs()
                raise StartFailed("crash", "the app process exited while starting", log=log)
            if self._probe(self.base_url):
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
        "--mount", f"type=bind,source={output_dir},target={CONTAINER_OUTPUT},readonly",
        "--mount", f"type=volume,source={venv_volume},target={VENV_DIR}",
        "--mount", f"type=volume,source={PIP_CACHE_VOLUME},target={PIP_CACHE_DIR}",
        "-p", f"127.0.0.1::{APP_PORT}",
    ]
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    return [*args, image]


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
