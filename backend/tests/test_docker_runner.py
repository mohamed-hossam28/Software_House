"""
The Docker app runner, driven through a fake `docker` command executor and a
fake clock: no Docker engine needed and no real waiting.
"""
from __future__ import annotations

import csv
import logging
import subprocess

import pytest

from backend.core.config import settings
from backend.core.runtime import RunnerUnavailable, RunSpec, StartFailed, UnavailableAppRunner, default_app_runner
from backend.core.runtime import docker_runner
from backend.core.runtime.docker_runner import PIP_CACHE_VOLUME, CommandResult, DockerAppRunner, docker_run_args
from backend.core.runtime.verification import verify_runtime
from backend.core.state import ProjectState, RuntimeVerdict
from backend.tests.fixtures.fake_app_runner import FakeAppRunner

FASTAPI_MAIN = "from fastapi import FastAPI\n\napp = FastAPI()\n"
SQLITE_SPEC = RunSpec(tech_stack={"backend": "FastAPI (Python 3.12)"}, database="SQLite", install_timeout=300)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeDocker:
    """Records every `docker` call; answers from overridable per-command results."""

    def __init__(self, clock: FakeClock | None = None, engine_up_at: float | None = 0.0,
                 image_exists: bool = True, install: CommandResult | None = None,
                 alive: int | list[int] = 0, app_log: str = "INFO: Application startup complete.\n",
                 missing_cli: bool = False, leftovers: list[str] | None = None):
        self.clock = clock or FakeClock()
        self.engine_up_at = engine_up_at
        self.image_exists = image_exists
        self.install = install or CommandResult(0, "Successfully installed fastapi\n")
        self.alive = alive
        self.app_log = app_log
        self.missing_cli = missing_cli
        self.leftovers = leftovers or []
        self.calls: list[list[str]] = []
        self.timeouts: list[tuple[str, float | None]] = []

    def __call__(self, args: list[str], timeout: float | None = None) -> CommandResult:
        if self.missing_cli:
            raise FileNotFoundError("docker")
        self.calls.append(list(args))
        cmd = args[0]
        self.timeouts.append((cmd, timeout))
        if cmd == "ps":
            return CommandResult(0, "".join(f"{name}\n" for name in self.leftovers))
        if cmd == "info":
            up = self.engine_up_at is not None and self.clock.now >= self.engine_up_at
            return CommandResult(0 if up else 1, "27.0.0" if up else "", "" if up else "cannot connect")
        if cmd == "image":
            return CommandResult(0 if self.image_exists else 1)
        if cmd == "port":
            return CommandResult(0, "127.0.0.1:49321\n")
        if cmd == "exec":
            script_args = [a for a in args[1:] if a != "-d"][2:]
            if script_args[0] == "install":
                return self.install
            if script_args[0] == "alive":
                if isinstance(self.alive, list):
                    return CommandResult(self.alive.pop(0) if len(self.alive) > 1 else self.alive[0])
                return CommandResult(self.alive)
            if script_args[0] == "logs":
                return CommandResult(0, self.app_log)
        return CommandResult(0)

    def commands(self, name: str) -> list[list[str]]:
        return [c for c in self.calls if c[0] == name]

    def execs(self, script_cmd: str) -> list[list[str]]:
        return [c for c in self.commands("exec") if script_cmd in c]


def make_runner(docker: FakeDocker, **kwargs) -> tuple[DockerAppRunner, dict]:
    seen = {"launches": 0, "notices": []}

    def launch():
        seen["launches"] += 1

    runner = DockerAppRunner(
        docker=docker, clock=docker.clock, sleep=docker.clock.sleep, start_engine=launch,
        notify=seen["notices"].append, probe=lambda url: True, cpus=1.5, memory="1g", **kwargs,
    )
    return runner, seen


@pytest.fixture
def app_workspace(workspace):
    backend = workspace.output_dir / "backend"
    backend.mkdir(parents=True)
    (backend / "main.py").write_text(FASTAPI_MAIN, encoding="utf-8")
    (backend / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
    return workspace


# ── Command construction ─────────────────────────────────────────────────────

def test_start_runs_the_app_read_only_non_root_limited_on_a_random_localhost_port(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)

    base_url = runner.start(app_workspace, SQLITE_SPEC)

    assert base_url == "http://127.0.0.1:49321"
    [run] = docker.commands("run")
    joined = " ".join(run)
    output_dir = str(app_workspace.output_dir.resolve())
    assert f"type=bind,source={output_dir},target=/workspace/output,readonly" in joined
    assert run[run.index("--user") + 1] == "10001:10001"
    assert run[run.index("--cpus") + 1] == "1.5" and run[run.index("--memory") + 1] == "1g"
    assert run[run.index("-p") + 1] == "127.0.0.1::8000"  # Docker picks a free host port
    assert f"type=volume,source={runner.venv_volume},target=/opt/venv" in joined
    assert f"type=volume,source={PIP_CACHE_VOLUME},target=/home/app/.cache/pip" in joined
    assert "DATABASE_URL=sqlite:////home/app/data/app.db" in run
    assert "INSTALL_TIMEOUT=300" in run and "--cap-drop" in run and "--init" in run
    assert run[-1].startswith("software-house-runtime-python-fastapi:")
    # stop (wipes data) → install the requirements → start main:app, detached
    [install] = docker.execs("install")
    assert install[-1] == "/workspace/output/backend/requirements.txt"
    [run_app] = docker.execs("run")
    assert "-d" in run_app
    assert len(docker.execs("stop")) == 1
    runner.stop()


def test_the_image_is_built_from_the_fixed_template_when_missing(app_workspace):
    docker = FakeDocker(image_exists=False)
    runner, _ = make_runner(docker)

    runner.start(app_workspace, SQLITE_SPEC)

    [build] = docker.commands("build")
    assert build[1:3] == ["-t", docker.commands("run")[0][-1]]
    runner.stop()


def test_every_requirements_file_under_the_backend_is_installed(app_workspace):
    extra = app_workspace.output_dir / "backend" / "db"
    extra.mkdir()
    (extra / "requirements-db.txt").write_text("sqlalchemy\n", encoding="utf-8")
    docker = FakeDocker()
    runner, _ = make_runner(docker)

    runner.start(app_workspace, SQLITE_SPEC)

    [install] = docker.execs("install")
    assert install[-2:] == ["/workspace/output/backend/requirements.txt",
                            "/workspace/output/backend/db/requirements-db.txt"]
    runner.stop()


# ── Unsupported stacks ───────────────────────────────────────────────────────

def test_a_stack_with_no_template_is_skipped_with_a_reason(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)

    with pytest.raises(RunnerUnavailable, match="no Docker template for the backend stack 'Express"):
        runner.start(app_workspace, RunSpec(tech_stack={"backend": "Express (Node.js 20)"}))
    assert docker.calls == []


def test_a_database_the_container_cannot_provide_is_skipped_with_a_reason(app_workspace):
    runner, _ = make_runner(FakeDocker())

    with pytest.raises(RunnerUnavailable, match="database 'PostgreSQL'"):
        runner.start(app_workspace, RunSpec(tech_stack={"backend": "FastAPI"}, database="PostgreSQL"))


def test_without_a_tech_stack_the_files_decide(app_workspace):
    runner, _ = make_runner(FakeDocker())
    assert runner.start(app_workspace, RunSpec()) == "http://127.0.0.1:49321"
    runner.stop()


# ── Engine check ─────────────────────────────────────────────────────────────

def test_a_missing_docker_cli_is_skipped_at_once(app_workspace):
    runner, seen = make_runner(FakeDocker(missing_cli=True))

    with pytest.raises(RunnerUnavailable, match="docker CLI"):
        runner.start(app_workspace, SQLITE_SPEC)
    assert seen["launches"] == 0


def test_engine_down_starts_desktop_notifies_at_60s_and_skips_after_120s_more(app_workspace):
    docker = FakeDocker(engine_up_at=None)
    runner, seen = make_runner(docker)
    notice_times = []
    runner._notify = lambda message: notice_times.append((docker.clock.now, message))

    with pytest.raises(RunnerUnavailable, match="Docker engine is not running"):
        runner.start(app_workspace, SQLITE_SPEC)

    assert seen["launches"] == 1
    [(at, message)] = notice_times
    assert at == 60.0 and "120 s" in message
    assert docker.clock.now == 180.0
    assert docker.commands("run") == []


def test_engine_up_within_60s_needs_no_notice(app_workspace):
    docker = FakeDocker(engine_up_at=30.0)
    runner, seen = make_runner(docker)

    runner.start(app_workspace, SQLITE_SPEC)

    assert seen["launches"] == 1 and seen["notices"] == []
    assert docker.clock.now < 60.0
    runner.stop()


def test_engine_up_after_the_notice_still_runs(app_workspace):
    docker = FakeDocker(engine_up_at=100.0)
    runner, seen = make_runner(docker)

    runner.start(app_workspace, SQLITE_SPEC)

    assert len(seen["notices"]) == 1 and 100.0 <= docker.clock.now < 180.0
    runner.stop()


# ── Start failures ───────────────────────────────────────────────────────────

def test_an_install_failure_is_reported_with_its_log_and_requirements_files(app_workspace):
    docker = FakeDocker(install=CommandResult(1, "ERROR: No matching distribution found for fastapi==99\n"))
    runner, _ = make_runner(docker)

    with pytest.raises(StartFailed) as raised:
        runner.start(app_workspace, SQLITE_SPEC)

    assert raised.value.kind == "install"
    assert "No matching distribution" in raised.value.log
    assert raised.value.files == ["output/backend/requirements.txt"]
    assert docker.execs("run") == []
    runner.stop()
    assert docker.commands("rm") and docker.commands("volume")


def test_an_install_timeout_is_an_install_failure(app_workspace):
    docker = FakeDocker(install=CommandResult(124, "Collecting fastapi\ndependency install timed out after 300 s\n"))
    runner, _ = make_runner(docker)

    with pytest.raises(StartFailed, match="timed out") as raised:
        runner.start(app_workspace, SQLITE_SPEC)
    assert raised.value.kind == "install"
    runner.stop()


def test_a_startup_crash_is_reported_with_the_container_log(app_workspace):
    traceback = "Traceback (most recent call last):\n  File \"main.py\", line 3\nKeyError: 'DATABASE_URL'\n"
    docker = FakeDocker(alive=1, app_log=traceback)
    runner, _ = make_runner(docker)

    with pytest.raises(StartFailed) as raised:
        runner.start(app_workspace, SQLITE_SPEC)

    assert raised.value.kind == "crash"
    assert "KeyError: 'DATABASE_URL'" in raised.value.log
    runner.stop()
    assert "KeyError" in runner.logs()  # still readable after removal


def test_an_app_that_never_accepts_connections_is_left_to_the_health_check(app_workspace):
    docker = FakeDocker()
    runner = DockerAppRunner(docker=docker, clock=docker.clock, sleep=docker.clock.sleep,
                             start_engine=lambda: None, notify=lambda m: None, probe=lambda url: False,
                             cpus=1, memory="1g", app_startup_timeout=5)

    assert runner.start(app_workspace, SQLITE_SPEC) == "http://127.0.0.1:49321"
    assert docker.clock.now == 5
    runner.stop()


# ── Restart and stop ─────────────────────────────────────────────────────────

def test_restart_restarts_the_app_inside_the_same_container(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)
    runner.start(app_workspace, SQLITE_SPEC)
    first_client = runner.client()

    assert runner.restart() == "http://127.0.0.1:49321"

    assert len(docker.commands("run")) == 1                       # no new container
    assert len(docker.execs("stop")) == 2                         # data wiped again
    assert len(docker.execs("install")) == 2                      # repaired requirements picked up
    assert len(docker.execs("run")) == 2
    assert runner.client() is not first_client and first_client.is_closed
    runner.stop()


def test_stop_removes_the_container_and_venv_and_is_idempotent(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)
    runner.start(app_workspace, SQLITE_SPEC)
    name, volume = runner.container, runner.venv_volume
    assert runner in docker_runner._LIVE_RUNNERS

    runner.stop()
    runner.stop()

    assert docker.commands("rm") == [["rm", "-f", "-v", name]]
    assert docker.commands("volume") == [["volume", "rm", "-f", volume]]
    assert runner not in docker_runner._LIVE_RUNNERS


def test_a_failed_container_create_is_still_removed(app_workspace):
    docker = FakeDocker()
    original = docker.__call__

    def failing(args, timeout=None):
        if args[0] == "run":
            docker.calls.append(list(args))
            return CommandResult(125, "", "invalid mount config")
        return original(args, timeout)

    runner = DockerAppRunner(docker=failing, clock=docker.clock, sleep=docker.clock.sleep,
                             start_engine=lambda: None, notify=lambda m: None, probe=lambda url: True,
                             cpus=1, memory="1g")
    with pytest.raises(RunnerUnavailable, match="invalid mount config"):
        runner.start(app_workspace, SQLITE_SPEC)
    name = docker.commands("run")[0][docker.commands("run")[0].index("--name") + 1]

    runner.stop()

    assert ["rm", "-f", "-v", name] in docker.calls


def test_exit_safety_net_removes_live_containers(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)
    runner.start(app_workspace, SQLITE_SPEC)

    docker_runner._stop_live_runners()

    assert docker.commands("rm") and runner.container is None


def test_a_docker_timeout_while_stopping_never_raises(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)
    runner.start(app_workspace, SQLITE_SPEC)

    def timing_out(args, timeout=None):
        raise subprocess.TimeoutExpired("docker", timeout)

    runner._docker = timing_out
    runner.stop()
    # nothing was removed: the runner keeps its state so the exit safety net can retry
    assert runner.container is not None and runner in docker_runner._LIVE_RUNNERS
    runner._docker = docker
    runner.stop()
    assert runner.container is None and runner not in docker_runner._LIVE_RUNNERS


def test_an_interrupt_during_removal_keeps_the_container_for_the_exit_safety_net(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)
    runner.start(app_workspace, SQLITE_SPEC)
    name, volume = runner.container, runner.venv_volume

    def interrupted(args, timeout=None):
        if args[0] == "rm":
            raise KeyboardInterrupt
        return docker(args, timeout)

    runner._docker = interrupted
    with pytest.raises(KeyboardInterrupt):
        runner.stop()
    assert (runner.container, runner.venv_volume) == (name, volume)
    assert runner in docker_runner._LIVE_RUNNERS

    runner._docker = docker
    docker_runner._stop_live_runners()
    assert ["rm", "-f", "-v", name] in docker.calls and ["volume", "rm", "-f", volume] in docker.calls
    assert runner.container is None and runner not in docker_runner._LIVE_RUNNERS


def test_an_interrupt_while_reading_the_log_still_removes_the_container(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)
    runner.start(app_workspace, SQLITE_SPEC)
    name = runner.container

    def interrupted(args, timeout=None):
        if args[0] == "exec" and "logs" in args:
            raise KeyboardInterrupt
        return docker(args, timeout)

    runner._docker = interrupted
    with pytest.raises(KeyboardInterrupt):
        runner.stop()
    assert ["rm", "-f", "-v", name] in docker.calls
    assert runner.container is None and runner not in docker_runner._LIVE_RUNNERS


def test_start_sweeps_leftover_containers_not_owned_by_a_live_runner(app_workspace):
    docker = FakeDocker()
    live, _ = make_runner(docker)
    live.start(app_workspace, SQLITE_SPEC)
    docker.leftovers = [live.container, "software-house-runtime-0123456789ab"]
    runner, _ = make_runner(docker)

    runner.start(app_workspace, SQLITE_SPEC)

    ps = docker.commands("ps")[-1]
    assert "label=software-house.runtime=1" in ps
    assert ["rm", "-f", "-v", "software-house-runtime-0123456789ab"] in docker.calls
    assert ["volume", "rm", "-f", "software-house-runtime-0123456789ab-venv"] in docker.calls
    assert ["rm", "-f", "-v", live.container] not in docker.calls
    runner.stop()
    live.stop()


def test_a_failing_sweep_never_blocks_the_start(app_workspace):
    docker = FakeDocker()

    def failing_ps(args, timeout=None):
        if args[0] == "ps":
            raise subprocess.TimeoutExpired("docker", timeout)
        return docker(args, timeout)

    runner, _ = make_runner(docker)
    runner._docker = failing_ps
    assert runner.start(app_workspace, SQLITE_SPEC) == "http://127.0.0.1:49321"
    runner.stop()


# ── Hardening ────────────────────────────────────────────────────────────────

def _mount_fields(args: list[str], target: str) -> dict[str, str]:
    """Parse a --mount value the way Docker does (one CSV record of key=value fields)."""
    for i, arg in enumerate(args):
        if arg == "--mount" and f"target={target}" in args[i + 1]:
            [record] = list(csv.reader([args[i + 1]]))
            return dict(field.split("=", 1) if "=" in field else (field, "") for field in record)
    raise AssertionError(f"no mount for {target}")


@pytest.mark.parametrize("output_dir", [
    r"C:\Users\me\Desktop\Software House\workspaces\p1\output",
    r"C:\Users\me\Desktop\a,b\output",
    '/home/me/we"ird,dir/output',
])
def test_the_bind_mount_source_survives_docker_csv_parsing(output_dir):
    args = docker_run_args(name="c", image="i", output_dir=output_dir, venv_volume="v",
                           cpus=1, memory="1g", env={})

    fields = _mount_fields(args, "/workspace/output")
    assert fields["source"] == output_dir
    assert fields["target"] == "/workspace/output" and "readonly" in fields


def test_a_plain_windows_path_is_mounted_unquoted():
    path = r"C:\Users\me\Desktop\Software_House\workspaces\p1\output"
    args = docker_run_args(name="c", image="i", output_dir=path, venv_volume="v", cpus=1, memory="1g", env={})
    assert f"type=bind,source={path},target=/workspace/output,readonly" in args


@pytest.mark.parametrize("env_var", ["PATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV",
                                     "APP_DIR", "INSTALL_TIMEOUT", "HOME", "USER", "SHELL",
                                     "1BAD", "BAD-NAME", "X=Y", "A B", ""])
def test_an_unsafe_db_url_env_var_falls_back_to_database_url(app_workspace, env_var, caplog):
    docker = FakeDocker()
    runner, _ = make_runner(docker)
    spec = RunSpec(tech_stack={"backend": "FastAPI"}, database="SQLite", db_url_env_var=env_var)

    with caplog.at_level(logging.WARNING, logger="backend.core.runtime.docker_runner"):
        runner.start(app_workspace, spec)

    [run] = docker.commands("run")
    assert "DATABASE_URL=sqlite:////home/app/data/app.db" in run
    if env_var:
        assert f"{env_var}=sqlite:////home/app/data/app.db" not in run
        assert "DATABASE_URL" in caplog.text
    runner.stop()


def test_a_safe_custom_db_url_env_var_is_used(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)

    runner.start(app_workspace, RunSpec(tech_stack={"backend": "FastAPI"}, database="SQLite",
                                        db_url_env_var="APP_DB_URL"))

    assert "APP_DB_URL=sqlite:////home/app/data/app.db" in docker.commands("run")[0]
    runner.stop()


def test_a_missing_pid_file_right_after_launch_is_not_a_crash(app_workspace):
    # `docker exec -d ... run` returns before the PID file exists: `alive` exits 2 meanwhile.
    docker = FakeDocker(alive=[2, 2, 0])
    runner, _ = make_runner(docker)

    assert runner.start(app_workspace, SQLITE_SPEC) == "http://127.0.0.1:49321"
    runner.stop()


def test_a_pid_file_that_never_appears_is_a_crash_after_the_grace_period(app_workspace):
    docker = FakeDocker(alive=2)
    runner, _ = make_runner(docker)

    with pytest.raises(StartFailed) as raised:
        runner.start(app_workspace, SQLITE_SPEC)

    assert raised.value.kind == "crash"
    assert docker_runner.APP_PID_GRACE <= docker.clock.now < docker_runner.APP_PID_GRACE + 1
    runner.stop()


def test_the_engine_probe_uses_a_short_timeout(app_workspace):
    docker = FakeDocker()
    runner, _ = make_runner(docker)
    runner.start(app_workspace, SQLITE_SPEC)

    info_timeouts = [t for cmd, t in docker.timeouts if cmd == "info"]
    assert info_timeouts and all(t == docker_runner.ENGINE_PROBE_TIMEOUT for t in info_timeouts)
    assert docker_runner.ENGINE_PROBE_TIMEOUT <= 10
    runner.stop()


@pytest.mark.parametrize("command", ["image", "build", "run", "port"])
def test_a_docker_timeout_while_building_or_creating_is_skipped(app_workspace, command):
    docker = FakeDocker(image_exists=False)

    def timing_out(args, timeout=None):
        if args[0] == command:
            docker.calls.append(list(args))
            raise subprocess.TimeoutExpired("docker", timeout)
        return docker(args, timeout)

    runner, _ = make_runner(docker)
    runner._docker = timing_out
    with pytest.raises(RunnerUnavailable, match="timed out"):
        runner.start(app_workspace, SQLITE_SPEC)
    runner._docker = docker
    runner.stop()
    assert runner not in docker_runner._LIVE_RUNNERS


def _start_script(tmp_path):
    import shutil
    from backend.core.runtime.docker_templates import DATA_DIR, PYTHON_FASTAPI

    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("no POSIX shell to run the start script")
    run_dir, data_dir = tmp_path / "run", tmp_path / "data"
    run_dir.mkdir()
    data_dir.mkdir()
    script = tmp_path / "runtime.sh"
    script.write_text(PYTHON_FASTAPI.start_script.replace("/home/app/run", run_dir.as_posix())
                      .replace(DATA_DIR, data_dir.as_posix()), encoding="utf-8", newline="\n")
    return sh, script, run_dir


def test_alive_tells_a_missing_pid_file_from_a_dead_app(tmp_path):
    sh, script, run_dir = _start_script(tmp_path)

    missing = subprocess.run([sh, script.as_posix(), "alive"], timeout=30)
    (run_dir / "app.pid").write_text("999999\n", encoding="utf-8")
    dead = subprocess.run([sh, script.as_posix(), "alive"], timeout=30)

    assert missing.returncode == 2 and dead.returncode == 1


def test_run_writes_the_pid_file_before_anything_else():
    from backend.core.runtime.docker_templates import PYTHON_FASTAPI

    run_case = PYTHON_FASTAPI.start_script.split("  run)\n", 1)[1]
    assert run_case.strip().splitlines()[0] == 'echo $$ >"$PID"'


# ── Wiring ───────────────────────────────────────────────────────────────────

def test_the_default_runner_is_docker_unless_runtime_verification_is_off(monkeypatch):
    monkeypatch.setattr(settings, "runtime_verification", "docker")
    assert isinstance(default_app_runner(), DockerAppRunner)
    monkeypatch.setattr(settings, "runtime_verification", "off")
    assert isinstance(default_app_runner(), UnavailableAppRunner)


def test_run_spec_comes_from_the_state():
    state = ProjectState(project_id="p", project_name="P")
    state.architecture.tech_stack = {"backend": "FastAPI (Python 3.12)"}

    spec = RunSpec.from_state(state, install_timeout=42)

    assert spec.tech_stack == {"backend": "FastAPI (Python 3.12)"}
    assert spec.database == state.architecture.persistence_contract.database
    assert spec.db_url_env_var == "DATABASE_URL" and spec.install_timeout == 42


class FailingRunner(FakeAppRunner):
    def __init__(self, failure: StartFailed):
        super().__init__()
        self.failure = failure

    def start(self, workspace, spec=None):
        self.starts += 1
        raise self.failure


@pytest.mark.parametrize("kind", ["install", "crash"])
def test_verification_records_the_start_failure_kind_and_log(workspace, kind):
    runner = FailingRunner(StartFailed(kind, "boom", log="the full log", files=["output/backend/requirements.txt"]))

    result = verify_runtime(ProjectState(project_id="p", project_name="P"), workspace, runner,
                            mode="docker", startup_timeout=0.1)

    assert result.verdict == RuntimeVerdict.FAILED
    [check] = result.smoke_checks
    assert (check.failure_kind, check.log) == (kind, "the full log")
    assert check.failure_files == ["output/backend/requirements.txt"]
    assert runner.stops == 1


def test_every_restart_clears_the_app_log_so_an_old_traceback_cannot_outlive_its_app(tmp_path):
    # The runner runs `stop` (then install, then run) on every (re)start; `stop` clears the log.
    import shutil
    from backend.core.runtime.docker_templates import DATA_DIR, PYTHON_FASTAPI

    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("no POSIX shell to run the start script")
    run_dir, data_dir = tmp_path / "run", tmp_path / "data"
    run_dir.mkdir()
    data_dir.mkdir()
    (data_dir / "app.db").write_text("old", encoding="utf-8")
    script = tmp_path / "runtime.sh"
    script.write_text(PYTHON_FASTAPI.start_script.replace("/home/app/run", run_dir.as_posix())
                      .replace(DATA_DIR, data_dir.as_posix()), encoding="utf-8", newline="\n")
    (run_dir / "app.log").write_text('Traceback (most recent call last):\n  File "old.py", line 1\n',
                                     encoding="utf-8")

    subprocess.run([sh, script.as_posix(), "stop"], check=True, timeout=30)
    logs = subprocess.run([sh, script.as_posix(), "logs", "50"], check=True, timeout=30,
                          capture_output=True, text=True)

    assert (run_dir / "app.log").read_text(encoding="utf-8") == ""
    assert "Traceback" not in logs.stdout
    assert not (data_dir / "app.db").exists()
