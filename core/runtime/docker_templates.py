"""
Fixed Docker templates for Runtime verification, one per stack.

A template is never LLM-written: a broken Dockerfile must never be mistaken for
a broken app. Each template is a Dockerfile plus `runtime.sh`, the start script
the Docker app runner drives inside the container:

  runtime.sh install <requirements files...>   install the app's dependencies into the venv
  runtime.sh stop                              stop the app process, wipe the data folder, clear the log
  runtime.sh run                               start the app (detached by the runner)
  runtime.sh alive                             exit 0 while the app process runs (2: no PID file yet)
  runtime.sh logs <lines>                      the app's last log lines

The container's main process only keeps it alive; the app process is started,
stopped and restarted inside the same container through `docker exec`.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

#: Where the workspace's `output/` folder is mounted (read-only) in the container.
CONTAINER_OUTPUT = "/workspace/output"

#: The app's port inside the container.
APP_PORT = 8000

#: The data folder, wiped on every (re)start: the only place the app may keep state.
DATA_DIR = "/home/app/data"

#: The writable venv and the persistent pip cache, each a Docker volume.
VENV_DIR = "/opt/venv"
PIP_CACHE_DIR = "/home/app/.cache/pip"

#: UID/GID of the non-root user the app runs as.
APP_UID = 10001

#: Databases the container can provide: their URL is pointed into the data folder.
SQLITE_URL = f"sqlite:///{DATA_DIR}/app.db"


@dataclass(frozen=True)
class StackTemplate:
    """A fixed Dockerfile and start script for one stack."""
    name: str          # e.g. "python-fastapi"
    label: str         # human name, e.g. "Python + FastAPI"
    dockerfile: str
    start_script: str

    @property
    def image_tag(self) -> str:
        """Image tag, keyed by the template's content so a changed template is rebuilt."""
        digest = hashlib.sha256((self.dockerfile + "\0" + self.start_script).encode()).hexdigest()[:12]
        return f"software-house-runtime-{self.name}:{digest}"


_PYTHON_DOCKERFILE = f"""\
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \\
    PYTHONDONTWRITEBYTECODE=1 \\
    PIP_DISABLE_PIP_VERSION_CHECK=1 \\
    PIP_CACHE_DIR={PIP_CACHE_DIR} \\
    VIRTUAL_ENV={VENV_DIR} \\
    PATH={VENV_DIR}/bin:$PATH \\
    HOME=/home/app \\
    DATA_DIR={DATA_DIR}
RUN groupadd --gid {APP_UID} app \\
 && useradd --uid {APP_UID} --gid app --create-home --home-dir /home/app app \\
 && mkdir -p {VENV_DIR} {PIP_CACHE_DIR} {DATA_DIR} /home/app/run {CONTAINER_OUTPUT} /opt/runtime \\
 && chown -R app:app {VENV_DIR} /home/app
COPY runtime.sh /opt/runtime/runtime.sh
RUN chmod 0755 /opt/runtime/runtime.sh
USER {APP_UID}:{APP_UID}
WORKDIR {CONTAINER_OUTPUT}/backend
EXPOSE {APP_PORT}
CMD ["sleep", "infinity"]
"""

_PYTHON_START_SCRIPT = f"""\
#!/bin/sh
# Start script of the Python + FastAPI runtime template. Fixed, never LLM-written.
RUN_DIR=/home/app/run
LOG="$RUN_DIR/app.log"
PID="$RUN_DIR/app.pid"
APP_DIR="${{APP_DIR:-{CONTAINER_OUTPUT}/backend}}"
INSTALL_TIMEOUT="${{INSTALL_TIMEOUT:-300}}"

install_deps() {{
  [ -x {VENV_DIR}/bin/python ] || python -m venv {VENV_DIR} || return 1
  for req in "$@"; do
    echo "+ pip install -r $req"
    {VENV_DIR}/bin/pip install -r "$req" || return 1
  done
  {VENV_DIR}/bin/python -c "import uvicorn" 2>/dev/null || {{
    echo "+ pip install uvicorn (the template's app server)"
    {VENV_DIR}/bin/pip install uvicorn || return 1
  }}
}}

case "$1" in
  install)
    shift
    timeout "$INSTALL_TIMEOUT" "$0" install-now "$@" >"$RUN_DIR/install.log" 2>&1
    status=$?
    cat "$RUN_DIR/install.log" >>"$LOG"
    cat "$RUN_DIR/install.log"
    if [ "$status" -eq 124 ]; then echo "dependency install timed out after $INSTALL_TIMEOUT s"; fi
    exit "$status"
    ;;
  install-now)
    shift
    install_deps "$@"
    ;;
  stop)
    if [ -f "$PID" ]; then
      pid=$(cat "$PID")
      kill "$pid" 2>/dev/null
      i=0
      while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 50 ]; do sleep 0.2; i=$((i + 1)); done
      kill -9 "$pid" 2>/dev/null
      rm -f "$PID"
    fi
    find {DATA_DIR} -mindepth 1 -delete
    : >"$LOG"    # each (re)start logs afresh: an old traceback must not outlive its app
    ;;
  run)
    echo $$ >"$PID"
    cd "$APP_DIR" || exit 1
    echo "+ uvicorn main:app (from $APP_DIR)" >>"$LOG"
    exec {VENV_DIR}/bin/python -m uvicorn main:app --host 0.0.0.0 --port {APP_PORT} >>"$LOG" 2>&1
    ;;
  alive)
    [ -f "$PID" ] || exit 2    # not written yet: the runner tolerates this briefly after launch
    kill -0 "$(cat "$PID")" 2>/dev/null || exit 1
    ;;
  logs)
    touch "$LOG"
    tail -n "${{2:-200}}" "$LOG"
    ;;
  *)
    echo "usage: runtime.sh install|stop|run|alive|logs" >&2
    exit 2
    ;;
esac
"""

PYTHON_FASTAPI = StackTemplate(
    name="python-fastapi",
    label="Python + FastAPI",
    dockerfile=_PYTHON_DOCKERFILE,
    start_script=_PYTHON_START_SCRIPT,
)

TEMPLATES: tuple[StackTemplate, ...] = (PYTHON_FASTAPI,)

#: Databases with no container of their own: the URL the app is given.
SUPPORTED_DATABASE_URLS: dict[str, str] = {"sqlite": SQLITE_URL}


def template_for(backend_stack: str, backend_has_fastapi_main: bool) -> StackTemplate | None:
    """The template for a backend stack, or None when there is none.

    *backend_stack* is the architecture's backend entry (e.g. "FastAPI (Python 3.12)");
    when it is empty the files decide (*backend_has_fastapi_main*).
    """
    stack = backend_stack.strip().lower()
    if stack:
        return PYTHON_FASTAPI if re.search(r"\bfastapi\b", stack) else None
    return PYTHON_FASTAPI if backend_has_fastapi_main else None
