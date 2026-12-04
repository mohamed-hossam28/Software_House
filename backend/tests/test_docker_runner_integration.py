"""
The Docker app runner against a real Docker engine: builds the Python + FastAPI
template for a tiny app, starts it, hits /health, restarts it and checks the
container is removed. Skipped when no Docker engine is running.
"""
from __future__ import annotations

import subprocess

import httpx
import pytest

from backend.core.runtime import RunSpec
from backend.core.runtime.docker_runner import DockerAppRunner


def _engine_running() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


pytestmark = pytest.mark.skipif(not _engine_running(), reason="Docker engine is not running")

TINY_APP = '''\
import os
from pathlib import Path

from fastapi import FastAPI

app = FastAPI()
DATA = Path(os.environ["DATA_DIR"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/mark")
def mark():
    (DATA / "mark").write_text("x")
    return {"marked": True}


@app.get("/mark")
def has_mark():
    return {"marked": (DATA / "mark").exists(), "uid": os.getuid()}


@app.get("/version")
def version():
    return {"version": 1}
'''


def _container_exists(name: str) -> bool:
    result = subprocess.run(["docker", "ps", "-a", "-q", "--filter", f"name=^{name}$"],
                            capture_output=True, text=True, timeout=30)
    return bool(result.stdout.strip())


def test_the_fastapi_template_starts_serves_restarts_and_is_removed(workspace):
    backend = workspace.output_dir / "backend"
    backend.mkdir(parents=True)
    (backend / "main.py").write_text(TINY_APP, encoding="utf-8")
    (backend / "requirements.txt").write_text("fastapi\nuvicorn\n", encoding="utf-8")
    runner = DockerAppRunner(notify=lambda message: None, cpus=1, memory="512m")
    spec = RunSpec(tech_stack={"backend": "FastAPI (Python 3.12)"}, database="SQLite", install_timeout=300)
    try:
        base_url = runner.start(workspace, spec)
        name = runner.container
        assert base_url.startswith("http://127.0.0.1:")
        client = runner.client()
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/mark").json() == {"marked": True}
        assert client.get("/mark").json()["uid"] == 10001          # non-root

        # read-only code mount: the app cannot write next to its code
        result = subprocess.run(["docker", "exec", name, "touch", "/workspace/output/backend/x"],
                                capture_output=True, timeout=30)
        assert result.returncode != 0

        (backend / "main.py").write_text(TINY_APP.replace('{"version": 1}', '{"version": 2}'), encoding="utf-8")
        assert runner.restart() == base_url
        client = runner.client()
        assert client.get("/version").json() == {"version": 2}     # changed code picked up
        assert client.get("/mark").json()["marked"] is False        # data folder wiped
        assert runner.container == name                             # same container
    finally:
        runner.stop()

    assert not _container_exists(name)
    with pytest.raises(httpx.HTTPError):
        httpx.get(f"{base_url}/health", timeout=2)
