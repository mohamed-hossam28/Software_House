"""
A fake app runner for tests: serves the generated FastAPI app in-process
through Starlette's TestClient (an httpx client), so no Docker is needed.

It imports `main.py` from the backend Layer root. An app that fails to import
is "started" but answers nothing (every request is a connection error), and its
traceback is in the log, as a crashed container's would be.
"""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

import httpx
from starlette.testclient import TestClient

from core.runtime import RunnerUnavailable
from core.workspace import BACKEND_ROOT, Workspace

BASE_URL = "http://testserver"


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused: the app is not running", request=request)


class FakeAppRunner:
    """Serves the generated app in-process; records starts, restarts and stops."""

    def __init__(self, unavailable: str | None = None, fail_on_client: Exception | None = None):
        self.unavailable = unavailable          # start raises RunnerUnavailable with this reason
        self.fail_on_client = fail_on_client    # client() raises this, to fail the node partway
        self.starts = 0
        self.restarts = 0
        self.stops = 0
        self._workspace: Workspace | None = None
        self._backend_root: Path | None = None
        self._client: httpx.Client | None = None
        self._log: list[str] = []

    # ── AppRunner ────────────────────────────────────────────────────────────

    def start(self, workspace: Workspace, spec=None) -> str:
        if self.unavailable:
            raise RunnerUnavailable(self.unavailable)
        self.starts += 1
        self._workspace = workspace
        self._backend_root = workspace.abs_path(BACKEND_ROOT)
        self._client = self._serve()
        return BASE_URL

    def client(self) -> httpx.Client:
        if self.fail_on_client is not None:
            raise self.fail_on_client
        assert self._client is not None, "start() first"
        return self._client

    def restart(self) -> str:
        self.restarts += 1
        self._close()
        self._client = self._serve()
        return BASE_URL

    def logs(self, lines: int = 200) -> str:
        return "\n".join("\n".join(self._log).splitlines()[-lines:])

    def stop(self) -> None:
        self.stops += 1
        self._close()

    # ── In-process serving ───────────────────────────────────────────────────

    def _serve(self) -> httpx.Client:
        root = str(self._backend_root)
        self._purge()
        sys.path.insert(0, root)
        try:
            spec = importlib.util.spec_from_file_location("_generated_main", self._backend_root / "main.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            app = module.app
        except BaseException:  # noqa: BLE001 — a crashed app, as a container log would show it
            self._log.append(traceback.format_exc())
            return httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(_refuse))
        finally:
            if root in sys.path:
                sys.path.remove(root)
        self._log.append("Application startup complete.")
        return TestClient(app, base_url=BASE_URL, raise_server_exceptions=False)

    def _close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        self._purge()

    def _purge(self) -> None:
        """Forget every module imported from the generated backend, so runs never share code."""
        if self._backend_root is None:
            return
        root = str(self._backend_root.resolve())
        generated = []
        for name, module in list(sys.modules.items()):
            paths = [getattr(module, "__file__", None) or ""]
            try:
                paths += list(getattr(module, "__path__", None) or [])  # namespace packages have no __file__
            except Exception:  # a namespace path can fail to recalculate; its file decides
                pass
            if name == "_generated_main" or any(p and str(Path(p).resolve()).startswith(root) for p in paths):
                generated.append(name)
        for name in generated:  # collected first: dropping a parent breaks its children's __path__
            sys.modules.pop(name, None)
