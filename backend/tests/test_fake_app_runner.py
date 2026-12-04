"""
The fake app runner keeps the generated app isolated: the backend root is on
sys.path and the working directory while it serves, and sys.path, the working
directory and os.environ are restored once it stops.
"""
import os
import sys

from backend.core.workspace import BACKEND_ROOT
from backend.tests.fixtures.fake_app_runner import FakeAppRunner

#: An app that reads a sibling module lazily, a relative file and sets an env var on import.
MAIN = (
    "import os\n"
    "from fastapi import FastAPI\n\n"
    "os.environ['SH_FAKE_RUNNER_LEAK'] = 'leaked'\n"
    "app = FastAPI()\n\n"
    "@app.get('/health')\n"
    "def health():\n"
    "    import helper\n"
    "    return {'cwd_file': open('marker.txt').read(), 'helper': helper.VALUE}\n"
)


def write_backend(workspace):
    root = workspace.abs_path(BACKEND_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    (root / "main.py").write_text(MAIN, encoding="utf-8")
    (root / "helper.py").write_text("VALUE = 'ok'\n", encoding="utf-8")
    (root / "marker.txt").write_text("here", encoding="utf-8")
    return root


def test_the_app_serves_from_its_backend_root_and_everything_is_restored_on_stop(workspace, monkeypatch):
    monkeypatch.delenv("SH_FAKE_RUNNER_LEAK", raising=False)
    root = write_backend(workspace)
    path_before, cwd_before = list(sys.path), os.getcwd()
    runner = FakeAppRunner()

    runner.start(workspace)
    response = runner.client().get("/health")

    assert response.status_code == 200
    assert response.json() == {"cwd_file": "here", "helper": "ok"}
    assert str(root) in sys.path

    runner.stop()

    assert sys.path == path_before
    assert os.getcwd() == cwd_before
    assert "SH_FAKE_RUNNER_LEAK" not in os.environ
    assert "helper" not in sys.modules


def test_purge_spares_modules_from_a_sibling_directory_sharing_the_root_prefix(workspace, tmp_path, monkeypatch):
    root = write_backend(workspace)
    sibling = root.parent / (root.name + "_sibling")
    sibling.mkdir()
    (sibling / "sh_sibling_mod.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(sibling))
    import sh_sibling_mod  # noqa: F401

    runner = FakeAppRunner()
    runner.start(workspace)
    runner.stop()

    assert "sh_sibling_mod" in sys.modules
    sys.modules.pop("sh_sibling_mod", None)
