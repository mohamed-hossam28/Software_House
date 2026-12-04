import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from backend.core.workspace import Workspace


@pytest.fixture
def workspace(tmp_path) -> Workspace:
    """A workspace rooted at a temporary directory — tests never write into the real output/."""
    return Workspace(tmp_path)


@pytest.fixture(autouse=True)
def _no_real_browser(monkeypatch):
    """Tests never launch a real browser by default: Runtime verification's
    default probe is a fake that loads a clean page. Tests that exercise the
    browser check inject their own probe."""
    from backend.core.runtime import verification
    from backend.tests.fixtures.fake_browser_probe import FakeBrowserProbe
    monkeypatch.setattr(verification, "default_browser_probe", FakeBrowserProbe)


@pytest.fixture(autouse=True)
def no_real_runtime_verification(monkeypatch):
    """Tests never start a real Docker container unless they ask for one: the
    default app runner is the Docker runner, so Runtime verification is off by default."""
    from backend.core.config import settings
    monkeypatch.setattr(settings, "runtime_verification", "off")
