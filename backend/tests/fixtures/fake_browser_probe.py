"""
A fake browser probe for tests: hands back a scripted page load instead of
driving a real browser, and records the URLs it was asked to load.
"""
from __future__ import annotations

from backend.core.runtime.browser import BrowserUnavailable, ProbeResult


class FakeBrowserProbe:
    """Loads nothing; every load returns *result* (a clean page by default)."""

    def __init__(self, result: ProbeResult | None = None, unavailable: str | None = None):
        self.result = result or ProbeResult()
        self.unavailable = unavailable          # load raises BrowserUnavailable with this reason
        self.loaded: list[str] = []

    def load(self, url: str) -> ProbeResult:
        if self.unavailable:
            raise BrowserUnavailable(self.unavailable)
        self.loaded.append(url)
        return self.result
