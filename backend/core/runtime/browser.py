"""
The browser probe seam: how the browser Smoke check loads the app's page.

A browser probe loads one URL in a real browser and reports what went wrong:
uncaught JS errors (and `console.error` output), requests that failed outright,
and 4xx/5xx responses. The production probe drives headless Chromium on the
host through Playwright (ADR 0001: the app runs in a container, the browser on
the host). A host without Playwright or its Chromium raises `BrowserUnavailable`,
and the browser Smoke check is skipped with that reason rather than failed.
"""
from __future__ import annotations

import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

#: Seconds a page load (and the network going quiet after it) may take.
PAGE_LOAD_TIMEOUT = 30.0

#: Requests browsers make on their own; a missing one is not the app's fault.
IGNORED_PATHS = ("/favicon.ico",)

#: Chromium's console echo of a failed response, already reported as a bad response.
#: This pins Chromium's English wording; another browser or locale would echo it
#: differently and the failure would then also show up as a console.error.
RESOURCE_ERROR_PREFIX = "Failed to load resource"

PLAYWRIGHT_MISSING = (
    "playwright is not installed on the host "
    "(pip install playwright && python -m playwright install chromium)"
)


class BrowserUnavailable(RuntimeError):
    """The host cannot run a browser; the browser Smoke check is skipped with this reason."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class ProbeResult:
    """What one page load went wrong with; empty lists mean a clean load."""
    js_errors:       list[str] = field(default_factory=list)   # uncaught errors and console.error output
    failed_requests: list[str] = field(default_factory=list)   # "GET <url>: <network error>"
    bad_responses:   list[str] = field(default_factory=list)   # "<status> GET <url>"

    @property
    def problems(self) -> list[str]:
        return (
            [f"JS error: {e}" for e in self.js_errors]
            + [f"failed request: {r}" for r in self.failed_requests]
            + [f"bad response: {r}" for r in self.bad_responses]
        )


@runtime_checkable
class BrowserProbe(Protocol):
    """Loads a page in a browser and reports its errors."""

    def load(self, url: str) -> ProbeResult:
        """Load *url* and wait for the network to go quiet.

        Raises BrowserUnavailable when the host cannot run a browser at all.
        """
        ...


class PlaywrightProbe:
    """Headless Chromium on the host, through Playwright (imported only when used)."""

    def __init__(self, timeout: float = PAGE_LOAD_TIMEOUT):
        self.timeout = timeout

    def load(self, url: str) -> ProbeResult:
        try:
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise BrowserUnavailable(PLAYWRIGHT_MISSING) from None

        result = ProbeResult()
        timeout_ms = self.timeout * 1000
        with ExitStack() as stack:
            try:
                # Starting the sync API raises inside a running asyncio loop; that is
                # this host's limit, not an app bug, so the check is skipped.
                playwright = stack.enter_context(sync_playwright())
            except PlaywrightError as exc:
                raise BrowserUnavailable(f"Playwright could not be started: {_first_line(exc)}") from None
            try:
                browser = playwright.chromium.launch(headless=True, timeout=timeout_ms)
            except PlaywrightError as exc:
                raise BrowserUnavailable(
                    f"headless Chromium could not be launched (python -m playwright install chromium): {_first_line(exc)}"
                ) from None
            stack.callback(browser.close)
            deadline = time.monotonic() + self.timeout
            page = browser.new_page()
            page.set_default_timeout(timeout_ms)
            navigation_failed: list[bool] = []

            def on_request_failed(request) -> None:
                _request_failed(request, result)
                if request.is_navigation_request() and request.frame.parent_frame is None:
                    navigation_failed.append(True)

            page.on("pageerror", lambda error: result.js_errors.append(str(error)))
            page.on("console", lambda msg: _console(msg, result))
            page.on("requestfailed", on_request_failed)
            page.on("response", lambda response: _response(response, result))
            try:
                page.goto(url, wait_until="load", timeout=timeout_ms)
            except PlaywrightError as exc:
                if not navigation_failed:   # else requestfailed already recorded this failure
                    result.failed_requests.append(f"GET {url}: {_first_line(exc)}")
                return result
            remaining_ms = (deadline - time.monotonic()) * 1000
            try:
                # 0 means "no timeout" to Playwright, so keep at least 1 ms.
                page.wait_for_load_state("networkidle", timeout=max(remaining_ms, 1))
            except PlaywrightError:
                pass  # a page that keeps polling never goes idle; what loaded so far counts
        return result


def default_browser_probe() -> BrowserProbe:
    """The production probe: headless Chromium on the host through Playwright."""
    return PlaywrightProbe()


def _ignored(url: str) -> bool:
    from urllib.parse import urlsplit

    return urlsplit(url).path in IGNORED_PATHS


def _console(message, result: ProbeResult) -> None:
    # console.error counts as a JS error on purpose: the spec fails the page on any
    # JS error, and frameworks often catch exceptions and log them via console.error.
    if message.type == "error" and not message.text.startswith(RESOURCE_ERROR_PREFIX):
        result.js_errors.append(f"console.error: {message.text}")


def _request_failed(request, result: ProbeResult) -> None:
    if not _ignored(request.url):
        result.failed_requests.append(f"{request.method} {request.url}: {request.failure or 'failed'}")


def _response(response, result: ProbeResult) -> None:
    if response.status >= 400 and not _ignored(response.url):
        result.bad_responses.append(f"{response.status} {response.request.method} {response.url}")


def _first_line(exc: Exception) -> str:
    return (str(exc).strip().splitlines() or [type(exc).__name__])[0]
