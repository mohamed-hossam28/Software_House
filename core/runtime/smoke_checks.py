"""
Smoke checks: deterministic, LLM-free checks against the running app.

The health Smoke check runs first and gates everything else: an app that does
not answer `GET /health` within the startup timeout has not come up. Once it is
up, the contract-routes check compares the API contract with the app's published
route list, and the frontend-assets check loads `/` and every asset it links.

A failing check lists each failing route or asset in `failures`; with the app's
log (attached by the caller) that is the failure record runtime repair consumes.
"""
from __future__ import annotations

import time
from typing import Any, Callable
from urllib.parse import urljoin

import httpx

from core.runtime.browser import BrowserProbe, BrowserUnavailable
from core.state import SmokeCheckFailure, SmokeCheckResult, SmokeCheckStatus
from core.static_checks.html_checker import local_links
from core.static_checks.http_paths import PATH_SLOT, PathShape, contract_entries, normalize_path, path_shape

HEALTH_PATH = "/health"

#: Seconds between `GET /health` attempts while the app starts.
HEALTH_POLL_INTERVAL = 0.5

#: Seconds one `GET /health` attempt may take: the timeout an app runner's
#: client should carry. It is not passed per request (Starlette's TestClient
#: deprecates that).
HEALTH_REQUEST_TIMEOUT = 5.0

#: The published route list of the FastAPI template.
ROUTE_LIST_PATH = "/openapi.json"

#: Seconds one route-list or asset request may take.
REQUEST_TIMEOUT = 10.0

_HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE"})


def health_check(
    client: httpx.Client,
    startup_timeout: float,
    *,
    poll_interval: float = HEALTH_POLL_INTERVAL,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> SmokeCheckResult:
    """Poll `GET /health` until it answers 2xx, or fail once *startup_timeout* seconds pass."""
    deadline = clock() + startup_timeout
    while True:
        try:
            response = client.get(HEALTH_PATH)
            if response.is_success:
                return SmokeCheckResult(
                    check="health", status=SmokeCheckStatus.PASSED,
                    message=f"GET {HEALTH_PATH} returned {response.status_code}",
                )
            last = f"GET {HEALTH_PATH} returned {response.status_code}"
        except httpx.HTTPError as exc:
            last = f"GET {HEALTH_PATH} failed: {type(exc).__name__}: {exc}"
        remaining = deadline - clock()
        if remaining <= 0:
            return SmokeCheckResult(
                check="health", status=SmokeCheckStatus.FAILED,
                message=f"the app did not answer GET {HEALTH_PATH} within {startup_timeout:g}s; last attempt: {last}",
            )
        sleep(min(poll_interval, remaining))


def contract_routes_check(client: httpx.Client, architecture: Any) -> SmokeCheckResult:
    """Every contract method and path must be in the app's published route list.

    Path parameters match regardless of name or type (`/todos/{id}` is
    `/todos/{todo_id}`), but a parameter route never stands in for a literal
    contract segment: `GET /todos/{todo_id}` does not provide `GET /todos/count`.
    """
    check = "contract_routes"
    entries = contract_entries(architecture)
    if not entries:
        return SmokeCheckResult(check=check, status=SmokeCheckStatus.SKIPPED,
                                message="the API contract has no routes")
    status: int | None = None
    published = None
    try:
        response = client.get(ROUTE_LIST_PATH, timeout=REQUEST_TIMEOUT)
        status, seen = response.status_code, f"returned {response.status_code}"
        if status == 200:
            published = _route_list(response.json())
    except (httpx.HTTPError, ValueError) as exc:
        seen = f"failed: {type(exc).__name__}: {exc}"
    if published is None:
        reason = f"GET {ROUTE_LIST_PATH} {seen}; the published route list could not be read"
        return SmokeCheckResult(
            check=check, status=SmokeCheckStatus.FAILED, message=reason,
            failures=[SmokeCheckFailure(method="GET", path=ROUTE_LIST_PATH, status=status, reason=reason)],
        )

    failures = [
        SmokeCheckFailure(method=method, path=path,
                          reason=f"{method} {path} is in the API contract but not in the app's route list")
        for method, path, shape in entries
        if method not in published.get(_untyped(shape), frozenset())
    ]
    if failures:
        missing = ", ".join(f"{f.method} {f.path}" for f in failures)
        return SmokeCheckResult(
            check=check, status=SmokeCheckStatus.FAILED, failures=failures,
            message=f"{len(failures)} of {len(entries)} contract routes missing from {ROUTE_LIST_PATH}: {missing}",
        )
    return SmokeCheckResult(check=check, status=SmokeCheckStatus.PASSED,
                            message=f"all {len(entries)} contract routes are in {ROUTE_LIST_PATH}")


def frontend_assets_check(client: httpx.Client) -> SmokeCheckResult:
    """`/` must serve HTML, and every local asset it links must return 200."""
    check = "frontend_assets"
    try:
        page = client.get("/", timeout=REQUEST_TIMEOUT)
    except httpx.HTTPError as exc:
        reason = f"GET / failed: {type(exc).__name__}: {exc}"
        return _assets_failed([SmokeCheckFailure(method="GET", path="/", reason=reason)], reason)
    content_type = page.headers.get("content-type", "")
    if page.status_code != 200 or "html" not in content_type.lower():
        reason = f"GET / returned {page.status_code} ({content_type or 'no content type'}), not the HTML page"
        return _assets_failed([SmokeCheckFailure(method="GET", path="/", status=page.status_code, reason=reason)],
                              reason)

    assets = list(dict.fromkeys(urljoin("/", link.split("#", 1)[0]) for link in local_links(page.text)))
    failures: list[SmokeCheckFailure] = []
    for asset in assets:
        try:
            status = client.get(asset, timeout=REQUEST_TIMEOUT).status_code
            if status == 200:
                continue
            reason = f"GET {asset} returned {status}"
        except httpx.HTTPError as exc:
            status, reason = None, f"GET {asset} failed: {type(exc).__name__}: {exc}"
        failures.append(SmokeCheckFailure(method="GET", path=asset, status=status,
                                          reason=f"{reason}; it is linked from /"))
    if failures:
        listed = "; ".join(f.reason.split("; ")[0] for f in failures)
        return _assets_failed(failures, f"{len(failures)} of {len(assets)} assets linked from / failed: {listed}")
    return SmokeCheckResult(check=check, status=SmokeCheckStatus.PASSED,
                            message=f"GET / served HTML and all {len(assets)} linked assets returned 200")


def _assets_failed(failures: list[SmokeCheckFailure], message: str) -> SmokeCheckResult:
    return SmokeCheckResult(check="frontend_assets", status=SmokeCheckStatus.FAILED,
                            message=message, failures=failures)


def _untyped(shape: PathShape) -> PathShape:
    """*shape* with every parameter slot, typed or not, as the one shared slot."""
    return tuple(PATH_SLOT if s.startswith("{") and s.endswith("}") else s for s in shape)


def _route_list(openapi: Any) -> dict[PathShape, frozenset[str]] | None:
    """The OpenAPI document's paths as untyped path shape → HTTP methods; None if it has none."""
    paths = openapi.get("paths") if isinstance(openapi, dict) else None
    if not isinstance(paths, dict):
        return None
    routes: dict[PathShape, frozenset[str]] = {}
    for raw, operations in paths.items():
        path = normalize_path(str(raw))
        if path is None or not isinstance(operations, dict):
            continue
        shape = _untyped(path_shape(path))
        methods = {m.upper() for m in operations if m.upper() in _HTTP_METHODS}
        routes[shape] = routes.get(shape, frozenset()) | methods
    return routes


def browser_check(probe: BrowserProbe, base_url: str) -> SmokeCheckResult:
    """Load the app's root page in a browser; fail on any JS error, failed request or 4xx/5xx response.

    Skipped (with the reason) when the host cannot run a browser. A failure lists
    every problem, one per line, for repair to route to the frontend.
    """
    url = base_url.rstrip("/") + "/"
    try:
        page = probe.load(url)
    except BrowserUnavailable as exc:
        return SmokeCheckResult(check="browser", status=SmokeCheckStatus.SKIPPED, message=exc.reason)
    problems = page.problems
    if not problems:
        return SmokeCheckResult(
            check="browser", status=SmokeCheckStatus.PASSED,
            message=f"GET {url} loaded in headless Chromium without errors",
        )
    return SmokeCheckResult(
        check="browser", status=SmokeCheckStatus.FAILED,
        message=f"GET {url} in headless Chromium: {len(problems)} problem(s)\n" + "\n".join(problems),
    )
