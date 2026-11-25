"""
Smoke checks: deterministic, LLM-free checks against the running app.

The health Smoke check runs first and gates everything else: an app that does
not answer `GET /health` within the startup timeout has not come up.
"""
from __future__ import annotations

import time
from typing import Callable

import httpx

from core.state import SmokeCheckResult, SmokeCheckStatus

HEALTH_PATH = "/health"

#: Seconds between `GET /health` attempts while the app starts.
HEALTH_POLL_INTERVAL = 0.5

#: Seconds one `GET /health` attempt may take: the timeout an app runner's
#: client should carry. It is not passed per request (Starlette's TestClient
#: deprecates that).
HEALTH_REQUEST_TIMEOUT = 5.0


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
