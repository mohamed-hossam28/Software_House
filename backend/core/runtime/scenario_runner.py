"""
The scenario runner: runs Acceptance scenarios against the live app, in order,
deterministically and without an LLM.

Each scenario starts with no saved values. Each step:
  - substitutes saved values: `{name}` in its path (URL-quoted) and header
    values must name a value an earlier step saved; in body strings only saved
    names are replaced and other braces are left alone (a string that is
    exactly `{name}` takes the saved value with its JSON type). Non-string
    values render JSON-style (`true`, `null`, `7`). Expected field values are
    substituted the same way as body strings, so a step can expect the id an
    earlier step saved (`"id": "{todo_id}"`);
  - sends the request under a total deadline of the step timeout: each phase
    (connect, read, ...) is bounded by it, and a body that trickles in past the
    deadline fails the step too;
  - passes when the status equals the expected status and the expected fields
    are a subset of the response (nested objects, and objects inside lists of
    the same length, too; extra fields never fail);
  - saves the named response fields.

Field paths, for expected fields and saves: the literal key is tried first,
then a dotted / indexed path (`a.b`, `items.0.id`, `items[0].id`).

A scenario stops at its first failed step and gets a failure record: the
scenario, the step, the request sent (credential headers masked), the expected
and actual response, and the app's recent log lines. Nothing here raises for a
misbehaving app.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Iterable, Optional
from urllib.parse import quote

import httpx

from backend.core.acceptance import AcceptanceScenario, ScenarioStep
from backend.core.state import (
    ScenarioFailure,
    ScenarioRequest,
    ScenarioResponse,
    ScenarioResult,
    ScenarioStatus,
)

#: Seconds one scenario request may take, in total (its deadline).
SCENARIO_REQUEST_TIMEOUT = 10.0

#: How many app log lines a failure record keeps.
FAILURE_LOG_LINES = 100

#: Longest non-JSON response body a failure record keeps.
MAX_TEXT_BODY = 2000

_PLACEHOLDER_RE = re.compile(r"\{([^{}/\s]+)\}")
_INDEX_RE = re.compile(r"\[(\d+)\]")

#: Headers whose value is a credential; any header whose name matches
#: _SECRET_NAME_RE is masked too.
_AUTH_HEADERS = frozenset({"authorization", "proxy-authorization"})
_SECRET_HEADERS = frozenset({"cookie", "set-cookie"})
_SECRET_NAME_RE = re.compile(r"token|secret|api[-_]?key|password|session|auth", re.IGNORECASE)


class _StepFailed(Exception):
    def __init__(self, reasons: list[str], request: ScenarioRequest, actual: ScenarioResponse):
        super().__init__("; ".join(reasons))
        self.reasons, self.request, self.actual = reasons, request, actual


class _DeadlinePassed(Exception):
    """The response did not arrive in full within the step's deadline."""


def run_scenarios(
    scenarios: Iterable[AcceptanceScenario],
    client: httpx.Client,
    *,
    logs: Callable[[], str] = lambda: "",
    timeout: float = SCENARIO_REQUEST_TIMEOUT,
    clock: Callable[[], float] = time.monotonic,
) -> list[ScenarioResult]:
    """Run *scenarios* in order through *client* (bound to the app's base URL); one result each."""
    return [run_scenario(s, client, logs=logs, timeout=timeout, clock=clock) for s in scenarios]


def run_scenario(
    scenario: AcceptanceScenario,
    client: httpx.Client,
    *,
    logs: Callable[[], str] = lambda: "",
    timeout: float = SCENARIO_REQUEST_TIMEOUT,
    clock: Callable[[], float] = time.monotonic,
) -> ScenarioResult:
    """Run one scenario's steps in order, stopping at the first failure."""
    saved: dict[str, Any] = {}
    for number, step in enumerate(scenario.steps, start=1):
        try:
            _run_step(step, client, saved, timeout, clock)
        except Exception as exc:  # anything a step raises fails it; later scenarios still run
            failed = exc if isinstance(exc, _StepFailed) else _unexpected(step, exc)
            return ScenarioResult(
                scenario=scenario.name, requirement=scenario.requirement,
                status=ScenarioStatus.FAILED, steps_run=number,
                failure=ScenarioFailure(
                    scenario=scenario, step=number, request=failed.request,
                    expected=step.expect, actual=failed.actual,
                    reasons=failed.reasons, log=_read_log(logs),
                ),
            )
    return ScenarioResult(
        scenario=scenario.name, requirement=scenario.requirement,
        status=ScenarioStatus.PASSED, steps_run=len(scenario.steps),
    )


def _unexpected(step: ScenarioStep, exc: Exception) -> _StepFailed:
    error = f"{type(exc).__name__}: {exc}"
    return _StepFailed([f"{step.method} {step.path} raised {error}"],
                       ScenarioRequest(method=step.method, path=step.path, body=step.body),
                       ScenarioResponse(error=error))


# ── One step ────────────────────────────────────────────────────────────────

def _run_step(
    step: ScenarioStep, client: httpx.Client, saved: dict[str, Any], timeout: float,
    clock: Callable[[], float],
) -> None:
    raw_headers = {str(k): str(v) for k, v in (getattr(step, "headers", None) or {}).items()}
    request = ScenarioRequest(method=step.method, path=step.path, body=step.body, headers=_masked(raw_headers))
    try:
        path = _substitute_path(step.path, saved)
        headers = {k: _substitute_text(v, saved) for k, v in raw_headers.items()}
    except KeyError as missing:
        raise _StepFailed([f"no saved value {missing.args[0]!r}: an earlier step must save it"],
                          request, ScenarioResponse(error="not sent")) from None
    body = _substitute_body(step.body, saved)
    request = ScenarioRequest(method=step.method, path=path, body=body, headers=_masked(headers))

    try:
        status, content, charset = _send(client, step.method, path, body, headers, timeout, clock)
    except (httpx.HTTPError, httpx.InvalidURL, _DeadlinePassed) as exc:
        raise _StepFailed([f"{step.method} {path} got no response: {type(exc).__name__}: {exc}"],
                          request, ScenarioResponse(error=f"{type(exc).__name__}: {exc}")) from None

    payload, is_json = _payload(content, charset)
    actual = ScenarioResponse(status=status, body=payload)

    reasons: list[str] = []
    if status != step.expect.status:
        reasons.append(f"status {status}, expected {step.expect.status}")
    if step.expect.fields:
        if not is_json or not isinstance(payload, dict):
            reasons.append(f"expected fields {sorted(step.expect.fields)} but the response is not a JSON object")
        else:
            reasons += _field_mismatches(_substitute_body(step.expect.fields, saved), payload)
    if not reasons:
        for name, field in step.save.items():
            found, value = _lookup(payload, field) if is_json else (False, None)
            if not found:
                reasons.append(f"cannot save {name!r}: the response has no field {field!r}")
            else:
                saved[name] = value
    if reasons:
        raise _StepFailed(reasons, request, actual)


def _send(
    client: httpx.Client, method: str, path: str, body: Any, headers: dict[str, str],
    timeout: float, clock: Callable[[], float],
) -> tuple[int, bytes, Optional[str]]:
    """Send the request; (status, body bytes, charset) once the whole body arrived before the deadline.

    The timeout goes on the built request, not `client.request(timeout=...)`,
    which Starlette's TestClient deprecates. It bounds each phase; the deadline
    bounds the total, so a server trickling its body cannot outlast the step.
    """
    deadline = clock() + timeout
    built = client.build_request(method, path, json=body, headers=headers or None, timeout=timeout)
    response = client.send(built, stream=True)
    try:
        chunks = []
        for chunk in response.iter_bytes():
            chunks.append(chunk)
            if clock() > deadline:
                raise _DeadlinePassed(f"no complete response within the step deadline of {timeout:g}s")
        return response.status_code, b"".join(chunks), response.charset_encoding
    finally:
        response.close()


# ── Substitution ────────────────────────────────────────────────────────────

def _render(value: Any) -> str:
    """A saved value as text: strings as they are, anything else JSON-style (true, null, 7)."""
    return value if isinstance(value, str) else json.dumps(value)


def _substitute_path(path: str, saved: dict[str, Any]) -> str:
    """Saved values into a path, URL-quoted; raises KeyError naming a value no step saved."""
    return _PLACEHOLDER_RE.sub(lambda m: quote(_render(saved[m.group(1)]), safe=""), path)


def _substitute_text(text: str, saved: dict[str, Any]) -> str:
    """Saved values into a header value; raises KeyError naming a value no step saved."""
    return _PLACEHOLDER_RE.sub(lambda m: _render(saved[m.group(1)]), text)


def _substitute_body(value: Any, saved: dict[str, Any]) -> Any:
    """Saved values into a JSON body; a `{name}` no step saved is left as it is."""
    if isinstance(value, str):
        whole = _PLACEHOLDER_RE.fullmatch(value)
        if whole and whole.group(1) in saved:
            return saved[whole.group(1)]   # keeps the saved value's JSON type
        return _PLACEHOLDER_RE.sub(
            lambda m: _render(saved[m.group(1)]) if m.group(1) in saved else m.group(0), value)
    if isinstance(value, dict):
        return {k: _substitute_body(v, saved) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_body(v, saved) for v in value]
    return value


def _masked(headers: dict[str, str]) -> dict[str, str]:
    """*headers* for a failure record: credential values masked, keeping an auth scheme ("Bearer ***")."""
    masked = {}
    for name, value in headers.items():
        lower = name.lower()
        if lower in _AUTH_HEADERS:
            scheme, sep, _ = value.strip().partition(" ")
            masked[name] = f"{scheme} ***" if sep else "***"
        elif lower in _SECRET_HEADERS or _SECRET_NAME_RE.search(name):
            masked[name] = "***"
        else:
            masked[name] = value
    return masked


# ── Matching ────────────────────────────────────────────────────────────────

def _payload(content: bytes, charset: Optional[str]) -> tuple[Any, bool]:
    if not content:
        return None, False
    try:
        return json.loads(content), True
    except ValueError:
        try:
            text = content.decode(charset or "utf-8", errors="replace")
        except LookupError:
            text = content.decode("utf-8", errors="replace")
        return text[:MAX_TEXT_BODY], False


def _field_mismatches(expected: dict[str, Any], actual: dict[str, Any], prefix: str = "") -> list[str]:
    reasons = []
    for key, want in expected.items():
        name = f"{prefix}{key}"
        found, got = _lookup(actual, key)
        if not found:
            reasons.append(f"field {name!r} is missing, expected {want!r}")
        elif isinstance(want, dict) and isinstance(got, dict):
            reasons += _field_mismatches(want, got, prefix=f"{name}.")
        elif not _equal(want, got):
            reasons.append(f"field {name!r} is {got!r}, expected {want!r}")
    return reasons


def _equal(want: Any, got: Any) -> bool:
    """JSON subset match: objects (also inside lists) need only the expected keys, lists the
    same length matched element-wise; a boolean never equals a number (True != 1)."""
    if isinstance(want, bool) or isinstance(got, bool):
        return type(want) is type(got) and want == got
    if isinstance(want, list) and isinstance(got, list):
        return len(want) == len(got) and all(_equal(w, g) for w, g in zip(want, got))
    if isinstance(want, dict) and isinstance(got, dict):
        return all(k in got and _equal(w, got[k]) for k, w in want.items())
    return want == got


def _lookup(payload: Any, field: str) -> tuple[bool, Optional[Any]]:
    """*field* of *payload*: the literal key first, then a dotted / indexed path (a.b, items.0.id, items[0].id)."""
    if isinstance(payload, dict) and field in payload:
        return True, payload[field]
    value = payload
    for part in (p for p in _INDEX_RE.sub(r".\1", field).split(".") if p):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return False, None
    return True, value


def _read_log(logs: Callable[[], str]) -> str:
    try:
        return logs() or ""
    except Exception as exc:  # a log that cannot be read never hides the failure
        return f"(could not read the app log: {exc})"
