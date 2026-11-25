"""
The scenario runner: runs Acceptance scenarios against the live app, in order,
deterministically and without an LLM.

Each scenario starts with no saved values. Each step:
  - substitutes saved values into its path, body and headers: `{name}` is
    replaced by the value an earlier step saved (a string that is exactly
    `{name}` takes the saved value with its JSON type);
  - sends the request with a per-request timeout;
  - passes when the status equals the expected status and the expected fields
    are a subset of the response (nested objects too; extra fields never fail);
  - saves the named response fields (`a.b` reaches into nested objects).

A scenario stops at its first failed step and gets a failure record: the
scenario, the step, the request sent, the expected and actual response, and
the app's recent log lines. Nothing here raises for a misbehaving app.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Optional

import httpx

from core.acceptance import AcceptanceScenario, ScenarioStep
from core.state import (
    ScenarioFailure,
    ScenarioRequest,
    ScenarioResponse,
    ScenarioResult,
    ScenarioStatus,
)

#: Seconds one scenario request may take.
SCENARIO_REQUEST_TIMEOUT = 10.0

#: How many app log lines a failure record keeps.
FAILURE_LOG_LINES = 100

#: Longest non-JSON response body a failure record keeps.
MAX_TEXT_BODY = 2000

_PLACEHOLDER_RE = re.compile(r"\{([^{}/\s]+)\}")


class _StepFailed(Exception):
    def __init__(self, reasons: list[str], request: ScenarioRequest, actual: ScenarioResponse):
        super().__init__("; ".join(reasons))
        self.reasons, self.request, self.actual = reasons, request, actual


def run_scenarios(
    scenarios: Iterable[AcceptanceScenario],
    client: httpx.Client,
    *,
    logs: Callable[[], str] = lambda: "",
    timeout: float = SCENARIO_REQUEST_TIMEOUT,
) -> list[ScenarioResult]:
    """Run *scenarios* in order through *client* (bound to the app's base URL); one result each."""
    return [run_scenario(s, client, logs=logs, timeout=timeout) for s in scenarios]


def run_scenario(
    scenario: AcceptanceScenario,
    client: httpx.Client,
    *,
    logs: Callable[[], str] = lambda: "",
    timeout: float = SCENARIO_REQUEST_TIMEOUT,
) -> ScenarioResult:
    """Run one scenario's steps in order, stopping at the first failure."""
    saved: dict[str, Any] = {}
    for number, step in enumerate(scenario.steps, start=1):
        try:
            _run_step(step, client, saved, timeout)
        except _StepFailed as failed:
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


# ── One step ────────────────────────────────────────────────────────────────

def _run_step(step: ScenarioStep, client: httpx.Client, saved: dict[str, Any], timeout: float) -> None:
    request = ScenarioRequest(method=step.method, path=step.path, body=step.body)
    try:
        path = _substitute_text(step.path, saved)
        body = _substitute(step.body, saved)
        headers = {str(k): _substitute_text(str(v), saved)
                   for k, v in (getattr(step, "headers", None) or {}).items()}
    except KeyError as missing:
        raise _StepFailed([f"no saved value {missing.args[0]!r}: an earlier step must save it"],
                          request, ScenarioResponse(error="not sent")) from None
    request = ScenarioRequest(method=step.method, path=path, body=body)

    try:
        response = client.request(
            step.method, path,
            json=body if body is not None else None,
            headers=headers or None,
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        raise _StepFailed([f"{step.method} {path} got no response: {type(exc).__name__}: {exc}"],
                          request, ScenarioResponse(error=f"{type(exc).__name__}: {exc}")) from None

    payload, is_json = _payload(response)
    actual = ScenarioResponse(status=response.status_code, body=payload)

    reasons: list[str] = []
    if response.status_code != step.expect.status:
        reasons.append(f"status {response.status_code}, expected {step.expect.status}")
    if step.expect.fields:
        if not is_json or not isinstance(payload, dict):
            reasons.append(f"expected fields {sorted(step.expect.fields)} but the response is not a JSON object")
        else:
            reasons += _field_mismatches(step.expect.fields, payload)
    if not reasons:
        for name, field in step.save.items():
            found, value = _lookup(payload, field) if is_json else (False, None)
            if not found:
                reasons.append(f"cannot save {name!r}: the response has no field {field!r}")
            else:
                saved[name] = value
    if reasons:
        raise _StepFailed(reasons, request, actual)


# ── Substitution ────────────────────────────────────────────────────────────

def _substitute_text(text: str, saved: dict[str, Any]) -> str:
    return _PLACEHOLDER_RE.sub(lambda m: str(saved[m.group(1)]), text)


def _substitute(value: Any, saved: dict[str, Any]) -> Any:
    """Saved values into a JSON body; raises KeyError naming a value no step saved."""
    if isinstance(value, str):
        whole = _PLACEHOLDER_RE.fullmatch(value)
        if whole:
            return saved[whole.group(1)]   # keeps the saved value's JSON type
        return _substitute_text(value, saved)
    if isinstance(value, dict):
        return {k: _substitute(v, saved) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, saved) for v in value]
    return value


# ── Matching ────────────────────────────────────────────────────────────────

def _payload(response: httpx.Response) -> tuple[Any, bool]:
    if not response.content:
        return None, False
    try:
        return response.json(), True
    except ValueError:
        return response.text[:MAX_TEXT_BODY], False


def _field_mismatches(expected: dict[str, Any], actual: dict[str, Any], prefix: str = "") -> list[str]:
    reasons = []
    for key, want in expected.items():
        name = f"{prefix}{key}"
        if key not in actual:
            reasons.append(f"field {name!r} is missing, expected {want!r}")
        elif isinstance(want, dict) and isinstance(actual[key], dict):
            reasons += _field_mismatches(want, actual[key], prefix=f"{name}.")
        elif not _equal(want, actual[key]):
            reasons.append(f"field {name!r} is {actual[key]!r}, expected {want!r}")
    return reasons


def _equal(want: Any, got: Any) -> bool:
    """JSON equality: a boolean never equals a number (True != 1)."""
    if isinstance(want, bool) or isinstance(got, bool):
        return type(want) is type(got) and want == got
    if isinstance(want, list) and isinstance(got, list):
        return len(want) == len(got) and all(_equal(w, g) for w, g in zip(want, got))
    if isinstance(want, dict) and isinstance(got, dict):
        return want.keys() == got.keys() and all(_equal(want[k], got[k]) for k in want)
    return want == got


def _lookup(payload: Any, field: str) -> tuple[bool, Optional[Any]]:
    value = payload
    for part in field.split("."):
        if not isinstance(value, dict) or part not in value:
            return False, None
        value = value[part]
    return True, value


def _read_log(logs: Callable[[], str]) -> str:
    try:
        return logs() or ""
    except Exception as exc:  # a log that cannot be read never hides the failure
        return f"(could not read the app log: {exc})"
