"""
Runtime verification: start the generated app through an app runner, run the
Smoke checks against it, and record a verdict. The runner is always stopped.

Verdicts: `passed` when every Smoke check passes; `failed` when one fails or the
app cannot be started; `skipped` (with its reason) when RUNTIME_VERIFICATION is
off or the runner cannot run anything. `repaired` arrives with runtime repair.
"""
from __future__ import annotations

import logging

from core.runtime.runner import AppRunner, RunnerUnavailable
from core.runtime.smoke_checks import contract_routes_check, frontend_assets_check, health_check
from core.state import (
    ProjectState,
    RuntimeResult,
    RuntimeVerdict,
    SmokeCheckResult,
    SmokeCheckStatus,
)
from core.workspace import FRONTEND_ROOT, Workspace

logger = logging.getLogger(__name__)

#: The RUNTIME_VERIFICATION value that turns Runtime verification off.
OFF = "off"


def skipped(reason: str) -> RuntimeResult:
    return RuntimeResult(verdict=RuntimeVerdict.SKIPPED, skip_reason=reason)


def verify_runtime(
    state: ProjectState,
    workspace: Workspace,
    runner: AppRunner,
    *,
    mode: str,
    startup_timeout: float,
) -> RuntimeResult:
    """Run Runtime verification over *workspace*'s generated app and return its result.

    *state* is the run so far: the contract and Acceptance scenarios later steps
    check against. Never raises; the runner is stopped on every path once started.
    """
    if mode == OFF:
        return skipped("RUNTIME_VERIFICATION=off")

    checks: list[SmokeCheckResult] = []
    try:
        try:
            runner.start(workspace)
        except RunnerUnavailable as exc:
            logger.warning("[Runtime] Skipped: %s", exc.reason)
            return skipped(exc.reason)
        except Exception as exc:
            checks.append(_failed("health", f"the app failed to start: {type(exc).__name__}: {exc}", runner))
            return _result(checks)

        health = health_check(runner.client(), startup_timeout)
        if health.status == SmokeCheckStatus.FAILED:
            health.log = _logs(runner)
        checks.append(health)

        if health.status == SmokeCheckStatus.PASSED:
            checks += _with_logs(runner, [
                contract_routes_check(runner.client(), state.architecture),
                frontend_assets_check(runner.client()) if _has_frontend(workspace)
                else SmokeCheckResult(check="frontend_assets", status=SmokeCheckStatus.SKIPPED,
                                      message="the run wrote no frontend"),
            ])

        # Later steps plug in here, only once the app is up: the browser Smoke
        # check, then the Acceptance scenarios, then Failure triage and up to 3
        # repair rounds (restart).
        return _result(checks)
    except Exception as exc:
        logger.exception("[Runtime] Runtime verification failed partway")
        checks.append(_failed("runtime", f"Runtime verification failed: {type(exc).__name__}: {exc}", runner))
        return _result(checks)
    finally:
        try:
            runner.stop()
        except Exception as exc:  # stopping must never fail the run
            logger.warning("[Runtime] Stopping the app runner failed: %s", exc)


def _result(checks: list[SmokeCheckResult]) -> RuntimeResult:
    failed = any(check.status == SmokeCheckStatus.FAILED for check in checks)
    return RuntimeResult(
        verdict=RuntimeVerdict.FAILED if failed else RuntimeVerdict.PASSED,
        skip_reason="",
        smoke_checks=checks,
    )


def _with_logs(runner: AppRunner, checks: list[SmokeCheckResult]) -> list[SmokeCheckResult]:
    """*checks*, each failing one given the app's recent log: its failure record is complete."""
    for check in checks:
        if check.status == SmokeCheckStatus.FAILED:
            check.log = _logs(runner)
    return checks


def _has_frontend(workspace: Workspace) -> bool:
    root = workspace.abs_path(FRONTEND_ROOT)
    return root.is_dir() and any(p.is_file() for p in root.rglob("*"))


def _failed(check: str, message: str, runner: AppRunner) -> SmokeCheckResult:
    return SmokeCheckResult(check=check, status=SmokeCheckStatus.FAILED, message=message, log=_logs(runner))


def _logs(runner: AppRunner) -> str:
    try:
        return runner.logs() or ""
    except Exception as exc:
        return f"(could not read the app log: {exc})"
