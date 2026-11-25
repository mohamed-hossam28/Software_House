"""
Runtime verification: start the generated app through an app runner, run the
Smoke checks against it, and record a verdict. The runner is always stopped.

Once the app is up and no Smoke check failed, the Acceptance scenarios run in
order (core/runtime/scenario_runner.py); each failed one carries a failure record.

Verdicts: `passed` when every Smoke check and scenario passes; `failed` when one
fails or the app cannot be started; `skipped` (with its reason) when RUNTIME_VERIFICATION is
off or the runner cannot run anything. `repaired` arrives with runtime repair.
"""
from __future__ import annotations

import logging

from core.runtime.browser import BrowserProbe, default_browser_probe
from core.runtime.coverage import scenario_coverage
from core.runtime.runner import AppRunner, RunnerUnavailable, RunSpec, StartFailed
from core.runtime.scenario_runner import FAILURE_LOG_LINES, run_scenarios
from core.runtime.smoke_checks import (
    browser_check, contract_routes_check, frontend_assets_check, health_check,
)
from core.state import (
    ProjectState,
    RuntimeResult,
    ScenarioResult,
    ScenarioStatus,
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
    browser_probe: BrowserProbe | None = None,
) -> RuntimeResult:
    """Run Runtime verification over *workspace*'s generated app and return its result.

    *state* is the run so far: the contract and Acceptance scenarios later steps
    check against. *browser_probe* loads the app's page for the browser Smoke
    check (default: headless Chromium on the host). Never raises; the runner is stopped on every path once started.
    """
    if mode == OFF:
        return skipped("RUNTIME_VERIFICATION=off")

    checks: list[SmokeCheckResult] = []
    scenarios: list[ScenarioResult] = []

    def _result(checks: list[SmokeCheckResult]) -> RuntimeResult:
        return _verdict(state, checks, scenarios)   # the scenarios run so far

    try:
        try:
            base_url = runner.start(workspace, RunSpec.from_state(state))
        except RunnerUnavailable as exc:
            logger.warning("[Runtime] Skipped: %s", exc.reason)
            return skipped(exc.reason)
        except StartFailed as exc:
            check = _failed("health", f"the app failed to start ({exc.kind}): {exc}", runner)
            check.log = exc.log or check.log
            check.failure_kind, check.failure_files = exc.kind, exc.files
            checks.append(check)
            return _result(checks)
        except Exception as exc:
            checks.append(_failed("health", f"the app failed to start: {type(exc).__name__}: {exc}", runner))
            return _result(checks)

        health = health_check(runner.client(), startup_timeout)
        if health.status == SmokeCheckStatus.FAILED:
            health.log = _logs(runner)
        checks.append(health)

        # The other Smoke checks run only once the app is up: contract routes,
        # frontend assets, then the browser page load.
        if health.status == SmokeCheckStatus.PASSED:
            checks += _with_logs(runner, [
                contract_routes_check(runner.client(), state.architecture),
                frontend_assets_check(runner.client()) if _has_frontend(workspace)
                else SmokeCheckResult(check="frontend_assets", status=SmokeCheckStatus.SKIPPED,
                                      message="the run wrote no frontend"),
            ])
            browser = browser_check(browser_probe or default_browser_probe(), base_url)
            if browser.status == SmokeCheckStatus.FAILED:
                browser.log = _logs(runner)
            checks.append(browser)

        # The Acceptance scenarios run only once the Smoke checks ran with none failed.
        # Failure triage and up to 3 repair rounds (restart) plug in after them.
        if not any(check.status == SmokeCheckStatus.FAILED for check in checks):
            scenarios.extend(run_scenarios(
                state.acceptance_scenarios, runner.client(),
                logs=lambda: runner.logs(FAILURE_LOG_LINES),
            ))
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


def _verdict(state: ProjectState, checks: list[SmokeCheckResult], scenarios: list[ScenarioResult]) -> RuntimeResult:
    failed = (any(check.status == SmokeCheckStatus.FAILED for check in checks)
              or any(result.status == ScenarioStatus.FAILED for result in scenarios))
    try:
        coverage = scenario_coverage(state, state.acceptance_scenarios, scenarios)
    except Exception as exc:  # reporting coverage must never fail the run
        logger.warning("[Runtime] Coverage failed: %s", exc)
        coverage = {}
    return RuntimeResult(
        verdict=RuntimeVerdict.FAILED if failed else RuntimeVerdict.PASSED,
        skip_reason="",
        smoke_checks=checks,
        scenario_results=scenarios,
        dropped_scenarios=list(state.dropped_scenarios),
        coverage=coverage,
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
