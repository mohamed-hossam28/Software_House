"""
Runtime verification: start the generated app through an app runner, run the
Smoke checks against it, and record a verdict. The runner is always stopped.

Once the app is up and no Smoke check failed, the Acceptance scenarios run in
order (core/runtime/scenario_runner.py); each failed one carries a failure record.

Each failure then goes to Failure triage, and the `code` ones to repair by the
owner of the file the routing rules pick (core/runtime/repair.py); the repaired
files pass the static checks again, the app restarts and is verified again, for
at most MAX_RUNTIME_REPAIR_ROUNDS rounds. A round in which nothing was
rewritten ends the loop. `scenario` verdicts are recorded in RuntimeResult.triage.

Verdicts: `passed` when every Smoke check and scenario passes; `repaired` when
they all pass after at least one repair round; `failed` when one still fails or
the app cannot be started; `skipped` (with its reason) when RUNTIME_VERIFICATION
is off or the runner cannot run anything.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from core.runtime.browser import BrowserProbe, default_browser_probe
from core.runtime.coverage import scenario_coverage
from core.runtime.repair import (
    MAX_RUNTIME_REPAIR_ROUNDS, MAX_TRIAGED_FAILURES, Repairer, RepairResult, Triage,
    collect_failures, repair_targets,
)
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
    TriageRecord,
    TriageVerdict,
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
    repairer: Repairer | None = None,
    max_rounds: int = MAX_RUNTIME_REPAIR_ROUNDS,
) -> RuntimeResult:
    """Run Runtime verification over *workspace*'s generated app and return its result.

    *state* is the run so far: the contract and Acceptance scenarios later steps
    check against. *browser_probe* loads the app's page for the browser Smoke
    check (default: headless Chromium on the host). With a *repairer*, every
    failure goes to Failure triage and the `code` ones to repair, then the app
    restarts and is verified again, for at most *max_rounds* rounds. Never
    raises; the runner is stopped on every path once started.
    """
    if mode == OFF:
        return skipped("RUNTIME_VERIFICATION=off")

    run = _Run()
    probe = browser_probe or default_browser_probe()
    try:
        try:
            base_url = runner.start(workspace, RunSpec.from_state(state))
        except RunnerUnavailable as exc:
            logger.warning("[Runtime] Skipped: %s", exc.reason)
            return skipped(exc.reason)
        except StartFailed as exc:
            run.checks.append(_start_failed(exc, runner))
        except Exception as exc:
            run.checks.append(_failed("health", f"the app failed to start: {type(exc).__name__}: {exc}", runner))
        else:
            _verify_pass(state, workspace, runner, base_url, startup_timeout, probe, run)

        # Failure triage and repair. An app that failed to start ran no
        # scenarios, so its log (with the traceback) goes to repair first.
        while repairer is not None and run.rounds < max_rounds and run.failed():
            try:
                changed = _repair_round(state, repairer, run, run.rounds + 1)
            except Exception:  # triage or routing broke: the last pass's results stand
                logger.exception("[Runtime] Repair round %d failed; repairing stops", run.rounds + 1)
                break
            if not changed:       # nothing was rewritten: another pass would see the same app
                break
            run.rounds += 1
            run.repaired_files = list(dict.fromkeys([*run.repaired_files, *changed]))
            run.checks, run.scenarios = [], []
            try:
                base_url = runner.restart()
            except StartFailed as exc:
                run.checks.append(_start_failed(exc, runner))
                continue
            except Exception as exc:
                run.checks.append(_failed(
                    "health", f"the app failed to restart: {type(exc).__name__}: {exc}", runner))
                continue
            _verify_pass(state, workspace, runner, base_url, startup_timeout, probe, run)
        return _verdict(state, run)
    except Exception as exc:
        logger.exception("[Runtime] Runtime verification failed partway")
        run.checks.append(_failed("runtime", f"Runtime verification failed: {type(exc).__name__}: {exc}", runner))
        return _verdict(state, run)
    finally:
        try:
            runner.stop()
        except Exception as exc:  # stopping must never fail the run
            logger.warning("[Runtime] Stopping the app runner failed: %s", exc)


@dataclass
class _Run:
    """What Runtime verification has found so far: the latest pass's results and the repairs."""
    checks: list[SmokeCheckResult] = field(default_factory=list)
    scenarios: list[ScenarioResult] = field(default_factory=list)
    rounds: int = 0
    repaired_files: list[str] = field(default_factory=list)
    triage: list[TriageRecord] = field(default_factory=list)

    def failed(self) -> bool:
        return (any(check.status == SmokeCheckStatus.FAILED for check in self.checks)
                or any(result.status == ScenarioStatus.FAILED for result in self.scenarios))


def _verify_pass(
    state: ProjectState, workspace: Workspace, runner: AppRunner, base_url: str,
    startup_timeout: float, probe: BrowserProbe, run: _Run,
) -> None:
    """One verification pass over the started app: the Smoke checks, then the
    scenarios. The client is fetched afresh: a restart may change the base URL."""
    health = health_check(runner.client(), startup_timeout)
    if health.status == SmokeCheckStatus.FAILED:
        health.log = _logs(runner)
    run.checks.append(health)

    # The other Smoke checks run only once the app is up: contract routes,
    # frontend assets, then the browser page load.
    if health.status == SmokeCheckStatus.PASSED:
        run.checks += _with_logs(runner, [
            contract_routes_check(runner.client(), state.architecture),
            frontend_assets_check(runner.client()) if _has_frontend(workspace)
            else SmokeCheckResult(check="frontend_assets", status=SmokeCheckStatus.SKIPPED,
                                  message="the run wrote no frontend"),
        ])
        browser = browser_check(probe, base_url)
        if browser.status == SmokeCheckStatus.FAILED:
            browser.log = _logs(runner)
        run.checks.append(browser)

    # The Acceptance scenarios run only once the Smoke checks ran with none failed.
    if not any(check.status == SmokeCheckStatus.FAILED for check in run.checks):
        run.scenarios.extend(run_scenarios(
            state.acceptance_scenarios, runner.client(),
            logs=lambda: runner.logs(FAILURE_LOG_LINES),
        ))


def _repair_round(state: ProjectState, repairer: Repairer, run: _Run, round_no: int) -> list[str]:
    """Triage every failure of the latest pass and repair the `code` ones, one
    repair call per target file. Returns the files whose code was rewritten and
    left runnable (a file whose repair left a syntax error is not one).

    At most MAX_TRIAGED_FAILURES failures get a triage call; the rest count as
    `code`. `scenario` verdicts are recorded in run.triage and not acted on here.
    """
    problems: dict[str, list[str]] = {}
    records: dict[str, list[TriageRecord]] = {}
    for index, failure in enumerate(collect_failures(run.checks, run.scenarios)):
        if index < MAX_TRIAGED_FAILURES:
            triage = repairer.triage(state, failure)
        else:
            triage = Triage(TriageVerdict.CODE, "over the per-round triage limit; counted as code")
        record = TriageRecord(round=round_no, failure=failure.kind, name=failure.name,
                              verdict=triage.verdict, reason=triage.reason, file=triage.file)
        run.triage.append(record)
        if triage.verdict != TriageVerdict.CODE:
            continue
        record.targets = repair_targets(state, failure, triage)
        if not record.targets:
            logger.warning("[Runtime] No file to repair for %s '%s'", failure.kind, failure.name)
        for target in record.targets:
            problems.setdefault(target, []).append(
                f"{failure.record()}\nTriage's reason: {triage.reason or '(none given)'}")
            records.setdefault(target, []).append(record)

    changed: list[str] = []
    for target, texts in problems.items():
        logger.info("[Runtime] Repair round %d: repairing %s (%d failure(s))", round_no, target, len(texts))
        try:
            result = repairer.repair(state, target, "\n\n".join(texts))
        except Exception as exc:  # a repair must never fail the run
            logger.error("[Runtime] Repairing %s failed: %s", target, exc)
            continue
        if not isinstance(result, RepairResult):
            result = RepairResult(rewritten=bool(result))
        if result.survivors:
            for record in records[target]:
                record.survivors[target] = list(result.survivors)
        if result.repaired:
            changed.append(target)
        elif result.rewritten:
            logger.warning("[Runtime] %s still has a syntax error after repair; not restarting for it", target)
    return changed


def _start_failed(exc: StartFailed, runner: AppRunner) -> SmokeCheckResult:
    """The failed health check of an app that could not be started (or restarted)."""
    check = _failed("health", f"the app failed to start ({exc.kind}): {exc}", runner)
    check.log = exc.log or check.log
    check.failure_kind, check.failure_files = exc.kind, list(exc.files)
    return check


def _verdict(state: ProjectState, run: _Run) -> RuntimeResult:
    try:
        coverage = scenario_coverage(state, state.acceptance_scenarios, run.scenarios)
    except Exception as exc:  # reporting coverage must never fail the run
        logger.warning("[Runtime] Coverage failed: %s", exc)
        coverage = {"coverage_error": f"{type(exc).__name__}: {exc}"}   # the report says why
    if run.failed():
        verdict = RuntimeVerdict.FAILED
    else:
        verdict = RuntimeVerdict.REPAIRED if run.rounds else RuntimeVerdict.PASSED
    return RuntimeResult(
        verdict=verdict,
        skip_reason="",
        smoke_checks=run.checks,
        scenario_results=run.scenarios,
        repaired_files=list(dict.fromkeys(run.repaired_files)),
        repair_rounds=run.rounds,
        triage=run.triage,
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
