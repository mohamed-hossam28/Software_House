"""
Coverage of the Acceptance scenarios: what the scenarios prove, by requirement
and by contract route (each route's success status and each of its error cases).

A requirement or route case with no scenario is reported as not covered; the
`not_testable_by_api` requirements are reported apart, with their reasons.
A requirement whose every scenario calls a route the frontend never calls is
`api_only`, not `covered`: the API works, but a user cannot do it from the UI.
It names those calls in `frontend_missing`. A route counts as never called
when its frontend coverage finding is still open after Integration (a
dismissed one is not) and the current frontend files still show it.
GET /health is left out of route coverage: the health Smoke check covers it.
A route case is `covered` when a scenario step expects it, and `proven` when
one of those scenarios also passed. Likewise a requirement is `proven` when one
of its scenarios passed: `covered` only says a scenario exists for it, so a run
whose scenarios never ran (a failed Smoke check) has covered requirements and no
proven ones. `unproven_requirements` lists those with scenarios and none passed.
"""
from __future__ import annotations

from typing import Any, Iterable

from backend.core.acceptance import AcceptanceScenario, match_contract, requirement_ids
from backend.core.runtime.smoke_checks import HEALTH_PATH
from backend.core.state import ProjectState, ScenarioResult
from backend.core.static_checks.frontend_coverage_checker import check_frontend_coverage, missing_route


def scenario_coverage(
    ps: ProjectState,
    scenarios: Iterable[AcceptanceScenario],
    results: Iterable[ScenarioResult] = (),
) -> dict[str, Any]:
    """Coverage by requirement and by route of *scenarios*, with each one's result when it ran."""
    scenarios = list(scenarios)
    status_of = {r.scenario: r.status.value for r in results}
    not_testable = {n.requirement: n.reason for n in ps.not_testable_by_api}
    gaps = _frontend_gaps(ps)

    requirements = []
    for rid, text in requirement_ids(ps.requirements).items():
        own = [s for s in scenarios if s.requirement == rid]
        names = [s.name for s in own]
        missing_per_scenario = [_gap_calls(s, gaps, ps.architecture.api_contracts) for s in own]
        missing: list[str] = []
        if own and all(missing_per_scenario):
            state = "api_only"
            missing = list(dict.fromkeys(call for calls in missing_per_scenario for call in calls))
        elif own:
            state = "covered"
        elif rid in not_testable:
            state = "not_testable"
        else:
            state = "not_covered"
        entry = {
            "requirement": rid, "text": text, "status": state,
            "scenarios": [{"name": n, "result": status_of.get(n, "not_run")} for n in names],
            "proven": any(status_of.get(n) == "passed" for n in names),
        }
        if missing:
            entry["frontend_missing"] = missing
        requirements.append(entry)

    contracts = [c for c in ps.architecture.api_contracts
                 if not (c.method.upper() == "GET" and c.path == HEALTH_PATH)]
    hits: dict[tuple[int, int], list[str]] = {}   # (contract index, status) -> scenario names
    for s in scenarios:
        for step in s.steps:
            contract = match_contract(step.method, step.path, contracts)
            if contract is None:
                continue
            key = (next(i for i, c in enumerate(contracts) if c is contract), step.expect.status)
            names = hits.setdefault(key, [])
            if s.name not in names:
                names.append(s.name)

    routes = []
    for i, contract in enumerate(contracts):
        route = f"{contract.method.upper()} {contract.path}"
        cases = [{"status": contract.success_status, "kind": "success", "condition": ""}]
        cases += [{"status": e.status, "kind": "error", "condition": e.condition} for e in contract.errors]
        for case in cases:
            names = hits.get((i, case["status"]), [])
            case["scenarios"] = [{"name": n, "result": status_of.get(n, "not_run")} for n in names]
            case["covered"] = bool(names)
            case["proven"] = any(status_of.get(n) == "passed" for n in names)
        routes.append({"route": route, "covered": any(c["covered"] for c in cases), "cases": cases})

    return {
        "requirements": requirements,
        "routes": routes,
        "uncovered_requirements": [r["requirement"] for r in requirements if r["status"] == "not_covered"],
        "api_only_requirements": [r["requirement"] for r in requirements if r["status"] == "api_only"],
        "unproven_requirements": [r["requirement"] for r in requirements if r["scenarios"] and not r["proven"]],
        "uncovered_routes": [
            f"{r['route']} -> {c['status']}" for r in routes for c in r["cases"] if not c["covered"]
        ],
        "not_testable_by_api": [n.model_dump(mode="json") for n in ps.not_testable_by_api],
    }


def _frontend_gaps(ps: ProjectState) -> set[tuple[str, str]]:
    """(METHOD, contract path) of each route the frontend should call but never does.

    A route counts only when Integration left its frontend coverage finding
    open (a dismissed finding was shown to be wrong) and a fresh check of the
    current files still reports it (a Runtime repair may have added the call).
    """
    open_gaps = {missing_route(f) for f in ps.static_checks.findings} - {None}
    if not open_gaps:
        return set()
    current = check_frontend_coverage(ps.generated_code.all_files(), ps.code_manifest, ps.architecture)
    return open_gaps & ({missing_route(f) for f in current} - {None})


def _gap_calls(scenario: AcceptanceScenario, gaps: set[tuple[str, str]], contracts: list) -> list[str]:
    """"METHOD path" of each route in *gaps* that a step of *scenario* calls, in step order."""
    if not gaps:
        return []
    calls: list[str] = []
    for step in scenario.steps:
        contract = match_contract(step.method, step.path, contracts)
        if contract is None:
            continue
        route = (str(contract.method).upper(), contract.path)
        if route in gaps and f"{route[0]} {route[1]}" not in calls:
            calls.append(f"{route[0]} {route[1]}")
    return calls
