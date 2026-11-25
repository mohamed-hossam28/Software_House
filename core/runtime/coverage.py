"""
Coverage of the Acceptance scenarios: what the scenarios prove, by requirement
and by contract route (each route's success status and each of its error cases).

A requirement or route case with no scenario is reported as not covered; the
`not_testable_by_api` requirements are reported apart, with their reasons.
GET /health is left out of route coverage: the health Smoke check covers it.
"""
from __future__ import annotations

from typing import Any, Iterable

from core.acceptance import AcceptanceScenario, match_contract
from core.runtime.smoke_checks import HEALTH_PATH
from core.state import ProjectState, ScenarioResult


def _requirement_ids(ps: ProjectState) -> dict[str, str]:
    """The requirements by id, numbered as the Test agent numbers them (FR-001..., NFR-001...)."""
    from agents.test import requirement_ids  # the Test agent owns the numbering

    return requirement_ids(ps.requirements)


def scenario_coverage(
    ps: ProjectState,
    scenarios: Iterable[AcceptanceScenario],
    results: Iterable[ScenarioResult] = (),
) -> dict[str, Any]:
    """Coverage by requirement and by route of *scenarios*, with each one's result when it ran."""
    scenarios = list(scenarios)
    status_of = {r.scenario: r.status.value for r in results}
    not_testable = {n.requirement: n.reason for n in ps.not_testable_by_api}

    requirements = []
    for rid, text in _requirement_ids(ps).items():
        names = [s.name for s in scenarios if s.requirement == rid]
        if names:
            state = "covered"
        elif rid in not_testable:
            state = "not_testable"
        else:
            state = "not_covered"
        requirements.append({
            "requirement": rid, "text": text, "status": state,
            "scenarios": [{"name": n, "result": status_of.get(n, "not_run")} for n in names],
        })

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
        routes.append({"route": route, "covered": any(c["covered"] for c in cases), "cases": cases})

    return {
        "requirements": requirements,
        "routes": routes,
        "uncovered_requirements": [r["requirement"] for r in requirements if r["status"] == "not_covered"],
        "uncovered_routes": [
            f"{r['route']} -> {c['status']}" for r in routes for c in r["cases"] if not c["covered"]
        ],
        "not_testable_by_api": [n.model_dump(mode="json") for n in ps.not_testable_by_api],
    }
