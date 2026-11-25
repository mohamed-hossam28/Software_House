"""
Runtime repair: what a runtime failure is, how its failure record reads, and
which file repairs it. Deterministic; the LLM calls (Failure triage, the repair
itself) come from a `Repairer` that Runtime verification is handed.

Each failed Smoke check and each failed Acceptance scenario is one
`RuntimeFailure`. Triage judges it; a `code` failure is routed to the file(s)
to repair, in this order:

  1. the traceback file from the container log (the deepest frame in a
     generated file);
  2. the route's handler file, from the route checker's route map;
  3. the frontend agent's files, for browser-check (and asset) failures;
  4. the requirements file(s), for install failures.

Failing those, the file triage named (when it is a generated file), then the
backend file planned to own the routes. A failure no rule routes stays
unrepaired.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterable, Protocol

from core.state import (
    APIContract,
    ProjectState,
    ScenarioFailure,
    ScenarioResult,
    ScenarioStatus,
    SmokeCheckResult,
    SmokeCheckStatus,
    TriageVerdict,
    owner_layer,
)
from core.static_checks.http_paths import normalize_path, path_shape, serves
from core.static_checks.route_checker import extract_backend_routes, route_file_target

#: At most this many runtime repair rounds (repair, static re-check, restart, re-verify).
MAX_RUNTIME_REPAIR_ROUNDS = 3

#: Log lines a failure record carries into a prompt.
RECORD_LOG_LINES = 60

#: Smoke checks whose failures go to the frontend agent's files.
FRONTEND_CHECKS = {"browser", "frontend_assets"}

_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+)')


@dataclass(frozen=True)
class Triage:
    """Failure triage's answer for one failure. Anything unclear counts as `code`."""
    verdict: TriageVerdict = TriageVerdict.CODE
    reason: str = ""
    file: str = ""


@dataclass
class RuntimeFailure:
    """One failed Smoke check or Acceptance scenario, as triage and repair see it."""
    smoke: SmokeCheckResult | None = None
    scenario: ScenarioFailure | None = None

    @property
    def kind(self) -> str:
        return "scenario" if self.scenario is not None else "smoke"

    @property
    def name(self) -> str:
        if self.scenario is not None:
            return self.scenario.scenario.name
        return self.smoke.check if self.smoke is not None else ""

    @property
    def log(self) -> str:
        source = self.scenario if self.scenario is not None else self.smoke
        return getattr(source, "log", "") or ""

    def routes(self) -> list[tuple[str, str]]:
        """The (method, path) pairs the failure is about: the failed request, or each failing route."""
        if self.scenario is not None:
            request = self.scenario.request
            return [(request.method.upper(), request.path)] if request.method else []
        if self.smoke is None or self.smoke.failure_kind:   # an app that never started served no route
            return []
        if self.smoke.check == "health":
            return [("GET", "/health")]
        return [(f.method.upper(), f.path) for f in self.smoke.failures if f.method and f.path]

    def record(self) -> str:
        """The failure record as prompt text: what ran, what was expected, what came back, the log tail."""
        lines: list[str] = []
        if self.scenario is not None:
            f = self.scenario
            lines += [
                f"Acceptance scenario '{f.scenario.name}' (requirement {f.scenario.requirement}) "
                f"failed at step {f.step}.",
                f"Request: {f.request.method} {f.request.path}"
                + (f" body={json.dumps(f.request.body)}" if f.request.body is not None else ""),
                f"Expected: status {f.expected.status}"
                + (f", fields {json.dumps(f.expected.fields)}" if f.expected.fields else ""),
                f"Actual: status {f.actual.status}, body {json.dumps(f.actual.body)}"
                + (f", error {f.actual.error}" if f.actual.error else ""),
                f"Reasons: {'; '.join(f.reasons) or '(none)'}",
            ]
        elif self.smoke is not None:
            s = self.smoke
            lines.append(f"Smoke check '{s.check}' failed: {s.message}")
            if s.failure_kind:
                lines.append(f"Start failure kind: {s.failure_kind}")
            for item in s.failures:
                status = f" (status {item.status})" if item.status is not None else ""
                lines.append(f"- {item.method} {item.path}{status}: {item.reason}".replace("-  ", "- "))
        log = "\n".join(self.log.splitlines()[-RECORD_LOG_LINES:])
        if log.strip():
            lines += ["App log (most recent lines):", log]
        return "\n".join(lines)


def collect_failures(checks: Iterable[SmokeCheckResult], scenarios: Iterable[ScenarioResult]) -> list[RuntimeFailure]:
    """Every failed Smoke check and failed Acceptance scenario, Smoke checks first."""
    failures = [RuntimeFailure(smoke=c) for c in checks if c.status == SmokeCheckStatus.FAILED]
    failures += [RuntimeFailure(scenario=r.failure) for r in scenarios
                 if r.status == ScenarioStatus.FAILED and r.failure is not None]
    return failures


class Repairer(Protocol):
    """The LLM half of runtime repair: Failure triage and the repair of one file."""

    def triage(self, state: ProjectState, failure: RuntimeFailure) -> Triage:
        """Judge *failure*: is the code or the scenario wrong? Never raises; unclear is `code`."""
        ...

    def repair(self, state: ProjectState, filepath: str, problem: str) -> bool:
        """Repair *filepath* for *problem* (failure records plus triage's reasons) through the
        owner repair path, re-running the static checks on it. True when its code was rewritten."""
        ...


# ── Context for triage ─────────────────────────────────────────────────────────

def contract_entries_for(state: ProjectState, failure: RuntimeFailure) -> list[APIContract]:
    """The API contract entries the failure's routes match."""
    entries: list[APIContract] = []
    for method, path in failure.routes():
        shape = _shape(path)
        if shape is None:
            continue
        for contract in state.architecture.api_contracts:
            known = _shape(contract.path)
            if known is not None and contract.method.upper() == method \
                    and serves({known: frozenset({method})}, method, shape) and contract not in entries:
                entries.append(contract)
    return entries


# ── Routing ────────────────────────────────────────────────────────────────────

def known_files(state: ProjectState) -> list[str]:
    """Every generated or planned file, by workspace path."""
    return list(dict.fromkeys([*state.generated_code.all_files(), *state.code_manifest.files]))


def traceback_file(log: str, files: Iterable[str]) -> str | None:
    """The generated file of the deepest traceback frame in *log* that is one; None when none is."""
    files = [f.replace("\\", "/") for f in files]
    for frame_path, _ in reversed(_FRAME_RE.findall(log or "")):
        frame = "/" + frame_path.replace("\\", "/")
        matches = [f for f in files if frame.endswith("/" + f)]
        if matches:
            return max(matches, key=len)
    return None


def route_handler_file(method: str, path: str, files: dict[str, str]) -> str | None:
    """The backend file whose FastAPI route serves *method* *path* (route checker's route map)."""
    shape = _shape(path)
    if shape is None:
        return None
    for filepath in sorted(files):
        if filepath.endswith(".py") and serves(extract_backend_routes({filepath: files[filepath]}),
                                               method.upper(), shape):
            return filepath
    return None


def frontend_files(state: ProjectState) -> list[str]:
    """The frontend agent's files: the ones it owns in the Code Manifest, else in its bucket."""
    owned = sorted(path for path, fm in state.code_manifest.files.items() if owner_layer(fm.agent) == "frontend")
    return owned or sorted(state.generated_code.frontend)


def requirements_files(state: ProjectState, failure: RuntimeFailure) -> list[str]:
    """The requirements file(s) of an install failure: the ones it names, else the planned ones."""
    named = list(failure.smoke.failure_files) if failure.smoke is not None else []
    return named or sorted(f for f in known_files(state) if f.rsplit("/", 1)[-1] == "requirements.txt")


def repair_targets(state: ProjectState, failure: RuntimeFailure, triage: Triage) -> list[str]:
    """The file(s) to repair for a `code` *failure*, by the routing rules in order."""
    files = known_files(state)
    found = traceback_file(failure.log, files)
    if found:
        return [found]
    generated = state.generated_code.all_files()
    handlers = [h for h in (route_handler_file(m, p, generated) for m, p in failure.routes()) if h]
    if handlers:
        return list(dict.fromkeys(handlers))
    smoke = failure.smoke
    if smoke is not None and smoke.check in FRONTEND_CHECKS:
        frontend = frontend_files(state)
        if triage.file in frontend:
            return [triage.file]
        if frontend:
            return frontend
    if smoke is not None and smoke.failure_kind == "install":
        reqs = requirements_files(state, failure)
        if reqs:
            return reqs
    if triage.file and triage.file in files:
        return [triage.file]
    fallback = route_file_target(state.code_manifest)
    return [fallback] if fallback else []


def _shape(path: str):
    normalized = normalize_path(path or "")
    return path_shape(normalized) if normalized else None
