"""
Runtime repair: what a runtime failure is, how its failure record reads, and
which file repairs it. Deterministic; the LLM calls (Failure triage, the repair
itself) come from a `Repairer` that Runtime verification is handed.

Each failed Smoke check and each failed Acceptance scenario is one
`RuntimeFailure`. Triage judges it; a `code` failure is routed to the file(s)
to repair, in this order:

  1. the traceback file from the container log (the deepest frame in a
     generated file) -- except for a route failure answered with a non-5xx
     status, where the route's handler comes first;
  2. the route's handler file, from the route checker's route map;
  3. for browser-check (and asset) failures, the frontend file the failure
     names plus every frontend file whose import or link asks for a URL that
     failed to load and that no file is served at (`import './api'` for a 404
     on `/js/api`); else the file triage names; else the frontend agent's
     script files;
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
from urllib.parse import urlsplit

from backend.core.acceptance import AcceptanceScenario
from backend.core.state import (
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
from backend.core.static_checks.html_checker import local_links, resolve_local_link
from backend.core.static_checks.http_paths import normalize_path, path_shape, serves
from backend.core.static_checks.route_checker import extract_backend_routes, route_file_target
from backend.core.runtime.docker_templates import CONTAINER_OUTPUT
from backend.core.workspace import FRONTEND_ROOT, OUTPUT_DIR, workspace_path

#: At most this many runtime repair rounds (repair, static re-check, restart, re-verify).
MAX_RUNTIME_REPAIR_ROUNDS = 3

#: Log lines a failure record carries into a prompt.
RECORD_LOG_LINES = 60

#: Smoke checks whose failures go to the frontend agent's files.
FRONTEND_CHECKS = {"browser", "frontend_assets"}

#: At most this many failures per round get a triage call; the rest count as `code` without one.
MAX_TRIAGED_FAILURES = 10

#: Static checks whose surviving error leaves a file unable to run.
SYNTAX_CHECKS = frozenset({"python_syntax", "js_syntax"})

#: Frontend files that run in the page: the browser check's likely culprits.
SCRIPT_EXTENSIONS = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".vue", ".svelte")

_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+)')


@dataclass
class RepairResult:
    """What one runtime repair of one file did: whether its code was rewritten,
    and the static error findings that survived it ("[check] message")."""
    rewritten: bool = False
    survivors: list[str] = field(default_factory=list)
    syntax_error: bool = False        # a survivor is a syntax error: the file cannot run

    @property
    def repaired(self) -> bool:
        """True when the rewrite is worth a restart: rewritten and still parseable."""
        return self.rewritten and not self.syntax_error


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
    """The LLM half of runtime repair: Failure triage, the repair of one file and
    the fix of one scenario."""

    def triage(self, state: ProjectState, failure: RuntimeFailure) -> Triage:
        """Judge *failure*: is the code or the scenario wrong? Never raises; unclear is `code`."""
        ...

    def repair(self, state: ProjectState, filepath: str, problem: str) -> RepairResult:
        """Repair *filepath* for *problem* (failure records plus triage's reasons) through the
        owner repair path, re-running the static checks on it, and say what came of it."""
        ...

    def fix_scenario(self, state: ProjectState, scenario: AcceptanceScenario, failure: str) -> AcceptanceScenario:
        """The Test agent's fix of *scenario*, triaged as wrong, given *failure* (its failure
        record plus triage's reason, or the contract validator's verdict on the last fix).
        May raise; Runtime verification counts that as a failed fix."""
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
    """The generated file of the deepest traceback frame in *log* that is one; None when none is.

    A container frame maps to its workspace path by stripping the mount point
    (CONTAINER_OUTPUT); a host frame (an in-process runner) by its path from an
    `output/` folder. Each is compared exactly; frames outside are ignored.
    """
    known = {workspace_path(f) for f in files}
    for frame_path, _ in reversed(_FRAME_RE.findall(log or "")):
        for candidate in _frame_workspace_paths(frame_path):
            if candidate in known:
                return candidate
    return None


def _frame_workspace_paths(frame_path: str) -> list[str]:
    """The workspace path(s) a traceback frame's file may be; none outside the output folder."""
    frame = frame_path.replace("\\", "/")
    mount = CONTAINER_OUTPUT.rstrip("/") + "/"
    if frame.startswith(mount):
        return [f"{OUTPUT_DIR}/{frame[len(mount):]}"]
    if frame.startswith(mount.rsplit("/", 2)[0] + "/") or re.search(r"/(site|dist)-packages/", frame):
        return []      # elsewhere in the container's workspace, or an installed package
    marker = f"/{OUTPUT_DIR}/"
    return [frame[i + 1:] for i in range(len(frame)) if frame.startswith(marker, i)]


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


#: A relative module specifier after `from` (imports and re-exports), or after
#: `import` itself (side-effect and dynamic imports).
_SPECIFIER_RE = re.compile(r"""(?:\bfrom|\bimport\s*\(?)\s*(['"])(\.{0,2}/[^'"\n]*)\1""")

#: A browser-check problem line naming a URL that failed to load.
_FAILED_LOAD_RE = re.compile(r"^(?:failed request|bad response):.*?(https?://\S+)", re.MULTILINE)


def referring_files(failure: RuntimeFailure, state: ProjectState) -> list[str]:
    """The frontend files whose import or link names a URL the browser/asset
    failure failed to load, when no frontend file is served at that URL: the
    files to fix are the ones asking for it (`import './api'` for `/js/api`)."""
    smoke = failure.smoke
    if smoke is None:
        return []
    frontend = frontend_files(state)
    served = {_served_url(path) for path in frontend}
    failed = {_url_path(url) for url in _FAILED_LOAD_RE.findall(smoke.message or "")}
    failed |= {f.path for f in smoke.failures if f.path and f.path != "/"}
    missing = failed - served - {"", None}
    if not missing:
        return []
    generated = state.generated_code.all_files()
    referrers = []
    for path in frontend:
        code = generated.get(path) or ""
        if path.lower().endswith((".html", ".htm")):
            refs = local_links(code)
        else:
            refs = [spec for _, spec in _SPECIFIER_RE.findall(code)]
        if any(_served_url(resolve_local_link(workspace_path(path), ref)) in missing for ref in refs):
            referrers.append(path)
    return sorted(referrers)


def _served_url(path: str) -> str:
    """The URL path the backend serves a frontend workspace *path* at ('' when outside the frontend root)."""
    rel = workspace_path(path)
    root = FRONTEND_ROOT.rstrip("/")
    return rel[len(root):] if rel.startswith(root + "/") else ""


def _url_path(url: str) -> str:
    """The path of a URL from a browser problem line, without the `:` that ends the URL there."""
    return urlsplit(url.rstrip(":")).path.rstrip(":")


def named_frontend_file(failure: RuntimeFailure, frontend: Iterable[str]) -> str | None:
    """The frontend file a browser/asset failure names: an asset URL or a JS error's source URL."""
    smoke = failure.smoke
    if smoke is None:
        return None
    text = "\n".join([smoke.message, *(f"{f.path} {f.reason}" for f in smoke.failures)])
    root = FRONTEND_ROOT.rstrip("/")
    for filepath in sorted(frontend, key=len, reverse=True):
        rel = workspace_path(filepath)
        if not rel.startswith(root + "/"):
            continue
        url_path = rel[len(root):]                       # 'output/frontend/a/b.js' -> '/a/b.js'
        if re.search(re.escape(url_path) + r"(?![\w/.-])", text):
            return filepath
    return None


def script_files(frontend: list[str]) -> list[str]:
    """The frontend's script files; all of *frontend* when it has none."""
    return [f for f in frontend if f.lower().endswith(SCRIPT_EXTENSIONS)] or frontend


def requirements_files(state: ProjectState, failure: RuntimeFailure) -> list[str]:
    """The requirements file(s) of an install failure: the ones it names, else the planned ones."""
    named = list(failure.smoke.failure_files) if failure.smoke is not None else []
    return named or sorted(f for f in known_files(state) if f.rsplit("/", 1)[-1] == "requirements.txt")


def repair_targets(state: ProjectState, failure: RuntimeFailure, triage: Triage) -> list[str]:
    """The file(s) to repair for a `code` *failure*, by the routing rules in order."""
    files = known_files(state)
    generated = state.generated_code.all_files()
    handlers = list(dict.fromkeys(
        h for h in (route_handler_file(m, p, generated) for m, p in failure.routes()) if h))
    if handlers and _answered_without_server_error(failure):
        return handlers          # the route answered: a traceback in the log is not this failure's
    found = traceback_file(failure.log, files)
    if found:
        return [found]
    if handlers:
        return handlers
    named = known_file(triage.file, files)
    smoke = failure.smoke
    if smoke is not None and smoke.check in FRONTEND_CHECKS:
        frontend = frontend_files(state)
        in_failure = named_frontend_file(failure, frontend)
        referrers = referring_files(failure, state)
        if in_failure or referrers:
            return list(dict.fromkeys([*([in_failure] if in_failure else []), *referrers]))
        if named and named in frontend:
            return [named]
        if frontend:
            return script_files(frontend)
    if smoke is not None and smoke.failure_kind == "install":
        reqs = requirements_files(state, failure)
        if reqs:
            return reqs
    if named:
        return [named]
    fallback = route_file_target(state.code_manifest)
    return [fallback] if fallback else []


def known_file(path: str, files: Iterable[str]) -> str | None:
    """*path* as triage may write it ('backend/app.py', './backend/app.py') as the known
    workspace path it names; None when it names none."""
    path = (path or "").strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    if not path.strip("/"):
        return None
    path = workspace_path(path)
    return next((f for f in files if workspace_path(f) == path), None)


def _answered_without_server_error(failure: RuntimeFailure) -> bool:
    """True for a scenario or contract-route failure answered with a non-5xx status (no crash)."""
    if failure.scenario is not None:
        status = failure.scenario.actual.status
        return status is not None and status < 500
    smoke = failure.smoke
    if smoke is None or smoke.check != "contract_routes" or smoke.failure_kind:
        return False
    return all(f.status is None or f.status < 500 for f in smoke.failures)


def _shape(path: str):
    normalized = normalize_path(path or "")
    return path_shape(normalized) if normalized else None
