"""
Frontend coverage check: every API contract marked `used_by_frontend` must be
called by the frontend.

A frontend that never calls a route it needs (an add form with no POST, a
checkbox with no PATCH) passes every other static check, so this check matches
each `used_by_frontend` contract against the frontend's HTTP calls — fetch,
axios and calls through a request helper, as extracted by
core.static_checks.js_checker — by method and path shape (parameter slots
match any value). A contract with no matching call is an ERROR finding naming
its method and path.

Each finding is attributed to the manifest-planned frontend file that should
make the call, so Integration's repair-by-owner path hands it to the frontend
agent; when the manifest plans no frontend file the finding stays file-less
and fails the run honestly. A run with no frontend at all (no planned
frontend file and no JavaScript) is not checked. Contracts not marked
`used_by_frontend` are never required.

Calls whose URL cannot be resolved statically are not seen, so a route the
frontend reaches only through such a call is reported; Integration's repair
step can dismiss that as a false positive.
"""
from typing import Any

from core.state import FindingSeverity, StaticFinding, owner_layer
from core.static_checks.http_paths import normalize_path, path_shape, shapes_match
from core.static_checks.js_checker import FrontendCall, extract_frontend_calls

_JS_SUFFIXES = (".js", ".mjs")


def check_frontend_coverage(
    files: dict[str, str],
    manifest: Any,
    architecture: Any = None,
) -> list[StaticFinding]:
    """Error for every `used_by_frontend` contract no frontend call matches."""
    required = _required_contracts(architecture)
    if not required:
        return []
    planned = _planned_frontend_files(manifest)
    has_js = any(path.endswith(_JS_SUFFIXES) for path in files)
    if not planned and not has_js:
        return []                                  # no frontend in this run
    calls = extract_frontend_calls(files)
    target = _call_file_target(planned)
    findings: list[StaticFinding] = []
    for method, path in required:
        if _called(method, path, calls):
            continue
        findings.append(StaticFinding(
            file=target,
            check="frontend_coverage",
            severity=FindingSeverity.ERROR,
            line=0,
            message=(
                f"Frontend never calls {method} {path}, a contract route marked "
                f"used_by_frontend (no fetch/axios/request-helper call matches "
                f"method and path); add the call the UI needs"
            ),
        ))
    return findings


def _required_contracts(architecture: Any) -> list[tuple[str, str]]:
    """(METHOD, path as written) for each contract marked used_by_frontend."""
    required: list[tuple[str, str]] = []
    for contract in getattr(architecture, "api_contracts", None) or []:
        if not getattr(contract, "used_by_frontend", False):
            continue
        method = str(getattr(contract, "method", "") or "").upper()
        path = str(getattr(contract, "path", "") or "")
        if method and normalize_path(path):
            required.append((method, path))
    return required


def _called(method: str, path: str, calls: list[FrontendCall]) -> bool:
    """True when any call uses *method* on a path reading that matches *path*."""
    shape = path_shape(normalize_path(path))
    return any(
        call.method == method and shapes_match(path_shape(candidate), shape)
        for call in calls
        for candidate in call.candidates
    )


def _planned_frontend_files(manifest: Any) -> list[tuple[str, Any]]:
    """(path, File Manifest) for every frontend-owned planned file, sorted by path."""
    entries = getattr(manifest, "files", {}) or {}
    return [
        (path, entries[path]) for path in sorted(entries)
        if owner_layer(getattr(entries[path], "agent", "")) == "frontend"
    ]


def _call_file_target(planned: list[tuple[str, Any]]) -> str:
    """The planned frontend file that should make HTTP calls; "" when none is planned.

    Priority: a script whose purpose names an API client / fetch / request
    role, then one whose path names api, then an app/main/index entry script,
    then any planned script, then any planned frontend file. First sorted
    match wins, so the target is deterministic.
    """
    purpose_hit = path_hit = entry_hit = script_hit = ""
    for filepath, fm in planned:
        if not filepath.endswith(_JS_SUFFIXES):
            continue
        purpose = str(getattr(fm, "purpose", "") or "").lower()
        norm = filepath.replace("\\", "/").lower()
        name = norm.rsplit("/", 1)[-1]
        if not purpose_hit and any(w in purpose for w in ("api", "fetch", "request", "http")):
            purpose_hit = filepath
        if not path_hit and "api" in norm.rsplit("/", 1)[-1]:
            path_hit = filepath
        if not entry_hit and name.rsplit(".", 1)[0] in ("app", "main", "index"):
            entry_hit = filepath
        script_hit = script_hit or filepath
    any_hit = planned[0][0] if planned else ""
    return purpose_hit or path_hit or entry_hit or script_hit or any_hit
