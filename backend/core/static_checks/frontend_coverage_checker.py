"""
Frontend coverage check: every API contract marked `used_by_frontend` must be
called by the frontend.

A frontend that never calls a route it needs (an add form with no POST, a
checkbox with no PATCH) passes every other static check, so this check matches
each `used_by_frontend` contract against the frontend's HTTP calls — fetch,
axios and calls through a request helper, as extracted by
core.static_checks.js_checker — by method and path shape (parameter slots
match any value). Top-level string constants are resolved
(`${API_BASE}/todos` with `const API_BASE = '/api'` is /api/todos); a call
whose leading base URL could not be resolved covers a contract whose path ends
with the call's path, method still required to match. A contract with no
matching call is an ERROR finding naming its method and path, worded as what
the checker observed rather than as a fact about the code; its evidence lists
the frontend calls the checker did read (method, path, file and line), so a
misread call is visible to the repair step and in the report.

A repair reply may dismiss such a finding only by quoting the call:
coverage_evidence_problem is the frontend coverage rule for that quote (see
core.static_checks.dismissal).

Each finding is attributed to the manifest-planned frontend file that should
make the call, so Integration's repair-by-owner path hands it to the frontend
agent; when the manifest plans no frontend file the finding stays file-less
and fails the run honestly. A run with no frontend at all (no planned
frontend file and no JavaScript) is not checked. Contracts not marked
`used_by_frontend` are never required, nor is GET of the page itself (/ or
/index.html), which the browser loads rather than a script fetching it.
missing_route reads the route back out of a finding (Runtime coverage uses it).

Calls whose URL cannot be resolved statically are not seen, so a route the
frontend reaches only through such a call is reported; Integration's repair
step can dismiss that as a false positive by quoting the call.
"""
import re
from typing import Any

from backend.core.state import FindingSeverity, StaticFinding, owner_layer
from backend.core.static_checks.http_paths import PATH_SLOT, normalize_path, path_shape
from backend.core.static_checks.js_checker import FrontendCall, call_served, extract_frontend_calls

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
    evidence = _calls_read(calls)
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
                f"No frontend call to {method} {path} was found; it is a contract "
                f"route marked used_by_frontend. If the UI does not make this call, "
                f"add it, in the script that owns its UI handler (form submit, "
                f"checkbox, button), which may not be the file this finding names. "
                f"If the code already makes this call, the checker misread it: "
                f"declare a false positive quoting the call"
            ),
            evidence=evidence,
        ))
    return findings


#: Most calls listed in a finding's evidence.
_MAX_EVIDENCE_CALLS = 15


def _calls_read(calls: list[FrontendCall]) -> str:
    """The frontend calls the checker read, as finding evidence."""
    if not calls:
        return "no frontend HTTP calls."
    shown = [
        f"{c.method} {c.candidates[0].replace(PATH_SLOT, '{param}')} ({c.file} line {c.line})"
        for c in calls[:_MAX_EVIDENCE_CALLS]
    ]
    more = len(calls) - len(shown)
    tail = f", and {more} more" if more > 0 else ""
    return "these frontend calls: " + ", ".join(shown) + tail + "."


_MESSAGE_RE = re.compile(r"^No frontend call to (\S+) (\S+) was found")
#: Methods whose name in a quote means the call is not a plain (GET) fetch.
_METHOD_WORDS = re.compile(r"\b(get|post|put|patch|delete)\b", re.IGNORECASE)


def missing_route(finding: StaticFinding) -> tuple[str, str] | None:
    """(METHOD, contract path) a frontend coverage finding says no call reaches; None for any other finding."""
    if finding.check != "frontend_coverage":
        return None
    match = _MESSAGE_RE.match(finding.message)
    return (match.group(1).upper(), match.group(2)) if match else None


def coverage_evidence_problem(finding: StaticFinding, evidence: str) -> str:
    """Why *evidence* does not show the call a coverage finding says is missing; "" when it does.

    The quote must be a call (has "("), mention the last literal segment of
    the route's path (`todos` for /api/todos/{id}; a variable such as
    TODOS_URL counts), and name the route's method, except that GET may go
    unnamed when no other method is named, since fetch defaults to GET.
    """
    route = missing_route(finding)
    if route is None:
        return ""
    method, path = route
    if "(" not in evidence:
        return f"evidence {evidence!r} is not a call"
    literals = [seg for seg in path.split("/") if seg and not seg.startswith("{")]
    if literals and literals[-1].lower() not in evidence.lower():
        return f"evidence {evidence!r} does not mention {literals[-1]!r} from {path}"
    named = {word.upper() for word in _METHOD_WORDS.findall(evidence)}
    if method in named or (method == "GET" and not named):
        return ""
    return f"evidence {evidence!r} does not show a {method} call"


#: Paths of the page itself: the browser loads them, no script fetches them.
_PAGE_PATHS = frozenset({"/", "/index.html"})


def _required_contracts(architecture: Any) -> list[tuple[str, str]]:
    """(METHOD, path as written) for each contract marked used_by_frontend.

    GET of the page itself (/ or /index.html) is never required, even when
    marked used_by_frontend: the browser loads it, so no frontend call exists.
    """
    required: list[tuple[str, str]] = []
    for contract in getattr(architecture, "api_contracts", None) or []:
        if not getattr(contract, "used_by_frontend", False):
            continue
        method = str(getattr(contract, "method", "") or "").upper()
        path = str(getattr(contract, "path", "") or "")
        if method == "GET" and (path.rstrip("/") or "/") in _PAGE_PATHS:
            continue
        if method and normalize_path(path):
            required.append((method, path))
    return required


def _called(method: str, path: str, calls: list[FrontendCall]) -> bool:
    """True when any call uses *method* on a path reading that reaches *path*."""
    index = {path_shape(normalize_path(path)): frozenset({method})}
    return any(call_served(call, index) for call in calls)


def _planned_frontend_files(manifest: Any) -> list[tuple[str, Any]]:
    """(path, File Manifest) for every frontend-owned planned file, sorted by path."""
    entries = getattr(manifest, "files", {}) or {}
    return [
        (path, entries[path]) for path in sorted(entries)
        if owner_layer(getattr(entries[path], "agent", "")) == "frontend"
    ]


_PURPOSE_WORDS = frozenset({"api", "fetch", "fetches", "request", "requests", "http", "https"})


def _words(text: str) -> set[str]:
    """Lowercase words of *text*, split on non-alphanumerics and camelCase."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return {word for word in re.split(r"[^a-z0-9]+", spaced.lower()) if word}


def _call_file_target(planned: list[tuple[str, Any]]) -> str:
    """The planned frontend file that should make HTTP calls; "" when none is planned.

    Priority: a script whose purpose names an API client / fetch / request
    role, then one whose file name has the word api, then an app/main/index
    entry script, then any planned script, then a planned HTML page, then any
    planned frontend file. Words match whole (camelCase split), so "rapid" is
    not "api". First sorted match wins, so the target is deterministic.
    """
    purpose_hit = path_hit = entry_hit = script_hit = html_hit = ""
    for filepath, fm in planned:
        if filepath.lower().endswith((".html", ".htm")):
            html_hit = html_hit or filepath
        if not filepath.endswith(_JS_SUFFIXES):
            continue
        purpose = str(getattr(fm, "purpose", "") or "")
        stem = filepath.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if not purpose_hit and _words(purpose) & _PURPOSE_WORDS:
            purpose_hit = filepath
        if not path_hit and "api" in _words(stem):
            path_hit = filepath
        if not entry_hit and stem.lower() in ("app", "main", "index"):
            entry_hit = filepath
        script_hit = script_hit or filepath
    any_hit = planned[0][0] if planned else ""
    return purpose_hit or path_hit or entry_hit or script_hit or html_hit or any_hit
