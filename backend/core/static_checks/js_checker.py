"""
JavaScript static checks: syntax parsing, relative imports, and
frontend-to-contract URL matching.

Syntax — every generated .js/.mjs file is parsed with the pure-Python esprima
parser (no JSX). A parse failure is an error finding; script vs module mode is
picked by a lightweight import/export heuristic with cross-try fallback.
esprima stops at ES2017, so before a file is reported a last attempt rewrites
the ES2020+ operators browsers run (`??`, `?.`, `??=`, `||=`, `&&=`) into ones
it parses, at the same length so line numbers hold (`import.meta` likewise).

Imports — the frontend runs as plain ES modules with no build step, so the
browser fetches each relative import specifier (`./x`, `../x`, `/x`) as a URL
exactly as written. Every relative `import`/`export ... from` must name a
written file: an extensionless `./api` is an error naming `./api.js`; a
specifier naming no written file is an error, unless the Code Manifest plans
that file (the missing-file check reports an unwritten planned file).

URL matching — fetch(...) and axios(...) calls, and calls through a request
helper that wraps fetch (`this.request('/todos/count')`, see "Request
helpers" below), are extracted, their URL
expression resolved to normalized path candidates (base-URL/env prefixes and
full URLs stripped to the path, query strings and trailing slashes removed,
`${id}` / `:id` / `{id}` parameters unified), and then matched by method and
path shape against the Architecture Agent's API contracts together with the
backend's implemented FastAPI routes (extracted by
core.static_checks.route_checker — the two-way HTTP contract story). A call is
clean when any candidate matches a contract or an implemented route; a call
whose every candidate matches neither — or that hits a known path only with a
different method — is an error finding. Candidates exist because a template
literal's leading interpolation is ambiguous: `${BASE}/todos` (base-URL
prefix) and `/${id}/todos` (leading path parameter) are structurally
identical, so both readings are tried and any-match wins — no false positives
at the cost of missing an error only when one reading matches. Top-level
string constants (`const API_BASE = '/api'`) are resolved, and a reading
whose leading base URL could not be resolved may match a known path by suffix
(see "URL normalization" below).

Calls whose URL cannot be statically resolved (a bare variable, a function
call) are skipped rather than guessed. The URL check runs when there is
anything to match against — API contracts or implemented backend routes
(see core.static_checks.route_checker); when both are empty it is skipped,
because flagging every frontend call would be noise.

The manifest is read only by the import check, for the planned files.
"""
import posixpath
import re
from typing import Any, NamedTuple

import esprima

from backend.core.js_scan import scan_js
from backend.core.state import FindingSeverity, StaticFinding
from backend.core.static_checks.html_checker import resolve_local_link
from backend.core.workspace import FRONTEND_ROOT, workspace_path
from backend.core.static_checks.http_paths import (
    HTTPIndex,
    PATH_SLOT,
    PathShape,
    contract_index,
    normalize_path,
    path_shape,
    shapes_match,
)
from backend.core.static_checks.route_checker import extract_backend_routes

HTTP_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"}
_AXIOS_VERBS = {"get", "post", "put", "patch", "delete", "head", "options", "request"}


def check_javascript(
    files: dict[str, str],
    manifest: Any,
    architecture: Any = None,
) -> list[StaticFinding]:
    """Run all JavaScript checks over *files* and return the findings.

    manifest's planned files are the ones an import may name before they are written.
    """
    findings: list[StaticFinding] = []
    js_files = {
        filepath: code
        for filepath, code in sorted(files.items())
        if filepath.endswith((".js", ".mjs")) and code
    }

    contracts = contract_index(architecture)
    routes = extract_backend_routes(files)
    targets = _merge_indexes(contracts, routes)

    trees: dict[str, Any] = {}
    for filepath, code in js_files.items():
        tree, error = _parse(code)
        if tree is None:
            findings.append(StaticFinding(
                file=filepath,
                check="js_syntax",
                severity=FindingSeverity.ERROR,
                line=error.get("line", 1),
                message=f"SyntaxError: {error.get('message', 'could not be parsed')}",
            ))
            continue
        trees[filepath] = tree
    written = {posixpath.normpath(workspace_path(p)) for p in files}
    planned = {posixpath.normpath(workspace_path(p)) for p in (getattr(manifest, "files", None) or {})}
    for filepath, tree in trees.items():
        findings.extend(_check_imports(filepath, tree, written, planned))
    if targets:
        helpers = _find_request_helpers(trees.values())
        for filepath, tree in trees.items():
            findings.extend(_check_urls(filepath, tree, targets, helpers))
    return findings


def _merge_indexes(contracts: HTTPIndex, routes: HTTPIndex) -> HTTPIndex:
    """Contracts and implemented backend routes as one path shape → methods map."""
    merged: HTTPIndex = {}
    for index in (contracts, routes):
        for shape, methods in index.items():
            merged[shape] = merged.get(shape, frozenset()) | methods
    return merged


# ── Parsing ──────────────────────────────────────────────────────────────────


def _looks_like_module(code: str) -> bool:
    return re.search(r"^\s*(import\s|export\s)", code, re.MULTILINE) is not None


def _parse(code: str) -> tuple[Any, dict[str, Any] | None]:
    """Parse *code* in the mode its shape suggests, falling back to the other.

    esprima cannot parse `import.meta`, so a final attempt rewrites it to a
    placeholder identifier before giving up.
    Returns (ast, None) on success or (None, {"message", "line"}) on failure.
    """
    attempts = (
        (esprima.parseModule, esprima.parseScript)
        if _looks_like_module(code)
        else (esprima.parseScript, esprima.parseModule)
    )
    primary_error: dict[str, Any] | None = None
    parsers = [*attempts, _sanitized_parser(attempts[0])]
    for parser in parsers:
        try:
            return parser(code, {"loc": True}), None
        except Exception as exc:  # esprima.error_handler.Error and defensive
            error = {
                "message": getattr(exc, "message", None) or str(exc),
                "line": getattr(exc, "lineNumber", None) or 1,
            }
            if primary_error is None:
                primary_error = error
    return None, primary_error


_IMPORT_META_RE = re.compile(r"\bimport\s*\.\s*meta\b")


def _sanitized_parser(parser):
    """Wrap *parser* to rewrite what esprima cannot parse first: the ES2020+
    operators (see _downlevel) and `import.meta` (into a plain identifier)."""

    def parse(code: str, options: dict[str, Any] | None = None):
        return parser(_IMPORT_META_RE.sub("__import_meta__", _downlevel(code)), options)

    return parse


def _downlevel(code: str) -> str:
    """*code* with each ES2020+ operator outside strings, comments and regexes
    rewritten to an ES2017 one of the same length and the same AST shape:

        a ?? b   ->  a || b       (a LogicalExpression either way)
        a?.b     ->  a .b         a?.[k] -> a  [k]      a?.(x) -> a  (x)
        a ??= b  ->  a   = b      (likewise `||=` and `&&=`)

    `?.` followed by a digit is a conditional (`ok?.5:1`), not optional chaining.
    """
    is_code = scan_js(code).code
    out = list(code)
    n = len(code)
    i = 0
    while i < n - 1:
        if not (is_code[i] and is_code[i + 1]):
            i += 1
            continue
        pair, after = code[i:i + 2], code[i + 2:i + 3]
        if pair in ("??", "||", "&&") and after == "=":
            out[i] = out[i + 1] = " "
            i += 3
        elif pair == "??":
            out[i] = out[i + 1] = "|"
            i += 2
        elif pair == "?." and not after.isdigit():
            out[i] = " "
            if after and after in "[(":
                out[i + 1] = " "
            i += 2
        else:
            i += 1
    return "".join(out)


# ── Relative imports ─────────────────────────────────────────────────────────

_IMPORT_NODES = frozenset({"ImportDeclaration", "ExportNamedDeclaration", "ExportAllDeclaration"})
_MODULE_EXTENSIONS = (".js", ".mjs")


def _check_imports(filepath: str, tree: Any, written: set[str], planned: set[str]) -> list[StaticFinding]:
    """An error for each relative import or re-export of *filepath* naming no file
    the browser can load (see the module docstring)."""
    path = posixpath.normpath(workspace_path(filepath))
    findings: list[StaticFinding] = []
    for node in getattr(tree, "body", None) or []:
        if getattr(node, "type", None) not in _IMPORT_NODES:
            continue
        specifier = getattr(getattr(node, "source", None), "value", None)
        if not isinstance(specifier, str) or not _is_relative(specifier):
            continue
        target = resolve_local_link(path, specifier)
        if target in written:
            continue
        ext = next((e for e in _MODULE_EXTENSIONS if target + e in written or target + e in planned), None)
        if ext is not None:
            message = (
                f"import '{specifier}' has no file extension: the browser requests it as "
                f"'{_served_url(target)}' and gets a 404. Import '{specifier}{ext}' instead."
            )
        elif target in planned:
            continue          # planned but not written: the missing-file check reports it
        else:
            message = (
                f"import '{specifier}' resolves to '{target}', which is not a written or "
                f"planned file: the browser gets a 404 for '{_served_url(target)}'."
            )
        findings.append(StaticFinding(
            file=filepath, check="js_imports", severity=FindingSeverity.ERROR,
            line=_node_line(node), message=message,
        ))
    return findings


def _is_relative(specifier: str) -> bool:
    return specifier.startswith(("./", "../", "/")) and not specifier.startswith("//")


def _served_url(target: str) -> str:
    """The URL the backend serves *target* at: its path under the frontend root."""
    root = FRONTEND_ROOT.rstrip("/")
    return target[len(root):] if target.startswith(root + "/") else target


def _walk(node: Any):
    """Yield every AST node (self first) reachable from *node*."""
    if not hasattr(node, "type"):
        return
    yield node
    for value in vars(node).values():
        if value is node:
            continue
        for child in (value if isinstance(value, list) else [value]):
            yield from _walk(child)


def _node_line(node: Any) -> int:
    """Source line of *node* as a plain integer (1 when location is unknown)."""
    line = getattr(getattr(getattr(node, "loc", None), "start", None), "line", None)
    return line or 1


# ── Frontend calls ───────────────────────────────────────────────────────────


class FrontendCall(NamedTuple):
    """One statically resolved frontend HTTP call."""
    file: str
    line: int
    method: str
    candidates: list[str]   # normalized path readings, best first
    #: Candidates read with a leading base URL dropped: only the tail of the
    #: real path, so they may match a known path by suffix (see call_served).
    base_dropped: frozenset[str] = frozenset()


def call_served(call: FrontendCall, index: HTTPIndex) -> bool:
    """True when *index* defines the call's method on a path one of its
    candidates can be: by shape, or, for a candidate whose leading base URL
    was dropped, as a suffix of a known path (`${API_BASE}/todos` reaches
    /api/todos when API_BASE is not a resolvable constant)."""
    return any(
        call.method in methods
        for path in call.candidates
        for known, methods in index.items()
        if _reading_matches(path_shape(path), path in call.base_dropped, known)
    )


def _reading_matches(shape: PathShape, base_dropped: bool, known: PathShape) -> bool:
    """Shape match, or a suffix match for a base-dropped reading.

    A suffix must carry at least one literal segment: a bare parameter tail
    (`${base}/${id}`) would otherwise reach every parameterised path.
    """
    if shapes_match(shape, known):
        return True
    return (
        base_dropped
        and 0 < len(shape) < len(known)
        and any(segment != PATH_SLOT for segment in shape)
        and shapes_match(shape, known[len(known) - len(shape):])
    )


def extract_frontend_calls(files: dict[str, str]) -> list[FrontendCall]:
    """Every fetch/axios/request-helper call in the JavaScript *files* whose
    method and path are statically known. Files that do not parse are skipped
    (the syntax check reports them)."""
    trees: dict[str, Any] = {}
    for filepath, code in sorted(files.items()):
        if filepath.endswith((".js", ".mjs")) and code:
            tree, _ = _parse(code)
            if tree is not None:
                trees[filepath] = tree
    helpers = _find_request_helpers(trees.values())
    calls: list[FrontendCall] = []
    for filepath, tree in trees.items():
        calls.extend(call._replace(file=filepath) for call in _frontend_calls(tree, helpers))
    return calls


def _frontend_calls(tree: Any, helpers: "_Helpers"):
    """FrontendCall (file left empty) for each resolvable HTTP call in *tree*.
    A helper body's own call that forwards its parameter as the URL is skipped:
    the helper's call sites are the real frontend calls."""
    for node in _walk(tree):
        if node.type != "CallExpression" or id(node) in helpers.forwarding:
            continue
        url_expr, method = _call_info(node)
        prefix: str | None = ""
        if url_expr is None:
            url_expr, method, prefix = _helper_call_info(node, helpers.specs)
        readings = _path_readings(url_expr, helpers.consts, prefix, helpers.bindings)
        if readings and method:
            yield FrontendCall(
                "", _node_line(node), method,
                [path for path, _ in readings],
                frozenset(path for path, dropped in readings if dropped),
            )


# ── Contract matching ────────────────────────────────────────────────────────


def _check_urls(
    filepath: str,
    tree: Any,
    targets: HTTPIndex,
    helpers: "_Helpers",
) -> list[StaticFinding]:
    findings: list[StaticFinding] = []
    for call in _frontend_calls(tree, helpers):
        candidates, method = call.candidates, call.method
        if call_served(call, targets):
            continue
        methods_on_path = _methods_on_any_candidate(call, targets)
        line = call.line
        if methods_on_path:
            message = (
                f"Frontend call to {method} {candidates[0]} hits a contract path but no "
                f"contract or implemented route defines {method} there "
                f"(defined: {', '.join(methods_on_path)})"
            )
        else:
            message = (
                f"Frontend call to {method} {candidates[0]} matches no API contract "
                f"or implemented backend route"
            )
        findings.append(StaticFinding(
            file=filepath,
            check="js_urls",
            severity=FindingSeverity.ERROR,
            line=line,
            message=message,
        ))
    return findings


def _methods_on_any_candidate(call: FrontendCall, targets: HTTPIndex) -> list[str]:
    """Methods contracts or routes define on any path a candidate could be."""
    methods: set[str] = set()
    for path in call.candidates:
        shape = path_shape(path)
        for known, known_methods in targets.items():
            if _reading_matches(shape, path in call.base_dropped, known):
                methods.update(known_methods)
    return sorted(methods)


def _call_info(call: Any) -> tuple[Any, str | None]:
    """(URL expression, HTTP method) for a fetch/axios call; (None, None) otherwise."""
    callee = call.callee
    args = list(call.arguments or [])

    if callee.type == "Identifier":
        if callee.name == "fetch" and args:
            return args[0], _method_from_config(args[1] if len(args) > 1 else None) or "GET"
        if callee.name == "axios" and args:
            if args[0].type == "ObjectExpression":
                return _axios_config_call(args[0])
            return args[0], "GET"
    elif callee.type == "MemberExpression":
        obj, prop = callee.object, callee.property
        if getattr(obj, "name", None) == "axios" and getattr(prop, "name", None) in _AXIOS_VERBS:
            verb = prop.name
            if not args:
                return None, None
            if verb == "request" and args[0].type == "ObjectExpression":
                return _axios_config_call(args[0])
            return args[0], "GET" if verb == "request" else verb.upper()
    return None, None


def _axios_config_call(config: Any) -> tuple[Any | None, str | None]:
    """(url, method) from an axios-style config object literal; method defaults to GET."""
    return _object_property(config, "url"), _method_from_config(config) or "GET"


def _method_from_config(arg: Any) -> str | None:
    """Uppercased 'method' from an options object literal, when statically known."""
    if arg is None or arg.type != "ObjectExpression":
        return None
    value = _object_property(arg, "method")
    if value is not None and value.type == "Literal" and isinstance(value.value, str):
        method = value.value.upper()
        return method if method in HTTP_METHODS else None
    return None


def _object_property(obj: Any, key: str) -> Any | None:
    """Value node of an object literal property *key*; None when absent/unknown."""
    for prop in getattr(obj, "properties", []) or []:
        prop_key = getattr(prop, "key", None)
        if prop_key is None:
            continue
        name = prop_key.name if prop_key.type == "Identifier" else prop_key.value
        if name == key:
            return prop.value
    return None


# ── Request helpers ──────────────────────────────────────────────────────────
#
# A request helper is a function that passes one of its parameters on as the
# URL of a fetch call — directly or through another request helper — e.g.
# `async request(path, options) { return fetch(`${API_BASE}${path}`, options) }`.
# A call to it (`this.request('/todos/count')`) is a frontend call: its path is
# the argument in the URL parameter's position and its method comes from the
# argument the helper forwards as fetch's method (a method parameter, an
# options parameter, or a literal). Helpers are found across all JavaScript
# files, so a client defined in api.js is recognised when app.js calls it.
#
# Calls are matched by receiver as well as name: a plain function is called
# by bare name (`request(...)`); a method is called on `this`, on the object
# or class that defines it (`api.request(...)`), or on an instance of that
# class (`client = new Client(); client.request(...)`). So `someMap.get(...)`
# is never mistaken for a helper named `get`. The fetch call inside a helper
# that forwards the helper's parameter as its URL is not itself a frontend
# call — its path is only known at the helper's call sites.
# The prefix the helper puts before the path (`${API_BASE}${path}` with a
# top-level `const API_BASE = '/api'`) is applied when it is static, with a
# second reading without it, like a leading constant; an unknown prefix is
# dropped as a base URL.

#: How a helper's HTTP method is decided:
#: ("literal", METHOD) | ("arg", index, default) | ("options", index, default).
_MethodSpec = tuple
#: How a call names its callee: (receiver, name); receiver None for `name(...)`,
#: "this" for `this.name(...)`, the identifier for `obj.name(...)`.
_CalleeKey = tuple


class _HelperSpec(NamedTuple):
    path_index: int          # argument position carrying the URL path
    method: _MethodSpec      # how the HTTP method is derived from the arguments
    prefix: str | None = ""  # static text put before the path; None when unknown


class _Helpers(NamedTuple):
    specs: dict[_CalleeKey, _HelperSpec]   # callee key → helper spec
    forwarding: set[int]                   # id() of calls forwarding a parameter as URL
    consts: dict[str, str]                 # top-level string constants by name
    bindings: dict[str, Any]               # unambiguous variables → their init expression


class _Function(NamedTuple):
    keys: list[_CalleeKey]                 # every callee key that reaches this function
    params: list[str | None]
    calls: list[tuple[Any, _CalleeKey | None, list[Any]]]   # (call, callee key, args)
    local_values: dict[str, Any]


_FETCH = _HelperSpec(0, ("options", 1, "GET"))
_FETCH_KEYS = [(None, "fetch"), ("window", "fetch"), ("globalThis", "fetch"), ("self", "fetch")]
_FUNCTION_TYPES = {"FunctionExpression", "ArrowFunctionExpression"}
_OWNER_TYPES = {"ClassDeclaration", "ClassExpression", "ObjectExpression"}


def _find_request_helpers(trees) -> _Helpers:
    """Request helpers defined in *trees*, by callee key; `fetch` itself included."""
    trees = list(trees)
    consts = _top_level_constants(trees)
    instances = _class_instances(trees)
    functions = [
        _prepare_function(keys, params, body)
        for tree in trees
        for keys, params, body in _function_definitions(tree, instances)
    ]
    specs: dict[_CalleeKey, _HelperSpec] = {key: _FETCH for key in _FETCH_KEYS}
    changed = True
    while changed:                       # helpers may wrap helpers: iterate to a fixpoint
        changed = False
        for fn in functions:
            if all(key in specs for key in fn.keys):
                continue
            spec = _derive_helper(fn, specs, consts)
            if spec is not None:
                for key in fn.keys:
                    specs.setdefault(key, spec)
                changed = True
    forwarding = {
        id(call)
        for fn in functions
        for call, key, args in fn.calls
        if _forwarded_path_index(fn, specs.get(key), args) is not None
    }
    return _Helpers(specs, forwarding, consts, _variable_bindings(trees))


def _class_instances(trees) -> dict[str, list[str]]:
    """{class name: identifiers assigned `new ClassName(...)`} across *trees*."""
    instances: dict[str, list[str]] = {}
    for tree in trees:
        for node in _walk(tree):
            if (
                node.type == "VariableDeclarator"
                and node.id.type == "Identifier"
                and node.init is not None
                and node.init.type == "NewExpression"
                and node.init.callee.type == "Identifier"
            ):
                instances.setdefault(node.init.callee.name, []).append(node.id.name)
    return instances


def _function_definitions(tree: Any, instances: dict[str, list[str]]):
    """(callee keys, parameter names, body) for every named function in *tree*."""
    owner_names: dict[int, list[str]] = {}       # id(class/object node) → names bound to it
    for node in _walk(tree):                     # parents are visited before children
        if node.type == "VariableDeclarator" and node.init is not None:
            if node.id.type == "Identifier" and node.init.type in _OWNER_TYPES:
                owner_names.setdefault(id(node.init), []).append(node.id.name)
        elif node.type == "AssignmentExpression" and node.right.type in _OWNER_TYPES:
            if node.left.type == "Identifier":
                owner_names.setdefault(id(node.right), []).append(node.left.name)

        if node.type in _OWNER_TYPES:
            yield from _member_functions(node, owner_names.get(id(node), []), instances)
        elif node.type == "FunctionDeclaration" and node.id is not None:
            yield [(None, node.id.name)], _params(node), node.body
        elif node.type == "VariableDeclarator" and node.init is not None:
            if node.id.type == "Identifier" and node.init.type in _FUNCTION_TYPES:
                yield [(None, node.id.name)], _params(node.init), node.init.body
        elif node.type == "AssignmentExpression" and node.right.type in _FUNCTION_TYPES:
            key = _callee_key(node.left)
            if key is not None:
                yield [key], _params(node.right), node.right.body


def _member_functions(owner: Any, names: list[str], instances: dict[str, list[str]]):
    """(callee keys, params, body) for the methods of a class or object literal."""
    if owner.type == "ObjectExpression":
        members = owner.properties or []
    else:
        if owner.id is not None:
            names = [*names, owner.id.name]
        members = owner.body.body or []
    receivers = ["this", *names]
    if owner.type != "ObjectExpression":
        receivers += [i for name in names for i in instances.get(name, [])]
    for member in members:
        if member.type not in ("MethodDefinition", "Property") or member.computed:
            continue
        value = getattr(member, "value", None)
        name = _key_name(member.key)
        if name and value is not None and value.type in _FUNCTION_TYPES:
            yield [(r, name) for r in dict.fromkeys(receivers)], _params(value), value.body


def _params(fn: Any) -> list[str | None]:
    return [_param_name(p) for p in fn.params or []]


def _key_name(key: Any) -> str | None:
    if key is None:
        return None
    if key.type == "Identifier":
        return key.name
    if key.type == "Literal" and isinstance(key.value, str):
        return key.value
    return None


def _param_name(param: Any) -> str | None:
    if param.type == "AssignmentPattern":
        param = param.left
    return param.name if param.type == "Identifier" else None


def _callee_key(callee: Any) -> _CalleeKey | None:
    """How a call names its callee: `name(...)`, `this.name(...)` or `obj.name(...)`."""
    if callee.type == "Identifier":
        return (None, callee.name)
    if callee.type == "MemberExpression" and not callee.computed:
        name = _key_name(callee.property)
        if name is None:
            return None
        if callee.object.type == "ThisExpression":
            return ("this", name)
        if callee.object.type == "Identifier":
            return (callee.object.name, name)
    return None


def _prepare_function(keys: list[_CalleeKey], params: list[str | None], body: Any) -> _Function:
    """The function with its calls and local variable values collected once."""
    calls = []
    local_values: dict[str, Any] = {}
    for node in _walk(body):
        if node.type == "CallExpression":
            calls.append((node, _callee_key(node.callee), list(node.arguments or [])))
        elif (
            node.type == "VariableDeclarator"
            and node.id.type == "Identifier"
            and node.init is not None
        ):
            local_values[node.id.name] = node.init
    return _Function(keys, params, calls, local_values)


def _forwarded_path_index(
    fn: _Function,
    spec: _HelperSpec | None,
    args: list[Any],
) -> int | None:
    """Parameter of *fn* that a call to a helper with *spec* receives as its URL path."""
    if spec is None or spec.path_index >= len(args):
        return None
    return _url_param_index(args[spec.path_index], fn.params, fn.local_values)


def _derive_helper(
    fn: _Function,
    specs: dict[_CalleeKey, _HelperSpec],
    consts: dict[str, str],
) -> _HelperSpec | None:
    """Spec of the function when it forwards a parameter as a known helper's URL."""
    for _call, key, args in fn.calls:
        spec = specs.get(key)
        path_index = _forwarded_path_index(fn, spec, args)
        if path_index is not None:
            local = _param_prefix(args[spec.path_index], fn.params[path_index], fn, consts)
            prefix = None if local is None or spec.prefix is None else spec.prefix + local
            return _HelperSpec(
                path_index,
                _forward_method(spec.method, args, fn.params, fn.local_values),
                prefix,
            )
    return None


def _param_prefix(
    expr: Any,
    param: str | None,
    fn: _Function,
    consts: dict[str, str],
) -> str | None:
    """Static text URL *expr* puts before parameter *param*; None when unknown."""
    for _ in range(4):                   # follow a local variable to its value
        if expr is None or expr.type != "Identifier" or expr.name == param:
            break
        expr = fn.local_values.get(expr.name)
    if expr is None:
        return None
    visible = {name: value for name, value in consts.items() if name not in fn.params}
    text = ""
    for part in _flatten(expr, visible):
        if part[0] == "text":
            text += part[1]
        elif part[1].type == "Identifier" and part[1].name == param:
            return text
        else:
            return None
    return None


def _url_param_index(
    expr: Any,
    params: list[str | None],
    local_values: dict[str, Any],
    depth: int = 0,
) -> int | None:
    """Parameter position whose value is the path part of URL *expr*; None if none.

    A parameter right after a "/" (`/todos/${id}`) is a path parameter, not
    the path, so it does not count. A local variable is followed to its value.
    """
    if expr is None or depth > 3:
        return None
    if expr.type == "Identifier":
        if expr.name in params:
            return params.index(expr.name)
        return _url_param_index(local_values.get(expr.name), params, local_values, depth + 1)
    if expr.type == "TemplateLiteral":
        quasis = list(expr.quasis or [])
        for index, inner in enumerate(expr.expressions or []):
            before = (quasis[index].value.raw or "") if index < len(quasis) else ""
            if inner.type == "Identifier" and inner.name in params and not before.endswith("/"):
                return params.index(inner.name)
        return None
    if expr.type == "BinaryExpression" and expr.operator == "+":
        right = expr.right
        if (
            right.type == "Identifier"
            and right.name in params
            and not _trailing_text(expr.left).endswith("/")
        ):
            return params.index(right.name)
        return _url_param_index(expr.left, params, local_values, depth + 1)
    return None


def _trailing_text(expr: Any) -> str:
    """Static text at the end of a string expression ("" when unknown)."""
    if expr.type == "Literal" and isinstance(expr.value, str):
        return expr.value
    if expr.type == "TemplateLiteral" and expr.quasis:
        return expr.quasis[-1].value.raw or ""
    if expr.type == "BinaryExpression" and expr.operator == "+":
        return _trailing_text(expr.right)
    return ""


def _forward_method(
    method: _MethodSpec,
    args: list[Any],
    params: list[str | None],
    local_values: dict[str, Any] | None = None,
) -> _MethodSpec:
    """The caller's method spec, given the arguments it passes to a helper with *method*.

    With no parameters (a call site), the result is always ("literal", METHOD).
    An argument that is a local variable of the caller (`var options = {method:
    method}; fetch(url, options)`) is read through to its value.
    """
    if method[0] == "literal":
        return method
    kind, index, default = method
    arg = args[index] if index < len(args) else None
    arg = _follow_local(arg, params, local_values or {})
    if kind == "arg":
        return _method_value_spec(arg, params, default) or ("literal", default)
    return _options_spec(arg, params, default)


def _follow_local(expr: Any, params, local_values: dict[str, Any]) -> Any:
    """*expr*, or the value a local (non-parameter) variable it names was given."""
    for _ in range(4):
        if (
            expr is None
            or expr.type != "Identifier"
            or expr.name in params
            or expr.name not in local_values
        ):
            break
        expr = local_values[expr.name]
    return expr


def _method_value_spec(expr: Any, params: list[str | None], default: str) -> _MethodSpec | None:
    """Spec for a method value expression; None when it cannot be read statically."""
    if expr is None:
        return ("literal", default)
    if expr.type == "Literal" and isinstance(expr.value, str):
        method = expr.value.upper()
        return ("literal", method) if method in HTTP_METHODS else None
    if expr.type == "Identifier" and expr.name in params:
        return ("arg", params.index(expr.name), default)
    if (
        expr.type == "MemberExpression"
        and expr.object.type == "Identifier"
        and expr.object.name in params
        and _key_name(expr.property) == "method"
    ):
        return ("options", params.index(expr.object.name), default)
    if expr.type == "LogicalExpression" and expr.operator in ("||", "??"):
        fallback = _method_value_spec(expr.right, (), default)
        fallback_method = fallback[1] if fallback and fallback[0] == "literal" else default
        return _method_value_spec(expr.left, params, fallback_method)
    return None


def _options_spec(expr: Any, params: list[str | None], default: str) -> _MethodSpec:
    """Spec for a fetch-style options argument (object literal or forwarded parameter)."""
    if expr is None:
        return ("literal", default)
    if expr.type == "LogicalExpression" and expr.operator in ("||", "??"):
        return _options_spec(expr.left, params, default)      # `options || {}`
    if expr.type == "Identifier" and expr.name in params:
        return ("options", params.index(expr.name), default)
    if _is_object_assign(expr):
        # Object.assign(defaults, options, ...): later sources win, like spreads.
        spec: _MethodSpec = ("literal", default)
        for source in expr.arguments or []:
            spec = _merge_options(spec, source, params, default)
        return spec
    if expr.type != "ObjectExpression":
        return ("literal", default)
    spec = ("literal", default)
    for prop in expr.properties or []:
        if prop.type == "SpreadElement":
            spec = _merge_options(spec, prop.argument, params, default)
        elif _key_name(getattr(prop, "key", None)) == "method":
            spec = _method_value_spec(prop.value, params, default) or spec
    return spec


def _is_object_assign(expr: Any) -> bool:
    callee = getattr(expr, "callee", None) if expr.type == "CallExpression" else None
    return (
        callee is not None
        and callee.type == "MemberExpression"
        and not callee.computed
        and callee.object.type == "Identifier"
        and callee.object.name == "Object"
        and _key_name(callee.property) == "assign"
    )


def _merge_options(spec: _MethodSpec, source: Any, params: list[str | None], default: str) -> _MethodSpec:
    """*spec* after merging options *source* (a spread or Object.assign argument) into it."""
    current = spec[1] if spec[0] == "literal" else spec[2]
    if source.type == "LogicalExpression" and source.operator in ("||", "??"):
        source = source.left                                   # `...(options || {})`
    if source.type == "Identifier" and source.name in params:
        return ("options", params.index(source.name), current)
    if source.type == "ObjectExpression":
        merged = _options_spec(source, params, current)
        has_method = any(
            _key_name(getattr(p, "key", None)) == "method" or p.type == "SpreadElement"
            for p in source.properties or []
        )
        return merged if has_method else spec
    return spec


def _helper_call_info(
    call: Any,
    specs: dict[_CalleeKey, _HelperSpec],
) -> tuple[Any, str | None, str | None]:
    """(URL expression, HTTP method, helper prefix) for a call through a request helper."""
    spec = specs.get(_callee_key(call.callee))
    args = list(call.arguments or [])
    if spec is None or spec.path_index >= len(args):
        return None, None, ""
    method = _forward_method(spec.method, args, [])
    return args[spec.path_index], method[1], spec.prefix


# ── URL normalization ────────────────────────────────────────────────────────
#
# A URL expression is flattened into parts — static text (string literals,
# template quasis, and top-level string constants such as
# `const API_BASE = '/api'`) and unresolved expressions — and read into one or
# more raw paths:
#
# - a leading constant is substituted, and a second reading drops it, since a
#   base-URL constant may be a prefix the backend routes do not carry;
# - a leading unresolved expression (`${base}/todos`, `base + '/todos'`) is
#   dropped as a base URL; a template additionally reads it as a parameter;
# - an unresolved expression after a "/" is a parameter slot (`/todos/${id}`,
#   `'/todos/' + id`); elsewhere a template reads it as a slot and a
#   concatenation drops it;
# - a constant base followed straight by an unresolved expression
#   (`API_BASE + endpoint`) has no static path, so that reading is discarded.
#
# A reading whose leading base URL was dropped is marked: it is only the tail
# of the real path, so matching may accept it as a suffix of a known path.

#: One flattened URL part: ("text", str, from_constant) or ("expr", node, origin),
#: origin "template" or "concat".
_Part = tuple
#: One raw URL reading: (text, base dropped, text so far is only a leading constant).
_Reading = tuple[str, bool, bool]


def _top_level_constants(trees) -> dict[str, str]:
    """{name: string value} of top-level `const` strings across *trees*.

    A value may be a string literal, or a template literal / concatenation
    built only from literals and other such constants. A name declared with
    different values in different files is dropped.
    """
    inits: dict[str, list[Any]] = {}
    for tree in trees:
        for stmt in getattr(tree, "body", None) or []:
            decl = stmt.declaration if stmt.type == "ExportNamedDeclaration" else stmt
            if getattr(decl, "type", None) != "VariableDeclaration" or decl.kind != "const":
                continue
            for d in decl.declarations or []:
                if d.id.type == "Identifier" and d.init is not None:
                    inits.setdefault(d.id.name, []).append(d.init)
    values: dict[str, str] = {}
    conflicting: set[str] = set()
    changed = True
    while changed:                       # constants may build on constants
        changed = False
        for name, exprs in inits.items():
            if name in values or name in conflicting:
                continue
            resolved = [_static_text(e, values) for e in exprs]
            if any(r is None for r in resolved):
                continue
            if len(set(resolved)) > 1:
                conflicting.add(name)
                continue
            values[name] = resolved[0]
            changed = True
    return values


def _variable_bindings(trees) -> dict[str, Any]:
    """{name: init expression} of variables declared exactly once across *trees*.

    Any scope and any kind (`var`, `let`, `const`), so a URL variable inside an
    IIFE or a function is followed. Scopes are not tracked, so a name is left
    out whenever it could mean something else at the call: declared more than
    once, ever reassigned, or used as a function parameter anywhere.
    """
    inits: dict[str, Any] = {}
    ambiguous: set[str] = set()
    for tree in trees:
        for node in _walk(tree):
            if node.type == "VariableDeclarator" and node.id.type == "Identifier":
                name = node.id.name
                if name in inits or node.init is None:
                    ambiguous.add(name)
                inits.setdefault(name, node.init)
            elif node.type == "AssignmentExpression" and node.left.type == "Identifier":
                ambiguous.add(node.left.name)
            elif node.type == "UpdateExpression" and node.argument.type == "Identifier":
                ambiguous.add(node.argument.name)
            elif node.type in ("FunctionDeclaration", *_FUNCTION_TYPES):
                ambiguous.update(p for p in _params(node) if p)
    return {name: init for name, init in inits.items() if name not in ambiguous}


def _static_text(expr: Any, consts: dict[str, str]) -> str | None:
    """The full string value of *expr* when every part is static; else None."""
    parts = _flatten(expr, consts)
    if not parts or any(part[0] != "text" for part in parts):
        return None
    return "".join(part[1] for part in parts)


def _flatten(
    expr: Any,
    consts: dict[str, str],
    origin: str = "concat",
    bindings: dict[str, Any] | None = None,
    expanding: frozenset[str] = frozenset(),
) -> list[_Part]:
    """*expr* as a sequence of static text and unresolved expression parts.

    With *bindings*, a variable that is not a constant is replaced by the parts
    of the expression it was declared with (`var url = base + '/todos'`); one
    whose value turns out fully static reads like a constant.
    """
    if expr.type == "Literal" and isinstance(expr.value, str):
        return [("text", expr.value, False)]
    if expr.type == "Identifier" and expr.name in consts:
        return [("text", consts[expr.name], True)]
    if (
        bindings
        and expr.type == "Identifier"
        and expr.name in bindings
        and expr.name not in expanding
        and len(expanding) < 4
    ):
        parts = _flatten(bindings[expr.name], consts, origin, bindings, expanding | {expr.name})
        if parts and all(part[0] == "text" for part in parts):
            return [("text", "".join(part[1] for part in parts), True)]
        return parts
    if expr.type == "TemplateLiteral":
        parts: list[_Part] = []
        expressions = list(expr.expressions or [])
        for index, quasi in enumerate(expr.quasis or []):
            if quasi.value.raw:
                parts.append(("text", quasi.value.raw, False))
            if index < len(expressions):
                parts.extend(
                    _flatten(expressions[index], consts, "template", bindings, expanding)
                )
        return parts
    if expr.type == "BinaryExpression" and expr.operator == "+":
        return (
            _flatten(expr.left, consts, "concat", bindings, expanding)
            + _flatten(expr.right, consts, "concat", bindings, expanding)
        )
    return [("expr", expr, origin)]


def _raw_readings(
    expr: Any,
    consts: dict[str, str],
    bindings: dict[str, Any] | None = None,
) -> list[_Reading]:
    """Raw (unnormalized) path readings of URL *expr*; see the section notes."""
    if expr is None:
        return []
    readings: list[_Reading] = [("", False, False)]
    for part in _flatten(expr, consts, "concat", bindings):
        next_readings: list[_Reading] = []
        for text, dropped, const_only in readings:
            if part[0] == "text":
                _, value, from_const = part
                if not text and from_const:          # leading constant: maybe a base URL
                    next_readings.append((value, dropped, True))
                    if value:
                        next_readings.append(("", True, False))
                else:
                    next_readings.append((text + value, dropped, const_only and from_const))
                continue
            origin = part[2]
            if not text:                             # leading unresolved: a base URL...
                next_readings.append(("", True, False))
                if origin == "template":             # ...or a leading path parameter
                    next_readings.append((PATH_SLOT, dropped, False))
            elif text.endswith("/"):
                next_readings.append((text + PATH_SLOT, dropped, False))
            elif const_only:
                continue                             # base constant + unknown path
            elif origin == "template":
                next_readings.append((text + PATH_SLOT, dropped, False))
            else:
                next_readings.append((text, dropped, const_only))
        readings = next_readings
    return readings


def _path_readings(
    expr: Any,
    consts: dict[str, str],
    prefix: str | None = "",
    bindings: dict[str, Any] | None = None,
) -> list[tuple[str, bool]]:
    """Normalized (path, base dropped) readings of a URL expression, best first.

    *prefix* is what a request helper puts before the call-site path: "" for
    none, the static text when known, None when unknown (dropped as a base
    URL). A known prefix yields readings without and with it, the call-site
    path first. Empty list = statically unresolvable as a standalone URL.
    """
    raws: list[tuple[str, bool]] = []
    for text, dropped, _ in _raw_readings(expr, consts, bindings):
        if prefix is None:
            raws.append((text, True))
        elif prefix:                     # the call-site path first: messages name it
            raws.append((text, True))
            raws.append((prefix + text, dropped))
        else:
            raws.append((text, dropped))
    paths: dict[str, bool] = {}
    for text, dropped in raws:
        path = normalize_path(text)
        if path:
            paths[path] = paths.get(path, False) or dropped
    return list(paths.items())
