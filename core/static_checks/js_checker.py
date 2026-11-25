"""
JavaScript static checks: syntax parsing and frontend-to-contract URL matching.

Syntax — every generated .js/.mjs file is parsed with the pure-Python esprima
parser (no JSX). A parse failure is an error finding; script vs module mode is
picked by a lightweight import/export heuristic with cross-try fallback.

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
at the cost of missing an error only when one reading matches.

Calls whose URL cannot be statically resolved (a bare variable, a function
call) are skipped rather than guessed. The URL check runs when there is
anything to match against — API contracts or implemented backend routes
(see core.static_checks.route_checker); when both are empty it is skipped,
because flagging every frontend call would be noise.

The manifest parameter is part of the uniform checker signature and is unused
by the JavaScript checks.
"""
import re
from typing import Any, NamedTuple

import esprima

from core.state import FindingSeverity, StaticFinding
from core.static_checks.http_paths import (
    HTTPIndex,
    PATH_SLOT,
    PathShape,
    contract_index,
    normalize_path,
    path_shape,
    serves,
    shapes_match,
)
from core.static_checks.route_checker import extract_backend_routes

HTTP_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"}
_AXIOS_VERBS = {"get", "post", "put", "patch", "delete", "head", "options", "request"}


def check_javascript(
    files: dict[str, str],
    manifest: Any,
    architecture: Any = None,
) -> list[StaticFinding]:
    """Run all JavaScript checks over *files* and return the findings.

    manifest is part of the uniform checker signature; it is unused by the
    JavaScript checks.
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
            return parser(code), None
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
    """Wrap *parser* to rewrite `import.meta` into a plain identifier first."""

    def parse(code: str):
        return parser(_IMPORT_META_RE.sub("__import_meta__", code))

    return parse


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
        if url_expr is None:
            url_expr, method = _helper_call_info(node, helpers.specs)
        candidates = _path_candidates(url_expr)
        if candidates and method:
            yield FrontendCall("", _node_line(node), method, candidates)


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
        if _any_candidate_matches(candidates, method, targets):
            continue
        methods_on_path = _methods_on_any_candidate(candidates, targets)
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


def _any_candidate_matches(
    candidates: list[str],
    method: str,
    targets: HTTPIndex,
) -> bool:
    """True when any path candidate matches a contract or implemented route."""
    return any(serves(targets, method, path_shape(path)) for path in candidates)


def _methods_on_any_candidate(
    candidates: list[str],
    targets: HTTPIndex,
) -> list[str]:
    """Methods contracts or routes define on any path shape a candidate could be."""
    methods: set[str] = set()
    for path in candidates:
        shape = path_shape(path)
        for known, known_methods in targets.items():
            if shapes_match(shape, known):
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
# Only the call-site path is matched — any prefix the helper adds is treated as
# a base URL, like a template literal's leading interpolation.

#: How a helper's HTTP method is decided:
#: ("literal", METHOD) | ("arg", index, default) | ("options", index, default).
_MethodSpec = tuple
#: How a call names its callee: (receiver, name); receiver None for `name(...)`,
#: "this" for `this.name(...)`, the identifier for `obj.name(...)`.
_CalleeKey = tuple


class _HelperSpec(NamedTuple):
    path_index: int          # argument position carrying the URL path
    method: _MethodSpec      # how the HTTP method is derived from the arguments


class _Helpers(NamedTuple):
    specs: dict[_CalleeKey, _HelperSpec]   # callee key → helper spec
    forwarding: set[int]                   # id() of calls forwarding a parameter as URL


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
            spec = _derive_helper(fn, specs)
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
    return _Helpers(specs, forwarding)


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
) -> _HelperSpec | None:
    """Spec of the function when it forwards a parameter as a known helper's URL."""
    for _call, key, args in fn.calls:
        spec = specs.get(key)
        path_index = _forwarded_path_index(fn, spec, args)
        if path_index is not None:
            return _HelperSpec(path_index, _forward_method(spec.method, args, fn.params))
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
) -> _MethodSpec:
    """The caller's method spec, given the arguments it passes to a helper with *method*.

    With no parameters (a call site), the result is always ("literal", METHOD).
    """
    if method[0] == "literal":
        return method
    kind, index, default = method
    arg = args[index] if index < len(args) else None
    if kind == "arg":
        return _method_value_spec(arg, params, default) or ("literal", default)
    return _options_spec(arg, params, default)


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
    if expr.type == "Identifier" and expr.name in params:
        return ("options", params.index(expr.name), default)
    if expr.type != "ObjectExpression":
        return ("literal", default)
    spec: _MethodSpec = ("literal", default)
    for prop in expr.properties or []:
        if prop.type == "SpreadElement":
            arg = prop.argument
            if arg.type == "Identifier" and arg.name in params:
                current = spec[1] if spec[0] == "literal" else spec[2]
                spec = ("options", params.index(arg.name), current)
        elif _key_name(getattr(prop, "key", None)) == "method":
            spec = _method_value_spec(prop.value, params, default) or spec
    return spec


def _helper_call_info(
    call: Any,
    specs: dict[_CalleeKey, _HelperSpec],
) -> tuple[Any, str | None]:
    """(URL expression, HTTP method) for a call through a request helper."""
    spec = specs.get(_callee_key(call.callee))
    args = list(call.arguments or [])
    if spec is None or spec.path_index >= len(args):
        return None, None
    method = _forward_method(spec.method, args, [])
    return args[spec.path_index], method[1]


# ── URL normalization ────────────────────────────────────────────────────────


def _path_candidates(expr: Any) -> list[str]:
    """Normalized path readings of a URL expression, best first.

    Empty list = statically unresolvable as a standalone URL. A template
    literal yields one reading per interpretation of its leading
    interpolation (base-URL prefix, or path parameter); other expressions
    yield at most one.
    """
    if expr is None:
        return []
    if expr.type == "Literal" and isinstance(expr.value, str):
        return _dedupe_paths([normalize_path(expr.value)])
    if expr.type == "TemplateLiteral":
        readings = [
            _template_raw(expr, leading_is_parameter=leading)
            for leading in (False, True)
        ]
        return _dedupe_paths(normalize_path(raw) for raw in readings)
    if expr.type == "BinaryExpression" and getattr(expr.operator, "operator", expr.operator) == "+":
        lefts = _path_candidates(expr.left) or [""]
        rights = _path_candidates(expr.right) or [""]
        return _dedupe_paths(normalize_path(left + right) for left in lefts for right in rights)
    return []


def _dedupe_paths(paths) -> list[str]:
    """Order-preserving dedupe; drops None (normalization failed) entries."""
    seen: list[str] = []
    for path in paths:
        if path and path not in seen:
            seen.append(path)
    return seen


def _template_raw(template: Any, leading_is_parameter: bool) -> str:
    """Raw text of a template literal; interpolations become {P} parameters.

    The first interpolation is ambiguous — it is a base-URL prefix in
    `${API_BASE}/todos` and a path parameter in `/${id}/todos`, which are
    structurally identical — so *leading_is_parameter* selects the reading:
    False drops it, True keeps it as a parameter. Later interpolations are
    always parameters.
    """
    pieces: list[str] = []
    expressions = list(getattr(template, "expressions", []) or [])
    for index, quasi in enumerate(getattr(template, "quasis", []) or []):
        pieces.append(quasi.value.raw or "")
        if index < len(expressions):
            if "".join(pieces):                    # path text precedes → mid-path parameter
                pieces.append(PATH_SLOT)
            elif leading_is_parameter:             # leading interpolation read as a parameter
                pieces.append(PATH_SLOT)
            # else: leading interpolation read as a base-URL prefix → dropped
    return "".join(pieces)
