"""
Shared HTTP path utilities for the static-check layer.

Path normalization and shape comparison used by both the JavaScript
frontend checker (URL candidates from fetch/axios calls) and the backend
route extractor (FastAPI route decorators), so both sides compare paths the
same way: scheme/host and query strings stripped, trailing slashes removed,
and `{id}` / `:id` parameter segments reduced to one shared placeholder slot.

Typed slots — a backend parameter known to be int/float/UUID (a FastAPI
annotation or a `{id:int}` path converter) becomes a typed slot ("{int}",
"{float}", "{uuid}") that serves only literal segments of that kind, so
`/todos/{todo_id}` with `todo_id: int` does not serve `/todos/count`. An
untyped slot serves any segment, as a `str` parameter does in FastAPI.
"""
import re
from typing import Any

#: Parameter slot in a normalized path shape ("{id}", ":id", "{}" → "{}").
PATH_SLOT = "{}"
_ABSOLUTE_URL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://[^/]*")

#: Typed slot per parameter type → the literal segments it serves.
_TYPED_SLOTS = {
    "{int}": re.compile(r"[0-9]+"),
    "{float}": re.compile(r"[0-9]+(\.[0-9]+)?"),
    "{uuid}": re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"),
}
#: Parameter types that make a typed slot ("int" → "{int}").
TYPED_PARAM_TYPES = frozenset(slot[1:-1] for slot in _TYPED_SLOTS)

#: PathShape — path reduced to comparable segments, parameters as PATH_SLOT.
PathShape = tuple[str, ...]
#: HTTPIndex — path shape → the HTTP methods defined on it.
HTTPIndex = dict[PathShape, frozenset[str]]


def normalize_path(raw: str) -> str | None:
    """Path portion of *raw*: scheme/host stripped, query and trailing slash removed."""
    path = _ABSOLUTE_URL_RE.sub("", raw or "")
    path = path.split("?", 1)[0]
    if not path.startswith("/"):
        start = path.find("/")
        if start < 0:
            return None
        path = path[start:]
    path = path.rstrip("/") or "/"
    return path


def path_shape(path: str) -> PathShape:
    """Path reduced to comparable segments; parameters become a shared placeholder."""
    segments: list[str] = []
    for segment in path.split("/"):
        if not segment:
            continue
        if segment.startswith("{") and segment.endswith("}"):
            converter = segment[1:-1].partition(":")[2].strip().lower()
            typed = "{" + converter + "}"
            segments.append(typed if typed in _TYPED_SLOTS else PATH_SLOT)
        elif segment.startswith(":"):
            segments.append(PATH_SLOT)
        else:
            segments.append(segment.lower())
    return tuple(segments)


def _is_slot(segment: str) -> bool:
    return segment.startswith("{") and segment.endswith("}")


def _segments_match(a: str, b: str) -> bool:
    """One segment pair: equal, slot vs slot, or a slot serving a literal."""
    if a == b or (_is_slot(a) and _is_slot(b)) or PATH_SLOT in (a, b):
        return True
    slot, literal = (a, b) if _is_slot(a) else (b, a)
    pattern = _TYPED_SLOTS.get(slot)
    return pattern is not None and pattern.fullmatch(literal) is not None


def shapes_match(call: PathShape, known: PathShape) -> bool:
    """True when the two path shapes align segment by segment.

    Untyped slots match any value; a typed slot matches any slot and only the
    literal segments of its type.
    """
    return len(call) == len(known) and all(
        _segments_match(a, b) for a, b in zip(call, known)
    )


def serves(index: HTTPIndex, method: str, shape: PathShape) -> bool:
    """True when *index* defines *method* on *shape*: exact shape first, then slot matches."""
    if method in index.get(shape, frozenset()):
        return True
    return any(
        method in methods
        for known, methods in index.items()
        if shapes_match(shape, known)
    )


def contract_index(architecture: Any) -> HTTPIndex:
    """The Architecture Agent's API contracts as path shape → HTTP methods.

    Empty when the architecture is absent or defines no contracts.
    """
    contracts = getattr(architecture, "api_contracts", None) or []
    index: HTTPIndex = {}
    for contract in contracts:
        method = str(getattr(contract, "method", "") or "").upper()
        path = str(getattr(contract, "path", "") or "")
        if not method or not path:
            continue
        shape = path_shape(normalize_path(path))
        index[shape] = index.get(shape, frozenset()) | {method}
    return index


def contract_entries(architecture: Any) -> list[tuple[str, str, PathShape]]:
    """(method, normalized path, path shape) per API contract, message-ready."""
    entries: list[tuple[str, str, PathShape]] = []
    for contract in getattr(architecture, "api_contracts", None) or []:
        method = str(getattr(contract, "method", "") or "").upper()
        raw_path = str(getattr(contract, "path", "") or "")
        path = normalize_path(raw_path)
        if method and path:
            entries.append((method, path, path_shape(path)))
    return entries
