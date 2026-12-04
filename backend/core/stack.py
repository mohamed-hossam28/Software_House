"""
The Runtime stack: the one stack every run builds.

It is the stack Runtime verification's Docker template can run
(core/runtime/docker_templates.py): a FastAPI backend in one process, SQLite in
the container's data folder, and a plain HTML/CSS/JavaScript frontend that the
backend serves at "/" with no build step. The container provides no cache,
queue, proxy or other service, so the stack has no such layer.

fit_to_runtime turns any requested stack into the Runtime stack: a layer it
names with another technology is replaced, a layer it adds is dropped, and each
change is returned as an assumption so the run's report says what was asked
for and what was built instead.
"""
from __future__ import annotations

from backend.core.state import DEFAULT_DATABASE

RUNTIME_BACKEND = "FastAPI (Python 3.12)"
RUNTIME_FRONTEND = "HTML5 + CSS3 + Vanilla JavaScript"
RUNTIME_DATABASE = DEFAULT_DATABASE

#: Layer → technology, for every layer a run has.
RUNTIME_STACK: dict[str, str] = {
    "backend": RUNTIME_BACKEND,
    "frontend": RUNTIME_FRONTEND,
    "database": RUNTIME_DATABASE,
}

#: Layer → a word every supported technology string for it contains.
_SUPPORTED_WORD: dict[str, str] = {
    "backend": "fastapi",
    "frontend": "vanilla",
    "database": "sqlite",
}


def runs_on_runtime(layer: str, tech: str) -> bool:
    """True when *tech* for *layer* is what the Runtime stack builds."""
    word = _SUPPORTED_WORD.get(layer)
    return word is not None and word in (tech or "").lower()


def fit_to_runtime(requested: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """The Runtime stack, plus one assumption per requested layer it replaced or dropped."""
    assumptions: list[str] = []
    for layer, tech in requested.items():
        if not (tech or "").strip() or runs_on_runtime(layer, tech):
            continue
        if layer in RUNTIME_STACK:
            assumptions.append(f"{tech} is not supported; using {RUNTIME_STACK[layer]}")
        else:
            assumptions.append(f"{tech} ({layer}) is not supported; the app runs without it")
    return dict(RUNTIME_STACK), assumptions
