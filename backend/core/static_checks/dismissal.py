"""
Evidence rule for dismissing a static finding as a false positive.

A repair reply may declare a finding a false positive instead of changing the
code. It is accepted only when the reply quotes, as evidence, code from the
file as it was sent for repair that shows the checker is wrong. Every check
gets the generic rule:

  - the quote is present and has at least MIN_EVIDENCE_CHARS non-space
    characters, so a token like `pass` proves nothing;
  - the quote appears in the file, comparing with all whitespace collapsed,
    so a quote may span lines and need not match indentation exactly.

A check that knows what its evidence must show adds its own rule through
EVIDENCE_RULES (check id -> rule(finding, evidence) -> problem or ""). The
frontend coverage rule requires the quote to be a call naming the route's
method and path.
"""
import re
from typing import Callable

from backend.core.state import StaticFinding
from backend.core.static_checks.frontend_coverage_checker import coverage_evidence_problem

#: Fewest non-space characters a quote must have to count as evidence.
MIN_EVIDENCE_CHARS = 8

#: Check-specific evidence rules, applied after the generic rule passes.
EVIDENCE_RULES: dict[str, Callable[[StaticFinding, str], str]] = {
    "frontend_coverage": coverage_evidence_problem,
}

_WHITESPACE = re.compile(r"\s+")


def _collapse(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def dismissal_problem(finding: StaticFinding, evidence: str | None, content: str) -> str:
    """Why quoting *evidence* from *content* does not dismiss *finding*; "" when it does."""
    quote = str(evidence or "").strip()
    if not quote:
        return "no evidence: quote the code from the file that shows the checker is wrong"
    if len(_WHITESPACE.sub("", quote)) < MIN_EVIDENCE_CHARS:
        return f"evidence {quote!r} is too short to show anything"
    if _collapse(quote) not in _collapse(content):
        return f"evidence {quote!r} was not found in the file"
    rule = EVIDENCE_RULES.get(finding.check)
    return rule(finding, quote) if rule else ""
