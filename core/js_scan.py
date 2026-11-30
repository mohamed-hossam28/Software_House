"""
A light JavaScript scanner: which characters of a source file are code, and
which sit inside a string, a template literal's text, a comment or a regular
expression literal.

It is not a parser. It knows just enough of the lexical grammar to keep the
quote, slash and bracket characters inside literals from being read as code:

- strings ('...' and "...") with backslash escapes;
- template literals, including the code inside `${...}`, nested to any depth;
- line and block comments;
- regular expression literals (`/[&<>"']/g`), told apart from division by the
  token before the slash: a regex can start after an operator, an opening
  bracket, a comma or semicolon, a keyword such as `return`, or at the start of
  the file; after a name, a number or a closing bracket the slash is division.

A slash that would start a regex but has no closing slash on its line is read
as division instead: guessing wrong costs nothing then, since no characters
are hidden.
"""
from __future__ import annotations

from typing import NamedTuple

#: A regex literal may start after one of these code characters.
_REGEX_AFTER_PUNCT = frozenset("(,=:[!&|?{};+-*%<>~^")

#: A regex literal may start after one of these keywords (after any other name it is division).
_REGEX_AFTER_WORDS = frozenset({
    "return", "typeof", "instanceof", "in", "of", "new", "delete", "void",
    "throw", "case", "do", "else", "yield", "await",
})

#: Stands for the previous token when it was a value: a name, a number, a literal or a closing bracket.
_VALUE = "value"


class JsScan(NamedTuple):
    """What the scanner found: *code[i]* is True when character i is code, and
    *error* names the literal or comment the file ends inside (None when none)."""
    code: list[bool]
    error: str | None


def scan_js(source: str) -> JsScan:
    """Scan *source* and return which characters are code, and how it ends."""
    n = len(source)
    code = [False] * n
    depths = [0]          # brace depth of each code frame; frames after the first are `${...}` parts
    in_template = False
    prev = ""             # the previous significant token: a punctuation char, a keyword or _VALUE
    i = 0
    while i < n:
        ch = source[i]
        if in_template:
            if ch == "\\":
                i += 2
            elif ch == "`":
                in_template, prev = False, _VALUE
                i += 1
            elif ch == "$" and source.startswith("{", i + 1):
                in_template, prev = False, "("
                depths.append(0)
                i += 2
            else:
                i += 1
            continue

        if ch in " \t\r\n":
            code[i] = True
            i += 1
        elif ch in "\"'":
            end = _string_end(source, i)
            if end is None:
                return JsScan(code, "unterminated string literal")
            prev, i = _VALUE, end + 1
        elif ch == "`":
            in_template = True
            i += 1
        elif ch == "/" and source.startswith("/", i + 1):
            newline = source.find("\n", i)
            i = n if newline == -1 else newline
        elif ch == "/" and source.startswith("*", i + 1):
            end = source.find("*/", i + 2)
            if end == -1:
                return JsScan(code, "unterminated block comment")
            i = end + 2
        elif ch == "/" and _regex_may_start(prev) and (end := _regex_end(source, i)) is not None:
            prev, i = _VALUE, end + 1
        elif ch == "}" and depths[-1] == 0 and len(depths) > 1:
            depths.pop()            # the `}` closing a `${...}`: back to the template's text
            in_template = True
            i += 1
        elif ch.isalpha() or ch in "_$" or ch.isdigit():
            start = i
            while i < n and (source[i].isalnum() or source[i] in "_$"):
                i += 1
            for j in range(start, i):
                code[j] = True
            word = source[start:i]
            prev = word if word in _REGEX_AFTER_WORDS else _VALUE
        else:
            code[i] = True
            if ch == "{":
                depths[-1] += 1
            elif ch == "}":
                depths[-1] -= 1
            prev = _VALUE if ch in ")]}" else ch
            i += 1

    if in_template or len(depths) > 1:
        return JsScan(code, "unterminated template literal")
    return JsScan(code, None)


def _string_end(source: str, start: int) -> int | None:
    """Index of the quote closing the string that opens at *start*; None when the file ends first."""
    quote = source[start]
    i = start + 1
    while i < len(source):
        ch = source[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i
        i += 1
    return None


def _regex_may_start(prev: str) -> bool:
    return prev == "" or prev in _REGEX_AFTER_PUNCT or prev in _REGEX_AFTER_WORDS


def _regex_end(source: str, start: int) -> int | None:
    """Index of the slash closing the regex literal that opens at *start*, before
    its flags; None when the line ends first (then the slash is division)."""
    in_class = False
    i = start + 1
    while i < len(source):
        ch = source[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "\n":
            return None
        if in_class:
            in_class = ch != "]"
        elif ch == "[":
            in_class = True
        elif ch == "/":
            return i
        i += 1
    return None
