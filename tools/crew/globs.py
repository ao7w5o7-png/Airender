"""Path patterns for ownership: which files a task may change, and whether two tasks could collide.

Patterns are repository paths with forward slashes. `*` and `?` stay inside one path segment, `**` spans
any number of segments, and a pattern that ends with `/` means everything below that directory.
"""

from __future__ import annotations

import re
from functools import lru_cache


def normalize(pattern: str) -> str:
    text = pattern.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    if text.endswith("/"):
        text += "**"
    if not text or text.startswith("/") or ".." in text.split("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"'{pattern}': a path pattern is relative to the repository and stays inside it")
    return re.sub(r"/{2,}", "/", text)


@lru_cache(maxsize=4096)
def _regex(pattern: str) -> re.Pattern:
    out = []
    segments = normalize(pattern).split("/")
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            out.append(".*" if last else "(?:[^/]+/)*")
            continue
        piece = "".join("[^/]*" if c == "*" else "[^/]" if c == "?" else re.escape(c) for c in segment)
        out.append(piece if last else piece + "/")
    return re.compile("".join(out) + r"\Z")


def match(path: str, pattern: str) -> bool:
    return _regex(pattern).match(path.replace("\\", "/")) is not None


def match_any(path: str, patterns) -> str | None:
    """The first pattern that matches `path`."""
    return next((p for p in patterns if match(path, p)), None)


def _segments_meet(a: str, b: str) -> bool:
    """Whether one name can match both segment patterns (`*`, `?` and literals)."""
    seen = set()
    stack = [(0, 0)]
    while stack:
        i, j = stack.pop()
        if (i, j) in seen:
            continue
        seen.add((i, j))
        if i == len(a) and j == len(b):
            return True
        if i < len(a) and a[i] == "*":
            stack.append((i + 1, j))
            if j < len(b):
                stack.append((i, j + 1))
        if j < len(b) and b[j] == "*":
            stack.append((i, j + 1))
            if i < len(a):
                stack.append((i + 1, j))
        if i < len(a) and j < len(b) and a[i] != "*" and b[j] != "*" and (a[i] == b[j] or "?" in (a[i], b[j])):
            stack.append((i + 1, j + 1))
    return False


@lru_cache(maxsize=65536)
def overlap(a: str, b: str) -> bool:
    """Whether some path matches both patterns: the same search one level up, `**` being the star."""
    left, right = normalize(a).split("/"), normalize(b).split("/")
    seen = set()
    stack = [(0, 0)]
    while stack:
        i, j = stack.pop()
        if (i, j) in seen:
            continue
        seen.add((i, j))
        if i == len(left) and j == len(right):
            return True
        if i < len(left) and left[i] == "**":
            stack.append((i + 1, j))
            if j < len(right):
                stack.append((i, j + 1))
        if j < len(right) and right[j] == "**":
            stack.append((i, j + 1))
            if i < len(left):
                stack.append((i + 1, j))
        if (i < len(left) and j < len(right) and left[i] != "**" and right[j] != "**"
                and _segments_meet(left[i], right[j])):
            stack.append((i + 1, j + 1))
    return False


def first_overlap(mine, theirs) -> tuple[str, str] | None:
    for a in mine:
        for b in theirs:
            if overlap(a, b):
                return a, b
    return None


def _witnesses(pattern: str) -> list[str]:
    """Paths the pattern matches, of different shapes: what a covering pattern has to match too."""
    segments = normalize(pattern).split("/")
    found = []
    for deep, name in (("", "x"), ("a", "xy.z"), ("a/b/c", "x-y_z.w")):
        parts = []
        for index, segment in enumerate(segments):
            if segment == "**":
                if index == len(segments) - 1:
                    parts.append(f"{deep}/{name}" if deep else name)
                elif deep:
                    parts.append(deep)
            else:
                parts.append(segment.replace("*", name).replace("?", "x"))
        found.append("/".join(parts))
    return found


def covered(patterns, domain) -> str | None:
    """The first of `patterns` that reaches outside `domain` (None: all inside, or no domain is set).

    A pattern is inside when one domain pattern matches paths of every shape it can take. Sampled, not
    proved: enough for the plain patterns of a role's domain, and a miss is reported, not let through.
    """
    if not domain:
        return None
    for pattern in patterns:
        samples = _witnesses(pattern)
        if not any(all(match(sample, allowed) for sample in samples) for allowed in domain):
            return pattern
    return None
