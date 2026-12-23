"""Rulebooks: what every asset of a kind must satisfy, as data.

A rulebook has rules (an id, a level, the text an author reads) and classes (the numbers the rules use:
budgets, ranges, sets). The harness ships one per kind in `rules/`. A project's own rulebook extends one
(`{"extends": "model", "classes": {...}}`) and changes what it must; an asset never carries an exception.
A class inherits along its dotted name: `prop.small` takes `default`, then `prop`, then its own values.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ("model", "texture", "material", "animation", "environment", "audio")
LEVELS = ("error", "warning", "off")


class ContentError(Exception):
    """A problem with the inputs (a spec, a rulebook, a path): reported in one line."""


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ContentError(f"{path.as_posix()}: {error.strerror or error}") from error
    except ValueError as error:
        raise ContentError(f"{path.as_posix()}: not JSON ({error})") from error


def merge(base: dict, over: dict) -> dict:
    """`over` on top of `base`: objects merge key by key, everything else is replaced."""
    out = dict(base)
    for key, value in over.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load(name: str, root: Path | None = None) -> dict:
    """A rulebook by kind (`model`) or by path (relative to `root`), with what it extends merged in."""
    if name in KINDS:
        path = HERE / "rules" / f"{name}.json"
    else:
        path = (root / name) if root and not Path(name).is_absolute() else Path(name)
    book = read_json(path)
    chain = [path.as_posix()]
    while book.get("extends"):
        parent = book.pop("extends")
        parent_path = HERE / "rules" / f"{parent}.json" if parent in KINDS else path.parent / parent
        if parent_path.as_posix() in chain:
            raise ContentError(f"{path.as_posix()}: rulebooks extend each other in a circle")
        chain.append(parent_path.as_posix())
        book = merge(read_json(parent_path), book)
    problems = check(book)
    if problems:
        raise ContentError(f"{path.as_posix()}: " + "; ".join(problems))
    book["source"] = chain
    return book


def check(book: dict) -> list[str]:
    problems = []
    if book.get("kind") not in KINDS:
        problems.append(f"kind must be one of {', '.join(KINDS)}")
    for rule, entry in book.get("rules", {}).items():
        if entry.get("level") not in LEVELS or not entry.get("text"):
            problems.append(f"rule {rule} needs a level ({', '.join(LEVELS)}) and a text")
    if "default" not in book.get("classes", {}):
        problems.append("classes need a `default`")
    return problems


def limits(book: dict, name: str) -> dict:
    """The numbers of a class: `default`, then every prefix of its dotted name, then itself."""
    classes = book["classes"]
    if name not in classes:
        raise ContentError(f"unknown class '{name}' (classes of {book['kind']}: {', '.join(sorted(classes))})")
    values = dict(classes["default"])
    parts = name.split(".")
    for count in range(1, len(parts) + 1):
        values = merge(values, classes.get(".".join(parts[:count]), {}))
    return values


def digest(value) -> str:
    """A hash of a JSON value that does not depend on the order of its keys."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def describe(book: dict) -> str:
    """The rulebook as an author reads it: conventions, rules, classes. A page, not a file dump."""
    lines = [f"{book['kind']} rules (schema {book.get('schema', 1)}): {book.get('about', '')}"]
    for key in ("conventions", "naming"):
        if book.get(key):
            lines.append(f"{key}: {book[key]}")
    for rule, entry in book["rules"].items():
        if entry["level"] != "off":
            lines.append(f"  {rule} [{entry['level']}] {entry['text']}")
    lines.append("classes:")
    for name in sorted(book["classes"]):
        values = limits(book, name)
        lines.append(f"  {name}: " + ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(values.items())))
    return "\n".join(lines)
