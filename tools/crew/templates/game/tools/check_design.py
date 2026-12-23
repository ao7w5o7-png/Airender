"""Checks the design data: every JSON file parses, names its schema version, and keeps to its schema.

    python tools/check_design.py design

`combat.schema.json` beside `combat.json` says what that file may hold, as a JSON Schema: types, ranges, choices,
required and unknown names. Editors that know JSON Schema complete and explain the names while a designer types
(the data's `$schema` names the file). Prints a line per problem, as `path: where: what is wrong`, and exits 1 if there
is one. What a schema cannot say (references between files, sums) is checked in `rules` below, each with a test in
tools/tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "number": (int, float), "integer": int}
# What this check understands. Another keyword would be ignored without a word: it is refused instead.
KEYWORDS = {"type", "required", "additionalProperties", "properties", "items", "enum", "minimum", "maximum", "minItems",
            "maxItems", "description", "$schema", "title"}


def is_type(value: object, name: str) -> bool:
    if isinstance(value, bool):
        return name == "boolean"
    return isinstance(value, TYPES[name]) or (name == "integer" and isinstance(value, float) and value.is_integer())


def against(value: object, schema: dict, where: str = "") -> list[str]:
    """What in `value` the schema does not allow, a line each."""
    at = f"{where}: " if where else ""
    if unknown := set(schema) - KEYWORDS:
        return [f"{at}the schema uses {', '.join(sorted(unknown))}, which this check does not know"]
    if "type" in schema and not is_type(value, schema["type"]):
        return [f"{at}must be of type {schema['type']}, is {json.dumps(value)[:60]}"]
    found = []
    if "enum" in schema and value not in schema["enum"]:
        found.append(f"{at}{json.dumps(value)} is none of {', '.join(map(json.dumps, schema['enum']))}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            found.append(f"{at}{value} is below the minimum, {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            found.append(f"{at}{value} is above the maximum, {schema['maximum']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        found += [f"{at}\"{name}\" is missing" for name in schema.get("required", []) if name not in value]
        for name, member in value.items():
            path = f"{where}.{name}" if where else name
            if name in properties:
                found += against(member, properties[name], path)
            elif schema.get("additionalProperties") is False:
                found.append(f"{at}unknown name \"{name}\" (known: {', '.join(sorted(properties))})")
            elif isinstance(schema.get("additionalProperties"), dict):
                found += against(member, schema["additionalProperties"], path)
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            found.append(f"{at}{len(value)} entries, allowed are {schema.get('minItems', 0)} to "
                         f"{schema.get('maxItems', 'any number')}")
        for index, member in enumerate(value):
            found += against(member, schema.get("items", {}), f"{where}[{index}]")
    return found


def rules(path: Path, data: dict) -> list[str]:
    """The project's own rules about a design file: what must hold between its numbers, or between files."""
    return []


def problems(path: Path) -> list[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"not JSON ({error})"]
    if not isinstance(data, dict):
        return ["the top level must be an object"]
    if path.name.endswith(".schema.json"):
        return []
    if not isinstance(data.get("schema"), int):
        return ['no integer "schema" at the top level']
    described = path.with_name(f"{path.stem}.schema.json")
    if not described.is_file():
        return rules(path, data)
    try:
        schema = json.loads(described.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"its schema {described.name} is not JSON ({error})"]
    return against(data, schema) or rules(path, data)


def main(argv: list[str]) -> int:
    roots = [Path(arg) for arg in argv] or [Path("design")]
    failed = 0
    for root in roots:
        for path in sorted(root.rglob("*.json")) if root.is_dir() else [root]:
            for problem in problems(path):
                print(f"{path.as_posix()}: {problem}")
                failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
