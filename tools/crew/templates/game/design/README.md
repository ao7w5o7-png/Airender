# Design

Rules, systems, levels and tuning, as data that the game and the tools read.

- One file per subject, JSON, with `"schema": N` at the top level: raise it when a reader must change.
- The reasoning sits in a document of the same name beside the data (`combat.json`, `combat.md`).
- A number lives in one place. Scripts (`require("@design/rules.json")`) and content refer to it; they do not copy it.
- What a file may hold stands in the schema beside it (`combat.schema.json`): types, ranges, choices, and a description
  of every name with its unit. Editors that know JSON Schema complete and explain the names while you type.
- `python tools/project.py try walker.speed=2` runs the plays with another number and prints what came out differently.
  It writes nothing: change the file when you like the result.
- `python tools/project.py design` is the check every delivery passes. What a schema cannot say (references that must
  resolve, sums) goes into `rules` of `tools/check_design.py`, with a test in `tools/tests`.
- An intent ("a careless player still finishes") is a play in `tests/plays` (`docs/qa/README.md`): it holds the next
  change to it.
