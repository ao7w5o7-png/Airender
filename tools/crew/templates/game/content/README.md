# Content

Models, textures, materials, animation, environments and sound are made here in batches, by rules, with the
engine's content harness (`python tools/project.py content ...`).

| Folder | Holds |
| --- | --- |
| `rulebooks/` | What every asset of a kind must satisfy in this project: each file extends the engine's rulebook of that kind and changes classes and levels. `content rules content/rulebooks/model.json` prints one. |
| `specs/<kind>/NAME.spec.json` | A batch: what to make, written out or generated from ranges and a seed, and the builder that makes it. |
| `specs/<kind>/NAME.manifest.json` | What `content build` made and found for that spec: the proof a delivery commits. |
| `generators/<kind>/` | The project's own builder scripts (Blender in the background, generators). |
| `world/`, `materials/`, `lighting/` | Outputs that are game data (placements, atmospheres, material definitions, lighting bindings): a spec's `files` folder. |
| `.cache/` | Every other output (meshes, textures, sounds): never committed, made again from the specs. |

A batch, start to end:

1. Read the rules: `content rules content/rulebooks/<kind>.json`.
2. Write or change `specs/<kind>/NAME.spec.json` (and a builder, if no existing one fits).
3. `content build content/specs/<kind>/NAME.spec.json` makes what is missing or stale, checks every item and
   writes the manifest. It prints a line per failure: fix the builder or the spec, not the rule.
4. `content sheet SPEC --capture` (under `crew gpu`) draws the items into review sheets: look at them.
5. Deliver the spec, the builder and the manifest. The gate runs `content check` on what changed; a reviewer
   runs `content verify SPEC --sample 8` to make a sample again.
