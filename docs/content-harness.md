# Content harness: assets in batches, by rules

Large amounts of content are made the way code is: from sources that can be read, by commands that can be
run again, under checks that do not depend on who made it. The harness is `tools/content` (Python, no
dependencies; Pillow adds pixel checks and review sheets). It ships in the engine's kit, so a game's
repository runs it without building anything: `python <kit>/tools/air.py content ...`.

| Part | What it is | Where |
| --- | --- | --- |
| Rulebook | What every asset of a kind must satisfy: rules with a level and a text, classes with the numbers | `tools/content/rules/<kind>.json`; a project extends one |
| Spec | A batch: kind, rulebook, builder, and items written out or generated from ranges and a seed | `NAME.spec.json` |
| Builder | A command that makes one item's outputs from its description | any script: Blender in the background, a generator |
| Validator | The rules as code, from an item's outputs to measurements and findings | `tools/content/validators.py` |
| Manifest | Per item: the hash of its inputs, its outputs' hashes, what was measured and found | `NAME.manifest.json`, next to the spec |
| Review sheet | The items' pictures in a grid, failures framed | `content/.cache/<spec>/sheet_NN.png` |

Kinds: `model`, `texture`, `material`, `animation`, `environment` (placements and atmospheres), `audio`.
Lighting has its own harness (`docs/lighting-harness.md`): its bindings are the specs, its captures the proof.

## Commands

```sh
python tools/air.py content rules model                  # the rules and classes, a page
python tools/air.py content plan SPEC [--json]           # the items a spec asks for
python tools/air.py content build SPEC ... [--only ID ...]   # make what is missing or stale, check, write the manifest
python tools/air.py content check SPEC ... | --files-from LIST   # do the manifests prove their batches? builds nothing
python tools/air.py content verify SPEC --sample 8       # make a sample again in a fresh place, compare
python tools/air.py content sheet SPEC [--capture]       # review sheets (capturing runs the renderer: use the GPU lock)
```

Run them from the repository's root. Each prints a line per failure (`FAIL item RULE what was found`) and
one summary line; `build`, `check` and `verify` exit 1 when something failed.

## A spec

```json
{
  "schema": 1,
  "kind": "model",
  "rulebook": "content/rulebooks/model.json",
  "class": "prop.small",
  "builder": {"run": ["{py}", "content/generators/models/rock.py", "{item}", "{out}"],
              "sources": ["content/generators/models/*.py"]},
  "items": [{"id": "rock_hero", "class": "prop.large", "seed": 7, "params": {"size": 2.4}}],
  "generate": [{"id": "rock_small_{index:02d}", "count": 200, "seed": 100,
                "params": {"size": [0.2, 0.9], "tint": {"choice": ["grey", "ochre", "moss"]}}}]
}
```

- `generate` makes `count` items: item `index` has seed `seed + index`; a parameter given as `[low, high]`
  is drawn from that range, `{"choice": [...]}` picks one, anything else is passed on. Draws depend only on
  the seed and the parameter's name: the same spec lists the same items on every machine.
- `class` picks the rulebook's numbers (budgets, ranges). A class inherits along its dotted name:
  `prop.small` takes `default`, then `prop`, then its own.
- `files` (optional) is a folder of the repository for outputs that are game data (placements, material
  definitions): they are committed. Without it outputs go to `content/.cache/<spec>/<item>/out`, which is
  never committed: they can be made again.

## A builder

A builder is run once an item, from the repository's root: `{item}` is a JSON file with the item (`id`,
`class`, `seed`, `params`, and `limits`: its class's numbers), `{out}` the folder its outputs go to;
`{py}`, `{root}`, `{content}` (the harness's folder) and `{blender}` are also filled in. It writes files
named after the item (`<id>.glb`, `<id>_basecolor.png`, `<id>.placement.json`) and exits 0. The same item
must give the same outputs: no clock, no unseeded randomness, no network. Keep generator scripts in a folder
whose name no ignore rule matches (`build*/` is a common one): the crew's gate refuses a delivery that
would leave ignored files of the task behind. A builder that needs scratch space makes a plain folder
beside `{out}` and removes it: the folders of Python's `tempfile` are closed to an agent's sandbox.

`tools/content/generators` and `tools/content/examples` hold one small example a kind. They show the
contract, not good assets: real ones come from scans, capture, recordings or an artist's tool through a
script of the same shape.

| Example batch | Kind | Generator | Makes |
| --- | --- | --- | --- |
| `rocks` | model | `rock.py` | a rock with embedded textures: `<id>.glb` |
| `surfaces` | texture | `surface.py` | a tiling set: `<id>_basecolor.png`, `_normal.png`, `_orm.png` |
| `materials` | material | `surface.py` with `material` | `<id>.material.json` and the textures it names |
| `sway` | animation | `sway.py` | a looping clip on a chain of bones: `<id>.glb` |
| `scatter` | environment | `scatter.py` | a cell's instances: `<id>.placement.json` |
| `atmospheres` | environment | `atmosphere.py` | sun, exposure, fog, clouds and wind for an hour and a weather: `<id>.atmosphere.json` |
| `ambience` | audio | `ambience.py` | a looping bed of noise: `<id>.wav` |

An item is made again only when its hash changes: the item itself, its class's numbers, the rulebook's
rules, the builder's command and the contents of its `sources`. A batch that was interrupted continues
where it stopped; a failing item does not stop the others.

## Rules

`content rules KIND` prints them. A project's rulebook is a file that extends the engine's:

```json
{"extends": "model", "classes": {"prop.small": {"maxTriangles": 800}, "ship": {"sizeMetres": [5, 80]}},
 "rules": {"M9": {"level": "error"}}}
```

A rule's level is `error` (the item fails), `warning` (reported) or `off`. Rules change in the rulebook,
through a task, for every asset at once; an asset never carries an exception. A rule that could not be
checked on a machine (pixels without Pillow) is reported as a warning: nothing passes by not being looked at.

## What a delivery commits, and who checks what

1. The author delivers the spec, the builder and the manifest. Game data outputs (`files`) are committed
   too; everything else stays in the cache.
2. The gate runs `content check` on what changed: every item of the spec is in the manifest with the hash
   of its present inputs and passed its rules. A rulebook or builder change makes every manifest it touches
   stale until its batch is built again.
3. The reviewer runs `content verify SPEC --sample N`: items made again in a fresh folder must come out as
   the manifest says (byte for byte where the builder is deterministic), and looks at the review sheet.
4. What numbers cannot tell (does it look right, does it fit the world) is a `human:` criterion: the
   person gets the sheet.

## Review sheets

`content sheet SPEC --capture` draws every item that has a model with the kind's `capture` command (the
renderer at a three-quarter view of the item's bounds) and lays the pictures out in pages of a grid, each
with its item's name, failures framed in red. It needs Pillow and, to capture, a renderer: `--cli`, `AIR_CLI`,
the kit the harness runs from, or the tree's build. Hold the GPU lock for it (`crew gpu -- python ...`).
An item that is a picture needs no renderer: without a capture the sheet shows its base colour (textures,
materials with their textures), so `content sheet SPEC` alone serves those kinds.
