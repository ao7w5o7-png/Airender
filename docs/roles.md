# Working by role

For everyone who makes the engine or a game with it, together with an agent or as one: where your work lives, the loop
you run, what you hand over and who judges it. Each loop is commands that print `ok` or `FAIL` and why, so an agent can
run it alone and a person can read the result.

Two kinds of repository: this one holds the **engine**, and each **game** has its own, made by `crew repo new NAME --path
DIR` from `tools/crew/templates/game`. Design, content and rules of a game never come here
(`docs/crew/decisions/0001-the-engine-holds-no-game.md`).

| Role | Works in | The loop | Hands over | Judged by |
|---|---|---|---|---|
| Design | game: `design/`, `tests/plays/` | `project.py run`, `try` → `design` → `play` | numbers, their schema, a play that states the intent | the plays; fun by a person |
| Art, audio | game: `content/` | `content rules` → `build` → `sheet` | spec, builder, manifest | validators, the review sheet; taste by a person |
| Gameplay programming | game: `scripts/`, `tests/` | `project.py run`, `scripts` → `test` → `check` | a script, its test, the values it exposes | the type check, tests, plays, a reviewer |
| Engine programming | engine: `src/`, `tests/` | `air.py test --suite ...` → `check` | code, its tests, the playbook's evidence | tests, probes, a reviewer |
| Testing | both: tests and plays | `project.py play`, `air.py test` | a failing play or test, with its report | whoever repeats it |
| Production | the crew's board | `crew status`, `crew plan apply` | tasks others finish without asking | the board, the merges |

`project.py` is `python tools/project.py` in a game's repository, `air.py` is `python3 tools/air.py` here.

## Design

- Rules and numbers are data in `design/*.json`; the `.schema.json` beside each says what is allowed and explains every
  name. The reasoning goes into the `.md` of the same name.
- Ask what a change would do before making it: `project.py try walker.speed=2` runs the plays with that number and
  prints what came out differently. It writes nothing.
- Feel it: `project.py run` opens the game. Save a number and the running game goes on with it.
- State the intent as a play (`tests/plays/*.json`: input, and what must come of it). A later change that breaks the
  intent then fails, whoever makes it.
- A number the game does not read yet is a request to a gameplay programmer: name it in the schema, with its unit.

## Art and audio

- Work in batches: a rulebook says what each asset of a kind must satisfy, a spec lists what to make, a builder makes it,
  the manifest proves it ([content harness](content-harness.md)). In a game: `project.py content rules model`.
- Look at the review sheet: an asset can pass every number and look wrong. Compare with photographs, say which.
- Lighting goes through the [lighting harness](lighting-harness.md), scenes from Blender through its
  [playbook](playbooks/blender.md), a look at the running renderer through `aireditor`.
- An asset that breaks a rule is mended in its builder or spec. A rule that is wrong is changed in the rulebook, for all.

## Gameplay programming

- The rules are scripts ([playbooks/scripting.md](playbooks/scripting.md)): a system a file, state in the world, numbers
  from the design data. Nothing is compiled, and `project.py check` takes seconds.
- A step depends on the state, the numbers and the input, never on a clock or a file. That is what lets plays, tests and
  agents run the game faster than real time, and a failure repeat.
- What plays and reports can see are the names that `values` in `scripts/main.luau` returns. Expose a new system's state
  there with the system.
- What the engine lacks is asked of the engine as the general mechanism behind the need, never patched in the game.
  Moving to a newer kit reads `docs/crew/contracts/kit.md` first.

## Engine programming

- `AGENTS.md`, then the playbook of the subsystem ([index](../CLAUDE.md#playbooks-index)): the scenes that stress it, the
  comparison that judges it. Where files go: [repository-layout.md](repository-layout.md).
- Keep the build short: `air.py impact Name.h` before editing a header many include, `air.py build TARGET` for what you
  run ([architecture.md](architecture.md) §10).
- Physics, audio, scripts and gameplay build and test without the renderer: `air.py test --suite physics [substring]`.
- What a game asks for arrives as a mechanism with a function for scripts, documented where it is registered
  ([playbooks/scripting.md](playbooks/scripting.md), "A new function for scripts").
- A change of a public header changes games: it goes into `docs/crew/contracts/kit.md` in the same change.

## Testing

- A bug is a reproduction: the commit, the command, what was expected, what happened. In a game the best one is a play
  that fails; `aircli script play scripts PLAY --report FILE` writes every value once a second beside it.
- In the engine: a test that fails before the fix. Pictures are compared by `aircli compare` against `aircli reference`,
  flicker by `aircli flicker`, never by eye alone.
- `air.py test` runs the suites side by side, names a test that crashes and goes on with the others. `--changed` runs
  the tests that a change calls for: enough while working and before landing, for CI runs all of them after a push.

## Production

- One person's session needs no board, also where it leads helpers. Work that goes on for many hours with nobody
  watching, or on another vendor's account, runs on the crew's ([README](crew/README.md)): a task has one role, its
  paths, and criteria that a command or a reviewer can check.

## Handing work from role to role

| From → to | What passes | Where it is checked |
|---|---|---|
| design → gameplay | a number with its schema, a play that states the intent | the play fails until the script does it |
| gameplay → design, testing | names in `values`, numbers read from `design/` | `project.py scripts`, `design` and `play` |
| art → gameplay | outputs a manifest proves, by the names in the spec | `content check` |
| testing → programming | a failing play or test | it passes after the fix, and stays |
| a game → the engine | the general mechanism it needs | the engine's own tests; it returns in the next kit |
