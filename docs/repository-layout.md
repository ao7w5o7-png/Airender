# Repository layout: what goes where

Every kind of file has one place. Find its row before you add a file. If it has none, ask the person in charge:
do not open a new top-level folder or a second place for the same thing.

`python3 tools/air.py layout` checks what a tool can (a part of `air.py check` and of CI), new files that are not
committed yet included: unknown folders, binaries and outputs of a run, text that is not English, links that lead nowhere,
playbooks missing from the index, documents and scripts that no document names. The folders there are stand in
`tools/layout.py`: a new one, once agreed, is added there and here.

## Code

| What | Where |
|---|---|
| A rendering algorithm or effect | `src/features/<name>/`, made by `python3 tools/air.py new-feature <name>`: `src/`, `shaders/`, `tests/`, and `include/air/features/<name>/` only for what others call |
| What several features or the scene need | `src/renderer` |
| Tasks, memory, files, math / the graphics API / the render graph | `src/core` / `src/rhi` / `src/rdg` |
| Simulation, sound | `src/physics`, `src/audio`: beside the renderer, on `src/core` alone |
| The script machine, its binding, its checker, the library that knows no engine | `src/script`, on `src/core` alone |
| What scripts call, the session of a scripted game, plays, the command line for scripts | `src/gameplay`, without the renderer |
| A scripted game in the renderer | `src/stage` |
| The interface of a module | `src/<module>/include/air/<module>/`; everything else stays in its `src/` |
| Command line, editor | `apps/aircli`, `apps/aireditor`: a user interface over the libraries, no algorithms |
| Build logic, third-party versions | `cmake/`; the packages are fetched into `.deps/`, never copied into the repository |
| Tests of a feature / of the engine / of physics, audio, scripts or gameplay / of the Python tools | `src/features/<name>/tests/` / `tests/` / `tests/physics/`, `tests/audio/`, `tests/script/`, `tests/gameplay/` (`library/*.test.luau`: in Luau) / `tools/tests/`. The game that the tests of `src/stage` play: `tests/stage/` |
| What only tests use: fixtures, set-ups, reference implementations | beside those tests, never in a library or its public headers |

A new `.cpp` file is added to the list in its `CMakeLists.txt` (`src/physics` and `tests/physics` are globbed).

**Built-in scenes** are fixtures: one earns its place by a test or a measurement that needs it, and nothing in it may
belong to one game. They are a library of their own, `src/scenes`, which the tools and the tests link and a game
does not: the `*Scenes.cpp` files, registered in `BuiltinScenes.cpp` (made in code) or `FileScenes.cpp` (made from
assets) and described in `air/scenes/Scenes.h`. What builds any scene (importers, terrain, vegetation, mesh and
material helpers) belongs to `src/renderer`. Another view of a scene is a
`--camera` written in the document that uses it, not another scene. Assets are fetched into `.deps/scenes`.

## Tools

| What | Where |
|---|---|
| A command everybody runs | a subcommand of `tools/air.py` |
| The scripts of one subsystem: training, capture, measurement | `tools/<subsystem>/` (`clouds`, `shadows`, `lighting`, `content`, `blender`) |
| The crew's own tools | `tools/crew/` |

A script is committed when all of this holds; otherwise it stays in `out/` and goes with the investigation:

- It runs on this repository alone. What it reads is made by a command that exists here (a mode of `aircli`, a built-in
  scene), or is given as an argument.
- It says in its docstring what it measures and how to run it, and a playbook or `docs/architecture.md` names it.
- Someone will run it again: to retrain, to check a change, to reproduce a number a document states.

A new folder under `tools/` that has tests gets its rule in `crew.json` (`affected`). The rule goes when the folder goes.

## Documents

| What | Where |
|---|---|
| How a system works, why, and the measurements that decided it | its section of `docs/architecture.md` |
| Who works where, with which commands, and what passes from role to role | `docs/roles.md` |
| How to iterate on a subsystem and judge it: commands, scenes, comparisons | `docs/playbooks/<subsystem>.md`, with its line in the index of `CLAUDE.md` |
| How code is written | `docs/coding-standards.md` |
| What binds everyone / what games may rely on | `docs/crew/decisions/` / `docs/crew/contracts/` |
| The pictures the `README.md` shows | `docs/images/`: JPEG, at most 1600 pixels wide and 400 KB, rendered by a command the `README.md` states |
| Rules for agents | `AGENTS.md` (every vendor), `CLAUDE.md` (the iteration loop and the index): short, details elsewhere |

Everything is in English. A document describes the engine as it is now. History belongs to git, except a measurement that
explains a decision.

## What is not committed

- Anything of one game: content, rules, cameras, capture modes, documents (`docs/crew/decisions/0001-the-engine-holds-no-game.md`).
- What a run writes: images, videos, reports, logs, captures, crash dumps, patches. They go to `out/`, which git ignores
  and anyone may empty: what must last does not live there alone. `out/.gpu` is the lock of the GPU: leave it.
- Hand-over notes, progress reports, plans of a session, presentations, handbooks and packages made for other people.
- Articles, papers, screenshots and other reference material: keep them outside the repository's folder.
- Images and other binaries, unless a test compares against them (`tests/golden/`) or the `README.md` shows them
  (`docs/images/`, a handful: git keeps every version of each).

## Moving and deleting

1. Look for every user first: `git grep` the name in code, `CMakeLists.txt`, `crew.json`, documents and tests. Other
   worktrees and the crew may use a folder of `out/`.
2. Take everything that named it along in the same change: the index, the module tables (`README.md`,
   `docs/architecture.md` §1), "Next Steps", the `crew.json` rule, links.
3. `src/*/include/**` is a contract. Removing or moving something there adds a line to `docs/crew/contracts/kit.md` in
   the same change. A function nobody calls is removed, not kept for later.
4. What was finished leaves the lists that asked for it (`docs/crew/backlog.json`, "Next Steps").
