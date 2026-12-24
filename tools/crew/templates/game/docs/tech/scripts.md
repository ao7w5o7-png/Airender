# The game's scripts

Luau with types. `scripts/main.luau` says what the game is made of; the engine calls it.

| File | Holds |
| --- | --- |
| `main.luau` | the controls, what is to be seen, the systems in their order, the start, and the values that plays see |
| `things.luau` | the types: what entities carry, what systems keep |
| `systems/NAME.luau` | one rule of the game each |
| `NAME.test.luau` | tests, beside what they hold |

How it works, in five sentences. An entity is a table of components; `world:spawn` makes one. A system names the
components it works on and gets every entity that has them, sixty times a second. Systems tell each other what happened
by events (`world:emit`, `on`). What a system must remember goes into `world.state`: a module's own variables are lost
when its file changes under the running game. Bodies, sounds, input and the picture are the engine's: `air.physics`,
`air.audio`, `air.input`, `air.scene`.

- The engine's handbook for scripts, with what makes them fast: `docs/playbooks/scripting.md` in its kit (`{{crew}} kit
  path {{engine}}` says where that is) and in its repository.
- The engine's functions with their descriptions: `python tools/project.py types` writes them to
  `build/script-types/air.d.luau`, and the framework that scripts require as `@air/...` beside them.
- An editor that knows Luau (luau-lsp) completes and checks with these files: `scripts/.luaurc` names the library, and the
  definitions file goes into the editor's settings.
- `python tools/project.py scripts` checks the types of every file, `test` runs the tests, `run` opens the game: save a
  file while it runs, and the game goes on with the new rule. A mistake leaves the old one running and is shown.
- The same seed and the same input give the same game. So no rule asks for the time of day or keeps its own random
  numbers: `world.time`, `world.random`.
- Something costly for hundreds of things (paths, perception) can go to other cores as a job: `air.jobs`.
