# {{title}}

A game built on the `{{engine}}` engine by a crew of agents (see `AGENTS.md`).

- The game is scripts (Luau) and data: the engine's programs run them, and nothing here is compiled.
  `python tools/project.py run` opens it; save a script and the running game goes on with it.
- The engine comes as a kit: `engine.lock.json` names the one this project uses (`crew kit pin {{engine}}`
  in a task moves it). Nothing here depends on where the engine's repository is checked out.
- `python tools/project.py check` runs everything a change must pass: the design data against its schemas, the scripts'
  types, their tests, the plays.
- `crew status` shows the board; `crew next` gives an agent its work.
- Without the crew: set `AIR_ENGINE_SOURCE` to a checkout of the engine with its programs built, and the same commands
  work.

| You are | Start with |
| --- | --- |
| a designer | `design/README.md`, then `python tools/project.py try walker.speed=2` |
| an artist, a sound designer | `content/README.md`, then `python tools/project.py content rules model` |
| a gameplay programmer | `scripts/main.luau`, then `docs/tech/scripts.md` and `python tools/project.py test` |
| a tester | `docs/qa/README.md`, then `python tools/project.py play` |
| directing | `crew status`, and the handbook in the engine's `docs/crew/README.md` |

What is here is a placeholder game (a walker, a goal, coins), small enough to read in ten minutes and complete enough
to show how the roles meet. Replace its rules and keep the shape.
