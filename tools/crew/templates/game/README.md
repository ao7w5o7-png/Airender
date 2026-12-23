# {{title}}

A game built on the `{{engine}}` engine by a crew of agents (see `AGENTS.md`).

- The engine comes as a kit: `engine.lock.json` names the one this project uses (`crew kit pin {{engine}}`
  in a task moves it). `crew configure` passes its place to CMake; nothing here depends on where the
  engine's repository is checked out.
- `python tools/project.py check` builds the game and runs everything a change must pass: the design data against its
  schemas, the C++ tests, the plays.
- `crew status` shows the board; `crew next` gives an agent its work.
- Without the crew: set `AIR_ENGINE_SOURCE` to a checkout of the engine, and the same commands work.

| You are | Start with |
| --- | --- |
| a designer | `design/README.md`, then `python tools/project.py try walker.speed=2` |
| an artist, a sound designer | `content/README.md`, then `python tools/project.py content rules model` |
| a gameplay programmer | `game/src/Simulation.h`, then `python tools/project.py test` |
| a tester | `docs/qa/README.md`, then `python tools/project.py play` |
| directing | `crew status`, and the handbook in the engine's `docs/crew/README.md` |

What is here is a placeholder game (a walker, a goal, coins), small enough to read in ten minutes and complete enough
to show how the roles meet. Replace its rules and keep the shape.
