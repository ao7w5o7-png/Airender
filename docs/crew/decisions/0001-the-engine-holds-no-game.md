# 0001: The engine's repository holds no game

Airender is the kernel that large games are built on. This repository holds the engine, its tools, its
tests and the samples that exercise it. A game or any other project built on the engine lives in a
repository of its own: its design, its content, its code and its documents are never committed here.

What follows from it:

- A need of one game arrives here as the general mechanism behind it, with a test that does not need the
  game. If only one game could ever use it, it belongs to that game.
- The engine reaches a game as a kit (`docs/crew/contracts/kit.md`); a game names the kit it uses and moves
  to a newer one by a task of its own. Engine work never waits for a game, and a game never builds against
  an engine that moves under it.
- Roles that make a game (design, gameplay, audio) have no domain in this repository's `crew.json`. The art
  roles' domains here are the engine's own samples and the examples of its content tools.
