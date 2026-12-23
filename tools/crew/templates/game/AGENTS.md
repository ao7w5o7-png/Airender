# {{title}}: rules for every agent

{{title}} is a game built on the `{{engine}}` repository's engine. This repository holds the game: its design,
its content and its code. The engine is not here and is not changed from here: what the game needs from it
is a task in the engine's repository, and the game moves to a newer engine by changing `engine.lock.json`.

## Always
- Everything written into the repository is in English: code, comments, documents, data, commit messages.
- Design lives in `design/` as data with its reasoning beside it; a number has one home. Code and content
  read it; they do not repeat it.
- Content is made by rules: `content/rulebooks/` says what every asset of a kind must satisfy,
  `content/specs/` lists what to make, scripts make it. An asset that cannot be made again from its spec is
  not finished. Record the source and licence of anything that came from elsewhere.
- Code in `game/` uses the engine through its public headers only, has a headless test for every system
  and keeps the simulation deterministic.
- Report what happened: a failing check with its output, a skipped step as skipped.
- `python tools/project.py check` is what every change must pass, whatever your role; its parts run alone (`design`,
  `test`, `play`), and `try` shows what other numbers would do.

## Working in the crew
Agents of several vendors work here as one crew. If you were started as a crew agent:
- `{{crew}} next` gives you your role, one task, what you may change and how the result is judged. Do that
  task only, inside its paths. Ask instead of guessing (`ask`, `block`).
- Deliver with `{{crew}} deliver --report FILE`: the harness commits, runs the gate and hands your work to a
  reviewer. Never merge your own work.
- Work on your task's branch in your own worktree. Never commit to, merge into or push `main`; never push.
- Build through `crew build`; render and time through `crew gpu`: the machine is shared.
- What binds everyone is in `docs/crew/decisions/`. A brief pins what it depends on, and you are told when
  that changes.

## Where things are
| Folder | Holds | Changed by |
| --- | --- | --- |
| `design/` | rules, systems, levels, tuning: data and its documents | design |
| `content/rulebooks/` | what every asset of a kind must satisfy | tools, with the art roles |
| `content/specs/`, `content/generators/` | what to make, the scripts that make it, the manifests that prove it (`content/README.md`) | the art and audio roles |
| `game/` | the game's code | gameplay |
| `tests/plays/` | input and what must come of it, as data (`docs/qa/README.md`) | qa, design, gameplay |
| `tests/` | tests that run without a person | qa, gameplay |
| `tools/` | the project's own checks and pipeline steps | tools |
| `docs/` | documents; `docs/qa/` testing; `docs/crew/decisions/` what binds everyone, `docs/crew/roles/` notes a role | director, qa |
