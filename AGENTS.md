# Airender: rules for every agent

Airender is an engine: the kernel that large games are built on. This repository holds the engine and its
tools, and nothing else. A game built on it lives in a repository of its own and uses the engine through
published kits; nothing that belongs to one game (its content, its rules, its code, its documents) is
committed here. What a game needs from the engine arrives as the general mechanism behind the need.

## Always

- Everything written into the repository is in English: code, comments, documents, commit messages.
- Do not name or refer to other game engines anywhere in the repository.
- Every kind of file has one place: read `docs/repository-layout.md` before you add, move or delete one. Scripts for one
  investigation, captures, reports, patches and hand-over notes stay in `out/`, articles and other reference material
  outside the repository. A new top-level folder needs the person's word.
- Standards: `docs/coding-standards.md`. Architecture: `docs/architecture.md`. How each subsystem is
  iterated on and judged (scenes, comparisons, tests): the [playbooks index](CLAUDE.md#playbooks-index).
  Read the playbook you touch.
- Read the large documents by section, never whole: `docs/architecture.md` has thousands of lines. List a
  document's headings (`rg -n "^#" FILE`), then read the lines of the section you need. What a session has
  read it carries, and pays for, at every later step.
- The machine is shared by several sessions. What renders or is timed runs as `python3 tools/air.py crew gpu -- COMMAND`,
  one call for each render: a script of many that is called so once keeps the card from everybody until its end,
  also while it loads and compares (nine tenths of the hours the card was held on 2026-12-25, at a load of 1 %).
- Do not stand in line. Where the GPU, a build or a test run keeps you waiting, start it in the background and go on
  with work that does not need its result; gather what is to be rendered, timed or tested and judge it at the end, all
  together. `crew gpu --show` says who has the card and who waits.
- Run the tests that a change calls for, not all: `python3 tools/air.py test --changed`, which `air.py check` includes.
  CI runs every test after a push.
- Evidence over adjectives: a failing test with its output, a skipped step as skipped, timings from the same
  machine and scene before and after. For anything on a frame's path, speed is part of correctness.
- A public header is a contract: games pin a kit and build against it. Removing or moving something in one adds a line
  to `docs/crew/contracts/kit.md` in the same change.

## Working in the crew

Agents of several vendors work here as one crew (`docs/crew/README.md`). If you were started as a crew agent:

- `crew next` gives you your role, one task, what you may change and how the result is judged. Do that task
  only, inside its paths. Ask instead of guessing (`crew ask`, `crew block`).
- Deliver with `crew deliver --report FILE`: the harness commits, runs the gate and hands your work to a
  reviewer that had no part in it. You never merge your own work.
- Work on your task's branch in your own worktree. Never commit to, merge into or push `main`; never push.
- Build through `crew build`; render and time through `crew gpu`. The machine is shared: never start a
  binary while its build runs, never stop a process you did not start.
- What binds everyone is in `docs/crew/decisions/` and `docs/crew/contracts/`. A brief pins what it depends
  on, and you are told when that changes.

## In a person's own session

It follows the person, and the rules under "Always" hold there too. It sorts every request before it starts on it,
also where nobody names the crew, by size and risk and not by kind:

- **Small:** a fix whose place is known, the tuning of a look or of parameters, a question, one measurement, and
  whatever needs the person's eye at every step. The session does it at once.
- **Middle:** what one session holds whole, at no high risk: most features, passes and tools. The session does it, runs
  the tests of what it touched, and has the change reviewed once, beside them:
  `python3 tools/air.py crew read --about "what it is for"` (`--difficulty hard` for hard work). No board, no brief.
- **Large:** several pieces that can go side by side, work that does not fit one session, or high risk, where a mistake
  reaches everything (the task system, the render graph, the device, a file format, a break in a public header). The
  session leads helpers of its own: it cuts the work, hands out the pieces, brings them together and answers for the
  whole. `docs/crew/README.md`, "A session with helpers of its own", says how, and which of the crew's tools it uses.
- **The crew's board** is for work that goes on for many hours with nobody watching, or on another vendor's account:
  the `crew` skill; without it, `docs/crew/README.md` and `tools/crew/roles/director.md`.

**How the work is arranged is free; how good it is, is not.**

- In doubt the smaller: work that grows moves up. One request may be split over the tiers, and who does which piece, on
  which model and how many at once, changes as the work shows more.
- Hard work that cannot be split gets the strongest model, not more agents. A bug nobody understands is looked into
  first, and sorted once its cause is known.
- Done means the same in every tier: a test that fails without the change where it behaves differently, a picture or a
  timing where it shows or costs something, and beyond small work an independent review.
- **Independent** is a new session that had no part in the work and is told the change and what it is for, not what its
  author thinks of it. `crew read` starts one; any vendor's model will do. The author does not count, nor a fork of its
  session, nor a helper that worked on the change. What the review finds and is right is mended; what the author turns
  down, the person hears of, with the reason.
- Helpers run on what their work needs, as the crew's sessions do: `crew limits` names the model for easy, medium and
  hard work, on the account that has room. Searching and reading are easy.
- **What it meets beside its work** and does not mend (an old bug, missing work, a look that is off) it files on the crew's
  board, at once and without asking: `python3 tools/air.py crew propose --kind bug ... --brief-file F --evidence PICTURE...`.
  The brief has the commit, the exact command, what was expected and what happened; a cause that was only read from the
  code is called a guess. It becomes a draft: nothing starts before somebody makes it ready. Helpers tell the session,
  which files it, and the report to the person names the task. Who mends one closes it: `crew task done ID --commit SHA`.
