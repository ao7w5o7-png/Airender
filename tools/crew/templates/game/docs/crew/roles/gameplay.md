- The rules live in `scripts/`, one system a file (`docs/tech/scripts.md`). What plays and reports see of the game are the
  names that `values` in `scripts/main.luau` returns: expose a new system's state there, with the system.
- `python tools/project.py scripts` finds a misspelt name in a second, `test` runs the tests beside the scripts, and
  `check` runs what the gate runs.
