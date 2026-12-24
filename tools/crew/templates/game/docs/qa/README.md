# Testing the game

## Plays

A play is input and what must come of it, as data: `tests/plays/NAME.json`. Anyone can write one, without programming.
`python tools/project.py play NAME` runs it, headless and faster than real time.

```json
{
  "schema": 1,
  "about": "What this play shows, in a sentence.",
  "seed": 1,
  "seconds": 30,
  "input": [ { "from": 0, "to": 12, "move": 1 } ],
  "expect": [
    { "by": 20, "value": "won", "min": 1 },
    { "at": 30, "value": "coins", "min": 5, "max": 5 },
    { "always": true, "value": "lost", "max": 0 }
  ]
}
```

- `input`: what the player does from one second to another, by the names of `controls` in `scripts/main.luau`: a number
  from -1 to 1, `true` for a button that is held, `[x, y]` for a stick. Where two overlap, the later line counts;
  outside them the player does nothing.
- `expect`: a value within `min` and `max` at a time (`at`), at some time until then (`by`), or in every step (`always`).
  The values are the names that `values` in `scripts/main.luau` returns; flags are 0 or 1.
- A play states an intent of the design ("a careless player still finishes"), not every number the game happens to
  produce: those change with the tuning, and rightly.
- A misspelt name, a play without expectations and an expectation after the end all fail: a play cannot pass by
  testing nothing.

`aircli script play scripts tests/plays/NAME.json --report build/report.json` (the engine's program, in its kit's `bin/`)
also writes every value once a second: read it to see how a failure came about. To see a play instead of reading it:
`python tools/project.py picture NAME SECONDS` writes `build/NAME.png` (it needs the graphics card), or play the game
yourself with `python tools/project.py run`.

## Tests in scripts

What a play cannot say (which entity, how many are left, what happens after the end) is a test in Luau beside the rule it
holds: `scripts/**.test.luau`, `python tools/project.py test`.

## Reporting a bug

1. The commit, and the exact command.
2. What was expected, and which document or play says so.
3. What happened: the output, or the seconds of the report where it goes wrong.
4. The smallest play that shows it, committed with the fix: it fails before and passes after.

What only a person can judge (fun, look, feel) is no bug report: say what you played, for how long, and what you felt
when, and give it to design.
