# Scripts

A game's rules are Luau scripts that call the engine. How it works inside: [architecture.md](../architecture.md) §11 (the
machine) and §12 (the session, what scripts call). This page is for whoever writes rules, and for whoever gives them a
new function of the engine.

## The loop

| Command | Says |
|---|---|
| `aircli script check DIR` | what is misspelt, of the wrong type or perhaps nil, in every file, without running one |
| `aircli script test DIR [FILTER]` | which tests (`*.test.luau`) fail, with the values and the calls that led there |
| `aircli script play DIR PLAY...` | which plays fail: input and what must come of it, as JSON |
| `aircli script bench DIR` | what a step costs, interpreted and as machine code, and which functions it goes to; without `DIR`: single operations |
| `aireditor --scripts DIR` | the game on the screen: save a file and the running game goes on with it |
| `aircli render --scripts DIR --play FILE` | pictures and a report of a play, without a window |
| `aircli script types --out FOLDER` | the engine's definitions and the library, for a code editor |
| `aircli script pack DIR --out FILE` | one file with everything, compiled |

Every command with a `DIR` takes `--alias design=FOLDER` (the same rules with other data); those that run a game (`test`,
`play`, `bench`, `render` and the editor) take `--assets FOLDER` (sounds and models). A game made by `crew repo new` has
them all behind `python tools/project.py`; its scripts are the example to start from (`tools/crew/templates/game/scripts`).
There `python tools/project.py picture NAME 3` writes a picture of what a play shows after 3 s.

All of them put the game on its level: what `scene.level` names is solid as it is drawn (`solidLevel = false`: it is
not), in a test and a play as on the screen. A call into the scripts that takes too long, as an endless loop does, ends
the game with an error: after 30 s in the commands, 5 s in the editor.

In a code editor with a Luau language server: `scripts/.luaurc` turns strict checking on and names the aliases (`"air"`
points at the `air` folder that `types` writes), and `air.d.luau` beside it goes into the server's definition files. Then
functions complete with their descriptions, and mistakes show while typing.

## What a game looks like

`main.luau` returns what `Game.define` makes of the controls, the scene, the systems, the start and the values that tests
see. A rule is a system in a file of its own:

```lua
--!strict
local World = require("@air/world")
local rules = require("@design/rules.json")

type Ship = World.Entity & { fuel: number, burning: boolean }

local system: World.System = {
    name = "fuel",
    query = { "fuel", "burning" }, -- gets the entities that have both
    step = function(world, dt, ships: { Ship })
        for _, ship in ships do
            ship.fuel -= rules.ship.burnRate * dt
            if ship.fuel <= 0 then
                world:set(ship, "burning", nil) -- a component comes or goes: the lists follow
                world:emit("emptied", ship) -- whoever cares has `emptied` in its `on`
            end
        end
    end,
}

return system
```

- **Entities are data.** A component is a field: a number, a vector, a table, or something of the engine (`body`,
  `character`, `visual`, `voice`: `@air/components` gives them back when the entity goes).
- **Systems do not know each other.** They meet in components and events, and `main.luau` says their order.
- **State lives in the world**, in components or in `world.state.<system>`. A variable of a module is lost when its file
  changes under the running game, and the check warns of it.
- **Numbers live in the design data.** A `.json` file is required like a script, typed by what it holds.
- **What takes time is a task**: `world.tasks:start(function(task) task:wait(2) ... end)`. One that waits goes on with the
  code it started with, also after a reload: tasks for what is over soon, components for what lasts.
- **The picture is not the game.** `step` decides; `frame` only shows (words on the screen, a camera's sway). Never change
  the world in `frame`: how often it runs depends on the machine.
- **A camera that goes somewhere else cuts**: `air.scene.setCamera(eye, target, nil, true)` begins another shot. Without
  it the picture flies there, and the renderer looks for what it showed before and finds smears.
- **The same input gives the same game.** `world.time`, `world.random`; there is no clock, and `math.random` is seeded.

## Types that help

- Give the entities of a system their type (`ships: { Ship }`), and a table that is kept in a local before it is handed
  on: `local setup: BodySetup = { ... }`, `local system: World.System = { ... }`. Without it the checker takes the
  literal's own type, and a wrong field is found only where it is used.
- An entity that events bring is `Game.Touch<Thing>`: take `touch.entity` and `touch.other` into locals, then test them.
  Two fields of one table tested in one condition lose their types.
- A string from JSON is a `string`, not one of an enum's names: `rules.surface :: Surface`, where the schema allows only
  those.
- `any` ends the help. `world:query(...)` returns `{ any }`: name the type at once.

## Speed

- Measure first: `aircli script bench DIR`, and the timings in the editor's Game window. A step has 16 ms, and the rules
  of most games need less than one.
- The bench names the functions the time goes to: their share alone, with the engine's functions they call, and with the
  script functions they call. A small function that the compiler put into its caller counts there. Other work on the
  machine shows as time of whatever it interrupted: `--seconds 60` evens that out.
- What costs is work for each entity at every step. An entity moved costs some 15 ns, a call into the engine 20, a ray
  170, a table made 30 and the collector's time later (on a busy machine twice that).
- Let the engine do what it does for all of them at once: `air.scene.follow` instead of placing visuals, `castRays`
  instead of a loop over `castRay`, a sensor instead of comparing distances, physics instead of moving by hand.
- Do not make tables or strings in a loop over many entities; vectors and numbers cost nothing.
- Not every entity needs every step: a guard may look around four times a second. Spread them by `(world.steps + id) % 15`.
- `--!native` at the top of a file with a loop that computes (noise, a grid search) makes it several times faster. Take
  what the loop computes with into locals that state their type (`local velocity: vector = ship.velocity`): machine code
  is made for the types it knows. For a file that mostly walks tables it changes little and costs memory.
- A computation for many things, or a long one, is a job: a module that returns a function. `air.jobs.map(score, inputs)`
  runs it now, on all cores; `task:run(score, input, 0.25)` on another core while the game goes on, and the task has the
  result a quarter of a second later, at the same step on every machine. What goes in and out is copied, so hand it
  numbers and small tables, and enough work: from some microseconds each.

## A new function for scripts

1. Is it a mechanism any game may want? Then it goes into the engine's module it belongs to; else it is a rule, and a
   script. A game that must have C++ of its own registers it in its own program (below).
2. Write a small C++ function beside the others (`src/gameplay/src/Bind*.cpp`): services first as references, then what
   scripts give. `Fail("...")` on what cannot be, in words a script's author understands. Several results as a
   `std::tuple`, a set-up as a struct with a `Record`, an id with a `Handle` (`air/script/Type.h`).
3. Give every number its limits: `Field(..., {0.0, 1.0})` in a record, `Within(kSizeLimits, size, "the size")` for a
   parameter (`air/gameplay/Bind.h` has the usual ones). They keep out what the engine cannot compute with, not what a
   game should not do.
4. Register it with its parameters' names and a sentence: that is its documentation and its type.
5. Test it in Luau, `tests/gameplay/library/*.test.luau`; the checker runs over those files too. The storm
   (`tests/gameplay/storm`) calls it at random by itself. When none of its calls works, the test says so: then
   `storm.luau` has to learn what the function wants.
6. If it is called for every entity, look at `aircli script bench` before and after. A function that allocates or hashes a
   name at every call is worth another look.

A program of a game with functions of its own:

```cpp
const air::script::Api& GetGameApi()
{
    static const std::unique_ptr<air::script::Api> api = []
    {
        auto made = std::make_unique<air::script::Api>();
        air::gameplay::AddModules(*made);
        made->Module("game.board", "The board.").Function<&FindPath>("findPath", "from, to", "...");
        return made;
    }();
    return *api;
}
// Session: SessionDesc::api = &GetGameApi(), its services through SessionDesc::prepare.
// The command line: air::gameplay::RunTool(args, GetGameApi(), levels), from air_gameplay_tool. `levels` makes the
// SessionDesc::level of a folder of assets, as apps/aircli/main.cpp does with stage::LoadLevels.
```

## Changing the machine

- `python3 tools/air.py test --suite script` and `--suite gameplay`, in Debug and in Release: the language checks its use
  by C++ in Debug only.
- A test for what a mistake in a script does belongs to every change of the binding: a wrong argument, a stale handle, a
  missing table must end as an error with the script's line, never as a crash.
- After a change of what scripts reach in the engine, a longer storm, in Debug, where the physics library checks itself:
  `AIR_STORM_SEEDS=100-160 build/tests/Debug/air_gameplay_tests Storm` (some 4 s a seed). A seed that fails fails again.
- Jobs, the watcher and the tests' runner use several threads: run the suites under TSAN (`air.py check --full` on Linux).
- `aircli script bench` before and after a change of `src/script/src` or the library's `world.luau`.
- The library (`src/script/library`, `src/gameplay/library`) is a contract as the public headers are: games call it.
