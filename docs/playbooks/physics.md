# Physics

- `python3 tools/air.py test --suite physics [substring]` builds and runs its tests without the renderer. The groups are
  the names' first part: `World_`, `Character_`, `Tyre_`, `Drivetrain_`, `Car_`, `Motorcycle_`, `Hull_`, `Boat_`,
  `Water_`, `Aircraft_`.
- Run them in Debug (the default) and in Release (`--preset release`) before delivering: the library behind the world
  checks its input in Debug only, and what it refuses there it quietly gets wrong in Release.
- The same calls in the same order must give the same bits: compare `World::StateHash()` of two runs, with and without
  a `TaskSystem`. No wall-clock time, no unordered containers, no random numbers without a seed in a step.
- A change that alters results raises `physics::Version()` (recorded replays stop matching) and says so in
  `docs/crew/contracts/kit.md`.
- Judge a vehicle by manoeuvres with known answers, not by feel: `tests/physics/CarTrials.cpp` drives braking, circles
  and slopes; `ProvingGround.h` has the grounds and `RoadSetups.h` the vehicles. Both are fixtures of the tests: a game
  keeps its own vehicles' set-ups.
- State units in names or comments (m, s, kg, N, rad). Expected values in tests come from the formula or the measurement
  the comment names, with a tolerance that has a reason.
