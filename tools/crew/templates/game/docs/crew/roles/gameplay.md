- The rules live in `game/src/Simulation.*`: no window, clock or file there. What plays and reports see are the names
  `Simulation::Values()` returns: expose a new system's state there, with the system.
- `python tools/project.py check` runs what the gate runs.
