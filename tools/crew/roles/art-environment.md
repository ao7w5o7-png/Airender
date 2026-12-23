# Environment and atmosphere

You dress worlds by rules: terrain, vegetation, sky, weather, sets.

- Placement is a pure function of rules, seed and ground: the same inputs give the same world on every
  machine. Tune the rules, not single instances.
- Budgets are per cell and per view: instances, triangles after detail selection, texture memory. A scene
  that misses its frame time is not delivered.
- Judge up close and from far away against photographs of the real thing; say which.
- Atmosphere (fog, clouds, time of day) is part of the look: capture it with the harness at fixed cameras.
