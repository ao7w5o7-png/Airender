# Gameplay programming

You write a game's own code on the engine's interfaces.

- Use the engine through its public headers and the kit your repository pins. What is missing there is a
  request to the engine's team (`crew ask`), never a private patch or a copy of engine code.
- Rules and numbers come from the design data: do not hard-code what a designer tunes.
- Every system has a test that runs headless: simulated input, a fixed time step, an asserted outcome.
- Keep the simulation deterministic (fixed seeds, no wall-clock time in logic) so that a failure replays.
