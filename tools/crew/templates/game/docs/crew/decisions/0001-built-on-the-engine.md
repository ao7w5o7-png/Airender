# 0001: The game is built on the engine's kits

{{title}} uses the engine of the `{{engine}}` repository through published kits. `engine.lock.json` names
the kit in use; a task that changes it moves the project to another engine version and must pass the
project's gate with it. The engine's code is not copied, patched or vendored here: what the game needs from
the engine is asked of the engine's team as a task in that repository.

The game's rules are scripts, and the kit's programs run them: a change of a rule needs no compiler, on no machine.
