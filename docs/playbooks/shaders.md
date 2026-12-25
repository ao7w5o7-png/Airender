# Shaders

- After editing HLSL: `python3 tools/air.py shaders` compiles every shader with the build's exact
  dxc command lines (no C++ build needed). A running editor hot-reloads saved shaders by itself
  (docs/architecture.md §9.1). It only checks them (into `build/shader-check`): `aircli` reads
  `build/shaders`, which `python3 tools/air.py build air_feature_<name>_shaders` updates
  (a restored file keeps its old time: touch it, or the build keeps the newer binary).
- An edit compiles the shaders whose program it changes, not each that includes the file: a comment or a function
  for one pass in a header of the integrator costs the others about a second each, and none of them minutes
  (docs/architecture.md §9.1).
- A large kernel can get slower by an edit that changes nothing it computes: a parameter nobody reads, or a factor
  that is always 1, gives DXC's program another order, and the driver makes another one of it (the sea's took 15%
  longer). What a variant does not need stays out of its text (`#if`), and the probes tell
  (`python3 tools/air.py crew probe sea`).
- Whether a kernel or the program around it got slower: run the new `aircli` with a copy of `build/shaders` that holds
  the old build's `.dxil` of this kernel, and the old one the other way round (`--shaders`). The time goes with one of
  the two.
- A scene that takes long to open waits for the driver, which compiles a kernel once for each change of its DXIL:
  `[PSOCache] the driver took N s for 'PASS'` names those of a second or more, and the line at exit sums up (`misses`,
  `load_ms` and `compile_ms` over all threads; docs/architecture.md §9.1). With no misses the wait is elsewhere. To time a
  cold start, point `AIR_PSO_CACHE_DIR` to an empty folder and run a copy of the program under a name that no run has
  had: the driver keeps a cache of its own by the program's file name, whatever the folder. Never clear
  that one, other sessions live on it.
