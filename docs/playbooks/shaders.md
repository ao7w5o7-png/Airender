# Shaders

- After editing HLSL: `python3 tools/air.py shaders` compiles every shader with the build's exact
  dxc command lines (no C++ build needed). A running editor hot-reloads saved shaders by itself
  (docs/architecture.md §9.1). It only checks them (into `build/shader-check`): `aircli` reads
  `build/shaders`, which `python3 tools/air.py build air_feature_<name>_shaders` updates
  (a restored file keeps its old time: touch it, or the build keeps the newer binary).
- An edit compiles the shaders whose program it changes, not each that includes the file: a comment or a function
  for one pass in a header of the integrator costs the others about a second each, and none of them minutes
  (docs/architecture.md §9.1).
