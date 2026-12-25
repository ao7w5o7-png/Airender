# Airender: conventions for AI agents

@AGENTS.md

Talk to the user in Chinese. Everything written into the repository (code comments, docs, commit
messages, PR descriptions) is in English. Full standards: docs/coding-standards.md; architecture:
docs/architecture.md. Do not name or reference other game engines anywhere in the repository.

## Iteration loop (run this first)
- Gate before pushing: `python3 tools/air.py check` (format + layering + layout + build + the tests the change calls
  for, which `test --changed` runs alone). Add `--full` (all tests, clang-tidy + TSAN) after touching concurrent code.
- Run a subset of tests: `python3 tools/air.py test <name substring>`; one suite, building only what it needs:
  `test --suite physics|audio|script|gameplay|engine|tools [substring]`.
- Build only what you run: `python3 tools/air.py build air_tests` (or `aircli`, `aireditor`). It is incremental, uses
  every free core below the priority of the person's own work, and shares them with other sessions' builds: do not start
  `cmake --build` or a compiler beside it (docs/architecture.md §10).
- Before touching a header: `python3 tools/air.py impact Name.h` says how many sources it compiles again.
- Who does what with which commands (design, art, programming, testing): [docs/roles.md](docs/roles.md).

## Playbooks index

Additions to a subsystem's iteration loop belong in its playbook, not in CLAUDE.md.

- [Lighting and atmosphere](docs/playbooks/lighting.md): Lighting harness, plans and capture rules.
- [Cloud motion](docs/playbooks/cloud-motion.md): Moving cloud edges measured against stationary references.
- [Shaders](docs/playbooks/shaders.md): Shader compilation, hot reload and renderer binaries.
- [Rendering and validation](docs/playbooks/rendering.md): Renderer reports, image comparisons, golden snapshots, debug views and Null backend.
- [GPU diagnostics](docs/playbooks/gpu-diagnostics.md): Frame profiles, captures, GPU and CPU crash diagnosis, and timing prerequisites.
- [Animation](docs/playbooks/animation.md): Skeletal deformation, temporal guides and BLAS refit comparisons.
- [Path tracing](docs/playbooks/pathtracing.md): CPU references, BSDF correctness and sample reuse.
- [Test scenes](docs/playbooks/test-scenes.md): Built-in scenes, asset fetching, models and camera selection.
- [Terrain](docs/playbooks/terrain.md): Terrain cuts, streaming, deformation and deterministic procedural worlds.
- [Vegetation](docs/playbooks/vegetation.md): Placement, grass, opacity micromaps, leaf cards and canopy performance.
- [Forest](docs/playbooks/forest.md): The forest pack's scenes, plants on the GPU, moving against still cameras, timings.
- [Sea](docs/playbooks/ocean.md): Wave spectra, surface cuts, foam, floating bodies and sea performance.
- [Blender](docs/playbooks/blender.md): Add-on installation, scene export and Live Link.
- [Wind and fallen leaves](docs/playbooks/dynamics.md): Leaf simulation, walkers, thrown balls, motion and reference captures.
- [Clustered geometry](docs/playbooks/clustered-geometry.md): Cluster caches, streaming, LOD, traversal and temporal histories.
- [World cells](docs/playbooks/world-cells.md): World streaming, render origins, TLAS partitions and HLOD.
- [Rasterized first surface](docs/playbooks/rasterization.md): Visibility buffers, shadow maps, occlusion and raster passes.
- [Hybrid frame](docs/playbooks/hybrid-direct.md): Hybrid direct lighting, shadow histories, comparisons and timings.
- [Real-time volumes](docs/playbooks/volumes.md): Volume marching, CPU comparisons and adaptive sampling.
- [Real-time denoising and temporal validation](docs/playbooks/denoising.md): Upscaling, denoiser signals, energy, camera motion and flicker measurements.
- [Subsurface scattering](docs/playbooks/subsurface.md): Subsurface models and white furnace checks.
- [Clear coats](docs/playbooks/clear-coats.md): Coat models and their comparison.
- [Water](docs/playbooks/water.md): Water transport, split passes, cached refraction and ripples.
- [Fog and fluids](docs/playbooks/fog.md): Froxel and tracked fog, fluid scenes, history and performance.
- [Particles](docs/playbooks/particles.md): Effect files, placing them into scenes and the editor's panel.
- [Probe GI](docs/playbooks/probe-gi.md): Voxel and probe lighting, presets, convergence, occlusion and screen-space reflections.
- [Ray-traced GI and reflections](docs/playbooks/hybrid-indirect.md): Hybrid indirect lighting, reuse, radiance caches and queue performance.
- [Exposure](docs/playbooks/exposure.md): Metering, adaptation, local exposure and halo checks.
- [Thin glass](docs/playbooks/glass.md): Glass fixtures, transmission masks, layer ownership and performance comparisons.
- [Physics](docs/playbooks/physics.md): Test groups, determinism, manoeuvres that judge a vehicle.
- [Audio](docs/playbooks/audio.md): Audio thread rules, tests by rendering, listening to a result.
- [Scripts](docs/playbooks/scripting.md): A game's rules in Luau: checking, testing, measuring, new functions for scripts.
- [Memory](docs/playbooks/memory.md): GPU pools, transient aliasing, CPU allocations, residency and small buffers.

## New algorithm = new feature
- `python3 tools/air.py new-feature <lower_snake_name>` creates a skeleton from
  `src/features/example`; CMake discovers it automatically.
- Features depend only on core / rhi / rdg / renderer and never include another feature
  (`air.py layers` enforces this).
- Expose tunables with `mParameters.Add(...)`; set them at runtime with `--set <feature>.<param>=<value>`.

## Writing passes
- Use `rdg::RenderGraph::AddPass`; declare every resource read/write and its `Access` in setup.
  Never write barriers by hand.
- Shader resources are always bindless: get indices with `ctx.SRV()/ctx.UAV()` in execute and
  pass them through push constants (≤ 128 bytes).
- Structs shared between C++ and HLSL live in the feature's `shaders/XxxShared.h` with
  `static_assert` size checks.
- CPU data of one frame goes through the frame's upload memory (docs/architecture.md §4.6):
  `graph.AllocateUpload()` for data shaders read in place (`ByteAddressBuffer` at the allocation's
  offset), `graph.UploadBuffer` / `UploadTexture` / `UploadToBuffer` for a Copy pass the graph orders.
  Do not keep host-visible rings of your own. Loading and rebuilding stream through
  `renderer::UploadQueue` (copy queue; `MakeAvailable` hands the resources to a queue).
- Execute lambdas may run concurrently on worker threads: capture by value or read only immutable data.
- Every new pass gets at least one Null backend test (`Headless` in `tests/TestHelpers.h`)
  asserting there are no validation errors.
- A compute pass that depends on little and is needed late can run on the compute queue: add
  `PassFlags::AsyncCompute`. The graph inserts the cross-queue waits and hand-over barriers; the
  pass may only use compute-queue states (no `SRVGraphics`, render targets, depth). Check the
  schedule in `DumpText()` (`Submissions:`), and compare GPU timings with `--no-async-compute`
  (docs/architecture.md §5.4).

## Features talk through the blackboard
- Publish and consume per-frame textures and values via `ctx.blackboard` with the keys in
  `renderer::slots` (guides, jitter, history reset); add new slots there rather than coupling features.
- The editor (`apps/aireditor`) is a UI over `FrameRunner`: its logic lives in `air_editor_ui`
  and is tested headless in `tests/EditorTests.cpp`.

## Thread safety
Device is thread-safe; CommandList is not; render graph construction is single threaded. One
lock-free work-stealing scheduler runs everything (`TaskSystem::Global()`, or `TaskSystem::Current()`
where none is handed in; docs/architecture.md §2): never create threads, never add a lock on a
per-frame / per-pass / per-command path. Give state one owner instead (a thread, a `Pipe`), hand
results over by a task's completion or a `TaskInbox`, accumulate per thread with
`ParallelForWithContext`; frame work is `High`, work nobody waits for this frame `Background`.
`aircli tasks-bench` measures the scheduler (run it before and after changing it); the TSAN run
(`air.py check --full`, Linux CI) checks the races.

## Style
- C++20, as defined by `.clang-format` / `.clang-tidy`: types and functions `PascalCase`, private
  members `mName`, constants `kName`.
- Braces of multi-line blocks on their own line (Allman), in C++ and HLSL alike; one-line inline
  functions and lambdas stay on one line. Run `python3 tools/air.py format` after editing: it runs
  clang-format 18 on C++ and fixes HLSL brace placement (clang-format cannot parse HLSL).
- Invariants use `AIR_CHECK` (always on, messages name the pass/resource); debug-only checks use `AIR_DCHECK`.
