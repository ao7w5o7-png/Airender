# Airender: conventions for AI agents

Talk to the user in Chinese. Everything written into the repository (code comments, docs, commit
messages, PR descriptions) is in English. Full standards: docs/coding-standards.md; architecture:
docs/architecture.md. Do not name or reference other game engines anywhere in the repository.

## Iteration loop (run this first)
- Gate before pushing: `python3 tools/air.py check` (format + layering + build + all tests). Add
  `--full` (clang-tidy + TSAN) after touching concurrent code.
- Run a subset of tests: `python3 tools/air.py test <name substring>`.
- After editing HLSL: `python3 tools/air.py shaders` compiles every shader with the build's exact
  dxc command lines (no C++ build needed). A running editor hot-reloads saved shaders by itself
  (docs/architecture.md §9.1). It only checks them (into `build/shader-check`): `aircli` reads
  `build/shaders`, which `cmake --build build --config Release --target air_feature_<name>_shaders`
  updates (a restored file keeps its old time: touch it, or the build keeps the newer binary).
- Run the renderer: `python3 tools/air.py run -- render --features pathtracer,example --frames 2 --report out/report.json`
  - The report is JSON: per-frame stats, feature parameters and status, `errors`, `passed`. Exit
    code 0 = passed, 1 = validation errors or leaks, 2 = usage or environment error.
  - `--dump-commands` prints the full command stream; `--dump-graph x.dot` writes the render
    graph; `aircli features` lists every feature and its parameters.
  - `--output x.ppm` is the image as the editor shows it (with `tonemap` last: display-encoded, compare
    8-bit values there), `x.pfm` the output's float values.
- Profile one frame as an HTML page: `aircli render --backend d3d12 ... --html out/profile.html`
  (GPU timeline per queue with async overlap and waits, the pipeline stages of every command,
  barriers, transient aliasing and heap offsets; docs/architecture.md §9.2). The data is the JSON
  in its `<script id="report-data">` element. The editor shows the same page live in its
  Profiler (HTML) panel; `aireditor --focus "Profiler (HTML)"` opens with that tab selected.
- GPU captures (docs/architecture.md §9, WinPixEventRuntime's pix3.h): `aireditor --pix` lets PIX
  attach to the running editor, and F11 writes the next frame's capture to `out/captures/*.wpix`; open
  it in PIX, or read it with `pixtool open-capture X.wpix save-event-list events.csv`. Shader sources
  for PIX's shader debugger are in `build/shaders/pdb/*.pdb` (add it to PIX's PDB search paths;
  `-DAIR_SHADER_OPTIMIZE=OFF` keeps every variable).
- GPU crashes (DirectX dump files, docs/architecture.md §9.3): a lost device logs the passes still in
  flight and the dump it left in `out/crashes/*.dxdmp`; `aircli render` then fails with `deviceLost` in
  its report. `python3 tools/air.py dxdmp [FILE]` summarises it with PIX's DxDmp (crash type, which
  sections hold data) and our crash context (each queue's unfinished submissions and their passes);
  drill down with `DxDmp <command> FILE` as the summary's content map says (shader objects in
  `build/shaders/<feature>`, PDBs in `build/shaders/pdb`). To reproduce a crash with more data, rerun
  with `--crash-dumps full` (aircli render, aireditor: the driver's costly tracking, DRED, the passes'
  events in the dump). Windows writes dumps from 11 24H2 / 25H2 build 26100.8524 / 26200.8524.
  Where PIX's `pix-diagnose` skill or its `pix-dxdmp` MCP server is installed (docs/architecture.md
  §9.3), follow that workflow for the diagnosis.
- Image comparison: `aircli compare ref.pfm test.pfm --diff diff.ppm` prints rmse / psnr /
  differing pixels as JSON.
- A failing golden snapshot (`tests/golden/`) means the command stream or render graph changed:
  once the change is confirmed as intended, run `python3 tools/air.py golden-update` and say so in
  the PR.
- Rendering correctness: `aircli reference --scene cornell_box --output ref.pfm` renders on the CPU
  with the same `.hlsli` integrator; compare a GPU `render --output gpu.pfm` against it. BSDF and
  integrator changes must keep `BsdfTests` / `IntegratorTests` (white furnace, energy) green.
- Sample reuse (ReSTIR DI / GI, on by default when `accumulate=0`; docs/architecture.md §8.7, §8.8)
  must stay unbiased: force it on while accumulating (`--set pathtracer.restirDi=2 --set
  pathtracer.restirGi=2`, thousands of frames) and compare the mean against an NEE reference of the
  same scene; `--set pathtracer.debugView=8` / `9` isolates the direct / indirect light. Its correlated
  noise can sparkle under DLSS Ray Reconstruction while the camera moves even where its own error is low:
  compare a moving camera's frames (`--camera-motion`, `--output-frames`) with still cameras' at the same
  places, with and without `restirGi=0` (§8.8: glossy metals keep their own samples, GI keeps 4 frames of
  history, `restirGiHistory`). Sparkles are single pixels: count the ones whose error departs from their
  neighbourhood's, and put a camera close to where the user saw them.
- Neural radiance cache (`--set pathtracer.nrc=1`, real time; `2` also when accumulating;
  docs/architecture.md §8.11): biased by design, so measure its bias and noise against a reference
  rendered with the same jitter (`accumulate=0`, same `--frames`, plain paths at high `spp`), and
  look at the cache itself with `--set pathtracer.debugView=10`. After changing the network code
  run `aircli mlp-check --backend d3d12 --shaders build/shaders`: the GPU's float32 and matrix-unit
  (Shader Model 6.10 linear algebra, docs/architecture.md §3.4) kernels against the CPU's.
  `--set pathtracer.nrcLinearAlgebra=0` runs the float32 kernels for an A/B comparison.
- Test scenes (`aircli scenes` lists them with sizes; docs/architecture.md §8.1): pick the one that
  stresses the change, e.g. `veach_mis` for MIS / light sampling, `many_lights` for light
  selection (light tree: `--set pathtracer.lightTreeBounces=N`, docs/architecture.md §8.6), `door`
  for indirect transport, `sphere_field` / `terrain` for instancing, dense geometry and memory,
  `sunset` for the physical sky (`--sun ELEVATION,AZIMUTH` gives any scene that sky, §8.9),
  `cumulus` for volumetric clouds (`--clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING]]]` adds them to
  any scene, `--cirrus COVERAGE[,ALTITUDE[,DEPTH]]` the high cirrus over them, §8.10; in real time
  they are ray marched into maps, `--set pathtracer.cloudMarch=0|1|2`, and drift with the wind,
  `pathtracer.cloudTime` / `cloudWindStep`, §8.19),
  `smoke` for volumes (`--volume FILE.vdb|plume[,EXTINCTION,ALBEDO,G] --volume-at X,Y,Z,SIZE` puts
  an OpenVDB grid in any scene, repeated for several; `aircli vdb FILE` lists a file's grids; §8.12),
  `braziers` for several volumes and lights close to them (§8.13), `textured` for material textures
  and normal maps (§8.15), `coated` for clear coats and their network (§8.17), `subsurface` for
  subsurface scattering (§8.20). File scenes made from
  real assets (§8.18): `picapica`, `sponza` (textures at scale, cutout foliage), `helmets`; fetch them
  first with `python3 tools/air.py fetch-scenes` (into `.deps/scenes`, never committed). `zorah` /
  `zorah_courtyard` (1.6 billion triangles, clustered geometry, §8.22) only by name: `fetch-scenes zorah`
  (7.8 GB download, then 61 GB of clusters built next to it in 10 - 25 minutes).
  `--model FILE[,X,Y,Z[,HEIGHT[,YAW]]]` adds any glTF, FBX or OBJ to any scene.
  `--camera EX,EY,EZ,TX,TY,TZ[,FOV]` and `--ev EV100` move a scene's camera.
  Validate GPU against `aircli reference` on the same scene.
- Blender (docs/architecture.md §8.25): a scene made in Blender is its glTF export with the add-on's extras
  (`tools/blender/airender`, installed by `python3 tools/air.py blender-install`), opened by path:
  `--scene X.glb` (aircli, aireditor; the editor loads it again whenever the file changes, which the add-on's
  Live Link does on every edit). Headless: `python3 tools/air.py blender-export X.blend X.glb`; a scene a
  script builds: `python3 tools/air.py blender-scene harbor` (`tools/blender/scenes/harbor.py`, the `harbor`
  scene: a town on a bay, its .blend beside the .glb in `.deps/scenes/harbor`). No MCP server is involved:
  `air.py` runs Blender in the background (AIR_BLENDER, PATH, or the installer's registry entry).
- Clustered geometry (docs/architecture.md §8.22; D3D12 with DXR clusters only): meshes built offline
  into a cluster LOD DAG (`aircli clusters FILE` builds or opens a model's cache), streamed by need and
  ray traced through a CLAS per cluster and a cluster BLAS per instance every frame. Render with
  `--stream-frames N` (warms up until streaming settles), `--lod-error PIXELS[,SHADOW[,OFFSCREEN]]`
  (pixels of the render height; the shadow maps' cut of the output height), `--cluster-memory G[,C]`; the
  report's `clusters` has residency, picks, overflows and `lodScale` (how much coarser than set the cut is
  to fit the pools; it must settle, `clusterStreaming.settled`, also at a maximized editor's 2576 x 1683:
  `--render-scale 0.5`, its DLSS Auto there). How dense a cut looks: `aircli triangle-sizes IMAGE.pfm` on a
  `debugView=20` image rendered at the render size with `--features pathtracer` (visible triangles, the
  median covered pixel's triangle in pixels). Popping or shimmer while the camera moves: `--camera-motion` and each
  frame's `frames[i].clusters` (groups requested and loading, loads, evictions, the scale: it must not
  step finer while the camera moves, and the cut must settle a few frames after it stops). A wrong image: `--cluster-validate` (checks every BLAS's clusters
  on the CPU); dark or bright wedges on coarse triangles: `aircli clusters FILE --only M --levels M`
  (per level of mesh M: errors, and how far the normals lean from their faces; find M by the glTF's node
  names). Builder or traversal changes keep `Cluster_*` green (every cut of a closed mesh closed, the
  measured errors bounding what simplification moved, every level's normals close to its faces, the view
  cone never opening a cut); raise `kClusterBuilderVersion` when the cache's content changes (Zorah's
  rebuild takes 10 - 25 minutes and some 23 GB of memory; `--budget M` lowers that). A shader reading a
  new block layout only goes live with that cache: a running editor hot-reloads shaders against its old
  one. Streaming bumps `GpuScene::geometryVersion` (accumulation and shadow maps restart), never
  `GpuScene::version`, which resets every temporal history (ReSTIR, DLSS, NRD, radiance caches).
- Rasterized first surface (`--set pathtracer.raster=1`, docs/architecture.md §8.23; D3D12): a visibility
  buffer (mesh shaders for clusters, two-pass occlusion culling) replaces the camera rays, and the sun
  lights it through cascaded shadow maps (PCSS, cached while nothing changes; sharp edges are traced by 8
  rays across the sun's disc, `shadowEdges=0` shows the maps' steps there). Only the first surface's
  sun shadows differ from tracing: compare with `rasterShadows=0` / `raster=0`; `rasterOcclusion=0`
  must give the same image (compare `debugView=1`, noise-free). New raster passes use
  `PassFlags::Raster`, `BeginRendering` / `EndRendering` and graphics pipelines (`LazyGraphicsPipeline`,
  stage named by `// air-shader-target: vs_6_6` etc. in the shader's first line).
- Real-time volumes (`pathtracer.volumeMarch`, on when `accumulate=0`; docs/architecture.md §8.13):
  measure the method against tracked volumes with its CPU twin, `aircli reference --volume-march`
  (the same shader code; `--frames` frames of `--spp` paths), and the GPU against both with
  `--set pathtracer.accumulate=1 --set pathtracer.volumeMarch=2`. Debug views 11 / 12 / 13 show the
  march's steps, adaptive sampling rate and volumes per ray. Adaptive sampling (lighting shared over
  2 x 2 / 4 x 4 pixels) has no CPU twin: compare the GPU's accumulated image at the full output size
  (it shares by the pixels a voxel covers) with `--set pathtracer.volumeAdaptive=0`, per 8 x 8 block.
  Time with `--set pathtracer.spp=1` and enough frames that the GPU's clocks have risen.
- Render below the output size with `--render-scale S` (dlss upscales; without it FrameRunner
  upscales bilinearly). Stages: Scene (render size, writes `sceneColor`) -> Upscale -> Post
  (output size); see docs/architecture.md §8.5.
- Neural texture compression (LibNTC, docs/architecture.md §8.16): `--neural-textures load|sample[,BPP]`
  on `render` / `reference` (the `textured` scene); decoding on sample runs in the path tracer's
  `AIR_PT_NEURAL` kernels. After touching the decode path run `aircli ntc-check --shaders build/shaders`
  (the shader's decode against LibNTC's CUDA decode, every texel), and compare an accumulated
  `sample` image with a `load` one (they agree within about 0.1%).
- Subsurface scattering (docs/architecture.md §8.20, scene `subsurface`): `--set
  pathtracer.subsurfaceModel=1|0|2` (random walk inside the mesh, the default and reference; neural
  profile; Burley's profile). Check energy with `--set pathtracer.furnace=1` (white, must stay 0.18)
  and the GPU against `aircli reference --subsurface-model N`. The neural profile's network is fit by
  `aircli subsurface-fit --write src/features/pathtracer/shaders/SubsurfaceProfileNetwork.h` (it prints
  its error against the half-space walk); refit after changing the medium or the walk.
- Neural shading, clear coats (docs/architecture.md §8.17, scene `coated`): `--set pathtracer.coatModel=0|1|2`
  (network, random walk reference, approximation). After changing the coat or its network run
  `aircli coat-check` and compare an accumulated `coatModel=0` image with a `coatModel=1` one; raise the
  version in `TrainNeuralCoat`'s cache key so stale networks are not reused.
- Probe GI (docs/architecture.md §8.21): indirect light without ray tracing (voxel cascades, screen
  probes, a world-space radiance cache): `--features pathtracer,probe_gi,taa,tonemap --set
  pathtracer.accumulate=0` (nrd before taa denoises the direct light). Compare `--set probe_gi.view=1`
  (its GI alone) with the path tracer's reference of it, `--set pathtracer.debugView=15` accumulated,
  over a few hundred frames (the voxels' bounces converge over frames), and by lobe `view=2` / `3`
  (diffuse irradiance / pi, specular light) with `pathtracer.debugView=16` / `17`; `view=4..7` show the voxels
  (albedo, light, steps, cascades), `multiBounce=0` against `maxBounces=2` checks one bounce, and the
  report's `voxelization` status shows each cascade's voxels and what overflowed. Move the camera
  (`--camera-motion`) to check the cascades' scrolling. Compare the mean of the last 100 of 400 frames
  (`--output-frames 100`), not one frame: the voxels' light drifts slowly (many_lights about 1%).
  `probe_gi.source=1` builds the voxels from what the camera and the path tracer's auxiliary views
  (`slots::kAuxView`) see instead of the triangles: any geometry (clustered, rasterized: Zorah with
  `pathtracer.raster=1`), its direct light from the frame; check it with `auxView=0` / `fog=0` against the
  reference too (the GI's mean fell to 0.19 / rose to 3.4 on sponza).
  `probe_gi.reflections=0` / `rayFilterRadius=0` / `filterRadius=1` switch the traced reflections and the
  probes' per-direction filter for comparison, `halfRes=0` gathers the pixels' light at the full size (on: a
  texel per 2 x 2 pixels, upsampled by surface), `mobile` the lighter preset, on by default with `source=1`
  (about 0.25 ms a frame at 960 x 540 on a 5070: the world's work in turns, the probes every second frame,
  `schedule=6`; with them every 4th, `schedule=4`, leaves a moving camera passed jumped; time it per frame type, not by
  the mean; `mobile=0` the full one, 0.69 ms; parameters set before the first frame keep their values, except one
  set to its default value, which the preset takes like the others: switch a preset parameter back with `mobile=0`
  and every other value set). A start
  (the first frame, another scene, a camera that jumped) observes every cascade and lights everything whole for 8
  frames: check it by a still camera's frames 30 / 60 / 150 against its frame 1000 (0.80 / 0.94 / 0.98 on sponza),
  and measure a move from a converged image (`--camera-motion ...,FRAMES,START`), against a still camera at its
  `finalCamera` (1.0 - 1.03; from the first frame the start's convergence read as a move's darkening).
  `occlusion=0` / `normalDetail=0` switch the pixels' short-range
  occlusion (folds, reliefs, contacts; `view=10` shows what it leaves; kept over frames: a noisy term left to
  dlss flickered through the specular light on metal) and their own normals' light: judge them by
  the local contrast against the reference in linear values (`--output x.pfm` without `tonemap`: a tone curve's toe
  doubles the ratios of dark regions), the slope of the image's high-pass on the reference's, and a still and a
  moving camera's frames through the chain the user looks at (`pathtracer,probe_gi,ssr,dlss,tonemap`,
  `--render-scale 0.667 --set pathtracer.spp=1`): 16 x 16 blocks' change from frame to frame and its second
  difference while moving. The
  specular light of smooth pixels alone: mask with
  `pathtracer.debugView=3` (roughness). `ssr` after probe_gi (`pathtracer,probe_gi,ssr,taa,tonemap`,
  §8.24) takes its specular lobe over: screen-space reflections, probe_gi's irradiance / pi where they miss;
  `ssr.view=1` (the specular light) against `pathtracer.debugView=17`, `ssr.view=2` the rays' hits.
- Real-time denoising (docs/architecture.md §8.14): two alternatives, never combined:
  `pathtracer,dlss,tonemap` (DLSS Ray Reconstruction denoises, anti-aliases and upscales; the editor's
  default, `--no-dlss` or a GPU without it falls back) and `pathtracer,nrd,taa,tonemap` (NRD on the
  surfaces' indirect light split by lobe, TAA for edges and the direct light; nrd needs D3D12). Indirect light added at the
  first surface must also add its lobe split to `kDiffuseSignal` / `kSpecularSignal` (as ReSTIR GI
  does), or NRD leaves it noisy. Direct light: only the diffuse part of the emissive triangles' goes to
  them (`pathtracer.denoiseDirect`, on); the sun's and specular direct light stay out (NRD washed out
  sharp shadows and highlights). The editor's ReSTIR DI / GI checkboxes switch them for comparison. Energy is part of correctness: check the mean of 32 real-time frames against an
  accumulated reference, in real lighting and in the white furnace (`--set pathtracer.furnace=1`;
  docs/architecture.md §8.14 "Energy"); a filter that clips or clamps noisy samples loses light.
  Two real-time defaults fight noise at its source, not after it: textures filtered over the pixel's footprint
  (`pathtracer.textureFilter`: mips, normal maps' spread as roughness; §8.15) and path regularization
  (`pathtracer.regularize`: caustics spread; §8.2). Switch them to 0 / 2 to see their part; accumulating
  (and the CPU reference) they are off.
- Real time is judged over frames, and a static camera hides trails: `--camera-motion
  RIGHT,UP,FORWARD[,YAW[,PITCH[,FRAMES[,START]]]]` moves the camera every frame (only for FRAMES frames, then
  holds it: what a move leaves behind; after standing still for START frames: what a move does to a converged
  image, where a move from the first frame also shows whatever still converges) and `--output-frames N` writes
  the last N frames. Compare a moving
  camera's last frame with a static camera's at the same place (the report's `finalCamera` is that place
  in `--camera` syntax; a static camera elsewhere is no baseline, even a few centimetres away) (trails,
  e.g. a denoiser reprojecting with the wrong motion), and a static camera's consecutive frames
  (flicker). Flicker is spots, not a mean: `aircli flicker IMAGE.ppm` on the frames of `--output IMAGE.ppm
  --output-frames 96` (through the chain the user looks at, after it has converged: `--frames 1400`; with
  `--set pathtracer.spp=1`, as the editor runs it under DLSS: aircli's default 4 hid a third of probe_gi's
  flickering pixels) counts the
  pixels and spots that change from frame to frame (`flick`), over frames 8 apart (`wide`: what repeats with the
  jitter's 32 phases or a schedule's turns, a few hertz, where the eye is most sensitive) or slowly (`swing`),
  with the strongest spots' boxes (`--map` shows where, `--ignore-bottom ROWS` leaves DLSS's overlay out;
  docs/architecture.md §7); run it on the chain it should look like too (`pathtracer,dlss,tonemap`), and find a
  spot's cause by switching one thing at a time (a feature's parameters, then its raw output per frame:
  `taa.blend=1` keeps the frame's jitter without the filter). Judge a change by the displayed frame, not by the
  raw one: what varied less before dlss flickered more after it, twice. Under a moving camera every pixel changes
  (dlss's textures shimmer as much in a ray traced frame): reproject the neighbouring frames onto each one through
  the depth of the same camera path (`pathtracer.debugView=5`, the hit distance / `debugScale`, display-encoded in
  a .pfm: encode it to sRGB again) and count 16 x 16 blocks whose signed change over 8 frames exceeds a level, where
  a patch of light that jumps shows and the textures' shimmer cancels (docs/architecture.md §8.21, History).
  Anything laid over the surfaces must keep
  the denoiser's guides consistent with it
  (docs/architecture.md §8.13, "Under a denoiser").
- Memory (docs/architecture.md §4): GPU pools grow their blocks, fill the fullest first and keep small
  allocations in pools of their own; the frames in flight share one transient heap (the Null device reports
  aliased memory reused on another queue without a wait); per-frame CPU data lives in the render graph's
  arena. Check a change with the report: `memory.pools` (`--profile`: reserved against used,
  `largestFreeBytes`), `transientPool`, and every frame's `cpuMemory` (general allocations; a steady frame
  stays near zero). `aircli render --alloc-sites N` lists the last frame's N busiest allocation call stacks
  (a Debug build names them); `--no-aliasing` rules transient aliasing out of a wrong image. Per-frame
  code: pass `graph.CreateTexture({...})` a temporary description, keep member lists and `clear()` them
  (`= {}` throws their memory away), and format text only when capturing.
- VRAM budget (docs/architecture.md §4.5): memory kept for reuse (empty pool blocks, idle transient heaps)
  gets the lowest residency priority, stays resident below 70% of the budget, is paged out above and
  released sooner the closer the budget, at once over it. `aircli render --vram-budget MIB` caps the
  budget to watch that on a GPU with room; every frame's JSON has `videoMemory` (usage, budget, pressure).
- Small GPU allocations (docs/architecture.md §4.2): with the driver's tight alignment a buffer takes
  its own size, else small buffers are packed into shared ones; `--no-tight-alignment` forces that
  fallback. A buffer written once by `renderer::UploadQueue` and then only read should carry
  `BufferUsage::Immutable` so the fallback can pack it.
- Before trusting GPU timings, check the report's `vramBudgetBytes`: other processes holding VRAM
  (graphics debuggers, IDEs) make WDDM page resources to system memory and inflate every pass.
- Debug a frame with `--set pathtracer.debugView=N` (normals, albedo, depth, heatmaps, direct /
  indirect; 18 - 20 clustered meshes' clusters, their levels of detail, triangles) or `--set
  pathtracer.furnace=1`; see docs/architecture.md §8.4.
- All of the above works without a GPU (Null backend), except GPU renders.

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
