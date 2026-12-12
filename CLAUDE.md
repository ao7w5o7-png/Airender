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
  §9.3), follow that workflow for the diagnosis. A CPU crash of aircli or aireditor, also while it exits,
  leaves a minidump, `out/crashes/<exe>-<date>-<time>-<pid>.dmp`, and a stderr line naming it: open it with
  WinDbg's `cdbX64 -z FILE -c ".ecxr;kn"` or Visual Studio (PDBs next to the executables, Release too).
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
- Test scenes (docs/architecture.md §8.1; loaded by name, `--scene NAME`, but left out of the scene lists,
  the editor's and `aircli scenes`, which hold `cornell_box`, the showcases of the large worlds and the sea
  (`prop_world`, `terrain_vista`, `forest`, `terrain_forest*`, `ocean*`, `coast*`) and the file scenes):
  pick the one that stresses the change, e.g. `veach_mis` for MIS / light sampling, `many_lights` for light
  selection (light tree: `--set pathtracer.lightTreeBounces=N`, docs/architecture.md §8.6),
  `sunset` for the physical sky (`--sun ELEVATION,AZIMUTH` gives any scene that sky, §8.9),
  `cumulus` for volumetric clouds (`--clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING[,TOWERING]]]]` adds them to
  any scene, TOWERING the share of the largest that grow into congestus, 0.3 by default, 0 in `cumulus`;
  `--cirrus COVERAGE[,ALTITUDE[,DEPTH]]` the high cirrus over them, §8.10; the editor gives every scene under the
  physical sky clouds, `aireditor --no-clouds` none; render real time, `--set pathtracer.accumulate=0`, to see them as
  the editor does: an accumulated frame through dlss turned them into grain; in real time
  they are ray marched into maps, `--set pathtracer.cloudMarch=0|1|2`, and drift with the wind,
  `pathtracer.cloudTime` / `cloudWindStep`, §8.19),
  `smoke` for volumes (`--volume FILE.vdb|plume[,EXTINCTION,ALBEDO,G] --volume-at X,Y,Z,SIZE` puts
  an OpenVDB grid in any scene, repeated for several; `aircli vdb FILE` lists a file's grids; §8.12),
  `braziers` for several volumes and lights close to them (§8.13), `textured` for material textures
  and normal maps (§8.15), `coated` for clear coats and their network (§8.17), `subsurface` for
  subsurface scattering (§8.20). File scenes made from
  real assets (§8.18): `picapica`, `sponza` (textures at scale, cutout foliage, indirect light in its
  arcades); fetch them first with `python3 tools/air.py fetch-scenes` (into `.deps/scenes`, never
  committed). `zorah` / `zorah_courtyard` (1.6 billion triangles, clustered geometry, §8.22) only by name:
  `fetch-scenes zorah` (7.8 GB download, then 61 GB of clusters built next to it in 10 - 25 minutes; it also
  fetches `lilies`, its water lilies made in Blender from photos, §8.22: `fetch-scenes lilies` rebuilds them after
  `tools/blender/lilies` changes, and without them Zorah's pads are made procedurally; and `leaves`, the fallen
  leaves' templates made from photos, §8.28, likewise).
  `--model FILE[,X,Y,Z[,HEIGHT[,YAW]]]` adds any glTF, FBX or OBJ to any scene.
  `--camera EX,EY,EZ,TX,TY,TZ[,FOV]` and `--ev EV100` move a scene's camera.
  Validate GPU against `aircli reference` on the same scene.
- Terrain (docs/architecture.md §8.30; D3D12 with DXR clusters, the Null device validates its operations): a
  heightfield (`SceneDesc::terrain`) drawn and traced as clusters made at run time: a restricted quadtree of 8 x 8
  quad nodes, each a CLAS instantiated from one of 16 stitching templates, its vertices made on the GPU from streamed
  height pages, one cluster BLAS; materials from a virtual texture baked from blended layers. Scenes `terrain` (across
  a valley), `terrain_ridge`, `terrain_vista` (an 8 x 8 km procedural world, made in about 2 s) and `terrain_patch` /
  `terrain_patch_mesh` (512 m of it as terrain and as a plain mesh of the same samples): validate the terrain against
  the mesh on the GPU (`debugView=1` / `5` noise-free, then lit), the mesh against `aircli reference` (which refuses
  terrains). `--lod-error` acts on it as on clustered meshes, and one memory-driven scale serves both: watch it with
  `terrain_boulders` (clustered boulders on the terrain) under a small `--cluster-memory` or `--terrain-memory
  NODES[,PAGES_MIB]` (the report's `lodScale` and `neededFill`, the clusters' and the terrain's, must settle together);
  the report's `terrain` has the cut (nodes per level, made, restitched), pages, pools and baked tiles; debug views
  18 - 20 show its clusters, levels and triangles. A move of the render origin moves only its instance (fly
  `terrain_vista` with `--origin-reach 600`: no rebuild, no sky through the ground), and with `raster=1` it casts into
  the virtual shadow maps (compare with `rasterShadows=0`). Bodies press it (snow, mud; §8.30 "Deformation"):
  `terrain_snow` / `terrain_mud` with `--walker-path 94.34,29.83,2.06,101.38,29.83,5.86,1.4,10` (a still camera watches
  the prints; the report's `terrain.deformation`), `--terrain-detail off` to compare; the detail levels below the
  samples (debug view 19: magenta) appear only where it is deformed and stay watertight (`Terrain_Detail*`). Place
  things with `Terrain::HeightAt` / `NormalAt` / `Drop`. Cut or template changes keep `Terrain_*` green (watertight cuts bit for bit across levels, monotone errors);
  the world and its layers must make the same bits everywhere (no `std::pow` / `sin` / `log`: `PortableMath.h`), and a
  change to them shows as a new hash in `Terrain_ProceduralWorldIsTheSameEverywhere` (check it, then take it). Judge
  the layers up close against photographs (`--camera` takes degrees).
- Vegetation (docs/architecture.md §8.31): `forest` (by name) is a meadow with oaks and hazels made from photos
  (`fetch-scenes vegetation`, Blender: `tools/blender/trees`; without it, the meadow alone) as clustered meshes
  (`forest_mesh`: plain instances, to compare), placed by `renderer::PlaceCell`, a pure function of cell, seed, biome
  rules and a `GroundQuery` (`Vegetation_*` tests) that makes the same bits on every platform (doubles,
  `PortableMath.h`, one random draw a statement: `Vegetation_PlacementIsTheSameEverywhere` holds its hashes; check a
  change, then take them); close view: its camera, wide: `--camera 60,25,90,-20,8,-40,50`. `terrain_forest` (in the
  wood), `terrain_forest_edge` and `terrain_forest_vista` put it on the 8 x 8 km terrain, streamed by cells
  (`VegetationCellSource` on `TerrainGround`: hazels within 600 m, oaks within 2.4 km); fly with `--camera-motion`
  and `--origin-reach 600` to move the render origin. Raster grass: `--set pathtracer.raster=1` on materials
  with `Material::grass` (glTF extra `grass`), `pathtracer.grass*` parameters; blades are mesh-shaded into the
  visibility buffer and made again from their ids in the trace kernel (`GrassBlade.hlsli`), never in the TLAS; wind
  `--wind`, trampling from the dynamics' colliders (`--balls N --throw ...`). `Material::translucency` (glTF extra)
  lets the sun through thin leaves and blades, never more than they do not reflect. Opacity micromaps (DXR 1.2, where
  the device has them; `--no-opacity-micromaps` turns them off) are baked from cut out meshes' alpha, and from cut
  out clusters' (`SceneDesc::clusterMicromaps`, linked by their CLAS), so that traversal leaves the alpha test to few
  micro-triangles: the image must not change (`debugView=2` with and without), `debugView=22` counts the
  alpha tests of the camera ray and its sun shadow ray. Clustered foliage: a glTF mesh with `airender.leafCards` in its
  extras has its cut out cards aggregated instead of simplified (`ClusterLeafCards.h`, `Cluster_LeafCard*` tests);
  `aircli clusters FILE --levels M` lists each part's area per level (`partAreas`), which cards keep. Time the
  forest as §8.31 "Performance" does (1920 x 1080, `--render-scale 0.667`, `raster=1`, `spp=1`, `--profile`, 100
  frames to warm the clocks): its first surfaces are the leaves' triangles at a pixel's error. A part's
  `ClusterMeshPart::errorWeight` draws it coarser (the bark's 0.5); judge a coarser canopy by its distant canopies'
  local contrast against full detail (fewer, larger cards sparkle), not by the mean alone.
- Sea (docs/architecture.md §8.36; D3D12 with DXR clusters, the Null device validates its passes): waves from a
  JONSWAP spectrum in 4 cascades, inverse FFTs on the GPU every frame, a surface of clusters to the horizon (the
  terrain's templates and cut, `QuadtreeCut`), a CPU twin of both (`Ocean`, `OceanSurface::MakeVertices`). Scenes
  `ocean`, `ocean_vista` (open sea, Beaufort 5, low sun), `coast`, `coast_cliff`, `coast_vista` (the procedural world as
  an island, `TerrainCoast`: beaches, cliffs, shallows, the forest on its land); `--sea LEVEL[,FETCH_KM[,CHOPPINESS
  [,DEPTH]]]` adds one to any scene (its waves from `--wind`; `--sea off` takes it away, to compare),
  `--swell HEIGHT,PERIOD[,HEADING]`, `--sea-time S`. After changing the spectrum, the FFT, the foam or the vertices run
  `aircli ocean-check --backend d3d12 --shaders build/shaders` (every texel, the foam's too, and vertex against the
  twin); foam changes keep the whitecaps at the share of the sea observed at their wind
  (`Ocean_WhitecapsCoverTheShareTheWindBreaks`); cut or filter changes keep `Ocean_*` green (watertight bit for bit
  across levels), the amplitudes' hash
  `Ocean_AmplitudesAreTheSameEverywhere` (check a change, then take it). Debug views 31 (cascades' heights, foam) and 32
  (the cut's levels); the report's `ocean` (nodes, made, levels, significant height, `cpuMs`). The sea is a mover:
  out of every shadow map, its shadows traced. Leaves and balls float on it (`Dynamics_*Float*`, `--leaves` / `--throw`
  over the water). Time it on `coast` at 1280 x 720 rendered (`--render-scale 0.667` of 1920 x 1080), `--profile`:
  the `Ocean.*` passes and the visibility's share, against 1.5 ms.
- Blender (docs/architecture.md §8.25): a scene made in Blender is its glTF export with the add-on's extras
  (`tools/blender/airender`, installed by `python3 tools/air.py blender-install`), opened by path:
  `--scene X.glb` (aircli, aireditor; the editor loads it again whenever the file changes, which the add-on's
  Live Link does on every edit). Headless: `python3 tools/air.py blender-export X.blend X.glb`. No MCP server
  is involved: `air.py` runs Blender in the background (AIR_BLENDER, PATH, or the installer's registry entry).
- Wind and fallen leaves (docs/architecture.md §8.28; needs ray tracing, the Null backend leaves them where they lie):
  leaves are instances a GPU simulation moves every frame (`shader/DynamicsStep.hlsli`, the same code the
  `Dynamics_*` tests step on the CPU), kicked by the walker's feet and thrown balls; the TLAS is built again in
  frames they move and their motion vectors come from `previousToWorld`. `aircli render`: `--wind
  SPEED[,HEADING[,GUSTINESS[,TURBULENCE]]]`, `--leaves X,Y,Z,RADIUS,COUNT[,SEED]` (dropped onto what lies below),
  `--walker` (feet under the camera) or `--walker-path X0,Y0,Z0,X1,Y1,Z1[,SPEED[,FRAME]]` (a still camera watches
  them), `--balls N --throw X,Y,Z,VX,VY,VZ[,RADIUS[,FRAME]]`, `--sim-step SECONDS`, `--leaf-dump FILE.csv` (every
  leaf's state: how many are lost and where); the report's `dynamics` (awake, airborne, moved). Zorah's leaves
  (some 30000) replace its modelled patches and strewn leaves where they lay. In calm air (`--wind 0`) the counts
  must fall to zero, and a moving camera's frames show no trails. Leaves that move restart an accumulated image every
  frame (the pathtracer status' `accumulatedSamples` stays 1, and Zorah's wind keeps some moving): render references
  of such scenes with `--wind 0`. Clustered geometry under the leaves stays fine wherever the camera looks
  (`--detail-error METRES`, 0: off): leaves falling through to the valley are a coarse cut.
- Clustered geometry (docs/architecture.md §8.22; D3D12 with DXR clusters only): meshes built offline
  into a cluster LOD DAG (`aircli clusters FILE` builds or opens a model's cache; textured parts keep 16-bit texture
  coordinates, so textures, normal maps and cutouts work on clusters, and the texture's displacement counts in the
  errors; `aircli render --cluster-meshes` clusters any scene's meshes to compare them with the meshes; groups are
  stored GDeflate-compressed and DirectStorage reads them straight into the pool, decompressed on the GPU, §8.33:
  `--no-direct-storage` takes the mapped file and tasks, the report's `clusters.reads` / `meanLatencyMs` and per frame
  `readBytes` / `latencyMs` / `streamCpuMs` compare them), streamed by need and
  ray traced through a CLAS per cluster and a cluster BLAS per instance, kept in a block of its own and built again
  when the instance's picks change (`frames[i].clusters.blasRebuilt` / `blasKept`; a still camera keeps every build
  and the TLAS: `frames[i].clusters.built`; a frame whose instances stayed refits the last build's TLAS, at most
  `--tlas-refits N` (32, 0: never) in a row, `frames[i].clusters.tlasRefit`; `--partitioned-tlas` changes a
  partitioned TLAS in place instead of building one, off: it traced 5 - 12% slower on Zorah; distant instances of a
  mesh share levels of detail built once, `--shared-levels N[,TRIANGLES[,PER_INSTANCE]]`,
  `frames[i].clusters.sharedInstances`). Render with
  `--stream-frames N` (warms up until streaming settles), `--lod-error PIXELS[,SHADOW[,OFFSCREEN[,MOTION]]]`
  (pixels of the render height; the shadow maps' cut of the output height; MOTION, 0.125: a moving camera streams
  in no detail its motion of a frame hides, `frames[i].clusters.motionPixels` / `motionError`, 0: off),
  `--cluster-memory G[,C]`; the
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
- World cells (docs/architecture.md §8.29): a world's clustered instances in cells of a quadtree, made on background
  tasks around the camera and dropped behind it, in slots of the clustered instance tables. `prop_world` (a test scene:
  4 x 4 km of villages, ruins, woods and towers on a meadow; `--world-size KM` makes it larger) and `--world-fixed` (the
  cells near the camera as fixed instances: compare its image with the streamed one's under `--world-hlod off`
  `--world-drop 0`, which it has no part of); the report's `world` /
  `frames[i].world` (cells, instances, slots, `cpuMs`: the streaming's work must not grow with the world's size). A slot
  given back waits 32 frames before reuse: ReSTIR's histories name instances by index. The GPU sees positions relative
  to a render origin on a 1024 m grid near the camera (`Scene::FollowCamera` before each frame's `Update`;
  `GpuScene::origin`): a feature that keeps a position from frame to frame moves it by the old origin less the new
  (`renderer::FollowOrigin`), and must not reset its history there. `--world-offset X,Y,Z` puts the scene 50 km out
  (compare with the scene at home), `--origin-reach 0` holds the origin at the world's zero (what a float keeps there),
  `frames[i].world.originMoved` marks a move: compare a camera moving past one with the same path under
  `--origin-reach 1e9`, frame by frame. The dynamics' bodies move with it on the GPU (`Dynamics.Shift`, no reset), the
  volumes with their tables: check `--wind` / `--leaves` / `--walker` / `--throw` / `--volume` the same way (in real
  time, `--set pathtracer.accumulate=0`), and the `--leaf-dump`s of both runs (scene coordinates; turbulent leaves
  amplify the move's rounding within tens of frames, leaves at rest stay put). `--partitioned-tlas` gives every cell a
  TLAS partition of its own (on a par with the TLAS built anew at 16k instances, so off): compare first hits
  (`debugView=1`, `--stream-frames 0`, the same frame), not accumulated images, whose warm-up may end a frame apart.
  With `--world-hlod on` (off by default: in prop_world it halves the TLAS but costs 0.2 ms a frame and memory) far
  cells show their HLOD (their instances' coarse cuts merged and clustered at load, cached in
  `.deps/scenes/prop_world_hlod`) where it is within the pixel error, and instances under 1 - 2 pixels leave the TLAS
  (`--world-drop PIXELS`, 0: off); the report's `world.hlod` and `frames[i].world` (`hlods`, `instancesHidden`,
  `instancesDropped`, `instancesTraced`). Judge a switch with accumulated `debugView=2` images (one frame's jitter hides
  it): a flight's held end against a still camera there.
- Rasterized first surface (`--set pathtracer.raster=1`, docs/architecture.md §8.23; D3D12): a visibility
  buffer (mesh shaders for clusters, two-pass occlusion culling) replaces the camera rays, and the sun
  lights it through virtual shadow maps (pages cached across frames, §8.32: `debugView=21` shows their levels and
  pages, the report's `virtualShadows` their counts) or, with `virtualShadows=0`, cascaded shadow maps (cached
  while nothing changes); both PCSS, sharp edges traced by 8
  rays across the sun's disc, `shadowEdges=0` shows the maps' steps there. Only the first surface's
  sun shadows differ from tracing: compare with `rasterShadows=0` / `raster=0`; `rasterOcclusion=0`
  must give the same image (compare `debugView=1`, noise-free), and so must `rasterMeshlets=0` (mesh instances by
  vertex pulling, culled on the CPU, instead of meshlets culled with the clusters: `debugView=20`'s triangle ids
  differ only in depth ties; a streamed cut differs from run to run). New raster passes use
  `PassFlags::Raster`, `BeginRendering` / `EndRendering` and graphics pipelines (`LazyGraphicsPipeline`,
  stage named by `// air-shader-target: vs_6_6` etc. in the shader's first line).
- Hybrid frame (`--set pathtracer.hybrid=1`, the editor's default: in real time raster, hybridDirect, hybridIndirect;
  docs/architecture.md §8.34): the first surface's direct light computed over the rasterized surfaces, the sun
  analytic over its disc times a ray traced visibility denoised as visibility (`hybridSunRays`, `hybridShadowRate`,
  `hybridShadowHistory`, `hybridShadowFilter`; grass, in no TLAS, shades by a march through the frame,
  `hybridGrassShadows`), the triangles' light ReSTIR DI's. In a frame of its own (no kernel) the direct light is whole
  as a texture (`PathTracer.HybridDirectLight` writes `PathTracer.DirectLight`) before the indirect light's passes,
  which read it; `PathTracer.HybridCompose` adds their parts last. The report's `hybrid` status says what ran and why a
  part fell back. Compare the mean of a few hundred frames of `debugView=8` (with `hybridDirect=1`: the sun over the
  paths' frame) with an accumulated `debugView=8` (`raster=0`), `debugView=25` (its direct light alone) with an
  accumulated `debugView=0` minus an accumulated `debugView=15`, and the frame with `hybridDirect=0` (virtual shadow
  maps) and `hybridDirect=0 --set pathtracer.rasterShadows=0` (the kernel's rays). Views 23 / 24 show the visibility
  denoised / this frame's rays (display views: encode a .pfm to sRGB again); the mean of view 24 over frames is view
  23's reference, and must stay so at thin shadows. Its history lags a move: compare a moved camera's frames 30 after
  it stopped with a still camera's there (view 25 without dlss, then through dlss). Time its passes with `--profile`
  (`PathTracer.Hybrid*`) apart from `PathTracer.Visibility`.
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
- Water (docs/architecture.md §8.37, test scenes `pool`, `still_sea`; Zorah's ponds): a surface wound towards the air
  over a medium (`renderer/Water.h`). Compare the GPU with `aircli reference` on the same camera, also under water
  (`--camera` below the surface); energy with `--set pathtracer.furnace=1` (0.18 above the water, 0.18 x 1.33^2 under
  it, less what normal maps and the bounce limit lose: 5.5% under the pool); lights seen from under water against
  `--set pathtracer.waterShadows=0` (blocked shadow rays: unbiased, slow to converge; `aircli reference
  --water-shadows 0`). `--set pathtracer.water=0|1|2` (still water; the water kernels, in real time only for the
  pixels whose camera ray meets water; everywhere) compares looks and cost; debug views 29 / 30 show the water's
  transmittance and which layer the denoisers' guides describe. At one sample a pixel the reflections' paths run in a
  pass of their own (`PathTracer.WaterBranch`); `--set pathtracer.waterBranchPass=0` keeps them in the trace's kernel
  for comparison (the same estimator and random numbers: accumulated with the split forced, `--set
  pathtracer.waterSplit=2 --set pathtracer.spp=1`, the images must agree to rounding). Under the hybrid's direct light
  (`hybridDirect`) a water pixel's sun (every pixel's with the camera in the water) stays the paths' while the water
  kernels run (with `water=0` the frame lights a water surface as any other): compare the mean of a few hundred
  real-time frames with `hybridDirect=0 --set pathtracer.rasterShadows=0` (the same on water pixels) and with the
  reference (`--set pathtracer.regularize=0 --set pathtracer.textureFilter=0` for an unbiased frame); `debugView=25`
  shows no sun there. Under its traced indirect light (`hybridIndirect`) the camera's paths end at their first vertex in
  clear water, which `PathTracer.WaterRefract` shades with the world radiance cache (`--set pathtracer.waterRefract=0`
  keeps them whole): judge it on `pool` from above and under water by the water pixels' mean of 512 real-time frames
  against the reference, the white furnace's over 2000 frames (the cache's light converges over hundreds), each of the
  first 16 frames after a start against the converged mean (within a few percent: the walks go on past cells the cache
  has not learned), a moving camera's frames against the kernel's whole paths on the same path and its held end against
  a still camera at its `finalCamera` (`--camera-motion`, also after a still start), and Trace + WaterBranch +
  WaterRefract with `--profile`. Ripples on still water (`Material::ripples`, `Ripples.hlsli`; Zorah's ponds, which are
  no medium), made after photographs of pools and ponds (§8.37 lists them): one set of the wind's waves of 5 - 50 cm,
  whole in drifting gust patches (cat's paws: `RipplePatch`, noise) and a fifth of them between, bend the normal, and
  the footprint's share of them widens the lobe; their clock holds while accumulating, as
  the reference's (which takes `--wind` for them): compare accumulated images with it, still them with `--set
  pathtracer.ripples=0`, count the sparkles of a camera moving low over Zorah's pond (single pixels that come and go)
  with and without, judge their motion by a still camera's frames through the editor's chain (how much the pond changes
  from frame to frame: a lattice of longer waves sliding over all of it looked too fast) and their look beside the
  photographs (a uniform grain under rounded patches, perfect mirrors between, looked unnatural; centimetre ripples over
  a metre-long swell, two scales apart, looked too fine and too coarse at once).
- Fog (docs/architecture.md §8.38): a height fog, local boxes and ellipsoids, and fluids (§8.39), `SceneDesc::fog`;
  `aircli render --fog DENSITY[,HEIGHT[,FALLOFF[,ALBEDO[,ANISOTROPY[,NOISE]]]]] --fog-volume X,Y,Z,SX,SY,SZ[,DENSITY
  [,EDGE[,box|ellipsoid[,YAW]]]] --fluid X,Y,Z,SX,SY,SZ[,RESOLUTION[,INITIAL]] --fluid-source X,Y,Z[,RADIUS[,RATE[,HEAT
  [,VX,VY,VZ]]]]`; test scenes `forest_fog` (god rays through the canopy), `fog_lamps` (lanterns in fog), `fog_fluid`
  (ground fog the walker stirs: `--walker-path` as on terrain_snow). `pathtracer.fog`: 1 tracks it accumulating (the
  volume kernel's delta and ratio tracking, also `aircli reference`) and lights it in froxels in real time
  (`PathTracer.Fog*`: the sun's visibility per froxel is the god rays, one light group's shadow ray, the sky's
  openness; history over `fogHistory` frames, `fogRate`), 2 froxels always, 3 tracked always. Validate the froxels
  against tracking: an accumulated `fog=2` image against an accumulated `fog=3` one (same scene and camera), and the
  tracked image against `aircli reference`; the CPU checks are `Fog_*`. Judge the froxels' history by a moving camera
  (`--camera-motion`) against a still one at its `finalCamera`, and their cost with `--profile` (`PathTracer.Fog*`,
  `Fluid.*`).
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
- Ray-traced GI and reflections (`--set pathtracer.hybridIndirect=1`, real time; `2` also when accumulating;
  docs/architecture.md §8.35): the kernel computes the first surface's direct light alone, compute passes add a GI ray
  per pixel while the camera stands still and one of each two while it moves (`indirectRate=0`, the default: over
  `indirectMotionPixels` a frame, with a hysteresis; `1|2|4` fix the rate; at 2 and 4 the others take their own ray of
  the previous frame or the traced pixels around them that fit their surfaces) and reflections (the screen first, rays
  where it has no answer), their hits shaded by `HitShading.hlsli` with a world radiance cache for the light beyond.
  Check each lobe accumulated (`hybridIndirect=2 --set pathtracer.accumulate=1`,
  `debugView=26` / `27` against the paths' `16` / `17`; `many_lights` for the hits' light sampling next to small bright
  emitters, where samples of unbounded value were clipped), the white furnace (must reach 0.18 once the cache has
  settled: its bounces take frames, some 256 in the closed cornell_box), the mean of 32 real-time frames, and flicker
  through dlss against `hybridIndirect=0` (`aircli flicker`); `debugView=28` shows where each pixel's specular light
  came from. Through DLSS a ray per pixel flickered least: the upsampled rates and a history of the GI flickered more.
  A still camera's frames are rate 1's; judge a moving camera's against `indirectRate=1` (after a stop, and through the
  depth-reprojected frames of the same path, where rate 2's noise must not crawl in patches).
  Without Ray Reconstruction (nrd, taa alone) the GI's samples are resampled across frames and pixels (ReSTIR GI,
  `indirectReuse`: 1, the default, stands aside under dlss, whose graph and shaders stay those without it; by default
  at half the resolution, `indirectReuseHalf`: a GI ray per 2 x 2 pixels, resampled at the traced texels and resolved
  at every pixel's surface, at rest and moving; at the full resolution it runs only where every pixel traces: at rest
  under the automatic rate, every frame at `indirectRate=1`; `indirectReuseVisibility` 0 / 1 / 2: visibility marched
  on the screen / a ray for the spatial partner / every test a ray): keep it unbiased by accumulating it
  (`indirectReuse=2 --set pathtracer.hybridIndirect=2 --set pathtracer.accumulate=1`, 2000 frames) against
  `indirectReuse=0`, 16 x 16 block by block (a weight that misses a domain, or a pixel without a sample of its own,
  loses light in some regions only: half the resolution's resolve loses the near field, canopies 5 - 10%), a moving
  camera's last frame at `indirectRate=1` against the reference at its `finalCamera`, and judge its noise through
  `pathtracer,nrd,taa,exposure,tonemap` and `pathtracer,taa,exposure,tonemap` (flicker, trails after a stop; at half
  the resolution NRD accumulates twice as long, `slots::kSignalSampleRate`, and `indirectReuseOutliers` empties a
  block's outlier reservoirs, which NRD widened into squares after a disocclusion). The cache's young cells trace rays
  of their own (`indirectCacheRays`, `indirectCacheYoung`; §8.35).
  Judge its cost by the frame: on the compute queue (`indirectAsync=1`) the passes' times looked alike, but the
  hand-overs left the GPU idle (the GI waits for the kernel, the reflections for the GI).
- Real-time denoising (docs/architecture.md §8.14): two alternatives, never combined:
  `pathtracer,dlss,tonemap` (DLSS Ray Reconstruction denoises, anti-aliases and upscales, and moves the reflections'
  history by the specular rays' lengths, `dlss.hitDistance`; the editor's default, `--no-dlss` or a GPU without it
  falls back) and `pathtracer,nrd,taa,tonemap` (NRD on the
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
- Exposure (docs/architecture.md §8.27; the editor runs `exposure` between the denoiser and `tonemap`): eye
  adaptation meters the output (the geometric mean of 10 - 90% of the lit pixels, `compensation` 0.5 for ACES;
  darker where the brighter half lies over `highlightStops` above it: shade with sunlit parts washed out)
  and follows it over time once the camera moves; a still camera takes it at once, so renders stay deterministic
  (`--set exposure.timeStep=S` makes a moving camera's too). Local exposure (a bilateral grid of log luminance)
  moves bright and dark regions towards middle grey. The report's `exposure` status has the metered
  `targetEv100` and the adapted `ev100` (read back a few frames late: render more frames than that); `view=1`
  shows the regions' smoothed luminance, `view=2` the local change. It stands aside in the white furnace and
  display debug views; compare against the camera's EV100 with `--set exposure.autoExposure=0 --set
  exposure.local=0`, and check images for halos at edges between sunlit and shaded regions.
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
