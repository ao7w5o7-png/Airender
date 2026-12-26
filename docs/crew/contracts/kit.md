# Contract: the engine's kit

A kit is what the engine gives the repositories built on it: an immutable folder published from a build of
the integration branch (`crew kit publish`), named `<date>-<time>-<commit>`.

## What a kit holds

| Folder | Holds | Used by |
| --- | --- | --- |
| `bin/<app>/` | `aircli`, `aireditor` with the libraries they load | everyone who renders, checks or looks |
| `shaders/` | the compiled shaders those executables read (`--shaders`) | the same |
| `tools/` | `air.py` and the harnesses (`content`, `lighting`), the Blender add-on | content and design roles |
| `docs/playbooks/scripting.md` | the handbook for whoever writes a game's scripts | gameplay |
| `sdk/` | headers, libraries and a CMake package (planned: see below) | a game's code |
| `kit.json` | the commit it was built from, when, what it holds | the tools |

## What a game may rely on

- A kit never changes after it is published. `engine.lock.json` in a game names one; `crew kit pin engine`
  writes it. A kit a lock names is not pruned.
- Command lines of `aircli` and `air.py` that `CLAUDE.md`, the subsystems' playbooks (`docs/playbooks/`) and
  the harnesses' documents describe keep their meaning within a kit; across kits they change only with a
  decision in `docs/crew/decisions/`.
- Public headers are `src/*/include/**`. A change that breaks a caller is a `high` risk task that updates
  this contract in the same delivery, so that games pinned to older kits know what moving costs.

- What scripts call (`air.*`, `@air/*`: `aircli script types` writes it all down) is a public interface like the
  headers. So are the commands of `aircli script`, the format of a play and the fields of `Game.define`.

## Scripts (2026-12-24)

A game's rules can be scripts that the kit's `aircli` and `aireditor` run: a game made from the template compiles
nothing and needs no SDK ([playbook](../../playbooks/scripting.md)). An existing game in C++ goes on as it is.

New libraries, all optional: `air_script` (with `air_script_check` for tools), `air_gameplay` (with
`air_gameplay_tool`) and `air_stage`. A game that adds C++ functions for its scripts links them.

Added to `air/audio`: `Mixer::IsIdle`, `ReadWavInfo`, `ReadWav`, `Output::SetPaused`; to `air/physics`: `World::IsFull`,
`World::JumpCount`, and an error text from `World::CreateBody`; to `air/renderer`: `Camera::cuts`, `Instance::hidden`,
`Scene::PlaceMover`, `Scene::HideMover`, `GpuScene::moversMin` and `moversMax`, `VertexBounds`, `ParameterSet::Get`,
`FrameRunner::GetParameter`. Nothing was removed or moved.
`World::CreateBody` refuses a dynamic body whose mass is not between 1e-9 and 1e12 kg, and `MakeConvexHull` points in
one plane, as its comment always said. `World::SetShape` with `updateMass` changes the inertia too, and refuses what
`CreateBody` would.
`physics::Version()` is 3: the principal moments of lopsided bodies (hulls, compounds of turned parts) are found in 64
bits, small bodies (a marble, a coin) have their own, where they turned as slowly as balls of 1 m, and a mesh of
triangles below a square millimetre is solid, where it had holes or no shape at all (`LoadShape` takes none that an older
kit saved: cook them again). Replays recorded with 2 may not match where they have such bodies.
`renderer::Validate` refuses an instance that is squeezed flat, which ended the program when its scene was made; the
importers leave such parts out. `ClusterSceneMeshes` takes no movers, and does not ask `pick` about them. The first
instance of a figure takes the others and what it carries along, also when it is placed or hidden.
`script::MemorySource` cannot be copied since 2026-12-26: it guards its files, which may be changed at any time.

## Analytic coast migration (ENG-4)

Kits after ENG-4 require callers of `shader/CoastWaves.h` to supply
`air::coast::CoastParameters` as the first argument to `CoastRadius`, `CoastInland`, `CoastStrand`,
`CoastFront`, `CoastOffshore`, `CoastHeightFiltered` and `CoastHeight`. `CoastRamp` and `CoastBore`
are unchanged. The header remains usable directly from C++ without a renderer instance.

A caller owns its coastline and shelter geometry: initialize `SceneDesc::coast`, set `enabled` positive,
and pass that same struct to CPU queries, for example
`air::coast::CoastHeight(scene.coast, worldX, worldZ, time, wind)`. Empty parameters disable the analytic
model. `Scene::SetCoast` now supplies only time and weather strengths; calling it alone does not opt in.
For precise queries at large world offsets, obtain a local copy with
`air::coast::CoastParametersRelativeTo(scene.coast, originX, originY, originZ)` and subtract that same origin
from double-precision query coordinates before converting them to floats. This changes no scalar layout.
The spectral sea and terrain-derived shallows remain independent. Geometry, lightning regions,
waterspout motion, local metering and the optional ripple-wind reference are described in architecture
§8.36. The previous implicit values exist only in `tests/CoastFixture.h` for regression and migration
reference; applications must provide their own values. This is the companion repository's migration work.

The shared `CoastContourReach` helper bounds all five supplied harmonics; surface, surf, spray and wet-sand
broad phases derive their extents from it and their own blend support. No amplitude restriction is added.
`spoutRadius` bounds the complete integration cylinder; it does not scale an implicit legacy cone.
These bound corrections preserve the scalar layout and require no further caller arguments.

Rebuild against the new headers and matching shaders together: `SceneDesc` and the internal GPU coast
and ocean layouts changed. Older immutable kits and callers pinned to them retain their prior contract.

## Removed and changed on 2026-12-22

Nothing in the engine called these, so later kits do not have them:

| Gone | Instead |
| --- | --- |
| `Scene::SetTerrainSettings` | the `TerrainSettings` a `Scene` is constructed with |
| `CreateTextureWithData` | `CreateTextureWithSubresources`, or `UploadQueue` while loading |
| `ShaderExists` | `LoadShader`: its blob is empty when the shader is missing, which it logs |
| `WaterKindFromName` | the `WaterKind` values |
| `Ocean::ShortWaveRms`, `NeuralNetwork::ReadParameters` | nothing |
| `air/physics/vehicles/ProvingGround.h`, `RoadSetups.h` | they are fixtures of `tests/physics` now; a game keeps its own vehicles' set-ups |

A physics height field with one `surface` for all its cells is made of that surface; before, it behaved as concrete.
`physics::Version()` is 2: replays recorded with 1 on such ground no longer match.

## Terrain surf and floating bodies (ENG-7)

Existing callers keep their arguments and layouts. Rebuild the shared headers and shaders together. On terrain
the longest spectral band can now cross mean sea level on the beach. Use the instantaneous surface relative
to the bed to decide whether a point is wet. The run-up band extends at most 30 cm vertically onto the shore.
The GPU dynamics sample a depth-dependent current there. A fully mapped column with no water above the bed
gives no buoyancy. At a map edge, incomplete coverage blends the flow without turning the sea off.
On a visible water hit, surface foam can reach the sand while submerged scattering vanishes at contact.
A moving sea keeps testing resting leaves and balls for renewed immersion even when the wind is still.
Dry sleepers skip the normal substeps. Lost bodies stay inactive. Reserving ball slots without throwing a
ball does not by itself keep the simulation stepping.
Balls use the supplied unit water normal for immersion on sloping surfaces. A horizontal plane retains the
previous cap volume. The optional analytic coast keeps its parameter contract.

## Layouts changed on 2026-12-23 (forests)

`gpu::MaterialData` is 172 bytes (164 before: `plantCards`, `specularCut`), and `Material`, `SceneDesc`, `GpuScene` and
`Terrain` hold more (docs/architecture.md §8.42, §8.30 "Cover"). Rebuild against the new headers and matching shaders
together. Nothing was removed, and a scene that sets none of it looks as it did.

## Removed on 2026-12-23 (neural materials, radiance cache, shadows, linear algebra)

| Gone | Instead |
| --- | --- |
| `pathtracer.nrc*`, `PathTracer::UsesRadianceCache`, `debugView` 10 | ReSTIR GI, `pathtracer.hybridIndirect` |
| `pathtracer.coatModel` 0, `debugView` 14, `PathTracer::SetTaskSystem`, `NeuralCoat.h` | `coatModel` 2, the new default (1: the reference) |
| `pathtracer.subsurfaceModel` 0, `SubsurfaceFit.h` | `subsurfaceModel` 1, the default, or 2 |
| `air/renderer/Mlp.h`, `NeuralNetwork.h`, `shader/Mlp*` | nothing |
| `CommandList::ConvertMatrices`, `Device::GetMatrixSize`, `MatrixLayout`, `MatrixType`, `MatrixConversion`, `PackedMatrixSize`, `DeviceCaps::linearAlgebra`, shaders of Shader Model 6.10 (`cs_6_10`) | nothing |
| `DeviceDesc::experimentalShaderModels` | `DeviceDesc::clusteredGeometry` alone enables the preview features it needs |
| `pathtracer.neuralContactShadows`, `neuralMicroShadows`, `neuralAdaptiveShadows` | the hybrid's rays and filter; `hybridShadowRate`, `hybridSunRays` |
| `aircli mlp-check`, `coat-check`, `subsurface-fit` | nothing |

Setting a removed value is an error. `CoatModel`'s and `ReferenceSettings::coatModel`'s values are the parameter's (1, 2).
The path tracer's status names `layeredKernels` what was `neuralKernels`. `gpu::FrameData` is smaller: rebuild headers
and shaders together. The learned cloud light is unchanged.

## Water as a mirror image, and the GI's history by the denoiser (2026-12-23)

`PathTracerSettings::waterMirror` is a `u32` (it was a `bool`, off): `kWaterMirrorOff`, `kWaterMirrorAll` (what `true`
was, and the other waters with the sea) and `kWaterMirrorDenoised`, the new default: where the frame's denoiser takes
the surfaces' light by lobe (NRD), the water the camera sees from the air is drawn without a random choice and kept
out of the denoiser (docs/architecture.md §8.37). A denoiser of a game's own that reads `kDiffuseSignal` and
`kSpecularSignal` leaves pixels alone whose diffuse albedo guide has an alpha of -2.75: their light is in the colour
already. `pathtracer.waterMirror=0` keeps the old picture. `HybridIndirectSettings::reuseHistory` is automatic by
default (`kIndirectReuseHistoryAuto`, 0): 2 frames where such a denoiser runs, 8 as before elsewhere. `gpu::FrameData`
and the water's buffers changed: rebuild headers and shaders together. `SampleWaterMirror` (`WaterBsdf.h`) is gone: no
path draws between the mirror and the foam any more; `EvaluateWaterFacets` gives what the mirror returns.

## The hybrid's rays bounce once (2026-12-24)

`HybridIndirectSettings::oneBounce` (the struct's new last member, on; `pathtracer.indirectOneBounce`): the GI's and the
reflections' rays end at their first hit, and the world radiance cache's cells trace rays of their own for every bounce
after it, also in the cells that know their light, one for every eight hits (docs/architecture.md §8.35). `cacheOwnRays`
0, or `oneBounce` off, keeps the hits' continuations as they were. `gpu::IndirectFrame::flags` has two new bits: rebuild
headers and shaders together.

## The scene's headers, and the built-in scenes in a library of their own

`air/renderer/Scene.h` was taken apart, so that an edit compiles less again. It still includes what it held, but for the
forest's types; whoever includes less than `Scene` can name the narrow header instead:

| Header | Holds |
|---|---|
| `Camera.h` | `Camera`, `ExposureScale`, `AuxViewCamera`, `WorldPosition`, `FollowOrigin` |
| `SceneDesc.h` | `SceneDesc` and all it is made of, mesh and texture makers, `Validate`, bounds, the light tables |
| `GpuScene.h` | `GpuScene`, `SceneFramePasses` |
| `ClusterSettings.h` | `ClusterSettings`, `ClusterStats` and what follows from them |
| `Forest.h` | `Forest` and its types. Include it where `Scene.h` was enough before |
| `Scene.h` | `Scene`, and all of the above but `Forest.h` |

`RenderFeature.h` includes `GpuScene.h` and `Camera.h`: a feature that reads the description behind
(`context.scene.desc`) includes `SceneDesc.h` itself.

The built-in scenes moved out of `air_renderer` into `air_scenes`, namespace `air::scenes`:

| Was in `air::renderer` | Is in `air::scenes` |
|---|---|
| `Scene.h`: `MakeCornellBox`, `MakeFurnaceScene`, `MakeBuiltinScene`, `BuiltinSceneNames`, `IsTestScene` | `air/scenes/Scenes.h` |
| `SceneFiles.h`: `FileSceneNames`, `MakeFileScene`, `SceneNames`, `MakeScene` | `air/scenes/Scenes.h` |
| `SceneFiles.h`: `AddLilyPads`, `LoadLilyModels` | `air/scenes/LilyPads.h` |
| `World.h`: `PropWorldOptions`, `MakePropWorld` | `air/scenes/PropWorld.h` |

Importing models (`ImportModel`, `ImportClusteredModel`, `MakeModelScene`, `PlaceModel`) stays in `air_renderer`.
`CheckOcean` takes the scene whose sea it checks.

## Building a game on it

A game's CMake receives two cache paths from `crew configure`:

- `AIR_ENGINE_SDK`: the kit's `sdk/` folder. With it nothing of the engine compiles in the game's tree:
  `find_package(Airender CONFIG REQUIRED PATHS "${AIR_ENGINE_SDK}" NO_DEFAULT_PATH)`.
- `AIR_ENGINE_SOURCE`: for a kit without an SDK, the engine's source at the kit's commit (a shared checkout
  under the team folder that nobody changes). The game adds it with `add_subdirectory(... EXCLUDE_FROM_ALL)`
  and its build tree builds the engine libraries it links, once.

Today kits carry no `sdk/`: games build in the second way. Exporting the SDK is a task of
`docs/crew/backlog.json`. Built inside a game's tree, the engine offers:

- its libraries as targets: `air_core`, `air_rhi`, `air_rdg`, `air_renderer`, `air_builtin_features` and
  each `air_feature_<name>`, `air_physics`, `air_audio`, and `air_scenes` for a tool or a test that wants the engine's
  own scenes (a game leaves it out, and builds nothing of it); and with `-DAIR_WITH_UI=ON` the UI libraries
  without the editor (`air_imgui_core`, `air_imgui`, `air_webview2`), for a game that opens its own window;
- the helpers a game's target calls: `air_target_defaults`, `air_use_engine_allocator`,
  `air_target_d3d12_runtime`, `air_target_dlss_runtime`;
- `AIR_ENGINE_DIR`, the engine's source (the test framework is `tests/TestMain.cpp`, `TestFramework.h`
  and `TestHelpers.h` there; a program with that `main` runs all tests, those matching a substring, or `--exact NAME...`,
  and prints the names with `--list`), and `AIR_SHADER_OUTPUT_DIR`, where that tree compiles the engine's shaders.

`air_compile_shaders` and `air_add_feature` read more of the engine's own directory and are not callable
from a game's CMake yet: a game's own shaders and render features wait for the SDK.

## Terrain height codes at a coastline

`Terrain::Desc` gains a trailing `heightFocus` field, default zero. Existing linear heightfields keep
their values. Rebuild binary consumers with the matching headers and shaders. Retain the descriptor
with saved height codes. For older linear data set the new field to zero.

Procedural coasts can now use a finer vertical interval around the waterline. Use `Terrain::SampleHeight`
or `HeightAt` for metres. `Sample` and `Heights` expose storage codes. Callers that decoded a code by
multiplying by `heightStep` must first call `gpu::TerrainHeightValue(code, desc.heightFocus)` from
`shader/TerrainShared.h`. To encode, round `gpu::TerrainHeightCode((y - heightBase) / heightStep, heightFocus)`
and clamp to the 16-bit range. A nonzero focus is one plus the start of the fine interval in base
steps. The uppermost 3968 base steps use half the previous precision. The endpoints are unchanged.
The eight-argument `TerrainSamplePosition` takes linear integer samples. For encoded heights use the
overload with the raw code and a ninth argument, `heightFocus`, to preserve fractional steps.
Custom GPU readers can use `TerrainPageValue` to decode a sample from its page before interpolation.

## Sea coverage in real-time guides

The optional `slots::kSeaMotion` value is 1 when a four-channel `kMotionVectors` guide marks the
rough sea surface with w = -2 and a bed seen through it with w = -3. Check `kMotionDepth` before
reading the extra channels. The interval [-1, 0) remains reserved for the grazing mirror weight.
Consumers that only need motion in pixels still read xy. The diffuse albedo's RGB remains the
reflectance guide. Its alpha is 1 on ordinary surfaces, 0.5 for a refracted bed in this mode,
-1 minus foam coverage for the spatially resolved sea, -2.75 for water shown as a mirror image
(below) and -3 for the separate mirror layer.
The guide layouts and the two-channel motion input to ray reconstruction are unchanged.

## The built-in scene `pool` is gone (2026-12-24)

`scenes::MakeBuiltinScene("pool")` finds none. `still_sea` has water a camera can dive into; a scene of one's own gets
clear water from `MakeWaterMaterial(name, MakeWaterMedium(WaterKind::Clear))`.

## The feature `probe_gi` is called `probegi` (2026-12-24)

Its name in a feature list, its settings (`probegi.view`, ...), its CMake target (`air_feature_probegi`) and its shader
folder follow. The old name finds nothing. Pass and resource names (`ProbeGi.*`) are unchanged.

## What grows on a scene's ground

`SceneDesc::groundCover` (`renderer/GroundCover.h`) says what grass a scene grows and which plants stand in it, wherever
a material lets it (`Material::grass`). A scene that leaves it alone keeps the grass it had.
`pt::GrassSettings::density`, `height` and `width` (`pathtracer.grassDensity`, `grassHeight`, `grassWidth`) are 0 now:
the scene's own. Set above 0 they hold as before. `radius` reaches 250 m instead of 45 by default, at most 800; the
ground beyond is shaded as the sward. `plants` (`pathtracer.grassPlants`) leaves the plants out.
`Scene::SetGroundPressers` takes capsules that press the plants down, for what a game moves itself; the limbs of the
scene's figures and the dynamics' bodies need no call. They hold until they are set again and keep their places in the
world when the render origin moves. `GpuScene::serial` tells one scene of the process from every other: whoever keeps
something for a scene over frames compares it, not `GpuScene::desc`, whose address the next scene may have. No two
scenes share a `GpuScene::version` either.

HLSL callers of `TerrainVirtualTexture` (`shader/TerrainSample.hlsli`) pass a last argument, `out float grass`: the
grass layer's share of the ground there. The virtual texture's third normal channel holds it where it held an occlusion
that nothing read. It is baked at run time: rebuilding the shaders is enough.

## Running water, swaying plants and other makers' plants

New, nothing to change in a caller:

- `renderer/River.h` solves the flow of a river from its bed and adds it to a scene (`AddRiver`); `renderer/FlowMap.h`,
  `Material::flow` and `SceneDesc::flows` give any water material a current. `Material::flow` is `kNoFlow` by default.
- `ClusterInstance::sway` (`PlantSway`, `PlantGive`) lets a clustered plant move in the wind; all instances of one plant
  need the same foot in the world.
- `ClusterImportOptions::leafCards` gives the cut out parts of a file that marks none the levels of leaf cards, and
  `maxTextureSize` bounds its textures (1024, as before).

Changed:

- Both glTF imports read `EXT_mesh_gpu_instancing` (an instance a place, where they made one), the factor of
  `KHR_materials_specular` and `KHR_materials_diffuse_transmission`; a clear coat over a dielectric of specular factor 0
  becomes a plain dielectric of the coat's roughness instead of a coat. A model without these extensions comes out as
  before, but for the colours under its cut-outs:
- The texels a cut-out or blended texture hides take the colour of the opaque ones around them, in every imported file
  (`FillUnderCutout`): the black that many files keep there no longer darkens the edges of leaves in the distance.
- Thin leaves let the sky's and the bounced light through as well as the sun's (`Material::translucency`): what lies in
  their shade is lighter than it was.
- `kRayMaskStatic` has a bit more, `kInstanceMaskSways`: the mask of clustered instances whose `PlantSway::Moves()`. A
  ray with `kInstanceMaskStatic` alone, or with it and `kInstanceMaskFoliage`, passes them by. An instance that is
  foliage as well keeps `kInstanceMaskFoliage`.
- Leaf cards of more than two triangles are thinned level by level before they are paired (`LeafLevelsVersion`). The
  caches that hold such cards are built again at their first load; those of plain quads and of all other files stay
  valid.
- `MaterialData` has 176 bytes (`flow` at its end): rebuild the shaders with the headers.
- `GrassSettings::rasterLight` (`pathtracer.grassRasterLight`, on): in the hybrid frame the raster grass is lit by shadow
  maps and the world radiance cache; off, by the frame's rays as before.
- The motion guide's w (`slots::kMotionDepth`) can be 2: thin geometry whose depth tells no occlusion (blades, leaves that
  sway), moving or not. Who tests `w > 0` for an object that moves by itself takes 0 < w < 1.5 now.
  `slots::kThinMotion` is 1 in frames that may hold such geometry.
- Passes of the raster frame are named after what they do: `PathTracer.Raster*` and `PathTracer.Visibility*` are
  `Raster.*`, `PathTracer.VirtualShadow*` are `VirtualShadow.*`, `PathTracer.SunShadows` is `ShadowCascades.Render`. Who
  reads timings by name takes the new ones.
- `GpuScene::castersVersion` and `GpuScene::posedInstances` tell a renderer when what casts moved, and how far a figure's
  parts reach as they are posed.
- `Validate` refuses a scene with a mesh that has a vertex over 100,000 km from its origin, or none at all (not a
  number): such a one is not seen, and makes every ray near its mesh many times as long.
- `RasterSettings::sunShadowMaps` (`pathtracer.rasterShadows`, on) holds for the hybrid frame too: its first surfaces take
  the sun's shadows from virtual shadow maps, whose edges are filtered, not traced, and into which characters and balls
  cast, blown leaves not. Off: rays, as before. `virtualShadowCutTolerance` is 24 texels, not 6.
- The shaders' shared shading code is in `air/renderer/shader/`: `Integrator.hlsli`, `Bsdf.hlsli`, `Camera.hlsli`, `Cutout.hlsli`,
  `PathTracerShared.h` (the frame's data), `Sampling.hlsli`, `SceneAccess.hlsli`, `SkinnedMotion.hlsli` and what they
  include. It changes with the renderer: no contract, as the feature's own shaders were none.
- `air/features/pathtracer/VirtualShadows.h` is `air/renderer/VirtualShadows.h`, its names in `air::pt` as before; the
  passes are `air/renderer/VirtualShadowMaps.h`, with `VirtualShadowSettings` (`RasterSettings::VirtualShadows()` makes
  them of the feature's). `RasterSettings` and the parameters are the same.
- `CloudMarchSettings`, `FogSettings`, `VolumeMarchSettings` and their constants are in
  `air/renderer/AtmosphereSettings.h`, which `PathTracer.h` includes, their names in `air::pt` as before; the passes are
  `air/renderer/CloudMarcher.h`, `FroxelFog.h` and `VolumeMarcher.h`.
- `RasterSettings` is in `air/renderer/RasterSettings.h`, which `PathTracer.h` includes, and
  `air/features/pathtracer/RasterMeshlets.h` is `air/renderer/RasterMeshlets.h`, their names in `air::pt` as before; the
  passes are `air/renderer/PrimaryRaster.h`. So is `GrassSettings`: `air/renderer/GrassSettings.h`, `Grass.h`.
- The feature `pathtracer` is `raytracing`: `air/features/pathtracer/` is `air/features/raytracing/`, `PathTracer.h` there is
  `Raytracer.h`, `pt::PathTracer` and `pt::PathTracerSettings` are `pt::Raytracer` and `pt::RaytracerSettings`, the library is
  `air_feature_raytracing`, the shaders' folder `shaders/raytracing`, and `air/renderer/shader/PathTracerShared.h` is
  `RaytracerShared.h`. `--features pathtracer`, `--set pathtracer.*` and `FrameRunner::FindFeature` and
  the scripts' `setParameter` take the old name too (`renderer::CurrentFeatureName`, `CurrentSettingName`); reports say `raytracing`, and who reads them by name takes the new one.
- Passes and resources are named after what they do: `PathTracer.Hybrid*` are `Hybrid.*`, `PathTracer.Indirect.*` `Indirect.*`,
  `PathTracer.ReSTIR*` `ReSTIR*`, `PathTracer.Water*` and `MirrorSea*` `Water.*`, `PathTracer.Fog*` `Fog.*` (`PathTracer.Fog`
  itself `Fog.Light`), `PathTracer.GlassLayer` `Glass.Layer`, `PathTracer.CoastComposite` `Coast.Composite`,
  `PathTracer.DirectLight` `Hybrid.SurfaceLight`, and the frame's own (`PathTracer.Resolve`, the guides, the signals)
  `Frame.*`. `PathTracer.Trace*`, `WaterBranch*`, `Aux*` stay.
- The sea is in the scene's TLAS only in frames in which a feature consumes `slots::kSeaRays`: a feature whose rays must
  meet it lists the slot in `ConsumedSlots()`, or finds it in its waves' fields where `slots::kSeaInstance` is published
  (`SceneAccess.hlsli` does, once the shader has called `SetSea`). `InstanceData` and `FrameData` readers: `FrameData` has
  grown by `seaInstance`, `seaLevel` and `seaReach`. `Integrator.hlsli` and `WaterScene.hlsli` load a hit's triangle by
  the hook `LoadHitTriangle`, and `Integrator.hlsli` asks `WavesHideSun` for the sun on water; `SceneAccess.hlsli` defines
  both.

## Fallen leaves are particles (2026-12-24)

`Dynamics` holds the wind, the balls and the walker only. Its `firstLeaf`, `leafCount`, `dropped`, `reach` and
`leafDensity` are `firstInstance`, `instanceCount`, `dropped`, `reach` and `bodyDensity` of the emitter named `leaves`
in `SceneDesc::particles` (`ParticleLook::Mesh`, `ParticleBody::Plate`); `FindLeaves(desc)` finds it, null without
leaves. `ScatterLeaves`, `PlaceLeaves` and `AddLeafKinds` are called as before and add to it. `Dynamics::Any()` no
longer says whether a scene has leaves: `SceneDesc::HasBodies()` does.

- `Scene::ReadLeaves()` is `Scene::ReadBodies(emitter)`, of any emitter with meshes; `gpu::LeafState` is
  `gpu::BodyState` (`shader/BodyShared.h`), `gpu::kLeafPlace` is `gpu::kBodyPlace`, `gpu::kLeafShapeShift` is
  `gpu::kBodyShapeShift`.
- `DynamicsStats::leaves`, `awakeLeaves`, `airborneLeaves`, `movedLeaves` and `fastestLeaf` are the emitter's
  `instanceCount` and `ParticleStats::awakeBodies`, `airborneBodies`, `movedBodies` and `fastestBody`, which count
  every body with a mesh.
- `shader/DynamicsStep.hlsli` holds the balls' and the feet's steps; the leaf's is in `shader/LeafStep.hlsli`, for which
  the including code defines two more functions before it: `void BodyForces(float3 p, inout float3 air, inout float3
  push)`, what force fields add at p, and `float4 BodyFlow(float3 p)`, the flow of a gas at p and how much of it is
  there (without either: leave `air` and `push` alone, return zeros). `DynamicsTrace` has to set `t` where it finds
  nothing too: to `tMax`, or to how far it could look.
- `gpu::LeafShape` is in `shader/BodyShared.h`, no longer in `shader/DynamicsShared.h`.
- Gone from `shader/DynamicsShared.h`: `DynamicsCounters` (what the bodies' step counts is `gpu::BodyCounters`, and
  `ParticleStats` on the CPU); of `DynamicsFrame` the fields `leaves`, `shapes`, `counters`, `firstLeaf`, `leafCount`
  and `leafDensity`; of `DynamicsShiftConstants` `leaves`, `firstLeaf` and `leafCount`. Both structs have other sizes:
  rebuild headers and shaders together.
- `Scene::SetParticles` takes emitters with meshes only where the scene was made with the same ones, for as many bodies
  or more (`Scene::TakesParticles`): their instances are made with the scene. An emitter that may need more later is
  given its `capacity` from the start.
- `Scene::Desc()` of a scene with such emitters has the instances it appended for them (`SceneDesc::firstBody`,
  `bodyCount`); a scene made from that description appends them anew in their place.

## Particles belong to the scene (2026-12-24)

| Gone | Instead |
| --- | --- |
| `GpuParticles.h`: `MakeGpuParticles(source)`, `ParticleBatch::Add` every frame | `SceneDesc::particles` (`Particles.h`): emitters the scene keeps, simulated on the GPU; `Scene::PlaceEmitter` moves one, `Scene::EmitParticles` asks for a burst somewhere (a splash, an impact), `Scene::SetParticles` changes them |
| `shader/GpuParticleShared.h`: `gpu::ParticleEmitter`, a source over an interval | `renderer::ParticleEmitter`: `rate`, `perMetre`, `bursts`; drops that tear are the look `Spray` |
| a feature registered in `Post` by the application | the feature `particles` of the chain: `raytracing,dlss,particles,exposure,tonemap` |

Effects can also be files (`ParticleFiles.h`, `AddParticleFile`; `docs/playbooks/particles.md`). New slots:
`slots::kParticleStates` and `kParticleCurves`; `kFogVolume` with `kFogSlices`, `kFogNear`, `kFogFar`, `kFogWidth`,
`kFogHeight`; `kSunShadowAtlas` with `kSunShadowState`, `kSunShadowData`, `kSunShadowDataOffset` (the hybrid frame's sun
shadow maps, for what has no surface: `shader/VirtualShadowBall.hlsli`); `kCloudShadowMap` and `kCloudSkyMap` with
`kCloudData`, `kCloudDataOffset` (the real-time clouds': `shader/CloudMaps.hlsli`).

## Fluids are the particles' gas volumes (2026-12-24)

| Gone | Instead |
| --- | --- |
| `Fog::fluids`, `Fluid` | `SceneDesc::particles.gases`, `ParticleGas` (`Particles.h`): the same fields and a name |
| `Fluid::sources`, `FluidSource` | emitters that name the gas (`ParticleEmitter::gas`, `gasDensity`, `gasHeat`, `gasPush`); `MakeGasSource(gas, index, position, radius, rate, heat, velocity)` makes one that does what a source did |
| `Scene::GetFluidStats`, `FluidStats` | `Scene::GetParticleStats().gases` |
| `FluidCells`, `FogMediaFluids(fog)` | `ParticleGasCells`, `FogMediaGases(fog, gases)` |
| `MakeFogMedia(fog, x, y, z, fluids)` | `MakeFogMedia(fog, gases, x, y, z)`; no gases: `{}` |
| `GpuScene::fluidVersion` | `GpuScene::gasVersion` |
| `shader/FluidShared.h` | `shader/ParticleGasShared.h`, `shader/ParticleGasFeed.hlsli` |
| the report's `fluids` (`aircli render`) | its `particles.gases` |

`Fog::Any()` no longer knows of gases (`GpuScene::fog` lists every medium the fog shows). A gas is changed with
`Scene::SetParticles`, not `SetFog`. `gpu::ParticleGasData` holds more: rebuild headers and shaders together.

## What moves has one TLAS mask, panes that move their own (2026-12-25)

| Gone | Instead |
| --- | --- |
| `gpu::kInstanceMaskLeaf`, `gpu::kInstanceMaskBall` | `gpu::kInstanceMaskLoose`, of all that moves: no ray told them apart |

`gpu::kInstanceMaskPane` stays for rays that look for panes or leave them out, but has two bits now, and is in
`shader/SceneShared.h` with the others (`shader/GlassShared.h` includes it): an instance wears `kInstanceMaskStillPane`
or, one that moves, `kInstanceMaskLoosePane`. `kRayMaskStatic` has a bit more, the first of the two: a ray that looks for
what stands still meets windows with it alone. With `kInstanceMaskPane` besides it would meet every splinter of glass in
the air. 0x04 is one of those bits: rebuild shaders that name masks by their numbers.

## Pipelines on disk and by tasks (2026-12-25)

- The pipelines a driver has compiled are one file each in a folder per driver, under `%LOCALAPPDATA%/Airender/PSO` or
  `AIR_PSO_CACHE_DIR`. The one `.airpso` file of older kits is not read, and goes with the files used longest ago.
- `ComputePipelineDesc`, `GraphicsPipelineDesc` and `RayTracingPipelineDesc` gain a trailing `async`, false by default:
  a task creates the pipeline and the handle comes at once. `rhi::Device` gains `IsPipelineRefused`, `WaitForPipeline`
  (one), `WaitForPipelines` and `GetPendingPipelineCount`, `DeviceDesc` at its end the Null device's `refusedPipeline`.
  Nothing changes for who leaves them.
- `LazyComputePipeline` and `LazyGraphicsPipeline` (`renderer/ShaderLoader.h`) create that way, so `Get()` returns a
  handle also for a pipeline that the driver then refuses. Who took `Get().IsValid()` for its answer calls `Create()`,
  or `renderer::CreatePipelines` for several: always before the GPU itself acts on what they write (TLAS instances,
  vertices of a BLAS, indirect arguments).
- `SceneFramePasses` gains `AskForPipelines` and `WaitForPipelines`, which do nothing unless overridden, `PrimaryRaster`
  and `VirtualShadowMaps` a `Create`.
