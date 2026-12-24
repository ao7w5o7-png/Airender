# Contract: the engine's kit

A kit is what the engine gives the repositories built on it: an immutable folder published from a build of
the integration branch (`crew kit publish`), named `<date>-<time>-<commit>`.

## What a kit holds

| Folder | Holds | Used by |
| --- | --- | --- |
| `bin/<app>/` | `aircli`, `aireditor` with the libraries they load | everyone who renders, checks or looks |
| `shaders/` | the compiled shaders those executables read (`--shaders`) | the same |
| `tools/` | `air.py` and the harnesses (`content`, `lighting`), the Blender add-on | content and design roles |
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
