# Airender

![A courtyard with a long pool under a glass vault, a domed palace behind it](docs/images/zorah.jpg)

Airender is an engine for large games, built around ray tracing: the real-time frame rasterizes its direct light
and traces its global illumination and reflections, and the engine's own path tracer is the reference it is judged by. Around it stand streamed worlds, a sea, weather, physics and audio. It is
written in C++20 on Direct3D 12, and made so that an AI agent can write code for it, run it, measure it and debug it
from the command line, without looking at a screen.

This repository holds the engine and its tools. A game lives in a repository of its own and uses the engine as a kit.

## Gallery

Frames of `aircli render` on an RTX 5070; [how they were made](#the-pictures) is below.

| | |
|---|---|
| ![A valley with trees in front of a hazy mountain](docs/images/woods.jpg) | ![Towering clouds in low sunlight](docs/images/clouds.jpg) |
| **Forest**: 12.4 million plants, their levels of detail chosen on the GPU and ray traced | **Clouds**: ray marched, lit by a physical sky |
| ![Trees in fog with the sun behind them](docs/images/fog.jpg) | ![Waves of an open sea](docs/images/sea.jpg) |
| **Fog**: light shafts through the leaves of trees made from photos | **Sea**: waves from a wind spectrum, out to the horizon |
| ![A shop window with vases behind clear, green and orange glass](docs/images/glass.jpg) | ![Green ridges below a snowy summit](docs/images/terrain.jpg) |
| **Glass**: tinted panes, path traced until converged | **Terrain**: procedural mountains, streamed around the camera |

The editor shows the same frame with everything that makes it: scene, weather, render settings, debug views, a GPU and
CPU profiler, memory and the log. Shaders reload while it runs.

![The editor: scene settings, the viewport, render settings and the log](docs/images/editor.jpg)

## What is in it

**Rendering**
- A path tracer with energy-conserving materials: rough metals and dielectrics, clear coats, subsurface scattering,
  water, glass and volumes ([§8](docs/architecture.md#8-ray-tracing-the-hybrid-frame-and-the-path-tracer-physically-based-energy-conserving)).
- Many lights in real time through a light tree and ReSTIR, for direct and indirect light.
- A hybrid frame: rasterized first surface and virtual shadow maps, ray-traced global illumination and reflections.
  Probe GI and screen-space reflections do without ray tracing for the indirect light.
- DLSS Ray Reconstruction, or NRD with temporal upsampling; eye adaptation and local exposure.

**Worlds**
- Clustered geometry with streaming, for scenes larger than video memory: 1.6 billion unique triangles in the picture
  at the top.
- Terrain that keeps footprints, vegetation placed by rules, world cells with a render origin that follows the camera.
- Physical sky, volumetric clouds, fog, smoke from OpenVDB grids, a sea with coasts, wakes and floating bodies, wind
  that moves plants and fallen leaves.

**Simulation and sound**, both without the renderer
- Physics: rigid bodies, characters, cars, motorcycles, boats and aircraft. The same calls give the same bits on every
  machine.
- Audio: a mixer, WAV files and an output.

**Game rules in scripts**
- A game's rules are Luau: type checked, tested without a window, replaced while the game runs. They call physics,
  characters, sounds, input and the scene; heavy work spreads over all cores ([§11](docs/architecture.md#11-scripts)).

**Under it**
- A lock-free work-stealing task system, a render graph with automatic barriers, memory aliasing and async compute,
  and a GPU memory allocator.

## How it is built

```mermaid
flowchart TD
    apps["<b>apps</b><br/>aireditor · aircli"] --> features["<b>features</b><br/>raytracing · probegi · ssr · dlss · nrd · taa · exposure · tonemap ..."]
    apps --> scenes["<b>scenes</b><br/>built-in test scenes"]
    features --> renderer["<b>renderer</b><br/>scene · streaming · feature registry · frame runner"]
    scenes --> renderer
    renderer --> rdg["<b>rdg</b><br/>render graph"]
    rdg --> rhi["<b>rhi</b><br/>Direct3D 12 · Null"]
    rhi --> core["<b>core</b><br/>tasks · memory · files · images"]
    physics["<b>physics</b>"] --> core
    audio["<b>audio</b>"] --> core
    script["<b>script</b><br/>Luau machine"] --> core
    gameplay["<b>gameplay</b><br/>a scripted game, headless"] --> physics
    gameplay --> audio
    gameplay --> script
    stage["<b>stage</b><br/>the same game on the screen"] --> gameplay
    stage --> renderer
    apps --> stage
```

A layer depends only on those below it, and features never on each other; `air.py layers` checks both.

| Directory | Contents |
|---|---|
| `src/core` | Task system, handle pool, logging, JSON, process runner, image files and their comparison |
| `src/rhi` | Device interface, GPU memory allocator, Direct3D 12 (DXR) and Null backends; Vulkan is a stub |
| `src/rdg` | Render graph: culling, automatic barriers, transient memory aliasing, parallel recording |
| `src/renderer` | Scene description and GPU scene, importers, streaming, terrain, vegetation, the sea; the feature interface |
| `src/features/*` | Rendering techniques as plugins, each with its shaders and tests |
| `src/scenes` | The scenes the tools and tests show the engine with; a game does not link them |
| `src/physics`, `src/audio` | Simulation and sound, on `src/core` alone |
| `src/script` | The script machine, the binding of C++ functions, the type checker, the library `@air`, on `src/core` alone |
| `src/gameplay`, `src/stage` | A game made of scripts: its steps and what it may call; the same game in the renderer |
| `apps/aireditor` | Editor: viewport, scene and render settings, debug views, GPU and CPU profiler, memory |
| `apps/aircli` | Command line: render, CPU reference, image comparison, flicker, scripts (check, test, play), JSON reports |
| `tools/air.py` | Developer commands: build, test, check, format, new features, scene downloads |
| `tests/` | Unit tests and golden snapshots |

## Quick start

To render: Windows 11, a GPU with ray tracing (the pictures here come from an RTX 5070), Visual Studio 2022
with C++, CMake 3.24 or newer and Python 3. The first build downloads its libraries into `.deps/`. Linux (GCC 13 or
Clang 18) builds the engine with the Null backend, which runs every test without a GPU.

```bash
python3 tools/air.py build --preset release aireditor aircli
build/apps/aireditor/Release/aireditor.exe --scene cornell_box     # start it in the repository's folder
```

In the viewport, WASD and QE move, the right mouse button looks around, the wheel sets the speed and F12 saves a
screenshot. Scenes made from downloaded models need their files first: `python3 tools/air.py fetch-scenes sponza`.

Render without a window, and measure the result against the CPU's reference:

```bash
aircli=build/apps/aircli/Release/aircli.exe
size="--width 640 --height 360"
$aircli render --backend d3d12 --shaders build/shaders --scene cornell_box $size --frames 300 --output out/gpu.pfm
$aircli reference --scene cornell_box $size --spp 512 --output out/ref.pfm
$aircli compare out/ref.pfm out/gpu.pfm --max-rmse 0.01 --max-differing 1 --diff out/diff.ppm
```

## Working on it

```bash
python3 tools/air.py test Clouds_             # the tests whose name holds this
python3 tools/air.py check                    # before pushing: format, layers, layout, build, the tests of what changed
python3 tools/air.py new-feature my_effect    # a new technique: code, shader and test that build and run at once
```

Every command says `ok` or `FAIL` and why, in text or JSON, so that an agent can work through the loop alone:

- The Null backend validates barriers, resource use and parameters on any machine.
- Golden snapshots turn a changed frame graph or command stream into a text diff.
- `aircli compare` and `aircli flicker` put numbers on a picture and on a sequence.

## Documentation

| Document | What it answers |
|---|---|
| [Architecture](docs/architecture.md) | How each system works, why, and the measurements that decided it |
| [Playbooks](CLAUDE.md#playbooks-index) | How to iterate on a subsystem and judge it, from clouds to physics |
| [Working by role](docs/roles.md) | Design, art, programming and testing, here and in a game |
| [Coding standards](docs/coding-standards.md) | How code is written |
| [Repository layout](docs/repository-layout.md) | What goes where |
| [Lighting harness](docs/lighting-harness.md) | Art direction, matched captures and image measurements |
| [Content harness](docs/content-harness.md) | Assets made and checked in batches, by rules |
| [Rules for agents](AGENTS.md), [the crew](docs/crew/README.md) | How AI agents work here, alone and together |

## State

Rendering runs on Direct3D 12 only; the Vulkan backend creates no device yet. DLSS needs an RTX GPU. Clustered
geometry (`zorah`) needs the preview Agility SDK, which the build downloads, Windows' Developer Mode and a driver that
supports it. What comes next is in the [architecture document](docs/architecture.md#11-next-steps).

## The pictures

The scenes are `zorah`, `woods`, `cumulus_golden`, `forest_fog`, `ocean`, `glass` and `terrain_vista`. Rendered as
below at 1920 x 1160 for 90 to 160 frames, cut to 1920 x 1080 (DLSS may write its settings over the bottom rows) and
scaled down:

```bash
aircli render --backend d3d12 --shaders build/shaders --scene SCENE --width 1920 --height 1160 --render-scale 0.667 \
  --features raytracing,dlss,exposure,tonemap --set raytracing.accumulate=0 --set raytracing.hybridIndirect=1 \
  --frames 120 --output out/SCENE.ppm
```

`glass` instead averages 500 frames of the path tracer at 1920 x 1080: `--features raytracing,tonemap --set
raytracing.accumulate=1 --frames 500`.

`zorah` is the geometry of NVIDIA's RTX Kit sample and `woods` NVIDIA's forest content pack, both under the MIT
license. The plants of `forest_fog` and the lilies and leaves in `zorah` are made from photos on Wikimedia Commons;
their authors and licenses are listed in [trees](tools/blender/trees/photos.json),
[lilies](tools/blender/lilies/photos.json) and [leaves](tools/blender/leaves/photos.json). The other scenes are made
in code.

## License

[MIT](LICENSE). Libraries and scene assets are downloaded, not part of this repository, and keep their own licenses.
