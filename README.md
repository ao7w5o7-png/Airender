# Airender

![A courtyard with a long pool under a glass vault, a domed palace behind it](docs/images/zorah.jpg)

Airender is a game engine made for AI workflows. Agents plan, program, model, light, test and review a game side by side,
each in its own role, and every step is a command that says `ok` or `FAIL` and why. People set the direction and judge
what only people can: whether it looks right and whether it is fun.

- **[A crew of agents](#a-crew-of-agents)**: a board, fourteen roles, a worktree for each agent, gates and reviews.
- **[Tests that agents can read](#tests-that-agents-can-read)**: a change is built, tested, measured and compared as a
  picture, without anybody looking at a screen.
- **[Art by harness](#art-by-harness)**: lighting, environments, models, scenes, textures, materials, animation and sound
  made in batches, by rules that are checked.
- **[A modern engine under it](#the-engine)**: ray-traced light, streamed worlds, a sea, weather, physics, audio, and game
  rules in scripts. C++20 on Direct3D 12.

This repository holds the engine and its tools. A game lives in a repository of its own and uses the engine as a kit.

## A crew of agents

`tools/crew` lets command-line agents of different vendors (Claude, Codex, Gemini) work as one team. They share no memory
and need not talk to each other: the state is an office of files, the work is Git branches, and one command, `crew`, is
the way to both.

| Role | Does |
|---|---|
| Director | Plans, writes the briefs, answers questions, passes on what a person decided |
| Design | Rules, levels and numbers, as data with a schema |
| Gameplay | The game's scripts and their tests |
| Engine, tools | The kernel; the harnesses, the build and the crew's own tools |
| Art: models, surfaces, animation, environment, lighting | Content in batches, by rulebooks |
| Audio | Sounds, the same way |
| QA | Tests, reproductions, long runs |
| Review | Judges deliveries and changes nothing |
| Integrator | Merges, keeps the integration branch green, publishes kits |

**One task, from plan to merge**

1. The director cuts the work into tasks. Each names its role, the files it may change, what it waits for, and criteria
   that a command, a reviewer or a person can check.
2. `crew next` gives an agent the next task of its role, on a branch in a worktree of its own. No two running tasks hold
   the same files, so many go on at once and still merge.
3. `crew deliver` hands the work in. The gate builds it, runs its tests, and measures frame time, memory and picture
   against the integration branch.
4. An agent that had no part in the work reviews it: logic, tests, performance, picture, memory, stability, contracts.
   What it finds goes back to the author.
5. What passed both is merged, and gated again on the merged tree.

`crew run` goes round this loop by itself for hours, within limits on time, sessions and tokens, until only a person's
word is missing.

**How the roles work together**

- A role hands on files that a check can prove: design a number with its schema, art an asset with its manifest, testing a
  play that fails. [Working by role](docs/roles.md) says what passes from whom to whom.
- Tasks wait for each other through `deps`, across repositories too: a game asks the engine for a mechanism, and gets it
  with the next kit.
- A brief pins the documents it rests on. When a decision or a contract changes, every agent it touches is told.
- Whoever meets a bug outside its task files it with its evidence (`crew propose`) and goes on with its own work.
- Builds share the machine's cores and renders queue for the GPU, so that sessions do not stand in each other's way.

```bash
python3 tools/air.py crew repo new mygame --path ../mygame   # a game's repository, with a small game to start from
python3 tools/air.py crew status                             # the board
python3 tools/air.py crew run                                # work until nothing moves without a person
```

A crew needs its office first: [the handbook](docs/crew/README.md#12-starting-and-adopting) says how to start one. A single
session needs none of it: every tool below works alone.

## Tests that agents can read

An agent learns with one command whether a change is right and, if not, what is wrong.

| It asks | It runs |
|---|---|
| Is my change right? | `air.py check`: format, layers, layout, build, and the tests that this change calls for |
| Does it still draw correctly? | The Null backend checks barriers, resources and parameters on any machine, without a GPU |
| Did the frame change? | Golden snapshots: the frame's graph and command stream as a text diff |
| Is the picture right? | `aircli compare` against the CPU's reference renderer: the error as a number, and a map of it |
| Does it flicker? | `aircli flicker` over a sequence of frames |
| What does it cost? | `aircli render --profile --report`, `crew probe`: pass times and memory against the integration branch |
| Do the game's rules hold? | `aircli script check`, `test`, `play`: types, unit tests, and plays |
| Why did it crash? | Crash dumps of the CPU and the GPU, written by themselves |

A play is a game's test as data: what is pressed, and what must come of it. It runs without a window and faster than real
time, and the same input gives the same game bit by bit. So a designer states an intent, and whoever breaks it later
hears of it.

## Art by harness

The harnesses make content the way code is made: from sources that can be read, by commands that can be run again, under
checks that do not depend on who made it. An agent writes a spec, builds the batch, reads what failed, mends the
builder and builds again. A person gets a review sheet and decides on taste.

![Trees in fog with the sun behind them](docs/images/fog.jpg)

*The trees are made by scripts from six photographs: the leaves are cut out, the branches grown, the meshes and their
textures built in Blender. Rules place the plants, from a seed.*

| Harness | An agent gives | It makes and checks |
|---|---|---|
| Lighting | A look in words, bound to a scene: sources, views, times of day | Sets sun, exposure and fog, renders every view, measures brightness, contrast and clipping |
| Environment | Hour and weather | Sun, exposure, fog, clouds and wind in physical ranges that fit together |
| Scene layout | What may stand in a cell, how dense, how far apart | Placements from a seed: bounds, spacing, scale, variety and budget |
| Models | Size, class and shape parameters | Meshes with their pivots, normals, levels of detail and triangle budgets |
| Textures | A surface and its variations | Complete tiling sets: base colour, normal, roughness |
| Materials | A surface's class | Physically based definitions: metalness, roughness and colour in range |
| Animation | A clip's class: idle, locomotion, action | Clips with even keys, closed loops, bone limits and root motion rules |
| Audio | An ambience or an effect | Sounds that keep their format, level and loop |

What makes them fit for production:

- **Batches.** A spec lists its items or draws hundreds from ranges and a seed. Only what changed is made again.
- **Rulebooks.** Budgets, scale, naming and physical ranges stand in one place for each kind. A game extends them; no asset
  has an exception.
- **Proof.** A manifest keeps the hash of every input and output and what was measured. The gate checks it, and a reviewer
  makes a sample again and compares.
- **Any builder.** A builder is a script: Blender in the background, a generator, a tool that turns photos into plants.
  The trees, water lilies and fallen leaves in these pictures were made that way. The generators that come with the
  harness are small examples of the contract; a game brings its own.

```bash
python3 tools/air.py content rules model                              # what a model must satisfy
python3 tools/air.py content build tools/content/examples/rocks.spec.json
python3 tools/air.py content sheet tools/content/examples/rocks.spec.json --capture
python3 tools/air.py lighting tools/lighting/examples/materials.json  # needs a Release build of aircli
```

More: [content harness](docs/content-harness.md), [lighting harness](docs/lighting-harness.md),
[Blender](docs/playbooks/blender.md) with a live link to the running editor.

## The engine

Frames of `aircli render` on an RTX 5070; [how they were made](#the-pictures) is below.

| | |
|---|---|
| ![A meadow with a birch in front of a wood](docs/images/landscape.jpg) | ![Oats and daisies in a meadow, seen from close by](docs/images/meadow.jpg) |
| **Landscape**: trees as clustered geometry, a meadow of rasterized grass | **Meadow**: the same scene from close by, oats and daisies among the grass |
| ![A plain of grass below a snowy mountain](docs/images/grassland.jpg) | ![A valley with trees in front of a hazy mountain](docs/images/woods.jpg) |
| **Grassland**: grass that goes on to the horizon, over streamed terrain | **Forest**: 12.4 million plants, their levels of detail chosen on the GPU and ray traced |
| ![Waves of an open sea](docs/images/sea.jpg) | ![Towering clouds in low sunlight](docs/images/clouds.jpg) |
| **Sea**: waves from a wind spectrum, out to the horizon | **Clouds**: ray marched, lit by a physical sky |
| ![A shop window with vases behind clear, green and orange glass](docs/images/glass.jpg) | ![The editor: scene settings, the viewport, render settings and the log](docs/images/editor.jpg) |
| **Glass**: tinted panes, path traced until converged | **Editor**: the running frame and everything that makes it |

**Light**
- A hybrid frame: rasterized first surface with virtual shadow maps, ray-traced global illumination and reflections.
- Many lights through a light tree and ReSTIR. Probe GI and screen-space reflections where rays are too dear.
- A path tracer with energy-conserving materials, on the GPU and on the CPU: the reference the real-time frame is judged by.
- DLSS Ray Reconstruction, or NRD with temporal upsampling; eye adaptation and local exposure.

**Materials**: rough metals and dielectrics, clear coats, subsurface scattering, foliage, glass, water and volumes.

**Worlds**
- Clustered geometry with streaming, for scenes larger than video memory: 1.6 billion triangles in the picture at the top.
- Terrain that keeps footprints; world cells with a render origin that follows the camera.
- Grass out to the horizon, forests of millions of plants that sway in the wind, fallen leaves.
- A sea from a wind spectrum, with coasts, wakes and floating bodies; rivers and brooks solved from their beds.
- Physical sky, volumetric clouds, fog with light shafts.
- Particles by the million on the GPU: smoke, fire, sparks, rain, snow, spray and debris, blown by the wind, and gases
  that flow.

**Physics**: rigid bodies, characters, cars, motorcycles, boats and aircraft. The same calls give the same bits on every
machine.

**Audio**: a mixer, WAV files and an output.

**Game rules in scripts**: Luau, type checked, tested without a window, and replaced while the game runs. A game compiles
nothing. Scripts call physics, characters, sounds, input and the scene, and spread heavy work over all cores.

**Under it**: a lock-free work-stealing task system, a render graph with automatic barriers, memory aliasing and async
compute, and a GPU memory allocator.

**The editor**: the running frame with its scene, weather, render settings, debug views, a GPU and CPU profiler, memory
and the log. Shaders and scripts reload while it runs.

## Quick start

To render: Windows 11, a GPU with ray tracing (the pictures here come from an RTX 5070), Visual Studio 2022
with C++, CMake 3.24 or newer and Python 3. The first build downloads its libraries into `.deps/`. Linux (GCC 13 or
Clang 18) builds the engine with the Null backend, which runs the tests without a GPU.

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

Work on the engine:

```bash
python3 tools/air.py test Clouds_             # the tests whose name holds this
python3 tools/air.py test --changed           # the tests that a change calls for
python3 tools/air.py check                    # before pushing
python3 tools/air.py new-feature my_effect    # a new technique: code, shader and test that build and run at once
```

## Where things are

| Directory | Contents |
|---|---|
| `src/core` | Task system, memory, logging, JSON, images and their comparison |
| `src/rhi`, `src/rdg` | Direct3D 12 and Null backends, GPU memory; the render graph |
| `src/renderer` | Scenes on the GPU, importers, streaming, terrain, vegetation, water, shadow maps; the interface of features |
| `src/features/*` | Rendering techniques as plugins, each with its shaders and tests |
| `src/scenes` | The scenes the tools and tests show the engine with; a game does not link them |
| `src/physics`, `src/audio`, `src/script` | Simulation, sound and the script machine, each on `src/core` alone |
| `src/gameplay`, `src/stage` | A game made of scripts, without a window; the same game on the screen |
| `apps/aireditor`, `apps/aircli` | The editor; the command line for renders, comparisons and scripts |
| `tools/air.py` | Every developer command, the harnesses and the crew included |
| `tools/crew`, `tools/content`, `tools/lighting`, `tools/blender` | The crew; the art harnesses; the Blender add-on and builders |
| `tests/` | Unit tests and golden snapshots |

A layer depends only on those below it, and features never on each other; `air.py layers` checks both.

## Documentation

| Document | What it answers |
|---|---|
| [Working by role](docs/roles.md) | Design, art, programming and testing, here and in a game |
| [The crew](docs/crew/README.md), [rules for agents](AGENTS.md) | How agents work together, and alone |
| [Content harness](docs/content-harness.md), [lighting harness](docs/lighting-harness.md) | Assets in batches; light by a brief, captures and measurements |
| [Scripts](docs/playbooks/scripting.md) | Writing, checking and testing a game's rules |
| [Playbooks](CLAUDE.md#playbooks-index) | How to iterate on a subsystem and judge it, from clouds to physics |
| [Architecture](docs/architecture.md) | How each system works, why, and the measurements that decided it |
| [Coding standards](docs/coding-standards.md), [repository layout](docs/repository-layout.md) | How code is written, and what goes where |

## State

Rendering runs on Direct3D 12 only; the Vulkan backend creates no device yet. DLSS needs an RTX GPU. Clustered
geometry (`zorah`) needs the preview Agility SDK, which the build downloads, Windows' Developer Mode and a driver that
supports it. What comes next is in the [architecture document](docs/architecture.md#13-next-steps).

## The pictures

The scenes are `zorah`, `landscape`, `grassland`, `woods`, `forest_fog`, `ocean`, `cumulus_golden` and `glass`. Rendered
as below at 1920 x 1160, cut to 1920 x 1080 (DLSS may write its settings over the bottom rows) and scaled down:

```bash
aircli render --backend d3d12 --shaders build/shaders --scene SCENE --width 1920 --height 1160 --render-scale 0.667 \
  --features raytracing,dlss,exposure,tonemap --set raytracing.accumulate=0 --set raytracing.hybrid=1 \
  --frames 120 --output out/SCENE.ppm
```

The meadow is `landscape` with `--camera 23.15,0.65,-20.84,22.549,0.685,-20.042,16.5`. `glass` averages 500 frames of the
path tracer at 1920 x 1080 instead: `--features raytracing,tonemap --set raytracing.accumulate=1 --frames 500`.

- `zorah` is the geometry of NVIDIA's RTX Kit sample, `woods` NVIDIA's forest content pack, both under the MIT license.
- `landscape` is Laubwerk's Landscape by Jan-Walter Schliep, Burak Kahraman and Timm Dapper
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), from the scenes of pbrt-v4. Its modelled meadow and its brook
  are replaced by the engine's.
- The plants of `forest_fog` and the lilies and leaves in `zorah` are made from photos on Wikimedia Commons; their authors
  and licenses are listed in [trees](tools/blender/trees/photos.json), [lilies](tools/blender/lilies/photos.json) and
  [leaves](tools/blender/leaves/photos.json).
- The other scenes are made in code.

## License

[MIT](LICENSE). Libraries and scene assets are downloaded, not part of this repository, and keep their own licenses.
