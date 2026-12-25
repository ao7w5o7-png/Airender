# Particles

How they work: [docs/architecture.md](../architecture.md) §8.44; what each field means: `air/renderer/Particles.h`.

## Scenes

| Scene | Shows |
|---|---|
| `particles` | a yard in the evening: a coal fire with smoke, steam, sparks that bounce, dust in the light |
| `particles_snow` | a million flakes around the camera, wherever it goes |
| `particles_blast` | an explosion every seven seconds: fire that turns into smoke, rubble with trails, dust, grit, sparks |
| `fog_fluid`, any with `--fluid` | gases that particles feed (§8.39) |
| `zorah`, any with `--leaves` | leaves as bodies with meshes (§8.28) |

## Judging a change

- Always with a camera that moves fast as well: `--camera-motion 0,0,0,-2.5,0,0,8 --output-frames 8` turns it by 2.5
  degrees a frame. What pops, crawls or trails shows only there.
- `--set particles.view=1` shows how many particles each pixel goes through (red: 128), `=2` how many its tiles hold and
  how many of them are looked at from the nodes.
- Times: `--profile --report FILE.json`, and the mean of the last fifty frames (`frames[].gpu.scopes`), not the last one
  alone. The passes are `Particles.*` and `Gas.*`. What decides the drawing is how many layers a pixel goes through,
  not how many particles there are: a hundred thousand puffs around the camera cost more than a million flakes.
  What they cost: the table in §8.44; the probe `particles` (`crew.json`) times the explosion against the integration
  branch. The form of a loop over a tile's splats changes its time by a factor of four: time every rewrite.
- A change of the drawing: the same frame before and after with `--set raytracing.hybrid=false`, whose frames repeat to
  the bit; the hybrid frame's differ a little from run to run.
- What costs too much is thinned out (§8.44, Crowds). To see whether that shows, compare a small picture (640 x 360) with
  the same one under `--set particles.tileSplats=16384`, which draws everything.

## Effect files

An effect is a JSON file of emitters and force fields (`air/renderer/ParticleFiles.h`). Keys are the field names of
`ParticleEmitter` and `ParticleForce` (`air/renderer/Particles.h`, which says what each means); what is left out keeps
its default. An unknown key is an error that names the nearest known one.

```json
{
  "emitters": [
    {"name": "flames", "shape": "disc", "extent": [0.2, 0, 0.2], "rate": 90, "lifetime": [0.5, 0.9],
     "buoyancy": 2.5, "look": "smoke", "opacityCurve": [[0, 0], [0.2, 1], [1, 0]],
     "emission": [[0, 1, 0.6, 0.2], [1, 0.4, 0.05, 0]], "emissionNits": 6000},
    {"name": "smoke", "parent": "flames", "rate": 1.5, "lifetime": [2, 3], "look": "smoke",
     "color": [0.25, 0.25, 0.27]},
    {"name": "coals", "bursts": [{"count": 30}], "lifetime": 0, "collide": true, "look": "mesh", "size": [0.6, 1.4],
     "meshes": [{"box": [0.03, 0.02, 0.025], "color": [0.03, 0.02, 0.02], "roughness": 0.95}]}
  ],
  "forces": [{"type": "vortex", "position": [0, 0.5, 0], "strength": 0.3}]
}
```

Smoke has two forms. As puffs (look `smoke`) it is cheap where it is wide or far, keeps its shape and needs no box.
As a gas its flow is simulated: `"gases": [{"name": "mist", "size": [8, 4, 8], "resolution": 96}]`, and an emitter of
the file with `"gas": "mist"`, `gasDensity`, `gasHeat` and `gasPush` feeds it and rides on it (look `gas` shows nothing
of its own). It fills its box and goes round what moves through it.

| Value | Written as |
|---|---|
| A range (`lifetime`, `size`, `speed`) | a number, or `[min, max]` |
| A curve over a particle's life | a number, or `[[at, value], ...]` |
| Colours (linear) | `[r, g, b]`, or `[[at, r, g, b], ...]` |
| Bursts | `[{"at": 1, "count": 40, "every": 2.5}]` |
| `parent`, `hitEmitter` | the name of an emitter of the file |
| Pictures of look `image` | `"image": "leaf.png"`, `"normalMap": "leaf_n.png"` beside the file (PNG, JPEG, TGA) |
| A body the file brings | `{"box": [x, y, z]}` (half sides), `{"sphere": r}` or `{"quad": [x, z]}`, with `color`, `roughness`, `metallic`, `image` |
| A material or mesh of the scene | its number (`material`; `{"mesh": 1, "material": 2}`), also for one half of a body: `{"mesh": 1, "color": [1, 0, 0]}`, `{"sphere": 0.1, "material": 2}` |

The file is UTF-8, the names of its pictures included. Numbers that a float cannot hold are errors, and so is whatever
the scene could not run with (`renderer::Validate`): the message says what, and the scene stays as it was.

An emitter with `around` follows the camera: `position` is its offset from it, which a place in the scene does not move,
only the effect's turn and scale. An emitter that another one's `hitEmitter` names, with `hits`, gives births where that
one's particles hit and no others: `rate`, `perMetre`, `bursts` or `parent` on it are errors. It has room for all of
these births; its `capacity` can only add to that.

## Into a scene

```
aircli render --scene cornell_box --particles campfire.json@0,0,0 --particles campfire.json@1,0,0,90,0.5
```

`--particles FILE[@X,Y,Z[,YAW[,SCALE]]]`, any number of times: at the scene's origin unless a place is given. The scale
grows lengths by it, and times and speeds by its square root, so that gravity stays what it is: a fire twice the size
flickers more slowly, with as many particles. `reference` leaves particles out.

## In the editor

Window > Particles (or `aireditor --focus Particles`): the scene's emitters with how many live
and every value of each, editable while they run; its force fields and gases as well. "Add effect" puts a file's effect
ahead of the camera, "Add gas" a box of gas with a source of smoke in it; each is listed with a button that takes it out
again. A file that changes on disk is loaded again; edits made here to that file's emitters give way to it, while what
others name of them (`parent`, `hitEmitter`, `gas`) stays, found by its name, or by its place where it has none. Values
the scene could not run with are refused, and the window says why. More bodies than the scene has room for make it anew,
which starts its particles over.

"Save particles" writes the scene's particles to one file, which may not be one of the effects added (it would be placed
on top of itself). Bodies and materials that files brought are written as those files had them, the scene's own by their
number. Emitters whose bodies lie in the scene (its leaves, `--leaves` and "Drop leaves") are not saved: they mean
nothing in another one. The window names what it left out.
