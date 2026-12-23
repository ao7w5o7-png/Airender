# Airender lighting harness

**Start with the intended read.** Describe what a viewer notices first, where the eye travels and what must remain visible in motion. Establish the light paths, test the picture from more than one position and keep the evidence with each decision.

| Layer | What to reuse | Where to change it |
| --- | --- | --- |
| Visual review | R1–R10, the questions to ask in every study | [English rulebook](../tools/lighting/rules.json) |
| Art direction | The requested mood, palette, source hierarchy, material response and optional time notes | [Vespers in the Mist](../tools/lighting/looks/vespers.json) or [Material study](../tools/lighting/looks/material-study.json) |
| Scene binding | Existing scene, source decisions, views, lighting states, measurements and local tolerances | [Arcade](../tools/lighting/examples/arcade.json) or [Materials](../tools/lighting/examples/materials.json) |
| Execution | Validate, plan, render, verify readback and measure | [Harness](../tools/lighting/harness.py) |

## The current look · Vespers in the Mist

A medieval interior above the streets of a fogbound city. The uneasy detail is an occupied place gone quiet. A sliver of reflected light on wood or metal leads towards a dark threshold. The near stonework frames the viewer. In the middle distance a broad shaft reveals the scale of the vault. Beyond it, the last arch almost disappears into the air.

Keep the illumination from upper and lower openings consistent with one exterior. Turn the light across the stone so that relief casts a shadow. Let small, existing flames bring out worn gold, deep fabric reds and warm wood against slate blue and muted green. Hold enough detail in the shade to distinguish a recess from a flat wall. Keep the edges of the beam soft where the source and air support it.

A stained pane can leave a faint motif on a quiet expanse of plaster. Where the same motif breaks up books, curtains or a silhouette, use plain transmitted light. Preserve the glass and the solid contact shadows. Decide separately whether the air carries any colour. Let the direction of the daylight change through the day while the interior retains its identity.

This direction belongs to one optional look. The complete [brief](../tools/lighting/looks/vespers.json) includes five time notes. The arcade adapts it to an existing open court with no practical lights or stained glass. Its four solar studies end at blue hour. The [second study](../tools/lighting/examples/materials.json) uses a ceiling panel, clear air and the authored materials.

## Reuse the process for a new direction

1. **Write the brief.** Name the feeling, the first thing the eye should find, and what the audience should discover later. Describe the depth, sources, transmission, air and finish in visual terms. Only include time notes if the change matters to the story.
2. **Walk the scene.** Identify the actual emitters, apertures, blockers and materials. Decide which parts of the brief the existing scene can support. Describe omissions in `adaptation`. Do not invent geometry or light paths to fulfil a reference.
3. **Set up a comparison.** Pick a hero view and an angle that could expose the trick. Specify what each region should reveal and select a diagnostic that could disprove the lighting choice. Keep all numeric targets with that scene.
4. **Revise one cause.** If a far landmark merges with the foreground, compare the same shot in clear air. When separation returns, test a change to the medium first. If the planes still merge, inspect light direction, blocking and surface response. Recheck every affected state before judging the result.

## Run a study

From the repository root, inspect the resolved plan without a GPU or image libraries.

```sh
python tools/air.py lighting tools/lighting/examples/arcade.json --plan
```

For capture, use a Windows D3D12 Release build of `aircli` with matching compiled shaders and Python with Pillow. The material study uses a built-in scene. The arcade requires the Sponza assets from `python tools/air.py fetch-scenes sponza` if they are missing.

```sh
python tools/air.py lighting tools/lighting/examples/materials.json
python tools/air.py lighting tools/lighting/examples/arcade.json --state midday --view approach --compare-air
python tools/air.py lighting tools/lighting/examples/arcade.json --compare-air
```

Use `--cli PATH` and `--shaders DIR` for a custom build. Use `--frames 8` for a quick framing test. Judge the final light with enough accumulated samples. The default output is a new timestamped folder under `out/lighting`. An explicit `--out DIR` must be new to prevent mixing runs.

The command prints the output folder. With `--compare-air`, compare each foggy shot with its matching `_clear.png` image, for example `midday_approach.png` and `midday_approach_clear.png`. The control keeps the same exposure, grade, sun and camera. It removes height fog and fog banks with `--fog off`. Independent scene volumes may still be present.

## Bind another scene

1. Copy a binding and choose a brief. Paths to the look and local `.glb` or `.gltf` files resolve relative to the binding. A built-in scene name also works. The runner only reads the scene.
2. Describe the source, receiver, solid shadow, transmission, air and reason for every relevant light path. Transmission can be `plain`, `pattern`, `tinted` or `pattern-and-tint`. Air can be `off`, `neutral` or `tinted`. These are art-review decisions. Implement any local changes with the scene's existing authoring controls.
3. Give each view a unique lowercase id and a camera `[eyeX, eyeY, eyeZ, targetX, targetY, targetZ, verticalFov]`. Use metres, Y up and degrees. Define optional image regions as `[left, top, right, bottom]` in 0–1 coordinates measured from the top left. A region measures a view and never chooses a lamp.
4. Set each state's EV100 once for all its cameras. Omit `sun` to preserve the authored lighting or supply `[elevation, azimuth]` in degrees and optional `aerosols` depth. Supply `fog` as `"off"` or `[extinctionPerMetre, baseHeightM, falloffM, albedo, anisotropy, noise]`. The adapter uses froxel fog and optional `multiple` for the higher-order scattering approximation. Optional `contrast` gives the local highlight and shadow contrast fractions. Omit it to bypass local exposure. Automatic exposure stays off.
5. Add checks only where the image has a defined purpose. Each names a rule, region, metric and a minimum or maximum. `against` measures an absolute difference between two regions. For R4 compare equivalent opening patches and explain legitimate differences. For R8 inspect the receiving surface and any specular peak. Thresholds belong to that binding.
6. Render a fresh set, inspect individual views, revise the contributing source and repeat. Record any unresolved issue, including views or platforms that were not tested. Recheck moving views separately when motion matters.

## Acceptance and limits

- **Renderer integrity.** A failed process, frame validation error, wrong scene, camera drift, parameter mismatch or incomplete sample count fails the run. The camera target is compared as a direction. When exposure processing is bypassed the planned EV is retained and the measured EV is null.
- **Pixel evidence.** Each region reports display-encoded Rec.709 luma on a 0–255 scale, its mean and P10/P50/P95/P99. `clipped` is the fraction of pixels with any channel at least 250. A flag requests inspection. A clean measurement does not grant art approval.
- **Visual decisions.** Apply [R1–R10](../tools/lighting/rules.json) to the captured images. Check what the artist wanted to preserve. Verify light paths, caster placement, contact shadows and the suitability of projected patterns in the actual scene. The harness does not infer geometry from pixels or create lights, colour filters, shadow masks, white balance or bloom. Look prose never sets renderer parameters.
- **Evidence.** `plan.json` keeps the resolved input, arguments and executable fingerprint. `study.json` adds per-shot readback, image hashes, metrics and flags. Each capture retains its lossless PNG, renderer JSON and log.

Run the independent tests with `python -m unittest discover -s tools/tests -p test_lighting.py`.
