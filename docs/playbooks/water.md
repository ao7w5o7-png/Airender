# Water

- Water (docs/architecture.md §8.37, test scene `still_sea`; Zorah's ponds): a surface wound towards the air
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
  keeps them whole): judge it on clear water from above and under water by the water pixels' mean of 512 real-time
  frames against the reference, the white furnace's over 2000 frames (the cache's light converges over hundreds), each
  of the first 16 frames after a start against the converged mean (within a few percent: the walks go on past cells the
  cache has not learned), a moving camera's frames against the kernel's whole paths on the same path and its held end
  against a still camera at its `finalCamera` (`--camera-motion`, also after a still start), and Trace + WaterBranch +
  WaterRefract with `--profile`. Under NRD the water seen from the air is a mirror image without a random choice, which
  the denoiser leaves alone (`pathtracer.waterMirror`, §8.37; 0 the paths, 1 in every real-time frame). Judge it through
  `pathtracer,nrd,taa,exposure,tonemap` on every kind of water (`still_sea`, `ocean`, Zorah's ponds; `coast`
  keeps its own resolve) by the last frames of a still camera (pixels far from the median of their 3 x 3, and the change
  from frame to frame), by its light against the accumulated reference row by row (the reflection's share and what it
  mirrors change fast towards the horizon), and by a camera moving over ripples (`--camera-motion 0.02,0,0.03,0.2` over
  Zorah's pond), where a grain would swim over the image. A camera that turns to the water or flies up to it fast meets
  cells that know nothing: `tools/lighting/check_fast_camera.py sea-turn sea-flight` (docs/playbooks/rendering.md).
  The water is lit another way with the camera in it: `under-still under-turn under-flight`.
  No built-in scene has clear water since `pool` was removed, and these cases passed with the white dots `pool` had
  shown: judge a change to `PathTracer.WaterRefract` on a scene of its own (`WaterKind::Clear`).
  Ripples on still water (`Material::ripples`, `Ripples.hlsli`;
  Zorah's ponds, which are
  no medium), made after photographs of pools and ponds (§8.37 lists them): one set of the wind's waves of 5 - 50 cm,
  whole in drifting gust patches (cat's paws: `RipplePatch`, noise) and a fifth of them between, bend the normal, and
  the footprint's share of them widens the lobe; their clock holds while accumulating, as
  the reference's (which takes `--wind` for them): compare accumulated images with it, still them with `--set
  pathtracer.ripples=0`, count the sparkles of a camera moving low over Zorah's pond (single pixels that come and go)
  with and without, judge their motion by a still camera's frames through the editor's chain (how much the pond changes
  from frame to frame: a lattice of longer waves sliding over all of it looked too fast) and their look beside the
  photographs (a uniform grain under rounded patches, perfect mirrors between, looked unnatural; centimetre ripples over
  a metre-long swell, two scales apart, looked too fine and too coarse at once).
- Running water (docs/architecture.md §8.43, `renderer/River.h`; the `landscape` scene's brook): `SolveRiver` logs what
  comes in and what leaves (they must agree within some percent: else give it more `seconds`), the fastest current and
  how long it took; `River_*` tests hold its flow against formulas. Judge its waves beside photographs of brooks as
  shallow and as fast, close (5 - 20 cm apart, crests across the current, still where they stand) and moving
  (`--sim-step 0.0167`: what drifts goes at the water's speed, no pulse every second), and the lake's far end, where
  only the wind's ripples may be left. Accumulated frames hold the clock still.
