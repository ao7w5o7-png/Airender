# Ray-traced GI and reflections

- Ray-traced GI and reflections (`--set raytracing.hybridIndirect=1`, real time; `2` also when accumulating;
  docs/architecture.md §8.35): the kernel computes the first surface's direct light alone, compute passes add a GI ray
  per pixel while the camera stands still and one of each two while it moves (`indirectRate=0`, the default: over
  `indirectMotionPixels` a frame, with a hysteresis; `1|2|4` fix the rate; at 2 and 4 the others take their own ray of
  the previous frame or the traced pixels around them that fit their surfaces) and reflections (the screen first, rays
  where it has no answer), their hits shaded by `HitShading.hlsli` with a world radiance cache for the light beyond.
  Check each lobe accumulated (`hybridIndirect=2 --set raytracing.accumulate=1`,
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
  (`indirectReuse=2 --set raytracing.hybridIndirect=2 --set raytracing.accumulate=1`, 2000 frames) against
  `indirectReuse=0`, 16 x 16 block by block (a weight that misses a domain, or a pixel without a sample of its own,
  loses light in some regions only: half the resolution's resolve loses the near field, canopies 5 - 10%), a moving
  camera's last frame at `indirectRate=1` against the reference at its `finalCamera`, and judge its noise through
  `raytracing,nrd,taa,exposure,tonemap` and `raytracing,taa,exposure,tonemap` (flicker, trails after a stop; at half
  the resolution NRD accumulates twice as long, `slots::kSignalSampleRate`; a long `indirectReuseHistory` makes the
  frames it averages share samples, which stay as blotches; and `indirectReuseOutliers` empties a
  block's outlier reservoirs, which NRD widened into squares after a disocclusion). The GI's and the
  reflections' rays end at their first hit, and the cache's cells trace rays of their own for every bounce after it
  (`indirectOneBounce`, `indirectCacheRays`, `indirectCacheYoung`; §8.35): judge a change to either by the light of a
  still picture against the kernel's accumulated one (`hybrid=0 accumulate=1`) by the first frames after a start and by
  `tools/lighting/check_fast_camera.py` (docs/playbooks/rendering.md).
  Judge its cost by the frame: on the compute queue (`indirectAsync=1`) the passes' times looked alike, but the
  hand-overs left the GPU idle (the GI waits for the kernel, the reflections for the GI).
