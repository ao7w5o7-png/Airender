# Probe GI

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
