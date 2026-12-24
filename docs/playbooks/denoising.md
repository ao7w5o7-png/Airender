# Real-time denoising and temporal validation

- Render below the output size with `--render-scale S` (dlss upscales; without it FrameRunner
  upscales bilinearly). Stages: Scene (render size, writes `sceneColor`) -> Upscale -> Post
  (output size); see docs/architecture.md §8.5.
- Real-time denoising (docs/architecture.md §8.14): two alternatives, never combined:
  `pathtracer,dlss,tonemap` (DLSS Ray Reconstruction denoises, anti-aliases and upscales, and moves the reflections'
  history by the specular rays' lengths, `dlss.hitDistance`; the editor's default, `--no-dlss` or a GPU without it
  falls back) and `pathtracer,nrd,taa,tonemap` (NRD on the
  surfaces' indirect light split by lobe, TAA for edges and the direct light; nrd needs D3D12). Indirect light added at the
  first surface must also add its lobe split to `kDiffuseSignal` / `kSpecularSignal` (as ReSTIR GI
  does), or NRD leaves it noisy. Direct light: only the diffuse part of the emissive triangles' goes to
  them (`pathtracer.denoiseDirect`, on); the sun's and specular direct light stay out (NRD washed out sharp shadows and
  highlights). Water seen from the air carries no signal: it is drawn without noise, and NRD leaves it alone
  (`pathtracer.waterMirror`, §8.37). The editor's ReSTIR DI / GI checkboxes switch them for comparison. Energy is part
  of correctness: check the mean of 32 real-time frames against an accumulated reference, in real lighting and in the
  white furnace (`--set pathtracer.furnace=1`;
  docs/architecture.md §8.14 "Energy"); a filter that clips or clamps noisy samples loses light.
  Two real-time defaults fight noise at its source, not after it: textures filtered over the pixel's footprint
  (`pathtracer.textureFilter`: mips, normal maps' spread as roughness; §8.15) and path regularization
  (`pathtracer.regularize`: caustics spread; §8.2). Switch them to 0 / 2 to see their part; accumulating
  (and the CPU reference) they are off.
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
