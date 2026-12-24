# Hybrid frame

- Hybrid frame (`--set pathtracer.hybrid=1`, the editor's default: in real time raster, hybridDirect, hybridIndirect;
  docs/architecture.md §8.34): the first surface's direct light computed over the rasterized surfaces, the sun
  analytic over its disc times its visibility from the virtual shadow maps (`rasterShadows=1`), or with
  `rasterShadows=0` from rays, denoised as visibility (`hybridSunRays`, `hybridShadowRate`, `hybridShadowHistory`,
  `hybridShadowFilter`); grass, in no TLAS, shades by a march through the frame, `hybridGrassShadows`; the triangles'
  light is ReSTIR DI's. In a frame of its own (no kernel) the direct light is whole
  as a texture (`PathTracer.HybridDirectLight` writes `PathTracer.DirectLight`) before the indirect light's passes,
  which read it; `PathTracer.HybridCompose` adds their parts last. The report's `hybrid` status says what ran and why a
  part fell back. Compare the mean of a few hundred frames of `debugView=8` (with `hybridDirect=1`: the sun over the
  paths' frame) with an accumulated `debugView=8` (`raster=0`), `debugView=25` (its direct light alone) with an
  accumulated `debugView=0` minus an accumulated `debugView=15`, and the frame with `hybridDirect=0` (virtual shadow
  maps) and `hybridDirect=0 --set pathtracer.rasterShadows=0` (the kernel's rays). Views 23 / 24 show the visibility
  denoised / this frame's before it, its rays' or the maps' (display views: encode a .pfm to sRGB again); with
  `rasterShadows=0` the mean of view 24 over frames is view 23's reference, and must stay so at thin shadows. Its
  history lags a move: compare a moved camera's frames 30 after
  it stopped with a still camera's there (view 25 without dlss, then through dlss). Time its passes with `--profile`
  (`PathTracer.Hybrid*`) apart from `Raster.Visibility`.
- The hybrid's sun by its maps against its rays: the same view with `rasterShadows=1` and `=0`, `debugView=23` for the
  visibility alone. Judge contacts (feet, table legs, stones on the ground: a map's bias opens a gap there), thin
  casters far away and the first frames after a cut; the report's virtual shadow statistics say how many pages a view
  needs.
- Sun shadows of things that move: `tools/shadows/validate_dynamic.py NAME` scores the shadow history over an animated
  scene (`skinned_sample`; fetch it with `air.py fetch-scenes skinned`) against frames that hold each pose still. Run
  `reference` once on the build before the change, then the variants, each with a name, its `--shaders` and
  `--set KEY=VALUE`.
