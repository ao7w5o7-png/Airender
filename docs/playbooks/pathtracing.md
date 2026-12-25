# Path tracing

- Rendering correctness: `aircli reference --scene cornell_box --output ref.pfm` renders on the CPU
  with the same `.hlsli` integrator; compare a GPU `render --output gpu.pfm` against it. BSDF and
  integrator changes must keep `BsdfTests` / `IntegratorTests` (white furnace, energy) green.
- Sample reuse (ReSTIR DI / GI, on by default when `accumulate=0`; docs/architecture.md §8.7, §8.8)
  must stay unbiased: force it on while accumulating (`--set raytracing.restirDi=2 --set
  raytracing.restirGi=2`, thousands of frames) and compare the mean against an NEE reference of the
  same scene; `--set raytracing.debugView=8` / `9` isolates the direct / indirect light. Its correlated
  noise can sparkle under DLSS Ray Reconstruction while the camera moves even where its own error is low:
  compare a moving camera's frames (`--camera-motion`, `--output-frames`) with still cameras' at the same
  places, with and without `restirGi=0` (§8.8: glossy metals keep their own samples, GI keeps 4 frames of
  history, `restirGiHistory`). Sparkles are single pixels: count the ones whose error departs from their
  neighbourhood's, and put a camera close to where the user saw them.
