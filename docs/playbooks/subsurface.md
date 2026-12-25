# Subsurface scattering

- Subsurface scattering (docs/architecture.md §8.20, scene `subsurface`): `--set
  raytracing.subsurfaceModel=1|2` (random walk inside the mesh, the default and reference; Burley's
  profile). Check energy with `--set raytracing.furnace=1` (white, must stay 0.18)
  and the GPU against `aircli reference --subsurface-model N`.
