# Animation

- For skeletal deformation run the Animation tests and NullDevice_BlasBatches. Compare
  `aircli render --scene skinned --anim-time 0.25` with `aircli reference` at the same time and
  camera. Check `--set pathtracer.debugView=1` with raster off and on. Use `--anim-step 0.016666667`
  for temporal tests. Inspect consecutive DLSS frames and the native `--features pathtracer,motion_vectors`
  guide in linear PFM. Check the first still frame after stopping. Profile `--figures 1`, 10 and 50 and
  compare `--anim-rebuild refit` with `all`. Verify unchanged golden streams for scenes without figures.
