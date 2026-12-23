# Fog and fluids

- Fog (docs/architecture.md §8.38): a height fog, local boxes and ellipsoids, and fluids (§8.39), `SceneDesc::fog`;
  `aircli render --fog DENSITY[,HEIGHT[,FALLOFF[,ALBEDO[,ANISOTROPY[,NOISE]]]]] --fog-volume X,Y,Z,SX,SY,SZ[,DENSITY
  [,EDGE[,box|ellipsoid[,YAW]]]] --fluid X,Y,Z,SX,SY,SZ[,RESOLUTION[,INITIAL]] --fluid-source X,Y,Z[,RADIUS[,RATE[,HEAT
  [,VX,VY,VZ]]]]`; test scenes `forest_fog` (god rays through the canopy), `fog_fluid`
  (ground fog the walker stirs: `--walker-path` as on terrain_snow). `pathtracer.fog`: 1 tracks it accumulating (the
  volume kernel's delta and ratio tracking, also `aircli reference`) and lights it in froxels in real time
  (`PathTracer.Fog*`: the sun's visibility per froxel is the god rays, one light group's shadow ray, the sky's
  openness; history over `fogHistory` frames, `fogRate`), 2 froxels always, 3 tracked always. Validate the froxels
  against tracking: an accumulated `fog=2` image against an accumulated `fog=3` one (same scene and camera), and the
  tracked image against `aircli reference`; the CPU checks are `Fog_*`. Judge the froxels' history by a moving camera
  (`--camera-motion`) against a still one at its `finalCamera`, and their cost with `--profile` (`PathTracer.Fog*`,
  `Fluid.*`).
