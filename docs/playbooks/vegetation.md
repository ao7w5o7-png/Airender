# Vegetation

- Vegetation (docs/architecture.md §8.31): `forest` (by name) is a meadow with oaks and hazels made from photos
  (`fetch-scenes vegetation`, Blender: `tools/blender/trees`; without it, the meadow alone) as clustered meshes
  (`forest_mesh`: plain instances, to compare), placed by `renderer::PlaceCell`, a pure function of cell, seed, biome
  rules and a `GroundQuery` (`Vegetation_*` tests) that makes the same bits on every platform (doubles,
  `PortableMath.h`, one random draw a statement: `Vegetation_PlacementIsTheSameEverywhere` holds its hashes; check a
  change, then take them); close view: its camera, wide: `--camera 60,25,90,-20,8,-40,50`. `terrain_forest` (in the
  wood) puts it on the 8 x 8 km terrain, streamed by cells
  (`VegetationCellSource` on `TerrainGround`: hazels within 600 m, oaks within 2.4 km); fly with `--camera-motion`
  and `--origin-reach 600` to move the render origin. Raster grass: `--set pathtracer.raster=1` on materials
  with `Material::grass` (glTF extra `grass`), `pathtracer.grass*` parameters; blades are mesh-shaded into the
  visibility buffer and made again from their ids in the trace kernel (`GrassBlade.hlsli`), never in the TLAS; wind
  `--wind`, trampling from the dynamics' colliders (`--balls N --throw ...`). `Material::translucency` (glTF extra)
  lets the sun through thin leaves and blades, never more than they do not reflect. Opacity micromaps (DXR 1.2, where
  the device has them; `--no-opacity-micromaps` turns them off) are baked from cut out meshes' alpha, and from cut
  out clusters' (`SceneDesc::clusterMicromaps`, linked by their CLAS), so that traversal leaves the alpha test to few
  micro-triangles: the image must not change (`debugView=2` with and without), `debugView=22` counts the
  alpha tests of the camera ray and its sun shadow ray. Clustered foliage: a glTF mesh with `airender.leafCards` in its
  extras has its cut out cards aggregated instead of simplified (`ClusterLeafCards.h`, `Cluster_LeafCard*` tests);
  `aircli clusters FILE --levels M` lists each part's area per level (`partAreas`), which cards keep. Time the
  forest as §8.31 "Performance" does (1920 x 1080, `--render-scale 0.667`, `raster=1`, `spp=1`, `--profile`, 100
  frames to warm the clocks): its first surfaces are the leaves' triangles at a pixel's error. A part's
  `ClusterMeshPart::errorWeight` draws it coarser (the bark's 0.5); judge a coarser canopy by its distant canopies'
  local contrast against full detail (fewer, larger cards sparkle), not by the mean alone.
