# Vegetation

- Vegetation (docs/architecture.md §8.31): `forest` (by name) is a meadow with oaks and hazels made from photos
  (`fetch-scenes vegetation`, Blender: `tools/blender/trees`; without it, the meadow alone) as clustered meshes
  (`forest_mesh`: plain instances, to compare), placed by `renderer::PlaceCell`, a pure function of cell, seed, biome
  rules and a `GroundQuery` (`Vegetation_*` tests) that makes the same bits on every platform (doubles,
  `PortableMath.h`, one random draw a statement: `Vegetation_PlacementIsTheSameEverywhere` holds its hashes; check a
  change, then take them); close view: its camera, wide: `--camera 60,25,90,-20,8,-40,50`. `terrain_forest` (in the
  wood) puts it on the 8 x 8 km terrain, streamed by cells (`VegetationCellSource` on `TerrainGround`: hazels within 600
  m, oaks within 2.4 km); fly with `--camera-motion` and `--origin-reach 600` to move the render origin.
  `Material::translucency` (glTF extra) lets the light through thin leaves and blades, never more than they do not
  reflect: the sun's and the rest's (`Integrator_LeavesLetTheSkysLightThrough`; without the rest a wood's shade is half
  as bright). Opacity micromaps (DXR 1.2, where the device has them; `--no-opacity-micromaps` turns them off) are baked
  from cut out meshes' alpha, and from cut out clusters' (`SceneDesc::clusterMicromaps`, linked by their CLAS), so that
  traversal leaves the alpha test to few micro-triangles: the image must not change (`debugView=2` with and without),
  `debugView=22` counts the alpha tests of the camera ray and its sun shadow ray. Clustered foliage: a glTF mesh with
  `airender.leafCards` in its extras has its cut out cards aggregated instead of simplified (`ClusterLeafCards.h`,
  `Cluster_LeafCard*` tests); for a file of somebody else's that marks none, `ClusterImportOptions::leafCards` (`aircli
  clusters FILE --leaf-cards`: the cache must be built with the option the scene loads it with). Bare crowns in the
  distance are the sign that it is missing; `aircli clusters FILE --levels M` lists each part's area per level
  (`partAreas`), which cards keep. Time the forest as §8.31 "Performance" does (1920 x 1080, `--render-scale 0.667`,
  `raster=1`, `spp=1`, `--profile`, 100 frames to warm the clocks): its first surfaces are the leaves' triangles at a
  pixel's error. A part's `ClusterMeshPart::errorWeight` draws it coarser (the bark's 0.5); judge a coarser canopy by
  its distant canopies' local contrast against full detail (fewer, larger cards sparkle), not by the mean alone.
- Raster grass (docs/architecture.md §8.31): `--set pathtracer.raster=1` (or `hybrid=1`, which rasterizes too) on
  materials with `Material::grass` (glTF extra `grass`). What grows is the scene's `groundCover`
  (`renderer/GroundCover.h`): the sward, and the plants in it by their form, density and patches. `grassland` (by name
  and in the lists) is the open plain to judge it on, `terrain_forest` and `forest` keep the sward they had. The
  `pathtracer.grass*` parameters override the scene's density, height and width, `grassPlants=0` leaves the plants out,
  `grass=0` everything. Blades and plants are mesh-shaded into the visibility buffer, never in the TLAS;
  `Grass.Surfaces` makes what a pixel shows of them again from its ids and writes it into a record, all that
  other passes read. So a change of the grass compiles its own six shaders only, as long as it leaves `GrassShared.h`,
  `GrassRecord.hlsli`, `GrassLeaves.hlsli` and `GrassSurface.hlsli` alone (those are in every kernel: ten minutes).
  - Its light in the hybrid frame needs no rays (`Grass.Light`, `Grass.Indirect`; architecture.md §8.31).
    `--set pathtracer.grassRasterLight=0` lights it by the frame's rays, also with `rasterShadows=1`: the reference
    for its brightness (compare the linear means of some 16 frames by bands of the image, in the open and under trees;
    `kGrassThrownBack` is what the sward gives back). Noise: a still camera, `--wind 0`,
    `pathtracer,nrd,taa,exposure,tonemap`, the deviation of each
    pixel over 16 frames. What flickers there is TAA's or the contact march's, not the light's.
  - Far and near must agree: render one view with `grassRadius` 250 and 20 and compare the ground's means by distance;
    a ring where the blades end is a mismatch of `GrassCanopy` with what the blades show.
  - Wind: `--wind SPEED,HEADING,GUSTINESS`. What presses the grass: `--walker-path`, `--balls N --throw ...`, and a
    figure that walks: `--model FILE.glb,X,Y,Z,HEIGHT,YAW --anim-step 0.0167 --figure-path X,Z,SPEED,FRAME` (at the
    speed its planted feet move back, else they slide).
  - Trails: `pathtracer,nrd,taa` shows them, DLSS hides them. A moving camera's last frame against the camera at rest
    there (`--camera-motion`, the report's `finalCamera`), and what passes before the grass (a ball thrown twice, a
    figure's heels) against the same view without it: its outline must leave no rings, its old shadow no spot.
  - Judge close-ups against photographs of meadows, the middle distance for its seed heads and patches, and the wide
    view for a seam where the blades end. Time it still and moving (`--camera-motion`).
- Swaying plants (docs/architecture.md §8.31): a cluster instance with a `sway` (`renderer::PlantSway`: its foot, its
  height and `PlantGive` of that height) bends in the scene's wind where the camera's raster draws it. All instances of
  one plant need the same foot in the world, to the bit, or it comes apart. `pathtracer.plantSway=0` holds them still,
  to compare; `PlantMotion.hlsli` is the motion alone (`Grass_PlantsMoveWithinTheirReach` checks its bound: a cluster
  that flickers at the frame's edge would be one that left it). Judge it moving, at `--sim-step 0.0167`, on `landscape`.
- `landscape` (docs/architecture.md §8.1) has all of it in one place, and its authors' own rendering
  (`source/view-0.png` in its assets) to hold beside it.
