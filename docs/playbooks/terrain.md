# Terrain

- Terrain (docs/architecture.md §8.30; D3D12 with DXR clusters, the Null device validates its operations): a
  heightfield (`SceneDesc::terrain`) drawn and traced as clusters made at run time: a restricted quadtree of 8 x 8
  quad nodes, each a CLAS instantiated from one of 16 stitching templates, its vertices made on the GPU from streamed
  height pages, one cluster BLAS; materials from a virtual texture baked from blended layers. Scenes `terrain` (across
  a valley), `terrain_vista` (an 8 x 8 km procedural world, made in about 2 s) and `terrain_patch` /
  `terrain_patch_mesh` (512 m of it as terrain and as a plain mesh of the same samples): validate the terrain against
  the mesh on the GPU (`debugView=1` / `5` noise-free, then lit), the mesh against `aircli reference` (which refuses
  terrains). `--lod-error` acts on it as on clustered meshes, and one memory-driven scale serves both: watch it with
  `terrain_boulders` (clustered boulders on the terrain) under a small `--cluster-memory` or `--terrain-memory
  NODES[,PAGES_MIB]` (the report's `lodScale` and `neededFill`, the clusters' and the terrain's, must settle together);
  the report's `terrain` has the cut (nodes per level, made, restitched), pages, pools and baked tiles; debug views
  18 - 20 show its clusters, levels and triangles. A move of the render origin moves only its instance (fly
  `terrain_vista` with `--origin-reach 600`: no rebuild, no sky through the ground), and with `raster=1` it casts into
  the virtual shadow maps (compare with `rasterShadows=0`). Bodies press it (snow, mud; §8.30 "Deformation"):
  `terrain_snow` with `--walker-path 94.34,29.83,2.06,101.38,29.83,5.86,1.4,10` (a still camera watches
  the prints; the report's `terrain.deformation`), `--terrain-detail off` to compare; the detail levels below the
  samples (debug view 19: magenta) appear only where it is deformed and stay watertight (`Terrain_Detail*`). Place
  things with `Terrain::HeightAt` / `NormalAt` / `Drop`. Cut or template changes keep `Terrain_*` green (watertight cuts bit for bit across levels, monotone errors);
  the world and its layers must make the same bits everywhere (no `std::pow` / `sin` / `log`: `PortableMath.h`), and a
  change to them shows as a new hash in `Terrain_ProceduralWorldIsTheSameEverywhere` (check it, then take it). Judge
  the layers up close against photographs (`--camera` takes degrees). A still camera keeps its cut
  (`Terrain_StillCameraKeepsItsCut`) and a moving one selects it on tasks, the cut and `refine`'s calls a single stack's
  (§8.30 "Kept and parallel cuts"): time a cut change by the report's terrain `cpuMs` under `--camera-motion`, and check
  that a moving camera's per-frame `terrain` (nodes, made, left, restitched) stays the same.
