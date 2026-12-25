# Sea

- Sea (docs/architecture.md §8.36; D3D12 with DXR clusters, the Null device validates its passes): waves from a
  JONSWAP spectrum in 4 cascades, inverse FFTs on the GPU every frame, a surface of clusters to the horizon (the
  terrain's templates and cut, `QuadtreeCut`), a CPU twin of both (`Ocean`, `OceanSurface::MakeVertices`). Scenes
  `ocean` (open sea, Beaufort 5, low sun), `coast` (the procedural world as
  an island, `TerrainCoast`: beaches, cliffs, shallows, the forest on its land); `--sea LEVEL[,FETCH_KM[,CHOPPINESS
  [,DEPTH]]]` adds one to any scene (its waves from `--wind`; `--sea off` takes it away, to compare),
  `--swell HEIGHT,PERIOD[,HEADING]`, `--sea-time S`. After changing the spectrum, the FFT, the foam or the vertices run
  `aircli ocean-check --backend d3d12 --shaders build/shaders` (every texel, the foam's too, and vertex against the
  twin); foam changes keep the whitecaps at the share of the sea observed at their wind
  (`Ocean_WhitecapsCoverTheShareTheWindBreaks`); cut or filter changes keep `Ocean_*` green (watertight bit for bit
  across levels), the amplitudes' hash
  `Ocean_AmplitudesAreTheSameEverywhere` (check a change, then take it). Debug views 31 (cascades' heights, foam) and 32
  (the cut's levels); the report's `ocean` (nodes, made, levels, significant height, `cpuMs`). The sea is a mover:
  out of every shadow map, its shadows traced. The hybrid's own frames leave it out of the TLAS and find it in its waves'
  fields (`OceanSearch.hlsli`, `OceanField.hlsli`): compare with the triangles by `--set raytracing.seaField=0`, still,
  turning and flying low over the waves, and with the camera in the water; the report's `seaField` says what a frame
  did, and `Ocean_RaysFindTheWaves` holds the search to waves it knows. Leaves and balls float on it (`Dynamics_*Float*`, `--leaves` / `--throw`
  over the water). Time it on `coast` at 1280 x 720 rendered (`--render-scale 0.667` of 1920 x 1080), `--profile`:
  the `Ocean.*` passes and the visibility's share, against 1.5 ms.
