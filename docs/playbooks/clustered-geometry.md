# Clustered geometry

- Clustered geometry (docs/architecture.md §8.22; D3D12 with DXR clusters only): meshes built offline
  into a cluster LOD DAG (`aircli clusters FILE` builds or opens a model's cache; textured parts keep 16-bit texture
  coordinates, so textures, normal maps and cutouts work on clusters, and the texture's displacement counts in the
  errors; `aircli render --cluster-meshes` clusters any scene's meshes to compare them with the meshes; groups are
  stored GDeflate-compressed and DirectStorage reads them straight into the pool, decompressed on the GPU, §8.33:
  `--no-direct-storage` takes the mapped file and tasks, the report's `clusters.reads` / `meanLatencyMs` and per frame
  `readBytes` / `latencyMs` / `streamCpuMs` compare them), streamed by need and
  ray traced through a CLAS per cluster and a cluster BLAS per instance, kept in a block of its own and built again
  when the instance's picks change (`frames[i].clusters.blasRebuilt` / `blasKept`; a still camera keeps every build
  and the TLAS: `frames[i].clusters.built`; a frame whose instances stayed refits the last build's TLAS, at most
  `--tlas-refits N` (32, 0: never) in a row, `frames[i].clusters.tlasRefit`; `--partitioned-tlas` changes a
  partitioned TLAS in place instead of building one, off: it traced 5 - 12% slower on Zorah; distant instances of a
  mesh share levels of detail built once, `--shared-levels N[,TRIANGLES[,PER_INSTANCE]]`,
  `frames[i].clusters.sharedInstances`). Render with
  `--stream-frames N` (warms up until streaming settles), `--lod-error PIXELS[,SHADOW[,OFFSCREEN[,MOTION]]]`
  (pixels of the render height; the shadow maps' cut of the output height; MOTION, 0.125: a moving camera streams
  in no detail its motion of a frame hides, `frames[i].clusters.motionPixels` / `motionError`, 0: off),
  `--cluster-memory G[,C]`; the
  report's `clusters` has residency, picks, overflows and `lodScale` (how much coarser than set the cut is
  to fit the pools; it must settle, `clusterStreaming.settled`, also at a maximized editor's 2576 x 1683:
  `--render-scale 0.5`, its DLSS Auto there). How dense a cut looks: `aircli triangle-sizes IMAGE.pfm` on a
  `debugView=20` image rendered at the render size with `--features pathtracer` (visible triangles, the
  median covered pixel's triangle in pixels). Popping or shimmer while the camera moves: `--camera-motion` and each
  frame's `frames[i].clusters` (groups requested and loading, loads, evictions, the scale: it must not
  step finer while the camera moves, and the cut must settle a few frames after it stops). A wrong image: `--cluster-validate` (checks every BLAS's clusters
  on the CPU); dark or bright wedges on coarse triangles: `aircli clusters FILE --only M --levels M`
  (per level of mesh M: errors, and how far the normals lean from their faces; find M by the glTF's node
  names). Builder or traversal changes keep `Cluster_*` green (every cut of a closed mesh closed, the
  measured errors bounding what simplification moved, every level's normals close to its faces, the view
  cone never opening a cut); raise `kClusterBuilderVersion` when the cache's content changes (Zorah's
  rebuild takes 10 - 25 minutes and some 23 GB of memory; `--budget M` lowers that). A shader reading a
  new block layout only goes live with that cache: a running editor hot-reloads shaders against its old
  one. Streaming bumps `GpuScene::geometryVersion` (accumulation and shadow maps restart), never
  `GpuScene::version`, which resets every temporal history (ReSTIR, DLSS, NRD, radiance caches).
