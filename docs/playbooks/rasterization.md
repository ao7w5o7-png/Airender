# Rasterized first surface

- Rasterized first surface (`--set raytracing.raster=1`, docs/architecture.md §8.23; D3D12): a visibility
  buffer (mesh shaders for clusters, two-pass occlusion culling) replaces the camera rays, and the sun
  lights it through virtual shadow maps (pages cached across frames, §8.32: `debugView=21` shows their levels and
  pages, the report's `virtualShadows` their counts) or, with `virtualShadows=0`, cascaded shadow maps (cached
  while nothing changes); both PCSS, sharp edges traced by 8
  rays across the sun's disc, `shadowEdges=0` shows the maps' steps there. Only the first surface's
  sun shadows differ from tracing: compare with `rasterShadows=0` / `raster=0`; `rasterOcclusion=0`
  must give the same image (compare `debugView=1`, noise-free), and so must `rasterMeshlets=0` (mesh instances by
  vertex pulling, culled on the CPU, instead of meshlets culled with the clusters: `debugView=20`'s triangle ids
  differ only in depth ties; a streamed cut differs from run to run). New raster passes use
  `PassFlags::Raster`, `BeginRendering` / `EndRendering` and graphics pipelines (`LazyGraphicsPipeline`,
  stage named by `// air-shader-target: vs_6_6` etc. in the shader's first line).
