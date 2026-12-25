// air-shader-target: cs_6_6
// Grass.Ask (docs/architecture.md §8.31): the raster grass's pixels ask the world radiance cache for the cells
// of the ground under them (CacheAsk), whose own rays then gather the sky and what the trees, rocks and slopes around
// throw back (Indirect.AskedTrace: rays per cell, some 16 x 16 pixels, not per pixel) before
// GrassIndirect.hlsl shows what they know.
//   IndirectConstants: the cache's buffers without the cells, primaryHits.

#include "lighting/HybridShared.h"
#include "indirect/IndirectCommon.hlsli"

#include "GrassCell.hlsli"

// One pixel of this many asks each frame: a cell spans some 256.
static const float kGrassAsks = 16.0f;

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    FrameData f = LoadFrame();
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    uint seed = StreamSeed(pixel, f.frameIndex, kStreamGrass ^ 1u);
    if (Rand(seed) * kGrassAsks >= 1.0f)
    {
        return;
    }
    PrimaryHit h = LoadPrimaryHit(g.primaryHits, pixel.y * f.width + pixel.x);
    if ((h.flags & kPrimaryHitCacheLit) == 0u)
    {
        return;
    }
    IndirectFrame q = LoadIndirectFrame();
    float3 direction = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, float2(f.width, f.height));
    GrassCell c = GrassCellAt(f, pixel, direction, h.distance);
    // Their rays start at the blades' height: the ground's maps and the triangles rays meet differ by less.
    uint slot = CacheInsert(q, CacheKeyAt(q, c.position, c.normal, c.distance, c.jitter));
    CacheAsk(q, slot, c.position + c.normal * max(c.height, 0.1f), c.normal);
}
