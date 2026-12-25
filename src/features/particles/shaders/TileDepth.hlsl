// Particles.TileDepth (ParticleDrawShared.h): the farthest surface in each of the smallest tiles, a thread per tile,
// and through them in the larger ones they lie in. The guides' depth is at the render resolution: two texels more on
// every side, as the pixels at a tile's edge look at their neighbours'. It also empties the tile's part of `edges`.
#include "ParticleDraw.hlsli"

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ParticleDrawFrame d = LoadDrawFrame();
    if (id.x >= d.tilesX[0] || id.y >= d.tilesY[0])
    {
        return;
    }
    Texture2D<float> viewDepth = ResourceDescriptorHeap[g.viewDepth];
    float2 scale = float2(d.depthWidth, d.depthHeight) / float2(d.width, d.height);
    int2 last = int2(d.depthWidth, d.depthHeight) - 1;
    int2 low = clamp(int2(floor(float2(id.xy * kSplatTile) * scale)) - 2, int2(0, 0), last);
    int2 high = clamp(int2(ceil(float2((id.xy + 1u) * kSplatTile) * scale)) + 1, int2(0, 0), last);
    float farthest = 0.0f;
    for (int y = low.y; y <= high.y; ++y)
    {
        for (int x = low.x; x <= high.x; ++x)
        {
            farthest = max(farthest, viewDepth[int2(x, y)]);
        }
    }
    RWStructuredBuffer<ParticleTile> tiles = ResourceDescriptorHeap[g.tiles];
    for (uint level = 0u; level < kSplatLevels; ++level)
    {
        InterlockedMax(tiles[TileIndex(d, level, id.xy >> (2u * level))].depth, asuint(farthest));
    }
    RWTexture2D<float2> edges = ResourceDescriptorHeap[g.edges];
    for (uint i = 0u; i < kSplatTile * kSplatTile; ++i)
    {
        uint2 pixel = id.xy * kSplatTile + uint2(i % kSplatTile, i / kSplatTile);
        if (pixel.x < d.width && pixel.y < d.height)
        {
            edges[pixel] = float2(0.0f, 0.0f);
        }
    }
}
