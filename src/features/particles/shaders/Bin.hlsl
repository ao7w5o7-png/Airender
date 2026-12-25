// Particles.Bin (ParticleDrawShared.h): every splat into the lists of its tiles, those that counted it; of a crowd that
// costs too much those that are drawn for all (Particles.Light left the others no opacity).
#include "ParticleDraw.hlsli"

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ParticleDrawFrame d = LoadDrawFrame();
    ByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
    if (id.x >= min(counters.Load(kCounterSplats * 4u), d.splatCapacity))
    {
        return;
    }
    StructuredBuffer<ParticleSplat> splats = ResourceDescriptorHeap[g.splats];
    ParticleSplat s = splats[id.x];
    if (!(s.opacity > 0.0f))
    {
        return;
    }
    RWStructuredBuffer<ParticleTile> tiles = ResourceDescriptorHeap[g.tiles];
    RWStructuredBuffer<uint> list = ResourceDescriptorHeap[g.list];
    SplatTiles at = TilesOf(d, s.centre, UnpackHalf2(s.axis), s.radius);
    for (int y = at.low.y; y <= at.high.y; ++y)
    {
        for (int x = at.low.x; x <= at.high.x; ++x)
        {
            uint index = TileIndex(d, at.level, uint2(x, y));
            ParticleTile tile = tiles[index];
            if (s.front < asfloat(tile.depth))
            {
                uint place;
                InterlockedAdd(tiles[index].filled, 1u, place);
                if (place < tile.count)
                {
                    list[tile.first + place] = id.x;
                }
            }
        }
    }
}
