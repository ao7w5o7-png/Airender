// Particles.Lists (ParticleDrawShared.h): a stretch of the list for every tile with splats, and the smallest tiles with
// something to draw.
#include "ParticleDraw.hlsli"

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ParticleDrawFrame d = LoadDrawFrame();
    RWStructuredBuffer<ParticleTile> tiles = ResourceDescriptorHeap[g.tiles];
    RWByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
    if (id.x >= d.tileCount)
    {
        return;
    }
    uint count = tiles[id.x].count;
    if (count > 0u)
    {
        uint first;
        counters.InterlockedAdd(kCounterListed * 4u, count, first);
        tiles[id.x].first = first;
        tiles[id.x].count = min(count, d.listCapacity - min(first, d.listCapacity)); // (as many as there is room for)
    }
    if (id.x < d.tilesX[0] * d.tilesY[0])
    {
        // (A larger tile's count is read as another group may just write it: what it was, or less where there is no room.)
        uint2 tile = uint2(id.x % d.tilesX[0], id.x / d.tilesX[0]);
        if (count + tiles[TileIndex(d, 1u, tile >> 2u)].count + tiles[TileIndex(d, 2u, tile >> 4u)].count > 0u)
        {
            uint place;
            counters.InterlockedAdd(kCounterTiles * 4u, 1u, place);
            counters.InterlockedMax(kCounterTileArgs * 4u, min(place + 1u, kParticleGroupsWide));
            counters.InterlockedMax((kCounterTileArgs + 1u) * 4u, place / kParticleGroupsWide + 1u);
            RWStructuredBuffer<uint> occupied = ResourceDescriptorHeap[g.occupied];
            occupied[place] = id.x;
        }
    }
}
