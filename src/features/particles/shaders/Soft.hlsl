// Particles.Soft (ParticleDrawShared.h): a group per tile with soft splats, a thread per node of it. Looks through
// the tile's soft splats, front to back (ParticleBlend.hlsli), and notes at the tile's depths and behind all of them what
// they send to the eye and let through: smoke is seen from fewer places than there are pixels.
#include "ParticleTiles.hlsli"

SamplerState gLinearClamp : register(s0);
SamplerState gLinearWrap : register(s2);

static ParticleDrawFrame d;
static float gSpacing; // pixels between the places the splats are looked at from

#include "ParticleBlend.hlsli"
#include "ParticleLooks.hlsli"

[numthreads(96, 1, 1)]
void Main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    d = LoadDrawFrame();
    uint number;
    if (!TileOfStage(d, kStageSoft, group, number))
    {
        return;
    }
    StructuredBuffer<SortedTile> sortedTiles = ResourceDescriptorHeap[g.sortedTiles];
    SortedTile t = sortedTiles[number];
    uint2 node = uint2(thread % (t.cells + 1u), thread / (t.cells + 1u));
    if (node.y > t.cells)
    {
        return;
    }
    // Whether it is one of those that note the depths, and where it does.
    uint every = t.cells / t.depthCells;
    uint depths = all(node % every == 0u) ? t.depthCount : 0u;
    uint own = DepthNotesOf(d, number) + ((node.y / every) * (t.depthCells + 1u) + node.x / every) * depths;
    gSpacing = float(kSplatTile) / float(t.cells);
    StructuredBuffer<uint> occupied = ResourceDescriptorHeap[g.occupied];
    uint at = occupied[number];
    float2 place = float2(node) * gSpacing;
    uint2 block = min(uint2(place) / kSplatBlock, kSplatBlocks - 1u);
    place += float2(uint2(at % d.tilesX[0], at / d.tilesX[0]) * kSplatTile);

    StructuredBuffer<ParticleSplat> splats = ResourceDescriptorHeap[g.splats];
    RWStructuredBuffer<uint2> notes = ResourceDescriptorHeap[g.notes];
    uint noted = 0u;
    float next = depths > 0u ? DepthOf(float(t.depths[0] & 0xFFFFu)) : 1e38f;
    uint looked = 0u;
    ParticleBlend blend = ParticleBlendBegin();
    TileWalk walk = WalkTile(t.soft, block.y * kSplatBlocks + block.x, true);
    uint i;
    for (uint step = 0u; blend.transmittance > kOpaque && NextSplat(walk, i) && step < kWalkMost; ++step)
    {
        ParticleSplat s = splats[i];
        SplatPixel p = SoftAt(s, place - s.centre);
        ++looked;
        if (p.tau <= 0.0f)
        {
            continue;
        }
        while (next <= s.front)
        {
            ParticleBlendTo(blend, next);
            notes[own + noted] = PackHalf4(float4(blend.light, blend.transmittance));
            ++noted;
            next = noted < depths ? DepthOf(float((t.depths[noted >> 1u] >> (16u * (noted & 1u))) & 0xFFFFu)) : 1e38f;
        }
        ParticleBlendTo(blend, s.front);
        ParticleBlendAdd(blend, s.front + s.thickness, p.tau, p.glow);
    }
    for (; noted < depths; ++noted)
    {
        ParticleBlendTo(blend, DepthOf(float((t.depths[noted >> 1u] >> (16u * (noted & 1u))) & 0xFFFFu)));
        notes[own + noted] = PackHalf4(float4(blend.light, blend.transmittance));
    }
    ParticleBlendTo(blend, t.last);
    notes[number * kNodes + thread] =
        PackHalf4(d.view == 1u ? float4(float(looked), 0.0f, 0.0f, 1.0f) : float4(blend.light, blend.transmittance));
}
