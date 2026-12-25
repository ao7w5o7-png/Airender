// A tile's sorted splats as the passes that look through them find them (ParticleDrawShared.h, SortedTile).
#ifndef AIR_PARTICLES_TILES_HLSLI
#define AIR_PARTICLES_TILES_HLSLI

#include "ParticleDraw.hlsli"

static const float kOpaque = 0.004f; // what is let through that nothing behind it matters for

float DepthOf(float mark)
{
    return exp2(mark / kDepthsPerOctave - 4.0f);
}

float MarkOf(float depth)
{
    return (log2(max(depth, 1e-6f)) + 4.0f) * kDepthsPerOctave;
}

uint2 PackHalf4(float4 v)
{
    uint4 h = f32tof16(clamp(v, 0.0f, 65000.0f));
    return h.xz | (h.yw << 16u);
}

float4 UnpackHalf4(uint2 v)
{
    return f16tof32(uint4(v.x & 0xFFFFu, v.x >> 16u, v.y & 0xFFFFu, v.y >> 16u));
}

// Where a tile's notes at its depths begin, all of a node's together.
uint DepthNotesOf(ParticleDrawFrame d, uint number)
{
    return d.tilesX[0] * d.tilesY[0] * kNodes + number * kDepthNotes;
}

// The place in `occupied` of the tile that a group of a stage's pass looks through; false: there is none.
bool TileOfStage(ParticleDrawFrame d, uint stage, uint3 group, out uint number)
{
    ByteAddressBuffer stages = ResourceDescriptorHeap[g.stages];
    uint place = ParticleGroupIndex(group);
    number = 0u;
    if (place >= stages.Load(stage * kStageWords * 4u + 12u))
    {
        return false;
    }
    number = stages.Load((kStages * kStageWords + stage * d.tilesX[0] * d.tilesY[0] + place) * 4u);
    return true;
}

// No walk through a tile's splats takes more steps than this. The loops ask for it for the driver's sake, and it matters
// where: once the next splat is found, before it is looked at (100,000 puffs: 1.4 ms). Asked for before that, or not at
// all, the same program takes 6.3 ms (RTX 5070): its compiler seems to make one loop then of the search for the next one
// and the work on it, in which few threads work at once. Time these loops after any change to them.
static const uint kWalkMost = kSortRounds * kSplatSorted;

// Goes through the splats that touch a block of a tile's pixels, front to back: the soft ones or the others.
struct TileWalk
{
    uint chunk; // the next one
    uint block;
    bool soft;
    uint list; // where this one's numbers begin,
    uint masks; // and the block's bits
    uint low;  // which of them are of the kind
    uint high;
    uint word; // of the bits, the next one
    uint base; // the splats of `bits` count from here
    uint bits; // those still to come of the last word
};

TileWalk WalkTile(uint chunk, uint block, bool soft)
{
    TileWalk w = (TileWalk)0;
    w.chunk = chunk;
    w.block = block;
    w.soft = soft;
    return w;
}

bool NextSplat(inout TileWalk w, out uint number)
{
    StructuredBuffer<uint> sorted = ResourceDescriptorHeap[g.sorted];
    number = 0u;
    while (w.bits == 0u)
    {
        if (w.word * 32u >= w.high)
        {
            if (w.chunk == kNoChunk)
            {
                return false;
            }
            uint head = sorted[w.chunk];
            uint count = head & 0xFFFFu;
            w.low = w.soft ? 0u : head >> 16u;
            w.high = w.soft ? head >> 16u : count;
            w.list = w.chunk + kChunkHead;
            w.masks = w.list + count + w.block * ((count + 31u) >> 5u);
            w.word = w.low >> 5u;
            w.chunk = sorted[w.chunk + 1u];
            continue;
        }
        w.base = w.word * 32u;
        w.bits = sorted[w.masks + w.word];
        w.bits &= w.base < w.low ? ~0u << (w.low - w.base) : ~0u;
        w.bits &= w.high - w.base < 32u ? (1u << (w.high - w.base)) - 1u : ~0u;
        ++w.word;
    }
    number = sorted[w.list + w.base + firstbitlow(w.bits)];
    w.bits &= w.bits - 1u;
    return true;
}

// The next one whose box holds a pixel's middle.
bool NextNear(inout TileWalk w, float2 middle, out uint number)
{
    StructuredBuffer<ParticleSplat> splats = ResourceDescriptorHeap[g.splats];
    number = 0u;
    for (uint step = 0u; step < kWalkMost && NextSplat(w, number); ++step)
    {
        if (all(abs(middle - splats[number].centre) < abs(UnpackHalf2(splats[number].axis)) + splats[number].radius))
        {
            return true;
        }
    }
    return false;
}

#endif
