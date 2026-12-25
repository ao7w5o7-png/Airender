// Particles.Sort (ParticleDrawShared.h): a group per tile with something to draw. It picks the tile's splats out of the
// lists of the three tiles it lies in and sorts them by where they begin, the soft ones (puffs of smoke, wide soft discs)
// before the others; for these it chooses the depths their nodes note them at, so that every surface of the tile and
// every other splat lies between two that are near it. It lists the tile for the passes that have to look through it.
#include "ParticleTiles.hlsli"

static ParticleDrawFrame d;

static const uint kThreads = 96u;
static const uint kBlockCount = kSplatBlocks * kSplatBlocks;
static const uint kMaskWords = kSplatSorted / 32u;
static const uint kMarkWords = 32u;
// Optical depths up to which a tile's puffs hide little enough of what is behind them that nobody sees their folds one by
// one, by themselves and in a crowd.
static const float kThin = 0.25f;
static const float kThinCrowd = 1.0f;
static const uint kCrowd = 64u;

// What a tile's splats sort by: the soft ones first, each kind by where it begins, to a sixteen thousandth of that; in
// the low bits its place among those picked. Of more in one place than are sorted at once (a burst from a point) only
// some would be drawn: each comes up to seven steps later than it would, always as many.
static const uint kPlaceBits = 9u;
static const uint kFine = 0x80000000u;
static const uint kSlices = 64u; // of the keys, to split a crowded tile's splats into rounds

// Where a tile has more soft splats than kStretch, those of them are left out that begin behind so many that nothing
// shines through. How much lies over each block is summed up where a stretch of the sorted ones ends and the next one
// begins: of a splat what it has at the block's far corner, no more than kMostOver of any, for in the creases of a few
// puffs something shines through; and of one that goes on behind that place, only what it has in front of it
// (ParticleBlend.hlsli: it fills its depths evenly). But once some hundreds of them are kept (a round), no less than
// kOneOfMany of each: where thousands begin in one place (a burst) none lies in front of another, and those kept show
// what all would. The other splats all stay: a bright spark may shine through what hides a puff.
static const uint kStretch = 256u;
static const uint kStretches = kSplatSorted / kStretch;
static const float kMostOver = 0.5f;
static const float kOneOfMany = 0.1f;
static const float kHides = 6.0f; // optical depth (kOpaque is 5.5)
static const float kOverParts = 1024.0f;

groupshared uint gKeys[kSplatSorted];
groupshared uint gPicked[kSplatSorted]; // the splats' numbers
groupshared uint gMasks[kBlockCount * kMaskWords]; // of a block of pixels: which of the sorted ones touch it
groupshared uint gFound;
groupshared uint gLast;
groupshared uint gLimit;
groupshared uint gSlices[kSlices];
groupshared uint gChunk; // where the last chunk went (kNoChunk: there was no room)
groupshared uint gOver[(kStretches + 1u) * kBlockCount]; // what lies over each block by a stretch's end; of the rounds before
groupshared uint gEnds[kStretches];                      // where the stretches end (as bits)
groupshared uint gSeen;                                  // how many of the sorted soft ones are seen,
groupshared uint gHidden;                                // and whether those behind them are not

groupshared uint gSoft;      // how many soft ones the tile has,
groupshared uint gSoftFirst; // where the first of them begins,
groupshared uint gSoftLast;  // the last one ends,
groupshared uint gSoftLeast; // the smallest radius,
groupshared uint gSoftMost;  // and the greatest optical depth through a middle (all as bits)
groupshared uint gFine;      // the same of the others
groupshared uint gFineFirst;
groupshared uint gFineLast;
groupshared uint gRich; // others with pictures or shapes of their own
groupshared uint gMarks[kMarkWords];   // where the tile's surfaces lie among the soft ones
groupshared uint gBounds[kNodeDepths]; // the depths to note them at (DepthOf)
groupshared uint gBoundCount;

uint KeyOf(uint number, StructuredBuffer<ParticleSplat> splats, out float radius)
{
    uint kind = splats[number].kind;
    radius = splats[number].radius;
    uint begins = (asuint(splats[number].front) >> kPlaceBits) + ((kind & kSplatSpread) >> kSplatSpreadAt);
    return (begins << kPlaceBits) | (IsSoft(kind & 0xFFu, radius) ? 0u : kFine);
}

uint WholeMarkOf(float depth)
{
    return uint(clamp(MarkOf(depth), 0.0f, float(kMarkWords * 32u - 1u)));
}

// The tile's splats whose key is in [from, to]: picked, or counted by `slice` (wide, of the keys). `survey`: what the
// tile holds is noted too.
void Pick(ParticleTile lists[kSplatLevels], float2 low, uint from, uint to, uint slice, bool survey, uint thread)
{
    StructuredBuffer<ParticleSplat> splats = ResourceDescriptorHeap[g.splats];
    StructuredBuffer<uint> list = ResourceDescriptorHeap[g.list];
    float2 middle = low + 0.5f * float(kSplatTile);
    for (uint level = 0u; level < kSplatLevels; ++level)
    {
        for (uint i = thread; i < lists[level].count; i += kThreads)
        {
            uint number = list[lists[level].first + i];
            float radius;
            uint key = KeyOf(number, splats, radius);
            float2 reach = abs(UnpackHalf2(splats[number].axis)) + radius + 0.5f * float(kSplatTile);
            float front = splats[number].front;
            if (any(abs(splats[number].centre - middle) >= reach) || asuint(front) >= lists[0].depth || key < from ||
                key > to)
            {
                continue;
            }
            if (slice > 0u)
            {
                InterlockedAdd(gSlices[min((key - from) / slice, kSlices - 1u)], 1u);
                continue;
            }
            uint place;
            InterlockedAdd(gFound, 1u, place);
            InterlockedMax(gLast, key);
            if (place < kSplatSorted)
            {
                gKeys[place] = key | place;
                gPicked[place] = number;
            }
            if (survey)
            {
                uint end = asuint(front + splats[number].thickness);
                if (key < kFine)
                {
                    InterlockedAdd(gSoft, 1u);
                    InterlockedMin(gSoftFirst, asuint(front));
                    InterlockedMax(gSoftLast, end);
                    InterlockedMin(gSoftLeast, asuint(radius));
                    InterlockedMax(gSoftMost, asuint(splats[number].opacity));
                }
                else
                {
                    InterlockedAdd(gFine, 1u);
                    InterlockedMin(gFineFirst, asuint(front));
                    InterlockedMax(gFineLast, end);
                    uint look = splats[number].kind & 0xFFu;
                    if (look == kParticleImage || look == kParticleSpray || look == kParticleFlame)
                    {
                        InterlockedOr(gRich, 1u);
                    }
                }
            }
        }
    }
}

// Where at the earliest a soft splat begins whose key is this or a later one (as bits).
uint BeginsAfter(uint key)
{
    return ((key >> kPlaceBits) - (kSplatSpread >> kSplatSpreadAt)) << kPlaceBits;
}

// Which blocks the sorted splats touch: a splat reaches as far from its axis as its radius, one whose edge bends
// (Spray, Flame) into the corners of the box around that. `over`: they are soft, and how much of them lies over each is
// summed up, of each this share of it at least; `next` is the first key of the next round, kFine behind the last one.
void Touch(uint found, float2 low, bool over, float least, uint next, uint thread)
{
    StructuredBuffer<ParticleSplat> splats = ResourceDescriptorHeap[g.splats];
    for (uint word = thread; word < kBlockCount * kMaskWords; word += kThreads)
    {
        gMasks[word] = 0u;
    }
    for (uint sum = thread; sum < kStretches * kBlockCount; sum += kThreads)
    {
        gOver[sum] = 0u;
    }
    if (over && thread < kStretches)
    {
        uint end = (thread + 1u) * kStretch;
        gEnds[thread] = end < found ? BeginsAfter(gKeys[end]) : next < kFine ? BeginsAfter(next) : 0x7F7FFFFFu;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint k = thread; k < found; k += kThreads)
    {
        uint number = gPicked[gKeys[k] & (kSplatSorted - 1u)];
        float2 centre = splats[number].centre;
        uint look = splats[number].kind & 0xFFu;
        float2 axis = UnpackHalf2(splats[number].axis);
        float along = 1.0f / max(dot(axis, axis), 1e-4f);
        float corner = 0.70710678f * float(kSplatBlock);
        float radius = splats[number].radius;
        float reach = radius * (look == kParticleSpray || look == kParticleFlame ? 1.41421356f : 1.0f) + corner;
        float thick = 0.0f;
        float front = splats[number].front;
        float thickness = splats[number].thickness;
        if (over)
        {
            thick = splats[number].opacity * PuffAsDisc(splats[number].kind);
        }
        for (uint block = 0u; block < kBlockCount; ++block)
        {
            float2 to = low + (float2(block % kSplatBlocks, block / kSplatBlocks) + 0.5f) * float(kSplatBlock) - centre;
            to -= axis * clamp(dot(to, axis) * along, -1.0f, 1.0f);
            float away2 = dot(to, to);
            if (away2 < reach * reach)
            {
                InterlockedOr(gMasks[block * kMaskWords + (k >> 5u)], 1u << (k & 31u));
                if (over)
                {
                    float far = (sqrt(away2) + corner) / radius;
                    float w = max(1.0f - far * far, 0.0f);
                    float all = min(thick * w * w, kMostOver) * kOverParts;
                    for (uint s = k / kStretch; s < kStretches; ++s)
                    {
                        float share = clamp((asfloat(gEnds[s]) - front) / thickness, least, 1.0f);
                        InterlockedAdd(gOver[s * kBlockCount + block], uint(all * share));
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// How many of the `count` soft ones sorted last are seen, by what lies over the blocks: they and those before them.
uint Seen(uint count, uint thread)
{
    if (thread == 0u)
    {
        gSeen = count;
        for (uint s = 0u; s * kStretch < count && gHidden == 0u; ++s)
        {
            uint thinnest = ~0u;
            for (uint block = 0u; block < kBlockCount; ++block)
            {
                thinnest = min(thinnest, gOver[kStretches * kBlockCount + block] + gOver[s * kBlockCount + block]);
            }
            if (thinnest >= uint(kHides * kOverParts))
            {
                gHidden = 1u;
                gSeen = min((s + 1u) * kStretch, count);
            }
        }
        for (uint b = 0u; b < kBlockCount; ++b)
        {
            gOver[kStretches * kBlockCount + b] += gOver[(kStretches - 1u) * kBlockCount + b];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    return gSeen;
}

// Of the tile's splats with keys in [from, limit] the first, as many as fit, in order; up to which key (`to`) that is all.
// How many. With `survey` all or none: `to` is `from` then. (`least`: Touch.)
uint Gather(ParticleTile lists[kSplatLevels], float2 low, uint from, uint limit, bool survey, float least, uint thread,
            out uint to)
{
    to = limit;
    GroupMemoryBarrierWithGroupSync(); // (all have read what the chunk before left)
    for (uint attempt = 0u; attempt < 6u; ++attempt)
    {
        if (thread == 0u)
        {
            gFound = 0u;
            gLast = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        Pick(lists, low, from, to, 0u, survey, thread);
        GroupMemoryBarrierWithGroupSync();
        if (gFound <= kSplatSorted || to - from < (1u << kPlaceBits))
        {
            break;
        }
        if (survey)
        {
            to = from;
            return 0u;
        }
        // Too many: the first slices of the keys that hold as many as fit; one that holds more itself is sliced again.
        uint slice = (((gLast - from) / kSlices >> kPlaceBits) + 1u) << kPlaceBits;
        if (thread < kSlices)
        {
            gSlices[thread] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        Pick(lists, low, from, to, slice, false, thread);
        GroupMemoryBarrierWithGroupSync();
        if (thread == 0u)
        {
            uint sum = gSlices[0];
            uint slices = 1u;
            while (slices < kSlices && sum + gSlices[slices] <= kSplatSorted)
            {
                sum += gSlices[slices];
                ++slices;
            }
            gLimit = slices >= kSlices ? to : from + slices * slice - 1u;
        }
        GroupMemoryBarrierWithGroupSync();
        to = min(gLimit, to);
    }
    uint found = min(gFound, kSplatSorted);

    // A bitonic sort, the places beyond the last as if behind all.
    uint size = 1u;
    while (size < found)
    {
        size <<= 1u;
    }
    for (uint block = 2u; block <= size; block <<= 1u)
    {
        for (uint half = block >> 1u; half > 0u; half >>= 1u)
        {
            // (In the first step of a block the second half is taken backwards, so that every step's order is the same
            // and a place that is not there never moves down.)
            bool turned = half == (block >> 1u);
            for (uint k = thread; k < size / 2u; k += kThreads)
            {
                uint a = (k / half) * (half * 2u) + k % half;
                uint b = turned ? (a / block) * block + block - 1u - (a % block) : a + half;
                if (b < found)
                {
                    uint x = gKeys[a];
                    uint y = gKeys[b];
                    if (y < x)
                    {
                        gKeys[a] = y;
                        gKeys[b] = x;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    Touch(found, low, !survey && from < kFine, least, to + 1u, thread);
    return found;
}

// Marks where the tile's surfaces lie among the soft splats.
void MarkSurfaces(float2 low, uint thread)
{
    Texture2D<float> viewDepth = ResourceDescriptorHeap[g.viewDepth];
    int2 guides = int2(d.depthWidth, d.depthHeight);
    float2 scale = float2(guides) / float2(d.width, d.height);
    int2 first = int2(round((low + 0.5f) * scale - d.jitter - 0.5f)) - 1;
    int2 last = int2(round((low + float(kSplatTile) - 0.5f) * scale - d.jitter - 0.5f)) + 1;
    uint2 size = uint2(last - first) + 1u;
    for (uint i = thread; i < size.x * size.y; i += kThreads)
    {
        float depth = viewDepth[clamp(first + int2(i % size.x, i / size.x), int2(0, 0), guides - 1)];
        if (depth > asfloat(gSoftFirst) && depth < asfloat(gSoftLast))
        {
            uint mark = WholeMarkOf(depth);
            InterlockedOr(gMarks[mark >> 5u], 1u << (mark & 31u));
        }
    }
}

uint EveryTwo(uint bits) // into one
{
    bits = (bits | (bits >> 1u)) & 0x55555555u;
    bits = (bits | (bits >> 1u)) & 0x33333333u;
    bits = (bits | (bits >> 2u)) & 0x0F0F0F0Fu;
    bits = (bits | (bits >> 4u)) & 0x00FF00FFu;
    return (bits | (bits >> 8u)) & 0x0000FFFFu;
}

void AddBound(uint bound)
{
    uint place = gBoundCount;
    while (place > 0u && gBounds[place - 1u] > bound)
    {
        --place;
    }
    if (place == 0u || gBounds[place - 1u] != bound)
    {
        for (uint k = gBoundCount; k > place; --k)
        {
            gBounds[k] = gBounds[k - 1u];
        }
        gBounds[place] = bound;
        ++gBoundCount;
    }
}

// One thread: the depths to note the soft splats at. They are of a ladder all tiles share, so that neighbours note the
// same; its rungs are as close as their number allows.
void ChooseDepths()
{
    // The other splats among them.
    uint a = WholeMarkOf(max(asfloat(gSoftFirst), asfloat(gFineFirst)));
    uint b = WholeMarkOf(min(asfloat(gSoftLast), asfloat(gFineLast)));
    bool fine = gFineLast > 0u && a <= b && gFineFirst < gSoftLast && gFineLast > gSoftFirst;
    // Two bounds around every mark; where that are too many, of every two marks one, and again.
    uint room = fine ? kNodeDepths - 3u : kNodeDepths;
    uint words = kMarkWords;
    uint level = 0u;
    for (; level < 10u; ++level)
    {
        uint n = 0u;
        uint carry = 0u;
        for (uint w = 0u; w < words; ++w)
        {
            uint used = gMarks[w];
            n += countbits(used | (used << 1u) | carry);
            carry = used >> 31u;
        }
        if (n + carry <= room)
        {
            break;
        }
        for (uint half = 0u; half < max(words / 2u, 1u); ++half)
        {
            gMarks[half] = EveryTwo(gMarks[2u * half]) | (words > 1u ? EveryTwo(gMarks[2u * half + 1u]) << 16u : 0u);
        }
        words = max(words / 2u, 1u);
    }
    uint last = 0u;
    for (uint word = 0u; word <= words; ++word)
    {
        uint used = word < words ? gMarks[word] : 0u;
        uint bounds = used | (used << 1u) | last;
        last = used >> 31u;
        while (bounds != 0u)
        {
            AddBound((word * 32u + firstbitlow(bounds)) << level);
            bounds &= bounds - 1u;
        }
    }
    if (fine)
    {
        uint left = kNodeDepths - gBoundCount;
        uint coarse = 0u;
        while ((b >> coarse) - (a >> coarse) + 2u > left)
        {
            ++coarse;
        }
        for (uint k = a >> coarse; k <= (b >> coarse) + 1u; ++k)
        {
            AddBound(k << coarse);
        }
    }
}

// Finds room for a chunk of so many (gChunk).
void FindRoom(uint count, uint thread)
{
    if (thread == 0u)
    {
        RWStructuredBuffer<ParticleTile> tiles = ResourceDescriptorHeap[g.tiles];
        uint size = kChunkHead + count + kBlockCount * ((count + 31u) >> 5u);
        uint first;
        InterlockedAdd(tiles[d.tileCount].count, size, first);
        first += d.tilesX[0] * d.tilesY[0] * 2u * kChunkKept;
        gChunk = first + size <= d.sortedCapacity ? first : kNoChunk;
    }
    GroupMemoryBarrierWithGroupSync();
}

// Of the sorted ones `count` from the place `from` on, `soft` of them soft, as a chunk at `at`.
void WriteChunk(uint at, uint from, uint count, uint soft, uint thread)
{
    RWStructuredBuffer<uint> sorted = ResourceDescriptorHeap[g.sorted];
    uint words = (count + 31u) >> 5u;
    if (thread == 0u)
    {
        sorted[at] = count | (soft << 16u);
        sorted[at + 1u] = kNoChunk;
    }
    for (uint k = thread; k < count; k += kThreads)
    {
        sorted[at + kChunkHead + k] = gPicked[gKeys[from + k] & (kSplatSorted - 1u)];
    }
    uint skipped = from & 31u;
    for (uint m = thread; m < kBlockCount * words; m += kThreads)
    {
        uint word = (from >> 5u) + m % words;
        uint block = (m / words) * kMaskWords;
        uint bits = gMasks[block + word] >> skipped;
        if (skipped > 0u && word + 1u < kMaskWords)
        {
            bits |= gMasks[block + word + 1u] << (32u - skipped);
        }
        sorted[at + kChunkHead + count + m] = bits;
    }
}

// Into the list of a pass that looks through the sorted tiles.
void AddTo(uint stage, uint number)
{
    RWByteAddressBuffer stages = ResourceDescriptorHeap[g.stages];
    uint args = stage * kStageWords * 4u;
    uint place;
    stages.InterlockedAdd(args + 12u, 1u, place);
    stages.InterlockedMax(args, min(place + 1u, kParticleGroupsWide));
    stages.InterlockedMax(args + 4u, place / kParticleGroupsWide + 1u);
    stages.Store((kStages * kStageWords + stage * d.tilesX[0] * d.tilesY[0] + place) * 4u, number);
}

[numthreads(kThreads, 1, 1)]
void Main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    d = LoadDrawFrame();
    ByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
    uint number = ParticleGroupIndex(group);
    if (number >= counters.Load(kCounterTiles * 4u))
    {
        return;
    }
    StructuredBuffer<uint> occupied = ResourceDescriptorHeap[g.occupied];
    RWStructuredBuffer<ParticleTile> tiles = ResourceDescriptorHeap[g.tiles];
    uint at = occupied[number];
    uint2 tile = uint2(at % d.tilesX[0], at / d.tilesX[0]);
    ParticleTile lists[kSplatLevels];
    for (uint level = 0u; level < kSplatLevels; ++level)
    {
        lists[level] = tiles[TileIndex(d, level, tile >> (2u * level))];
        lists[level].count = min(lists[level].count, lists[level].filled); // (of a crowd not all came)
    }
    float2 low = float2(tile * kSplatTile);
    if (thread == 0u)
    {
        gSoft = gFine = gRich = 0u;
        gSoftFirst = gSoftLeast = gFineFirst = 0x7F7FFFFFu;
        gSoftLast = gFineLast = gSoftMost = 0u;
        gBoundCount = 0u;
        gHidden = 0u;
    }
    if (thread < kBlockCount)
    {
        gOver[kStretches * kBlockCount + thread] = 0u;
    }
    if (thread < kMarkWords)
    {
        gMarks[thread] = 0u;
    }
    SortedTile t = (SortedTile)0;
    t.soft = kNoChunk;
    t.fine = kNoChunk;
    uint2 kept = number * 2u * kChunkKept + uint2(0u, kChunkKept); // the room for its nearest ones of either kind
    uint to;
    uint found = Gather(lists, low, 0u, ~0u, true, 0.0f, thread, to);
    bool once = to == ~0u && gSoft <= kStretch;
    if (once && found > 0u)
    {
        // All of them at once.
        FindRoom(found, thread);
        uint2 of = uint2(gSoft, found - gSoft);
        if (gChunk != kNoChunk)
        {
            WriteChunk(gChunk, 0u, found, of.x, thread);
            t.soft = of.x > 0u ? gChunk : kNoChunk;
            t.fine = of.y > 0u ? gChunk : kNoChunk;
        }
        else
        {
            if (of.x > 0u)
            {
                WriteChunk(kept.x, 0u, min(of.x, kSplatsKept), min(of.x, kSplatsKept), thread);
                t.soft = kept.x;
            }
            if (of.y > 0u)
            {
                WriteChunk(kept.y, of.x, min(of.y, kSplatsKept), 0u, thread);
                t.fine = kept.y;
            }
        }
    }
    else if (!once)
    {
        // In rounds, the soft ones and the others each on their own, as far as they are seen.
        RWStructuredBuffer<uint> sorted = ResourceDescriptorHeap[g.sorted];
        for (uint kind = 0u; kind < 2u; ++kind)
        {
            uint from = kind == 0u ? 0u : kFine;
            uint end = kind == 0u ? kFine - 1u : ~0u;
            uint before = kNoChunk;
            for (uint round = 0u; round < kSortRounds; ++round)
            {
                float least = before != kNoChunk ? kOneOfMany : 0.0f;
                found = Gather(lists, low, from, end, false, least, thread, to);
                if (found > 0u)
                {
                    found = kind == 0u ? Seen(found, thread) : found;
                    FindRoom(found, thread);
                    uint chunk = gChunk;
                    bool full = chunk == kNoChunk;
                    if (full && before != kNoChunk)
                    {
                        break;
                    }
                    if (full)
                    {
                        chunk = kind == 0u ? kept.x : kept.y;
                        found = min(found, kSplatsKept);
                    }
                    WriteChunk(chunk, 0u, found, kind == 0u ? found : 0u, thread);
                    if (before == kNoChunk)
                    {
                        t.soft = kind == 0u ? chunk : t.soft;
                        t.fine = kind == 0u ? t.fine : chunk;
                    }
                    else if (thread == 0u)
                    {
                        sorted[before + 1u] = chunk;
                    }
                    before = chunk;
                    if (full)
                    {
                        break;
                    }
                }
                if (to >= end || (kind == 0u && gHidden != 0u))
                {
                    break;
                }
                from = to + 1u;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    if (t.soft != kNoChunk)
    {
        MarkSurfaces(low, thread);
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread > 0u)
    {
        return;
    }
    if (t.soft != kNoChunk)
    {
        ChooseDepths();
        // Where the folds of all of them are wider than two pixels, or all are so thin that nobody sees them, fewer
        // nodes show as much.
        float texel = asfloat(gSoftLeast) / (float(kPuffNoise) * kFolds);
        t.cells = kNodeCells / (texel >= 4.0f * float(kNodeStep) ? 4u : texel >= 2.0f * float(kNodeStep) ? 2u : 1u);
        t.cells = asfloat(gSoftMost) < (gSoft >= kCrowd ? kThinCrowd : kThin) ? min(t.cells, kNodeCells / 2u) : t.cells;
        t.first = asfloat(gSoftFirst);
        t.last = asfloat(gSoftLast);
        t.depthCount = gBoundCount;
        t.depthCells = DepthCells(t.cells, t.depthCount);
        for (uint k = 0u; k < kNodeDepths; ++k)
        {
            t.depths[k >> 1u] |= (k < gBoundCount ? gBounds[k] : kNoDepth) << (16u * (k & 1u));
        }
        AddTo(kStageSoft, number);
    }
    t.counts = min(gSoft, 0xFFFFu) | (min(gFine, 0xFFFFu) << 16u);
    if (gSoft + gFine > 0u)
    {
        AddTo(gRich != 0u ? kStageRich : kStagePlain, number);
    }
    RWStructuredBuffer<SortedTile> sortedTiles = ResourceDescriptorHeap[g.sortedTiles];
    sortedTiles[number] = t;
}
