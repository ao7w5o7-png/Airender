// The world radiance cache of the hybrid's GI and reflections (docs/architecture.md §8.35, HybridIndirectShared.h):
// the light arriving at the scene's surfaces, kept in the cells of a hash table (path space filtering, Binder, Fricke
// and Keller 2019; a hashed radiance cache, Gautron 2020) whose cells grow with their distance from the camera (Boisse
// et al. 2023), so that one spans about as many pixels wherever it lies and a large world fits a bounded table.
//
// A cell is the key (level, the normal's main direction of six, the integer cell of the world position at that level's
// size 2^level metres). It is anchored in the world, not in the render origin: positions are relative to the origin,
// which moves by whole steps of 2^kCacheMaxLevel metres (docs/architecture.md §8.29), so the cell of
// position + origin is that of (position + originRest) / size plus originCells * 2^(kCacheMaxLevel - level), exact in
// integers. A key lives in its bucket of kCacheBucketSlots slots as a 32-bit fingerprint (0: empty); lookups scan the
// whole bucket. A cell not trained for more than IndirectFrame::maxAge frames is forgotten: its light is unknown
// again, and a new cell may take its slot when its bucket has no free one. Nothing ever sweeps the table, so the cache
// costs what the frame's rays touch, however large the world.
//
// A cell keeps irradiances / pi (nits): `beyond`, what does not reach it straight from the emitters and the sun (the
// sky and the light other surfaces reflect), and `total`, all of it (CacheCell). The hits of the GI's and the
// reflections' rays train them: their next event estimation samples the direct light; a continuation in a cosine
// direction samples `beyond`: the cache's own light at the surface it reaches (its albedo times that cell's `total`)
// or the sky, every bounce after the first through the cache's feedback. A frame's samples add up in 32-bit fixed
// point, and the cells they touched go on a list, over which the update pass (IndirectCacheUpdate.hlsl) folds them
// into each cell's running means: a slow one of `beyond`, which the hits show, and a fast one of `total`, which the
// bounces read, so that light passed over many bounces arrives within a few of its blends.
//
// The including shader declares `g` with cacheKeys, cacheCells, cacheSums, cacheList and cacheArgs
// (IndirectConstants), and includes Sampling.hlsli (Pcg, Rand, MakeFrame) before.
#ifndef AIR_PT_WORLD_CACHE_HLSLI
#define AIR_PT_WORLD_CACHE_HLSLI

#include "HybridIndirectShared.h"
#include "PackUnit.hlsli"
#include "WorldCacheKey.hlsli"

// The cell of a point p (relative to the render origin) on a surface of geometric normal n at `distance` from the
// camera. u jitters the level (u.x: the level's fraction decides between the two nearest) and the position in the
// surface's plane (u.yz, by up to half a cell), so that lookups and training blend neighbouring cells and levels
// instead of showing their edges.
CacheKey CacheKeyAt(IndirectFrame q, float3 p, float3 n, float distance, float3 u)
{
    int level = clamp(int(floor(log2(max(distance * q.cellScale, 1e-6f)) + u.x)), kCacheMinLevel, kCacheMaxLevel);
    float size = exp2(float(level));
    Frame plane = MakeFrame(n);
    float3 jittered = p + (plane.t * (u.y - 0.5f) + plane.b * (u.z - 0.5f)) * size;
    int3 cell = int3(floor((jittered + q.originRest) / size));
    cell += int3(q.originCellX, q.originCellY, q.originCellZ) << (kCacheMaxLevel - level);
    float3 a = abs(n);
    uint axis = a.x >= a.y && a.x >= a.z ? 0u : (a.y >= a.z ? 1u : 2u);
    float along = axis == 0u ? n.x : (axis == 1u ? n.y : n.z);
    uint direction = axis * 2u + (along < 0.0f ? 1u : 0u);
    return CacheKeyOf(level, direction, cell.x, cell.y, cell.z, q.buckets);
}

// A bucket's slots: their fingerprints and the cache frames they were last trained in.
struct CacheBucket
{
    uint fingerprint[kCacheBucketSlots];
    uint frame[kCacheBucketSlots];
};

CacheBucket LoadBucket(RWByteAddressBuffer keys, uint base)
{
    CacheBucket b;
    [unroll]
    for (uint i = 0u; i < kCacheBucketSlots; i += 2u)
    {
        uint4 v = keys.Load4((base + i) * 8u);
        b.fingerprint[i] = v.x;
        b.frame[i] = v.y;
        b.fingerprint[i + 1u] = v.z;
        b.frame[i + 1u] = v.w;
    }
    return b;
}

// The slot holding the cell, kInvalidIndex where it is not in the cache.
uint CacheFind(CacheKey k)
{
    RWByteAddressBuffer keys = ResourceDescriptorHeap[g.cacheKeys];
    uint base = k.bucket * kCacheBucketSlots;
    CacheBucket b = LoadBucket(keys, base);
    uint slot = kInvalidIndex;
    [unroll]
    for (uint i = 0u; i < kCacheBucketSlots; ++i)
    {
        slot = b.fingerprint[i] == k.fingerprint ? base + i : slot;
    }
    return slot;
}

// The slot holding the cell, taken for it if it is new: a free one, else that of the bucket's cell trained longest
// ago (more than maxAge frames); kInvalidIndex where none is. Every thread tries the free slots in the same order, so
// two threads inserting the same cell meet at the same slot (the update pass is the only one to free slots).
uint CacheInsert(IndirectFrame q, CacheKey k)
{
    RWByteAddressBuffer keys = ResourceDescriptorHeap[g.cacheKeys];
    uint base = k.bucket * kCacheBucketSlots;
    CacheBucket b = LoadBucket(keys, base);
    uint oldest = kInvalidIndex;
    uint oldestAge = q.maxAge;
    [unroll]
    for (uint i = 0u; i < kCacheBucketSlots; ++i)
    {
        if (b.fingerprint[i] == k.fingerprint)
        {
            return base + i;
        }
        uint age = q.cacheFrame - b.frame[i];
        if (b.fingerprint[i] != 0u && age > oldestAge)
        {
            oldest = i;
            oldestAge = age;
        }
    }
    for (uint j = 0u; j < kCacheBucketSlots; ++j)
    {
        if (b.fingerprint[j] == 0u)
        {
            uint original;
            keys.InterlockedCompareExchange((base + j) * 8u, 0u, k.fingerprint, original);
            if (original == 0u)
            {
                keys.Store((base + j) * 8u + 4u, q.cacheFrame); // new: not forgotten before its first update
            }
            if (original == 0u || original == k.fingerprint)
            {
                return base + j;
            }
        }
    }
    if (oldest != kInvalidIndex)
    {
        uint original;
        keys.InterlockedCompareExchange((base + oldest) * 8u, b.fingerprint[oldest], k.fingerprint, original);
        if (original == b.fingerprint[oldest])
        {
            keys.Store((base + oldest) * 8u + 4u, q.cacheFrame);
        }
        if (original == b.fingerprint[oldest] || original == k.fingerprint)
        {
            return base + oldest;
        }
    }
    return kInvalidIndex;
}

// A slot's light: unknown (0 samples) where the slot went to another cell this frame, or where its cell has gone
// untrained for more than maxAge frames.
CacheCell CacheLoad(IndirectFrame q, uint slot, CacheKey k)
{
    RWByteAddressBuffer keys = ResourceDescriptorHeap[g.cacheKeys];
    StructuredBuffer<CacheCell> cells = ResourceDescriptorHeap[g.cacheCells];
    uint frame = keys.Load(slot * 8u + 4u);
    CacheCell cell = cells[slot];
    if (cell.key != k.fingerprint || q.cacheFrame - frame > q.maxAge)
    {
        cell = (CacheCell)0;
    }
    return cell;
}

// The light of the cell at p (CacheKeyAt's jitter u) or, where that cell does not know it (not in the cache, new this
// frame, forgotten), of the cell at the other of the two levels the jitter picks between at this distance, which the
// training reaches as often: light read as none where it is unknown darkens every bounce after it.
CacheCell CacheLookup(IndirectFrame q, float3 p, float3 n, float distance, float3 u)
{
    float level = log2(max(distance * q.cellScale, 1e-6f));
    float other = u.x < 1.0f - frac(level) ? 0.99999f : 0.0f; // the upper level where u picked the lower, and back
    CacheCell cell = (CacheCell)0;
    [unroll]
    for (uint attempt = 0u; attempt < 2u; ++attempt)
    {
        CacheKey key = CacheKeyAt(q, p, n, distance, float3(attempt == 0u ? u.x : other, u.y, u.z));
        uint slot = CacheFind(key);
        if (slot != kInvalidIndex)
        {
            cell = CacheLoad(q, slot, key);
            if (cell.total.w > 0.0f)
            {
                break;
            }
        }
    }
    return cell;
}

// Adds light to a part of this frame's sums of a slot (kCacheDirect ..): fixed point, rounded stochastically, so that
// the sums' mean stays unbiased.
void CacheAddLight(uint slot, uint part, float3 light, float exposure, AIR_INOUT(uint) seed)
{
    RWByteAddressBuffer sums = ResourceDescriptorHeap[g.cacheSums];
    uint at = slot * kCacheSumBytes + part * 16u;
    float3 v = clamp(light * exposure, 0.0f, kCacheMaxSample) * kCacheFixedPoint;
    v = select(isnan(v), 0.0f, v);
    uint3 fixed = uint3(floor(v + Rand(seed)));
    sums.InterlockedAdd(at + 0u, fixed.x);
    sums.InterlockedAdd(at + 4u, fixed.y);
    sums.InterlockedAdd(at + 8u, fixed.z);
}

// Puts a slot on the frame's list of trained cells, the first thread that touched it this frame.
void CacheList(IndirectFrame q, uint slot)
{
    RWByteAddressBuffer list = ResourceDescriptorHeap[g.cacheList];
    uint index;
    list.InterlockedAdd(0u, 1u, index);
    if (index < q.listCapacity)
    {
        list.Store(4u + index * 4u, slot);
        if (index % kCacheUpdateGroup == 0u)
        {
            RWByteAddressBuffer args = ResourceDescriptorHeap[g.cacheArgs];
            args.InterlockedAdd(0u, 1u);
        }
    }
}

// Adds a sample of a cell's direct light (kCacheDirect) or of the light beyond (kCacheBeyond) to this frame's sums and
// counts it; false where the part is full this frame. Every trained hit adds a direct sample: the first of the frame
// puts the slot on the list of trained cells (`first`).
bool CacheAddSample(IndirectFrame q, uint slot, uint part, float3 light, float exposure, AIR_INOUT(uint) seed,
                    out bool first)
{
    first = false;
    if (slot == kInvalidIndex)
    {
        return false;
    }
    RWByteAddressBuffer sums = ResourceDescriptorHeap[g.cacheSums];
    uint at = slot * kCacheSumBytes + part * 16u;
    uint count;
    sums.InterlockedAdd(at + 12u, 1u, count);
    if (part == kCacheDirect && count == 0u)
    {
        first = true;
        CacheList(q, slot);
    }
    if (CacheTrainedHits(count) >= kCacheMaxCount)
    {
        sums.InterlockedAdd(at + 12u, 0xFFFFFFFFu); // full for this frame: the sums would overflow
        return false;
    }
    CacheAddLight(slot, part, light, exposure, seed);
    return true;
}

bool CacheAddSample(IndirectFrame q, uint slot, uint part, float3 light, float exposure, AIR_INOUT(uint) seed)
{
    bool first;
    return CacheAddSample(q, slot, part, light, exposure, seed, first);
}

// A trained hit's direct light sample (CacheAddSample, kCacheDirect); the first of the frame also leaves its point and
// geometric normal for the cell's own rays (kCachePoint, PathTracer.Indirect.CacheTrace).
void CacheAddDirect(IndirectFrame q, uint slot, float3 light, float exposure, float3 position, float3 normal,
                    AIR_INOUT(uint) seed)
{
    bool first;
    CacheAddSample(q, slot, kCacheDirect, light, exposure, seed, first);
    if (first && q.ownRays > 0u)
    {
        RWByteAddressBuffer sums = ResourceDescriptorHeap[g.cacheSums];
        sums.Store4(slot * kCacheSumBytes + kCachePoint * 16u, uint4(asuint(position), IndirectPackUnit(normal)));
    }
}

// Asks for the light beyond (CacheCell::beyond, not `total`) at a point no ray needs to land at (the ground under the
// raster grass, which is in no TLAS): the cell's own rays start there this frame (PathTracer.Indirect.AskedTrace),
// also where a hit of a pass before trained it (which leaves a point only for cells that trace without being asked).
// It adds no sample.
void CacheAsk(IndirectFrame q, uint slot, float3 position, float3 normal)
{
    if (slot == kInvalidIndex)
    {
        return;
    }
    RWByteAddressBuffer sums = ResourceDescriptorHeap[g.cacheSums];
    uint at = slot * kCacheSumBytes;
    uint before;
    sums.InterlockedOr(at + kCacheDirect * 16u + 12u, kCacheAsked, before);
    if (CacheAskLeavesPoint(before))
    {
        sums.Store4(at + kCachePoint * 16u, uint4(asuint(position), IndirectPackUnit(normal)));
    }
    if (CacheAskLists(before))
    {
        CacheList(q, slot);
    }
}

#endif
