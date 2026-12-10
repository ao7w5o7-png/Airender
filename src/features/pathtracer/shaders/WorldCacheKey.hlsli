// The world radiance cache's keys (WorldCache.hlsli, docs/architecture.md §8.35), shared by HLSL and C++ (see
// air/renderer/shader/HlslCompat.h; Sampling.hlsli's Pcg before), so that the tests check the keys the passes make.
#ifndef AIR_PT_WORLD_CACHE_KEY_HLSLI
#define AIR_PT_WORLD_CACHE_KEY_HLSLI

#include "HybridIndirectShared.h"

struct CacheKey
{
    uint bucket;      // its slots begin at bucket * kCacheBucketSlots
    uint fingerprint; // nonzero
};

// The key of the cell at integer world position (x, y, z) of `level` (cells of 2^level metres) whose surfaces face
// `direction` (the normal's main axis and its sign, 0 - 5), in a table of `buckets` buckets (a power of two). The
// bucket and the fingerprint come from two independent hashes: a fingerprint made from the bucket's own hash told the
// cells of a bucket apart by that hash's other bits alone (16 at 2^16 buckets), so that a lookup in a full bucket took
// another cell's light about once in 8000.
AIR_INLINE CacheKey CacheKeyOf(int level, uint direction, int x, int y, int z, uint buckets)
{
    uint levelDirection = uint(level - kCacheMinLevel) | (direction << 8u);
    uint h = Pcg(uint(x) ^ Pcg(uint(y) ^ Pcg(uint(z) ^ Pcg(levelDirection))));
    uint check = Pcg(uint(z) + Pcg(uint(x) + Pcg(uint(y) + Pcg(levelDirection ^ 0x6A09E667u))));
    CacheKey k;
    k.bucket = h & (buckets - 1u);
    k.fingerprint = check | 1u;
    return k;
}

#endif
