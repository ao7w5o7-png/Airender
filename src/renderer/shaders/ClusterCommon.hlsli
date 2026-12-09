// Helpers of the clustered geometry passes (ClusterShared.h, renderer::ClusterScene).
#ifndef AIR_CLUSTER_COMMON_HLSLI
#define AIR_CLUSTER_COMMON_HLSLI

#include "air/renderer/shader/ClusterShared.h"
#include "air/renderer/shader/SceneShared.h"

// The detail grid's words, for ClusterLod.hlsli.
uint DetailGridWord(uint grid, uint index)
{
    ByteAddressBuffer words = ResourceDescriptorHeap[grid];
    return words.Load(index * 4u);
}

#include "air/renderer/shader/ClusterLod.hlsli"

uint ClusterMix(uint h)
{
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    h *= 0x846CA68Bu;
    h ^= h >> 16u;
    return h;
}

// Where clustered instance `i`'s BLAS lies, as ClusterScan decided (`verdict`, kClusterBlas*): its mesh's coarse BLAS,
// a shared level's, the frame's arena, or its block (ClusterBlasRecord).
uint2 ClusterBlasAddress(uint i, uint mesh, uint verdict, uint coarseAddresses, uint sharedAddresses,
                         uint arenaAddresses, uint records)
{
    if (verdict == kClusterBlasCoarse)
    {
        StructuredBuffer<uint2> coarse = ResourceDescriptorHeap[coarseAddresses];
        return coarse[mesh];
    }
    if ((verdict & kClusterBlasShared) == kClusterBlasShared)
    {
        StructuredBuffer<uint2> levels = ResourceDescriptorHeap[sharedAddresses];
        return levels[verdict & kClusterBlasIndexMask];
    }
    if ((verdict & kClusterBlasArena) != 0u)
    {
        StructuredBuffer<uint2> arena = ResourceDescriptorHeap[arenaAddresses];
        return arena[verdict & kClusterBlasIndexMask];
    }
    StructuredBuffer<ClusterBlasRecord> blocks = ResourceDescriptorHeap[records];
    ClusterBlasRecord record = blocks[i];
    return uint2(record.addressLow, record.addressHigh);
}

// Whether the frame builds the instance's BLAS (in its block or in the arena): one of the verdict's high bits alone.
bool ClusterBlasBuiltNow(uint verdict)
{
    uint high = verdict >> 30u;
    return high == 1u || high == 2u;
}

// A picked cluster's part of its instance's hash (ClusterBlasBuilt): a 64-bit hash of its slot, which the instance's
// picks sum in whatever order they come. The slot says which cluster: a slot holds another group's cluster only frames
// after its group was evicted (a load takes slots as it uploads and turns resident once its CLAS sizes came back), and
// in the frame of the eviction every instance that picked it picks otherwise (the scan builds it again) or is not
// traversed (and is built again once it is).
uint64_t ClusterPickHash(uint slot)
{
    uint low = ClusterMix(slot * 0x9E3779B1u + 0x7F4A7C15u);
    uint high = ClusterMix((slot ^ 0xC2B2AE3Du) * 0x85EBCA77u);
    return uint64_t(low) | (uint64_t(high) << 32);
}

#endif
