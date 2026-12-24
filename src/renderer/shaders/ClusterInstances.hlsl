// The frame's TLAS instances: the regular instances as the CPU wrote them, then every clustered instance with its
// own cluster BLAS (in its block, kept or built again, or in the frame's arena) or one its mesh's instances share
// (the coarse BLAS, a shared level's), as ClusterScan decided.

#include "ClusterCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<ClusterInstanceConstants> g : register(b0);

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer descs = ResourceDescriptorHeap[g.descs];
    if (id.x < g.regularCount)
    {
        ByteAddressBuffer regular = ResourceDescriptorHeap[g.regularDescs];
        [unroll]
        for (uint q = 0u; q < 4u; ++q)
        {
            descs.Store4(id.x * 64u + q * 16u, regular.Load4(id.x * 64u + q * 16u));
        }
        return;
    }
    uint i = id.x - g.regularCount;
    if (i >= g.clusterCount)
    {
        return;
    }
    StructuredBuffer<ClusterInstanceData> instances = ResourceDescriptorHeap[g.instances];
    StructuredBuffer<uint> verdicts = ResourceDescriptorHeap[g.verdicts];
    ClusterInstanceData instance = instances[i];
    uint2 address = ClusterBlasAddress(i, instance.mesh, verdicts[i], g.coarseAddresses, g.sharedAddresses,
                                       g.arenaAddresses, g.records);
    uint at = id.x * 64u;
    descs.Store4(at, asuint(instance.objectToWorld0));
    descs.Store4(at + 16u, asuint(instance.objectToWorld1));
    descs.Store4(at + 32u, asuint(instance.objectToWorld2));
    // InstanceID (24 bits) | mask << 24, hit group offset (24 bits) | flags << 24 (cull disable, force opaque but for
    // an instance with cutouts: its CLAS say which clusters are opaque).
    uint mask = (instance.flags & kClusterInstanceFoliage) != 0u ? kInstanceMaskFoliage
                : (instance.flags & kClusterInstanceSways) != 0u ? kInstanceMaskSways
                                                                   : kInstanceMaskStatic;
    if ((instance.flags & kClusterInstanceHidden) != 0u) // an empty or dropped slot of streamed instances: inactive
    {
        mask = 0u;
        address = uint2(0u, 0u);
    }
    uint flags = (instance.flags & kClusterInstanceCutout) != 0u ? 0x1u : 0x1u | 0x4u;
    descs.Store4(at + 48u, uint4((instance.tlasIndex & 0xFFFFFFu) | (mask << 24u), flags << 24u, address.x, address.y));
}
