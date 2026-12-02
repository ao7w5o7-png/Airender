// The frame's TLAS instances: the regular instances as the CPU wrote them, then every clustered instance
// with its own cluster BLAS of this frame, or its mesh's coarse BLAS.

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
    StructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    StructuredBuffer<uint> traversed = ResourceDescriptorHeap[g.traversedFlags];
    StructuredBuffer<uint2> blas = ResourceDescriptorHeap[g.blasAddresses];
    StructuredBuffer<uint2> coarse = ResourceDescriptorHeap[g.coarseAddresses];
    ClusterInstanceData instance = instances[i];
    uint2 address = traversed[i] != 0u && counts[i] > 0u ? blas[i] : coarse[instance.mesh];
    uint at = id.x * 64u;
    descs.Store4(at, asuint(instance.objectToWorld0));
    descs.Store4(at + 16u, asuint(instance.objectToWorld1));
    descs.Store4(at + 32u, asuint(instance.objectToWorld2));
    // InstanceID (24 bits) | mask << 24, hit group offset (24 bits) | flags << 24 (cull disable, force opaque).
    descs.Store4(at + 48u, uint4((instance.tlasIndex & 0xFFFFFFu) | (0xFFu << 24u), (0x1u | 0x4u) << 24u, address.x,
                                 address.y));
}
