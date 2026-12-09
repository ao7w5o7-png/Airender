// The slots of streamed clustered instances that changed hands since the last frame, and the instances the render
// origin moved (WorldShared.h), one thread per record: the instance's ClusterInstanceData (inactive where the slot was
// given back) and its scene InstanceData; with a partitioned TLAS its bounds and partition, and its TLAS instance
// marked for ClusterTlasOps to write again.

#include "air/renderer/shader/WorldShared.h"

[[vk::push_constant]] ConstantBuffer<ClusterInstanceUpdateConstants> g : register(b0);

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.count)
    {
        return;
    }
    ByteAddressBuffer records = ResourceDescriptorHeap[g.records];
    ClusterInstanceRecord r = records.Load<ClusterInstanceRecord>(g.offset + id.x * kClusterInstanceRecordBytes);
    RWStructuredBuffer<ClusterInstanceData> instances = ResourceDescriptorHeap[g.instances];
    RWStructuredBuffer<InstanceData> sceneInstances = ResourceDescriptorHeap[g.sceneInstances];
    instances[r.slot] = r.cluster;
    sceneInstances[g.firstScene + r.slot] = r.scene;
    if (g.bounds != 0u)
    {
        RWStructuredBuffer<float4> bounds = ResourceDescriptorHeap[g.bounds];
        RWStructuredBuffer<uint> partitions = ResourceDescriptorHeap[g.partitions];
        RWByteAddressBuffer held = ResourceDescriptorHeap[g.held];
        bounds[r.slot * 2u] = float4(r.boundsMin.xyz, 0.0f);
        bounds[r.slot * 2u + 1u] = float4(r.boundsMax.xyz, 0.0f);
        partitions[g.firstTlas + r.slot] = asuint(r.boundsMin.w);
        held.Store((g.firstTlas + r.slot) * 64u + 48u, 1u);
    }
}
