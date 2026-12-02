// The level of detail of every clustered instance, step one: an instance whose finer groups are all fine
// enough for the camera takes its mesh's coarse BLAS (the coarsest groups, shared by its instances);
// the others start a traversal of their mesh's trees at the roots.

#include "ClusterCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<ClusterSeedConstants> g : register(b0);

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.view.instanceCount)
    {
        return;
    }
    StructuredBuffer<ClusterInstanceData> instances = ResourceDescriptorHeap[g.instances];
    StructuredBuffer<ClusterMeshData> meshes = ResourceDescriptorHeap[g.meshes];
    StructuredBuffer<uint> roots = ResourceDescriptorHeap[g.roots];
    RWStructuredBuffer<uint2> queue = ResourceDescriptorHeap[g.queueOut];
    RWStructuredBuffer<ClusterQueueState> state = ResourceDescriptorHeap[g.state];
    RWStructuredBuffer<uint> traversed = ResourceDescriptorHeap[g.traversedFlags];

    ClusterInstanceData instance = instances[id.x];
    ClusterMeshData mesh = meshes[instance.mesh];
    bool coarse = mesh.fineError <= 0.0f ||
                  ClusterFineEnough(g.view, instance, mesh.fineCenter, mesh.fineRadius, mesh.fineError);
    traversed[id.x] = coarse ? 0u : 1u;
    if (coarse)
    {
        return;
    }
    InterlockedAdd(state[0].groupsX, 1u); // ClusterFeedback::traversed
    for (uint r = 0u; r < mesh.rootCount; ++r)
    {
        uint slot;
        InterlockedAdd(state[1].count, 1u, slot);
        if (slot >= g.maxQueue)
        {
            state[0].groupsZ = 1u; // ClusterFeedback::overflow
            return;
        }
        queue[slot] = uint2(id.x, roots[mesh.firstRoot + r]);
        if (slot % kClusterTraverseGroupSize == 0u)
        {
            InterlockedAdd(state[1].groupsX, 1u);
        }
    }
}
