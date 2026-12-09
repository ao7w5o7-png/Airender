// The render origin moved (docs/architecture.md §8.29): every body moves by -shift in the GPU's coordinates, where the
// CPU moved everything else, so that nothing jumps and no motion vector sees the move. A thread per leaf; the first
// threads also take a ball, a collider, and thread 0 the walker and the detail grid's corner.

#include "air/renderer/shader/ClusterShared.h"
#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/SceneShared.h"

[[vk::push_constant]] ConstantBuffer<DynamicsShiftConstants> g : register(b0);

// A body's InstanceData (its transform and the one before, so that its motion vector stays its own motion) and its TLAS
// instance's translation.
void ShiftInstance(uint index)
{
    RWStructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    InstanceData d = instances[index];
    d.objectToWorld0.w -= g.shift.x;
    d.objectToWorld1.w -= g.shift.y;
    d.objectToWorld2.w -= g.shift.z;
    d.previousToWorld0.w -= g.shift.x;
    d.previousToWorld1.w -= g.shift.y;
    d.previousToWorld2.w -= g.shift.z;
    instances[index] = d;
    RWByteAddressBuffer descs = ResourceDescriptorHeap[g.descs];
    uint at = index * 64u;
    descs.Store(at + 12u, asuint(d.objectToWorld0.w));
    descs.Store(at + 28u, asuint(d.objectToWorld1.w));
    descs.Store(at + 44u, asuint(d.objectToWorld2.w));
}

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i < g.leafCount)
    {
        RWStructuredBuffer<LeafState> leaves = ResourceDescriptorHeap[g.leaves];
        LeafState s = leaves[i];
        s.position -= g.shift;
        leaves[i] = s;
        ShiftInstance(g.firstLeaf + i);
    }
    if (i < g.ballCount)
    {
        RWStructuredBuffer<BallState> balls = ResourceDescriptorHeap[g.balls];
        BallState s = balls[i];
        s.position -= g.shift;
        balls[i] = s;
        ShiftInstance(g.firstBall + i);
    }
    if (i < kMaxColliders)
    {
        RWStructuredBuffer<Collider> colliders = ResourceDescriptorHeap[g.colliders];
        Collider c = colliders[i];
        c.a -= g.shift;
        c.b -= g.shift;
        colliders[i] = c;
    }
    if (i == 0u)
    {
        RWStructuredBuffer<WalkerState> walkers = ResourceDescriptorHeap[g.walker];
        WalkerState w = walkers[0];
        w.hip -= g.shift;
        w.feet[0].xyz -= g.shift;
        w.feet[1].xyz -= g.shift;
        walkers[0] = w;
        if (g.detailGrid != kNoDetailGrid)
        {
            RWByteAddressBuffer grid = ResourceDescriptorHeap[g.detailGrid];
            grid.Store3(0u, asuint(asfloat(grid.Load3(0u)) - g.shift));
        }
    }
}
