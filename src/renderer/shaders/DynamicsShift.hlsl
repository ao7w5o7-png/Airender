// The render origin moved (docs/architecture.md §8.29): every body moves by -shift in the GPU's coordinates, where the
// CPU moved everything else, so that nothing jumps and no motion vector sees the move. One group: a thread takes a ball
// and a collider, thread 0 the walker and the detail grid's corner. (The particles' bodies move in their own pass.)

#include "air/renderer/shader/ClusterShared.h"
#include "air/renderer/shader/DynamicsShared.h"
#include "DynamicsShift.hlsli"

[[vk::push_constant]] ConstantBuffer<DynamicsShiftConstants> g : register(b0);

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i < g.ballCount)
    {
        RWStructuredBuffer<BallState> balls = ResourceDescriptorHeap[g.balls];
        BallState s = balls[i];
        s.position -= g.shift;
        balls[i] = s;
        ShiftInstance(g.instances, g.descs, g.firstBall + i, g.shift);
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
