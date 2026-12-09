// The frame's bodies (docs/architecture.md §8.28), one group: the balls thrown this frame start, every ball takes its
// steps, the walker's feet step under the camera, and the colliders the leaves meet are written. It also clears the
// frame's counters for DynamicsLeaves.hlsl.

#include "DynamicsCommon.hlsli"

Collider LoadCollider(uint index)
{
    RWStructuredBuffer<Collider> colliders = ResourceDescriptorHeap[f.colliders];
    return colliders[index];
}

#include "air/renderer/shader/DynamicsStep.hlsli"
#include "DynamicsWrite.hlsli"

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    LoadFrame();
    RWStructuredBuffer<Collider> colliders = ResourceDescriptorHeap[f.colliders];
    Collider none = (Collider)0;
    uint i = id.x;
    if (i < kMaxBalls)
    {
        if (i >= f.ballCount)
        {
            colliders[kWalkerFeet + i] = none;
            return;
        }
        RWStructuredBuffer<BallState> balls = ResourceDescriptorHeap[f.balls];
        BallState s = balls[i];
        bool thrown = false;
        for (uint k = 0u; k < f.throwCount; ++k)
        {
            BallThrow t = f.throws[k];
            if (t.ball == i)
            {
                s.position = t.position;
                s.radius = t.radius;
                s.velocity = t.velocity;
                s.still = 0.0f;
                s.orientation = float4(0.0f, 0.0f, 0.0f, 1.0f);
                s.spin = float3(0.0f, 0.0f, 0.0f);
                s.flags = 0u;
                thrown = true;
            }
        }
        float3 position = s.position;
        float4 orientation = s.orientation;
        BallFrameStep(s, f.ballMass, f.wind, f.substeps, f.timeStep, f.bottom);
        bool visible = s.radius > 0.0f && (s.flags & kBodyLost) == 0u;
        bool moved = thrown || any(s.position != position) || any(s.orientation != orientation);
        if (moved || (s.flags & kBodyMoved) != 0u)
        {
            // A thrown ball jumps to where it was thrown from: no motion there.
            WriteInstance(f.firstBall + i, s.position, s.orientation, max(s.radius, 1e-3f),
                          visible ? kInstanceMaskBall : 0u, thrown || !moved);
        }
        s.flags = moved && !thrown ? (s.flags | kBodyMoved) : (s.flags & ~kBodyMoved);
        balls[i] = s;
        Collider c = none;
        if (visible)
        {
            c.a = s.position;
            c.b = s.position;
            c.radius = s.radius;
            c.velocity = s.velocity;
        }
        colliders[kWalkerFeet + i] = c;
    }
    else if (i == kMaxBalls)
    {
        RWStructuredBuffer<WalkerState> walkers = ResourceDescriptorHeap[f.walker];
        WalkerState w = walkers[0];
        Collider left;
        Collider right;
        WalkerFrameStep(w, f.walkerEyes, f.timeStep * float(f.substeps), f.walkerOn != 0u, left, right);
        walkers[0] = w;
        colliders[0] = left;
        colliders[1] = right;
    }
    else if (i == kMaxBalls + 1u)
    {
        RWByteAddressBuffer counters = ResourceDescriptorHeap[f.counters];
        counters.Store4(0u, uint4(0u, 0u, 0u, 0u));
        counters.Store4(16u, uint4(0u, 0u, 0u, 0u));
    }
}
