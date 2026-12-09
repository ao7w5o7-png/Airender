// Every leaf's frame (docs/architecture.md §8.28), a thread each: put on the ground when dropped, stirred awake by the
// air or a collider, stepped, put to sleep when it lies still; the moved ones' InstanceData and TLAS instances
// written, and the frame's counts added.

#include "DynamicsCommon.hlsli"

groupshared Collider gColliders[kMaxColliders];

Collider LoadCollider(uint index)
{
    return gColliders[index];
}

#include "air/renderer/shader/DynamicsStep.hlsli"
#include "DynamicsWrite.hlsli"

// The detail grid's level 0 cell holding p, outside the grid too (ClusterShared.h).
int3 DetailCell(float3 p)
{
    RWByteAddressBuffer grid = ResourceDescriptorHeap[f.detailGrid];
    return int3(floor((p - asfloat(grid.Load3(0u))) / asfloat(grid.Load(12u))));
}

// renderer::MarkDetailGrid on the GPU: the cells around p, its level 0 cell and the 26 next to it, at every level of
// the detail grid. Returns how many bits it set that were clear.
uint MarkDetail(float3 p)
{
    RWByteAddressBuffer grid = ResourceDescriptorHeap[f.detailGrid];
    float3 origin = asfloat(grid.Load3(0u));
    float cell = asfloat(grid.Load(12u));
    uint3 cells = grid.Load3(16u);
    uint levels = grid.Load(28u);
    float3 at = floor((p - origin) / cell);
    if (any(at < 0.0f) || any(at >= float3(cells)))
    {
        return 0u;
    }
    uint3 i = uint3(at);
    uint3 lo = uint3(max(int3(i) - 1, 0));
    uint3 hi = min(i + 1u, cells - 1u);
    uint set = 0u;
    for (uint level = 0u; level < levels; ++level)
    {
        uint3 n = (cells + (1u << level) - 1u) >> level;
        uint offset = grid.Load((8u + level) * 4u);
        uint3 a = lo >> level;
        uint3 b = hi >> level;
        for (uint z = a.z; z <= b.z; ++z)
        {
            for (uint y = a.y; y <= b.y; ++y)
            {
                for (uint x = a.x; x <= b.x; ++x)
                {
                    uint index = x + n.x * (y + n.y * z);
                    uint bit = 1u << (index & 31u);
                    uint old;
                    grid.InterlockedOr((offset + (index >> 5u)) * 4u, bit, old);
                    set += (old & bit) == 0u ? 1u : 0u;
                }
            }
        }
    }
    return set;
}

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID, uint3 local : SV_GroupThreadID)
{
    LoadFrame();
    if (local.x < kMaxColliders)
    {
        RWStructuredBuffer<Collider> colliders = ResourceDescriptorHeap[f.colliders];
        gColliders[local.x] = colliders[local.x];
    }
    GroupMemoryBarrierWithGroupSync();

    bool awake = false;
    bool airborne = false;
    bool moved = false;
    float speed = 0.0f;
    uint marks = 0u;
    uint i = id.x;
    if (i < f.leafCount)
    {
        RWStructuredBuffer<LeafState> leaves = ResourceDescriptorHeap[f.leaves];
        StructuredBuffer<LeafShape> shapes = ResourceDescriptorHeap[f.shapes];
        LeafState s = leaves[i];
        LeafBody b = MakeLeafBody(shapes[s.flags >> kLeafShapeShift], s.scale, f.leafDensity, i);
        float3 position = s.position;
        float3 velocity = s.velocity;
        float4 orientation = s.orientation;
        bool jumped = false; // placed: no motion
        if ((s.flags & kLeafPlace) != 0u)
        {
            LeafPlace(s, b);
            jumped = true;
        }
        else
        {
            LeafFrameStep(s, b, f.wind, f.substeps, f.timeStep, f.time, f.bottom);
            // Now and then a sleeping leaf checks the ground under it: a clustered mesh's level of detail changes.
            if ((s.flags & (kBodyAsleep | kBodyLost)) == kBodyAsleep && ((i + f.frame) & 31u) == 0u)
            {
                LeafReseat(s, b);
            }
        }
        moved = any(s.position != position) || any(s.orientation != orientation);
        // The clustered geometry stays fine around the leaves (the detail grid): one put down or come to another cell
        // sets the cells around it, and a moving one those where it will be in 0.3 s (ahead of streaming it in).
        if (f.detailGrid != kNoDetailGrid && (s.flags & kBodyLost) == 0u)
        {
            if (jumped || any(DetailCell(s.position) != DetailCell(position)))
            {
                marks += MarkDetail(s.position);
            }
            float3 ahead = s.position + s.velocity * 0.3f;
            if ((s.flags & kBodyAsleep) == 0u && any(DetailCell(ahead) != DetailCell(position + velocity * 0.3f)))
            {
                marks += MarkDetail(ahead);
            }
        }
        if (moved || jumped || (s.flags & kBodyMoved) != 0u)
        {
            bool lost = (s.flags & kBodyLost) != 0u;
            WriteInstance(f.firstLeaf + i, s.position, s.orientation, s.scale, lost ? 0u : kInstanceMaskLeaf,
                          jumped || !moved);
        }
        s.flags = moved && !jumped ? (s.flags | kBodyMoved) : (s.flags & ~kBodyMoved);
        leaves[i] = s;
        awake = (s.flags & kBodyAsleep) == 0u;
        airborne = awake && (s.flags & kBodyContact) == 0u;
        speed = length(s.velocity);
    }
    uint awakeCount = WaveActiveCountBits(awake);
    uint airborneCount = WaveActiveCountBits(airborne);
    uint movedCount = WaveActiveCountBits(moved);
    float fastest = WaveActiveMax(speed);
    uint markCount = WaveActiveSum(marks);
    if (WaveIsFirstLane())
    {
        RWByteAddressBuffer counters = ResourceDescriptorHeap[f.counters];
        counters.InterlockedAdd(0u, awakeCount);
        counters.InterlockedAdd(4u, airborneCount);
        counters.InterlockedAdd(8u, movedCount);
        counters.InterlockedMax(12u, asuint(fastest));
        counters.InterlockedAdd(16u, markCount);
    }
}
