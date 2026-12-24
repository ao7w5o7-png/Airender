// The frame's operations on the partitioned TLAS (rhi::PartitionedTlasDesc), one thread per TLAS instance: what
// changed since the last build. A regular instance is written again when its TLAS instance changed (the dynamics move
// leaves). A clustered one is written once, with explicit bounds over every level of detail (and its mesh's coarse
// BLAS, null until built), and updated whenever its BLAS changed: built again (in its block, where the address stays,
// or in the frame's arena) or another one (another block, the coarse BLAS, a shared level's: built once, they never
// change). DXR asks for an update of a BLAS built
// again in place too, explicit bounds or not; without, the GPU hung within some 50 frames of a moving camera.
// A world's streamed instances (docs/architecture.md §8.29) are written again where their slot changed hands (into
// their cell's partition; a slot given back into the global partition with a null BLAS: disabled, it takes no update),
// where they were dropped or came back (WorldStreamer: out into the global partition like a slot given back, back into
// their cell's) and where the render origin moved them: ClusterInstanceUpdate marks those. A disabled instance keeps its
// place in the top level by its bounds: the empty slots are never written (inactive), and a hidden one is put at a
// point far below the world, out of every ray's way (32k empty slots where they lay traced 3 - 15 times slower; the
// point in a cell's partition stretched it over the rays near the camera: 13% slower in a far view of prop_world).

#include "ClusterCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<ClusterTlasOpsConstants> g : register(b0);

static const uint kWriteBytes = 104u;  // rhi::kPtlasWriteInstanceBytes
static const uint kUpdateBytes = 16u;  // rhi::kPtlasUpdateInstanceBytes
static const uint kCullDisable = 0x1u; // rhi::kTlasInstanceFlag*
static const uint kForceOpaque = 0x4u;
static const uint kExplicitBounds = 0x40u; // rhi::kPtlasInstanceFlagExplicitBounds
static const uint kGlobalPartition = 0xFFFFFFFFu; // rhi::kPtlasGlobalPartition
static const float4 kParked = float4(0.0f, -1e7f, 0.0f, 0.0f); // where a hidden instance's box lies

// `parked`: a hidden instance, disabled, into the global partition (a dropped one's slot names its cell's).
void WriteInstance(uint4 row0, uint4 row1, uint4 row2, uint4 words, uint2 blas, uint index, bool parked, float4 lo,
                   float4 hi)
{
    RWByteAddressBuffer ops = ResourceDescriptorHeap[g.ops];
    RWByteAddressBuffer writes = ResourceDescriptorHeap[g.writes];
    StructuredBuffer<uint> partitions = ResourceDescriptorHeap[g.partitions];
    uint at;
    ops.InterlockedAdd(4u, 1u, at); // the WriteInstance entry's count
    at *= kWriteBytes;
    writes.Store4(at, row0);
    writes.Store4(at + 16u, row1);
    writes.Store4(at + 32u, row2);
    writes.Store4(at + 48u, words); // InstanceID, mask, hit group offset, flags
    writes.Store4(at + 64u, uint4(blas, index, parked ? kGlobalPartition : partitions[index]));
    writes.Store4(at + 80u, asuint(float4(lo.xyz, hi.x)));
    writes.Store2(at + 96u, asuint(hi.yz));
}

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer held = ResourceDescriptorHeap[g.held];
    if (id.x == 0u) // the entries but their counts
    {
        RWByteAddressBuffer ops = ResourceDescriptorHeap[g.ops];
        ops.Store(0u, 0u); // WriteInstance
        ops.Store4(8u, uint4(g.writesLow, g.writesHigh, kWriteBytes, 0u));
        ops.Store(24u, 1u); // UpdateInstance
        ops.Store4(32u, uint4(g.updatesLow, g.updatesHigh, kUpdateBytes, 0u));
        ops.Store(48u, 2u);
    }
    uint at = id.x * 64u;
    if (id.x < g.regularCount)
    {
        ByteAddressBuffer regular = ResourceDescriptorHeap[g.regularDescs];
        uint4 d0 = regular.Load4(at);
        uint4 d1 = regular.Load4(at + 16u);
        uint4 d2 = regular.Load4(at + 32u);
        uint4 d3 = regular.Load4(at + 48u);
        bool same = all(d0 == held.Load4(at)) && all(d1 == held.Load4(at + 16u)) &&
                    all(d2 == held.Load4(at + 32u)) && all(d3 == held.Load4(at + 48u));
        if (g.writeAll == 0u && same)
        {
            return;
        }
        held.Store4(at, d0);
        held.Store4(at + 16u, d1);
        held.Store4(at + 32u, d2);
        held.Store4(at + 48u, d3);
        // D3D12_RAYTRACING_INSTANCE_DESC's packed words, unpacked. A mover out of sight has no BLAS (DynamicScene).
        uint4 words = uint4(d3.x & 0xFFFFFFu, d3.x >> 24u, d3.y & 0xFFFFFFu, d3.y >> 24u);
        bool hidden = all(d3.zw == 0u);
        words.w |= hidden ? kExplicitBounds : 0u;
        WriteInstance(d0, d1, d2, words, d3.zw, id.x, hidden, kParked, kParked);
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
    uint verdict = verdicts[i];
    bool inactive = (instance.flags & kClusterInstanceHidden) != 0u; // empty, or dropped (WorldStreamer)
    uint2 address = inactive ? uint2(0u, 0u)
                             : ClusterBlasAddress(i, instance.mesh, verdict, g.coarseAddresses, g.sharedAddresses,
                                                  g.arenaAddresses, g.records);
    bool built = !inactive && ClusterBlasBuiltNow(verdict);
    if (g.writeAll != 0u || held.Load(at + 48u) != 0u)
    {
        held.Store(at + 48u, 0u);
        if (inactive && g.writeAll != 0u) // an empty or dropped slot: never written, inactive
        {
            held.Store2(at + 56u, address);
            return;
        }
        StructuredBuffer<float4> bounds = ResourceDescriptorHeap[g.bounds];
        float4 lo = inactive ? kParked : bounds[i * 2u];
        float4 hi = inactive ? lo : bounds[i * 2u + 1u];
        uint mask = (instance.flags & kClusterInstanceFoliage) != 0u ? kInstanceMaskFoliage
                    : (instance.flags & kClusterInstanceSways) != 0u ? kInstanceMaskSways
                                                                       : kInstanceMaskStatic;
        uint opaque = (instance.flags & kClusterInstanceCutout) != 0u ? 0u : kForceOpaque; // cutouts: the CLAS say
        uint4 words = uint4(instance.tlasIndex & 0xFFFFFFu, mask, 0u, kCullDisable | opaque | kExplicitBounds);
        WriteInstance(asuint(instance.objectToWorld0), asuint(instance.objectToWorld1), asuint(instance.objectToWorld2),
                      words, address, id.x, inactive, lo, hi);
    }
    else if (!inactive && (built || any(address != held.Load2(at + 56u))))
    {
        RWByteAddressBuffer ops = ResourceDescriptorHeap[g.ops];
        RWByteAddressBuffer updates = ResourceDescriptorHeap[g.updates];
        uint k;
        ops.InterlockedAdd(28u, 1u, k); // the UpdateInstance entry's count
        updates.Store4(k * kUpdateBytes, uint4(id.x, 0u, address));
    }
    else
    {
        return;
    }
    held.Store2(at + 56u, address);
}
