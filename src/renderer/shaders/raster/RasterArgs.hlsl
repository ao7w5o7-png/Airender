// The raster lists' dispatches (PrimaryRaster). kRasterArgsDraws: the mesh dispatches of lists firstView .. +
// viewCount - 1 (a view's, or the late pass's) and the camera's meshlets (RasterMeshlets.h), their clusters clamped to
// a list's room, as rows of kRasterGroupsX thread groups, one group per cluster: the entries from a list's start and
// those from its end (kRasterCounts), two groups per cluster from the start of the camera's cluster lists (halves,
// kClusterHalves); from the early pass's lists, also the late cull's over the deferred entries. kRasterArgsCull: a
// cull's over the entries of list `listCount` counts (RasterCull.hlsl, kRasterCullThreads).

#include "air/renderer/shader/RasterShared.h"

[[vk::push_constant]] ConstantBuffer<RasterCullConstants> g : register(b0);

// A cull's thread groups over `n` entries: rows of kRasterGroupsX groups of kRasterCullThreads threads.
uint3 CullDispatch(uint n)
{
    uint groups = (n + kRasterCullThreads - 1u) / kRasterCullThreads;
    return uint3(min(groups, kRasterGroupsX), (groups + kRasterGroupsX - 1u) / kRasterGroupsX, 1u);
}

[numthreads(8, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    if (g.mode == kRasterArgsCull)
    {
        if (id.x == 0u)
        {
            StructuredBuffer<uint> listCount = ResourceDescriptorHeap[g.listCount];
            args.Store3((kRasterCullArgs + g.firstView) * 12u, CullDispatch(min(listCount[0], g.capacity)));
        }
        return;
    }
    // After the views' lists, the camera's meshlets' (early, or late with the late list).
    bool meshlets = id.x == g.viewCount && g.meshletCapacity > 0u;
    if (id.x >= g.viewCount && !meshlets)
    {
        return;
    }
    uint list = meshlets ? (g.firstView == kRasterLateList ? kRasterMeshletLateList : kRasterMeshletList)
                         : g.firstView + id.x;
    RWStructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    // Its entries from the start and from the end (kRasterCounts), together within its room; the camera's clusters that
    // split in halves at most kRasterMaxHalves.
    bool halves = !meshlets && (list == 0u || list == kRasterLateList);
    uint capacity = meshlets ? g.meshletCapacity : g.viewCapacity;
    uint n = min(counts[list], halves ? min(capacity, kRasterMaxHalves) : capacity);
    uint fromEnd = min(counts[kRasterCounts + list], capacity - n);
    counts[list] = n; // the mesh shaders' bounds
    counts[kRasterCounts + list] = fromEnd;
    uint groups = halves ? 2u * n : n;
    args.Store3(list * 12u, uint3(min(groups, kRasterGroupsX), (groups + kRasterGroupsX - 1u) / kRasterGroupsX, 1u));
    args.Store3((kRasterCounts + list) * 12u,
                uint3(min(fromEnd, kRasterGroupsX), (fromEnd + kRasterGroupsX - 1u) / kRasterGroupsX, 1u));
    if (list == 0u)
    {
        // The early pass's: the late cull over the clusters and meshlets it deferred (as many as the list holds).
        args.Store3(kRasterCullLateArgs * 12u,
                    CullDispatch(min(counts[kRasterDeferredCount], g.viewCapacity + g.meshletCapacity)));
    }
}
