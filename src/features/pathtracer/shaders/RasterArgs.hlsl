// The raster lists' mesh dispatches (PrimaryRaster): lists firstView .. + viewCount - 1 (a view's, or the
// late pass's) and the camera's meshlets (RasterMeshlets.h), their clusters clamped to a list's room, as rows
// of kRasterGroupsX thread groups, one group per cluster: the opaque ones' and the cutouts' (kRasterCounts).

#include "RasterShared.h"

[[vk::push_constant]] ConstantBuffer<RasterCullConstants> g : register(b0);

[numthreads(8, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    // After the views' lists, the camera's meshlets' (early, or late with the late list).
    bool meshlets = id.x == g.viewCount && g.meshletCapacity > 0u;
    if (id.x >= g.viewCount && !meshlets)
    {
        return;
    }
    uint list = meshlets ? (g.firstView == kRasterLateList ? kRasterMeshletLateList : kRasterMeshletList)
                         : g.firstView + id.x;
    RWStructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    RWByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    // Its opaque entries and its cutouts (kRasterCounts), together within its room.
    uint capacity = meshlets ? g.meshletCapacity : g.viewCapacity;
    uint n = min(counts[list], capacity);
    uint cutouts = min(counts[kRasterCounts + list], capacity - n);
    counts[list] = n; // the mesh shaders' bounds
    counts[kRasterCounts + list] = cutouts;
    args.Store3(list * 12u, uint3(min(n, kRasterGroupsX), (n + kRasterGroupsX - 1u) / kRasterGroupsX, 1u));
    args.Store3((kRasterCounts + list) * 12u,
                uint3(min(cutouts, kRasterGroupsX), (cutouts + kRasterGroupsX - 1u) / kRasterGroupsX, 1u));
}
