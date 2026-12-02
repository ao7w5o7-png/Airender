// The raster lists' mesh dispatches (PrimaryRaster): lists firstView .. + viewCount - 1 (a view's, or the
// late pass's), their clusters clamped to a list's room, as rows of kRasterGroupsX thread groups, one group
// per cluster.

#include "RasterShared.h"

[[vk::push_constant]] ConstantBuffer<RasterCullConstants> g : register(b0);

[numthreads(8, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.viewCount)
    {
        return;
    }
    uint list = g.firstView + id.x;
    RWStructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    RWByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    uint n = min(counts[list], g.viewCapacity);
    counts[list] = n; // the mesh shader's bound
    args.Store3(list * 12u, uint3(min(n, kRasterGroupsX), (n + kRasterGroupsX - 1u) / kRasterGroupsX, 1u));
}
