// The visibility pass's depth pyramid (PrimaryRaster): each texel the farthest (smallest, reversed) depth of
// the 2 x 2 texels below it, so that a sphere nearer than it in its rectangle may be visible and one farther
// is not. Mip 0 halves the depth; each further mip halves the one before (sizes rounded up, so the last
// row and column also cover the clamped texels beyond).

#include "air/renderer/shader/RasterShared.h"

[[vk::push_constant]] ConstantBuffer<RasterHzbConstants> g : register(b0);

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.width || id.y >= g.height)
    {
        return;
    }
    uint2 s = id.xy * 2u;
    uint2 last = uint2(g.sourceWidth - 1u, g.sourceHeight - 1u);
    float d;
    if (g.fromDepth != 0u)
    {
        Texture2D<float> source = ResourceDescriptorHeap[g.source];
        d = min(min(source[min(s, last)], source[min(s + uint2(1u, 0u), last)]),
                min(source[min(s + uint2(0u, 1u), last)], source[min(s + uint2(1u, 1u), last)]));
    }
    else
    {
        RWTexture2D<float> source = ResourceDescriptorHeap[g.source];
        d = min(min(source[min(s, last)], source[min(s + uint2(1u, 0u), last)]),
                min(source[min(s + uint2(0u, 1u), last)], source[min(s + uint2(1u, 1u), last)]));
    }
    RWTexture2D<float> destination = ResourceDescriptorHeap[g.destination];
    destination[id.xy] = d;
}
