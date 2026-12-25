// The tiles of the pages to render cleared to the farthest depth (VirtualShadowMaps, docs/architecture.md §8.32):
// thread group i draws a quad over the tile of the frame's i-th page to render, whose pipeline writes depth 0 over
// whatever the tile held (CompareOp::Always).

#include "VirtualShadowCommon.hlsli"

struct VirtualShadowClearVertex
{
    float4 position : SV_Position;
};

[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex, out vertices VirtualShadowClearVertex vertices[4],
          out indices uint3 triangles[2])
{
    ByteAddressBuffer state = ResourceDescriptorHeap[g.state];
    VirtualShadowData d = LoadShadowData();
    uint entry = state.Load(d.renderOffset + groupId.x * 4u);
    uint physical = state.Load(d.tableOffset + entry * 8u) & kVsmPhysicalMask;
    SetMeshOutputCounts(4u, 2u);
    float2 corner = float2(float(thread & 1u), float(thread >> 1u)) * float(kVsmTileTexels) +
                    float2(VsmTileX(physical), VsmTileY(physical));
    float2 atlas = corner * float2(d.atlasTexelX, d.atlasTexelY);
    vertices[thread].position = float4(atlas.x * 2.0f - 1.0f, 1.0f - atlas.y * 2.0f, 0.0f, 1.0f);
    if (thread < 2u)
    {
        triangles[thread] = thread == 0u ? uint3(0u, 1u, 2u) : uint3(1u, 3u, 2u);
    }
}
