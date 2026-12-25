// Fog.TileDepth (FroxelFogShared.h): per froxel column, the farthest view depth of its pixels (the froxels
// behind it are hidden: FogInject does not light them).

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/FroxelFogShared.h"

[[vk::push_constant]] ConstantBuffer<FroxelConstants> g : register(b0);

[numthreads(8, 8, 1)]
void Main(uint2 id : SV_DispatchThreadID)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.froxelData];
    FroxelFrame fr = data.Load<FroxelFrame>(g.froxelOffset);
    if (id.x >= fr.gridX || id.y >= fr.gridY)
    {
        return;
    }
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    Texture2D<float> viewDepth = ResourceDescriptorHeap[g.viewDepth];
    RWTexture2D<float> tileDepth = ResourceDescriptorHeap[g.tileDepth];
    uint2 first = id * fr.tile;
    uint2 last = min(first + fr.tile, uint2(f.width, f.height));
    float farthest = 0.0f;
    for (uint y = first.y; y < last.y; ++y)
    {
        for (uint x = first.x; x < last.x; ++x)
        {
            float depth = viewDepth[uint2(x, y)];
            farthest = max(farthest, depth);
            if (g.depthKeep != kInvalidIndex)
            {
                RWTexture2D<float> keep = ResourceDescriptorHeap[g.depthKeep];
                keep[uint2(x, y)] = depth;
            }
        }
    }
    tileDepth[id] = farthest;
}
