// Probe GI, the voxels from what the camera sees (Observe.hlsli): the farthest view depth of each tile of a view
// (ObserveView::depthTiles; kDepthTile pixels a side, kAuxDepthTile for the auxiliary views), for ObserveSelect.hlsl
// to leave out the bricks lying wholly behind what a view shows. Pixels with nothing rendered (depth 0) tell nothing
// and are left out; a tile of them alone is 0. One group per kDepthTile x kDepthTile pixels, a thread per pixel.
//   GiConstants: input0 the view's depth (Texture2D<float>), width, height its size, input1 its tile's side (a
//   divisor of kDepthTile), output RWTexture2D<float>.

#include "GiCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

groupshared uint gsFarthest[kDepthTile * kDepthTile]; // asuint of non-negative floats (they order as their bits)

[numthreads(kDepthTile, kDepthTile, 1)]
void Main(uint3 id : SV_DispatchThreadID, uint3 thread : SV_GroupThreadID, uint lane : SV_GroupIndex)
{
    gsFarthest[lane] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint tile = g.input1;
    uint2 own = thread.xy / tile; // its tile in the group's
    float z = 0.0f;
    if (id.x < g.width && id.y < g.height)
    {
        Texture2D<float> depth = ResourceDescriptorHeap[g.input0];
        z = depth.Load(int3(id.xy, 0));
        z = z > 0.0f ? z : 0.0f; // also NaN
    }
    uint slot = own.y * (kDepthTile / tile) + own.x;
    InterlockedMax(gsFarthest[slot], asuint(z));
    GroupMemoryBarrierWithGroupSync();
    if (all(thread.xy % tile == 0u))
    {
        uint2 texel = id.xy / tile;
        uint2 size = (uint2(g.width, g.height) + tile - 1u) / tile;
        if (all(texel < size))
        {
            RWTexture2D<float> tiles = ResourceDescriptorHeap[g.output];
            tiles[texel] = asfloat(gsFarthest[slot]);
        }
    }
}
