// The raster grass's patches (GrassShared.h, docs/architecture.md §8.31), a thread per patch of the window around the
// camera: a patch with blades this frame (GrassPatchBlades) whose box the camera's frustum touches becomes mesh shader
// groups of its level of detail, a record each (GrassBlades.hlsl). Mode kGrassCullArgs: the groups' dispatch.
#include "air/renderer/shader/SceneShared.h"
#include "PathTracerShared.h"

[[vk::push_constant]] ConstantBuffer<GrassCullConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "GrassBlade.hlsli"

float4 Clip(float3 p)
{
    float4 q = float4(p, 1.0f);
    return float4(dot(g.clip[0], q), dot(g.clip[1], q), dot(g.clip[2], q), dot(g.clip[3], q));
}

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    if (g.mode == kGrassCullArgs)
    {
        if (id.x == 0u)
        {
            uint count = min(args.Load(0), kGrassMaxGroups);
            args.Store3(16, uint3(min(count, kGrassGroupsX), (count + kGrassGroupsX - 1u) / kGrassGroupsX, 1u));
        }
        return;
    }
    if (id.x >= g.patches * g.patches)
    {
        return;
    }
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    GrassData d = frames[g.frameSlot].grass;
    int2 patch = int2(g.firstPatchX, g.firstPatchZ) + int2(id.x % g.patches, id.x / g.patches);
    float distance;
    float4 centre;
    uint count = uint(ceil(GrassPatchBlades(d, patch, distance, centre)));
    if (count == 0u)
    {
        return;
    }
    // Its box: the ground's heights at its corners and middle, with room for the map's interpolation and for its
    // blades, which rise and lean out of the patch by up to the tallest one's height (MakeGrassBlade: about twice the
    // mean) and its half width.
    float2 lo = float2(patch) * kGrassPatchSize;
    float2 hi = lo + kGrassPatchSize;
    float low = centre.x;
    float high = centre.x;
    for (uint c = 0u; c < 4u; ++c)
    {
        float h = GrassGround(d, float2((c & 1u) != 0u ? hi.x : lo.x, (c & 2u) != 0u ? hi.y : lo.y)).x;
        low = min(low, h);
        high = max(high, h);
    }
    float tallest = 2.0f * d.height;
    float reach = tallest + d.width * GrassWiden(d, distance);
    lo -= reach;
    hi += reach;
    low -= 0.25f;
    high += tallest + 0.25f;
    uint outside[5] = {0u, 0u, 0u, 0u, 0u};
    for (uint k = 0u; k < 8u; ++k)
    {
        float y = (k & 2u) != 0u ? high : low;
        float4 q = Clip(float3((k & 1u) != 0u ? hi.x : lo.x, y, (k & 4u) != 0u ? hi.y : lo.y));
        outside[0] += q.x < -q.w ? 1u : 0u;
        outside[1] += q.x > q.w ? 1u : 0u;
        outside[2] += q.y < -q.w ? 1u : 0u;
        outside[3] += q.y > q.w ? 1u : 0u;
        outside[4] += q.w <= 1e-4f ? 1u : 0u;
    }
    if (outside[0] == 8u || outside[1] == 8u || outside[2] == 8u || outside[3] == 8u || outside[4] == 8u)
    {
        return;
    }
    uint level = GrassLevel(d, distance);
    uint segments = kGrassLevels - level;
    uint perGroup = min(kGrassMaxVertices / (2u * segments + 1u), kGrassMaxTriangles / (2u * segments - 1u));
    uint groups = (count + perGroup - 1u) / perGroup;
    uint first;
    args.InterlockedAdd(0, groups, first);
    RWStructuredBuffer<uint2> records = ResourceDescriptorHeap[g.records];
    for (uint i = 0u; i < groups && first + i < kGrassMaxGroups; ++i)
    {
        uint blades = min(perGroup, count - i * perGroup);
        records[first + i] = uint2((uint(patch.x) & 0xFFFFu) | ((uint(patch.y) & 0xFFFFu) << 16u),
                                   (i * perGroup) | (blades << 8u) | (level << 16u));
    }
}
