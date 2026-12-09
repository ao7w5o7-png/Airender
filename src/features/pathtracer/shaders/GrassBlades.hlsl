// The raster grass's blades (GrassShared.h, docs/architecture.md §8.31): thread group i draws the blades of the i-th
// record GrassCull.hlsl wrote (a patch's blades of one level of detail) into the visibility buffer and its depth, with
// the ids the trace kernel makes them again from (GrassBlade.hlsli). RasterClusterIds.hlsl writes the ids.
#include "air/renderer/shader/SceneShared.h"
#include "PathTracerShared.h"

[[vk::push_constant]] ConstantBuffer<GrassDrawConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "GrassBlade.hlsli"

struct GrassVertex
{
    float4 position : SV_Position;
};

struct GrassPrimitive
{
    uint instance : INSTANCE;   // GrassHitIds
    uint primitive : PRIMITIVE;
};

AIR_CONST uint kGrassGroupBlades = 84u; // at most (level 3: blades of 3 vertices)

groupshared float3 gsRoot[kGrassGroupBlades];
groupshared float3 gsControl[kGrassGroupBlades];
groupshared float3 gsTip[kGrassGroupBlades];
groupshared float4 gsSide[kGrassGroupBlades]; // xyz side, w width

[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex,
          out vertices GrassVertex vertices[kGrassMaxVertices],
          out indices uint3 triangles[kGrassMaxTriangles],
          out primitives GrassPrimitive primitives[kGrassMaxTriangles])
{
    // The rows' last groups lie beyond the records: they output nothing (no branch before SetMeshOutputCounts).
    ByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    uint count = min(args.Load(0), kGrassMaxGroups);
    uint index = groupId.y * kGrassGroupsX + groupId.x;
    bool active = index < count;
    StructuredBuffer<uint2> records = ResourceDescriptorHeap[g.records];
    uint2 r = records[min(index, max(count, 1u) - 1u)];
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    GrassData d = frames[g.frameSlot].grass;
    int2 patch = int2(GrassUnwrap(r.x & 0xFFFFu, d.camera.x), GrassUnwrap(r.x >> 16u, d.camera.z));
    uint firstBlade = r.y & 0xFFu;
    uint blades = active ? min((r.y >> 8u) & 0xFFu, kGrassGroupBlades) : 0u;
    uint level = (r.y >> 16u) & 3u;
    uint segments = kGrassLevels - level;
    uint bladeVertices = 2u * segments + 1u;
    uint bladeTriangles = 2u * segments - 1u;
    SetMeshOutputCounts(blades * bladeVertices, blades * bladeTriangles);
    if (thread < blades)
    {
        GrassBlade b = MakeGrassBlade(d, patch, firstBlade + thread, false);
        gsRoot[thread] = b.root;
        gsControl[thread] = b.control;
        gsTip[thread] = b.tip;
        gsSide[thread] = float4(b.side, b.width);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint v = thread; v < blades * bladeVertices; v += 128u)
    {
        uint blade = v / bladeVertices;
        GrassBlade b = (GrassBlade)0;
        b.root = gsRoot[blade];
        b.control = gsControl[blade];
        b.tip = gsTip[blade];
        b.side = gsSide[blade].xyz;
        b.width = gsSide[blade].w;
        float3 p;
        float3 n;
        float2 uv;
        GrassBladeVertex(b, segments, v - blade * bladeVertices, p, n, uv);
        float4 q = float4(p, 1.0f);
        vertices[v].position = float4(dot(g.clip[0], q), dot(g.clip[1], q), dot(g.clip[2], q), dot(g.clip[3], q));
    }
    for (uint t = thread; t < blades * bladeTriangles; t += 128u)
    {
        uint blade = t / bladeTriangles;
        uint j = t - blade * bladeTriangles;
        triangles[t] = GrassBladeTriangle(segments, j) + blade * bladeVertices;
        uint2 ids = GrassHitIds(patch, level, firstBlade + blade, j);
        GrassPrimitive p;
        p.instance = ids.x;
        p.primitive = ids.y;
        primitives[t] = p;
    }
}
