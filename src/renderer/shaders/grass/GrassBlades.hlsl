// The raster grass's blades (GrassFrameShared.h, docs/architecture.md §8.31): thread group i draws the blades of the
// i-th record GrassCull.hlsl wrote (a patch's blades of one level of detail) into the visibility buffer and its depth,
// with the ids GrassSurfaces.hlsl makes them again from (GrassBlade.hlsli). GrassIds.hlsl writes the ids.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/GrassFrameShared.h"

[[vk::push_constant]] ConstantBuffer<GrassDrawConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "GrassBlade.hlsli"

struct GrassVertex
{
    float4 position : SV_Position;
};

struct GrassPrimitive
{
    uint instance : INSTANCE; // GrassBladeIds
    uint primitive : PRIMITIVE;
};

AIR_CONST uint kGrassGroupBlades = 84u; // at most (blades of one segment: 3 vertices)

groupshared float3 gsRoot[kGrassGroupBlades];
groupshared float3 gsControl[kGrassGroupBlades];
groupshared float3 gsTip[kGrassGroupBlades];
groupshared float4 gsSide[kGrassGroupBlades]; // xyz side, w width
groupshared float3 gsTurn[kGrassGroupBlades]; // xy roll, z flower

[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex,
          out vertices GrassVertex vertices[kGrassMaxVertices],
          out indices uint3 triangles[kGrassMaxTriangles],
          out primitives GrassPrimitive primitives[kGrassMaxTriangles])
{
    // The rows' last groups lie beyond the records: they output nothing (no branch before SetMeshOutputCounts).
    ByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    uint count = min(args.Load(0u), kGrassMaxGroups);
    uint index = groupId.y * kGrassGroupsX + groupId.x;
    bool active = index < count;
    StructuredBuffer<uint2> records = ResourceDescriptorHeap[g.records];
    uint2 r = records[min(index, max(count, 1u) - 1u)];
    GrassFrame d = LoadGrassFrame(g.grass, g.grassOffset);
    uint firstBlade = r.y & 0x1FFu;
    uint blades = active ? min((r.y >> 9u) & 0x7Fu, kGrassGroupBlades) : 0u;
    uint level = (r.y >> 16u) & 7u;
    uint segments = clamp(r.y >> 19u, 1u, kGrassMaxSegments);
    float size = GrassPatchMetres(level);
    int2 patch = int2(GrassUnwrap(r.x & 0xFFFFu, d.eye.x, size), GrassUnwrap(r.x >> 16u, d.eye.z, size));
    uint bladeVertices = 2u * segments + 1u;
    uint bladeTriangles = 2u * segments - 1u;
    SetMeshOutputCounts(blades * bladeVertices, blades * bladeTriangles);
    if (thread < blades)
    {
        GrassBlade b = MakeGrassBlade(d, level, patch, firstBlade + thread);
        gsRoot[thread] = b.root;
        gsControl[thread] = b.now.control;
        gsTip[thread] = b.now.tip;
        gsSide[thread] = float4(b.side, b.width);
        gsTurn[thread] = float3(b.roll, b.flower);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint v = thread; v < blades * bladeVertices; v += 128u)
    {
        uint blade = v / bladeVertices;
        GrassCurve c;
        c.control = gsControl[blade];
        c.tip = gsTip[blade];
        float2 place = GrassBladePlace(segments, v - blade * bladeVertices);
        float3 turn = gsTurn[blade];
        vertices[v].position = GrassClip(d, gsRoot[blade] + GrassBladeVertex(c, gsSide[blade].xyz, turn.xy,
                                                                             gsSide[blade].w, turn.z, place));
    }
    for (uint t = thread; t < blades * bladeTriangles; t += 128u)
    {
        uint blade = t / bladeTriangles;
        uint j = t - blade * bladeTriangles;
        triangles[t] = GrassBladeTriangle(segments, j) + blade * bladeVertices;
        uint2 ids = GrassBladeIds(patch, level, segments, firstBlade + blade, j);
        GrassPrimitive p;
        p.instance = ids.x;
        p.primitive = ids.y;
        primitives[t] = p;
    }
}
