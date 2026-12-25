// The plants among the raster grass's blades (GrassPlantShared.h, docs/architecture.md §8.31): thread group i draws up
// to kGrassGroupQuads quads of the plant the i-th record GrassCull.hlsl wrote names into the visibility buffer and its
// depth, with the ids GrassSurfaces.hlsl makes them again from. GrassIds.hlsl writes the ids.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/GrassFrameShared.h"

[[vk::push_constant]] ConstantBuffer<GrassDrawConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "GrassPlant.hlsli"

struct GrassVertex
{
    float4 position : SV_Position;
};

struct GrassPrimitive
{
    uint instance : INSTANCE; // GrassPlantIds
    uint primitive : PRIMITIVE;
};

[outputtopology("triangle")]
[numthreads(64, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex,
          out vertices GrassVertex vertices[4u * kGrassGroupQuads],
          out indices uint3 triangles[2u * kGrassGroupQuads],
          out primitives GrassPrimitive primitives[2u * kGrassGroupQuads])
{
    ByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    uint count = min(args.Load(4u), kGrassMaxGroups);
    uint index = groupId.y * kGrassGroupsX + groupId.x;
    bool active = index < count;
    StructuredBuffer<uint4> records = ResourceDescriptorHeap[g.records];
    uint4 r = records[min(index, max(count, 1u) - 1u)];
    uint quads = active ? min(r.w, kGrassGroupQuads) : 0u;
    SetMeshOutputCounts(quads * 4u, quads * 2u);
    if (thread >= quads)
    {
        return;
    }
    GrassFrame d = LoadGrassFrame(g.grass, g.grassOffset);
    uint layer = r.y >> 8u;
    uint plant = r.y & 0xFFu;
    GrassPlantLayer l = LoadGrassPlantLayer(d, layer);
    int2 cell = int2(GrassUnwrap(r.x & 0xFFFFu, d.eye.x, l.cell), GrassUnwrap(r.x >> 16u, d.eye.z, l.cell));
    GrassPlant p = GrassPlantAt(d, l, layer, cell, plant);
    GrassPlantTemplate t = LoadGrassPlantTemplate(d, p.shape);
    GrassStand s = GrassStandAt(d, l, t, p, plant, GrassGroundAt(d, p.xz));
    uint quad = min(r.z + thread, t.quads - 1u);
    float3 now[4];
    float3 before[4];
    GrassQuadLook look;
    GrassPlantCorners(d, l, t, p, s, LoadGrassPlantQuad(d, t.firstQuad + quad), quad, now, before, look);
    for (uint k = 0u; k < 4u; ++k)
    {
        vertices[4u * thread + k].position = GrassClip(d, s.root + now[k]);
    }
    triangles[2u * thread] = uint3(0u, 1u, 3u) + 4u * thread;
    triangles[2u * thread + 1u] = uint3(0u, 3u, 2u) + 4u * thread;
    for (uint j = 0u; j < 2u; ++j)
    {
        uint2 ids = GrassPlantIds(layer, cell, plant, quad, j);
        GrassPrimitive q;
        q.instance = ids.x;
        q.primitive = ids.y;
        primitives[2u * thread + j] = q;
    }
}
