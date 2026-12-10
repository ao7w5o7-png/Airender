// The ocean's surface vertices (docs/architecture.md §8.36): a group per node of the cut, a thread per vertex, its grid
// point displaced by the cascades at its filter level and moved by the frame's geomorph (OceanSurface.hlsli: the CPU
// twin's, so that the nodes sharing a vertex make it alike) and its normal, into its slot of the vertex pool.

#include "air/renderer/shader/OceanShared.h"

[[vk::push_constant]] ConstantBuffer<OceanVertexConstants> g : register(b0);

float4 OceanTexel(uint field, uint cascade, uint mip, uint x, uint z)
{
    Texture2DArray<float4> texture = ResourceDescriptorHeap[field == 0u ? g.displacement : g.derivatives];
    return texture.Load(int4(int(x), int(z), int(cascade), int(mip)));
}

float OceanDepthTexel(uint level, uint x, uint z)
{
    Texture2DArray<float> depth = ResourceDescriptorHeap[g.depth];
    return depth.Load(int4(int(x), int(z), int(level), 0));
}

float3 OceanMorphCamera()
{
    ByteAddressBuffer jobs = ResourceDescriptorHeap[g.jobs];
    return asfloat(jobs.Load3(g.morphOffset));
}

float2 OceanMorphRange(uint level)
{
    ByteAddressBuffer jobs = ResourceDescriptorHeap[g.jobs];
    uint levels = jobs.Load(g.morphOffset + 12u);
    return level < levels ? asfloat(jobs.Load2(g.morphOffset + 16u + level * 8u)) : float2(0.0f, 0.0f);
}

#include "air/renderer/shader/OceanSurface.hlsli"

// The geomorph's targets of the node's vertices of its own filter level (OceanSurfaceVertex): its even grid points one
// level coarser, made once and shared, the odd points' targets the midpoints of two of them (the CPU twin makes each
// target's points itself: the same function at the same points, but for the last bit of their coordinates).
groupshared float3 gParent[kTerrainNodeVertices];
groupshared float3 gParentNormal[kTerrainNodeVertices];
groupshared uint gMorphing;

[numthreads(96, 1, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint index = group.y * 65535u + group.x;
    uint v = thread.x;
    if (index >= g.jobCount) // (the whole group)
    {
        return;
    }
    ByteAddressBuffer info = ResourceDescriptorHeap[g.info];
    ByteAddressBuffer jobs = ResourceDescriptorHeap[g.jobs];
    RWByteAddressBuffer vertices = ResourceDescriptorHeap[g.vertices];
    OceanHeader h = info.Load<OceanHeader>(0u);
    h.shallow.depthMap = g.depth;
    OceanVertexJob job = jobs.Load<OceanVertexJob>(g.jobOffset + index * 32u);
    bool live = v < kTerrainNodeVertices;
    uint i = v % (kTerrainGrid + 1u);
    uint j = v / (kTerrainGrid + 1u);
    float spacing = h.surface.spacing0 * float(1u << job.level);
    float x = job.originX + float(i) * spacing;
    float z = job.originZ + float(j) * spacing;
    uint at = OceanVertexLevel(job.level, job.mask, job.corners, i, j);
    float3 p = float3(0.0f, 0.0f, 0.0f);
    float3 n = float3(0.0f, 1.0f, 0.0f);
    float morph = 0.0f;
    if (v == 0u)
    {
        gMorphing = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (live)
    {
        OceanSurfacePoint(h.surface, h.shallow, x, z, at, p, n);
        morph = OceanMorphFactor(h.surface.seaLevel, at, x, z);
        if (morph > 0.0f && at == job.level)
        {
            InterlockedOr(gMorphing, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool oddX = (i & 1u) != 0u;
    bool oddZ = (j & 1u) != 0u;
    if (live && gMorphing != 0u && !oddX && !oddZ)
    {
        float3 parent;
        float3 parentNormal;
        OceanSurfacePoint(h.surface, h.shallow, x, z, job.level + 1u, parent, parentNormal);
        gParent[v] = parent;
        gParentNormal[v] = normalize(parentNormal);
    }
    GroupMemoryBarrierWithGroupSync();
    if (!live)
    {
        return;
    }
    if (morph > 0.0f)
    {
        float3 target;
        float3 targetNormal;
        if (at != job.level)
        {
            // A side stitched to a coarser node, a corner: as the CPU twin (OceanSurfaceVertex).
            OceanSurfaceVertex(h.surface, h.shallow, job.originX, job.originZ, spacing, job.level, job.mask,
                               job.corners, job.child, i, j, target, targetNormal);
            p = target;
            n = targetNormal;
        }
        else
        {
            if (!oddX && !oddZ)
            {
                target = gParent[v];
                targetNormal = gParentNormal[v];
            }
            else
            {
                int ax = oddX ? -1 : 0;
                int az = oddZ ? -1 : 0;
                uint quadX = (job.child & 1u) * 4u + (i >> 1u);
                uint quadZ = ((job.child >> 1u) & 1u) * 4u + (j >> 1u);
                if (oddX && oddZ && ((quadX == 7u && quadZ == 0u) || (quadX == 0u && quadZ == 7u)))
                {
                    az = 1;
                }
                uint a = uint(int(v) + ax + az * int(kTerrainGrid + 1u));
                uint b = uint(int(v) - ax - az * int(kTerrainGrid + 1u));
                target = (gParent[a] + gParent[b]) * 0.5f;
                targetNormal = normalize(gParentNormal[a] + gParentNormal[b]);
            }
            float3 own = normalize(n);
            p = p + (target - p) * morph;
            n = own + (targetNormal - own) * morph;
        }
    }
    vertices.Store4((job.slot * kTerrainNodeVertices + v) * 16u, uint4(asuint(p), TerrainEncodeNormal(normalize(n))));
}
