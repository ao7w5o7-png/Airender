// The vertices of the nodes entering the terrain's cut, and of those the deformation changed under (docs/architecture.md
// §8.30), a group per node and a thread per vertex, into its slot of the vertex pool. A vertex is a fine unit of the
// heightfield (TerrainShared.h): on a sample of its node's mip, its height read from the height page (the CPU's, bit for
// bit, so that neighbouring nodes of two levels share their edges' vertices exactly), its smooth normal from the samples
// next to it at its mip's spacing (Terrain::SampleNormal); between samples (the detail levels), on the finest level's
// triangles (TerrainFineValue) with the four corners' normals interpolated. Every vertex then sinks by the deformation
// map's value at its fine unit (any level, so that the levels still share their edges), the detail levels' normals
// bent by its slope.

#include "air/renderer/shader/TerrainShared.h"

[[vk::push_constant]] ConstantBuffer<TerrainVertexConstants> g : register(b0);

// Sample (x, z) of a page, x and z in [-1, kTerrainPageQuads + 1] (its apron).
float PageSample(ByteAddressBuffer pages, uint page, int x, int z)
{
    uint at = page * kTerrainPageBytes + uint((z + 1) * int(kTerrainPagePitch) + x + 1) * 2u;
    return float((pages.Load(at & ~3u) >> ((at & 2u) * 8u)) & 0xFFFFu);
}

// The smooth normal at a page's sample, `step` samples of the heightfield apart: central differences.
float3 PageNormal(ByteAddressBuffer pages, uint page, int x, int z, float scale)
{
    float dx = (PageSample(pages, page, x + 1, z) - PageSample(pages, page, x - 1, z)) * scale;
    float dz = (PageSample(pages, page, x, z + 1) - PageSample(pages, page, x, z - 1)) * scale;
    return normalize(float3(-dx, 1.0f, -dz));
}

// The deformation at fine unit (u, v): metres below the heightfield.
float Deformation(Texture2D<float> map, int u, int v)
{
    if (!TerrainDeformHolds(g.deform, u, v))
    {
        return 0.0f;
    }
    int mask = int(g.deform.resolution) - 1;
    return map.Load(int3(u & mask, v & mask, 0));
}

[numthreads(128, 1, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint index = group.y * 65535u + group.x;
    uint v = thread.x;
    if (index >= g.jobCount || v >= kTerrainNodeVertices)
    {
        return;
    }
    ByteAddressBuffer jobs = ResourceDescriptorHeap[g.jobs];
    ByteAddressBuffer pages = ResourceDescriptorHeap[g.pages];
    RWByteAddressBuffer vertices = ResourceDescriptorHeap[g.vertices];
    TerrainVertexJob job = jobs.Load<TerrainVertexJob>(g.jobOffset + index * 32u);
    uint i = v % (kTerrainGrid + 1u);
    uint j = v / (kTerrainGrid + 1u);
    uint fx = job.fineX + i * job.step;
    uint fz = job.fineZ + j * job.step;
    uint shift = kTerrainFineShift + job.mip;
    int x = int(fx >> shift) - int(job.pageX);
    int z = int(fz >> shift) - int(job.pageZ);
    uint fraction = (1u << kTerrainFineShift) - 1u;
    float value;
    float3 n;
    if (job.mip > 0u || ((fx | fz) & fraction) == 0u)
    {
        // On a sample of its mip; over two steps also where the heightfield ends (the apron repeats its edge there),
        // as on the CPU.
        value = PageSample(pages, job.page, x, z);
        n = PageNormal(pages, job.page, x, z, g.heightStep / (2.0f * float(1u << job.mip) * g.spacing));
    }
    else
    {
        // Within quad (qx, qz) of the full resolution; its far edge where the heightfield ends.
        uint qx = fx >> kTerrainFineShift;
        uint qz = fz >> kTerrainFineShift;
        float ux = float(fx & fraction) / float(1u << kTerrainFineShift);
        float uz = float(fz & fraction) / float(1u << kTerrainFineShift);
        if (qx >= g.quads)
        {
            qx = g.quads - 1u;
            ux = 1.0f;
            x -= 1;
        }
        if (qz >= g.quads)
        {
            qz = g.quads - 1u;
            uz = 1.0f;
            z -= 1;
        }
        value = TerrainFineValue(PageSample(pages, job.page, x, z), PageSample(pages, job.page, x + 1, z),
                                 PageSample(pages, job.page, x, z + 1), PageSample(pages, job.page, x + 1, z + 1), ux,
                                 uz, qx, qz);
        float scale = g.heightStep / (2.0f * g.spacing);
        float3 n0 = lerp(PageNormal(pages, job.page, x, z, scale), PageNormal(pages, job.page, x + 1, z, scale), ux);
        float3 n1 =
            lerp(PageNormal(pages, job.page, x, z + 1, scale), PageNormal(pages, job.page, x + 1, z + 1, scale), ux);
        n = normalize(lerp(n0, n1, uz));
    }
    float fine = g.spacing / float(1u << kTerrainFineShift);
    float3 p = float3(g.originX + float(fx) * fine, g.heightBase + value * g.heightStep, g.originZ + float(fz) * fine);
    if ((g.deform.flags & kTerrainDeformOn) != 0u)
    {
        Texture2D<float> map = ResourceDescriptorHeap[g.deform.map];
        p.y -= Deformation(map, int(fx), int(fz));
        if (job.mip == 0u && job.step < (1u << kTerrainFineShift))
        {
            // The detail levels' normals follow the deformation's slope (y = height - depth), over their spacing.
            int s = int(job.step);
            float gx = (Deformation(map, int(fx) + s, int(fz)) - Deformation(map, int(fx) - s, int(fz))) /
                       (2.0f * float(s) * fine);
            float gz = (Deformation(map, int(fx), int(fz) + s) - Deformation(map, int(fx), int(fz) - s)) /
                       (2.0f * float(s) * fine);
            n = normalize(n / max(n.y, 0.05f) + float3(gx, 0.0f, gz));
        }
    }
    vertices.Store4((job.slot * kTerrainNodeVertices + v) * 16u, uint4(asuint(p), TerrainEncodeNormal(n)));
}
