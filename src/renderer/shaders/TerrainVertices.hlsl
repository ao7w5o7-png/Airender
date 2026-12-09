// The vertices of the nodes entering the terrain's cut (docs/architecture.md §8.30), a group per node and a thread per
// vertex: its position from its height page (TerrainSamplePosition: the CPU's, bit for bit, so that neighbouring nodes
// of two levels share their edges' vertices exactly) and its smooth normal from the samples next to it at its level's
// spacing (Terrain::SampleNormal), into its slot of the vertex pool.

#include "air/renderer/shader/TerrainShared.h"

[[vk::push_constant]] ConstantBuffer<TerrainVertexConstants> g : register(b0);

// Sample (x, z) of a page, x and z in [-1, kTerrainPageQuads + 1] (its apron).
float PageSample(ByteAddressBuffer pages, uint page, int x, int z)
{
    uint at = page * kTerrainPageBytes + uint((z + 1) * int(kTerrainPagePitch) + x + 1) * 2u;
    return float((pages.Load(at & ~3u) >> ((at & 2u) * 8u)) & 0xFFFFu);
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
    int x = int(job.localX + i);
    int z = int(job.localZ + j);
    float h = PageSample(pages, job.page, x, z);
    float3 p = TerrainSamplePosition(g.originX, g.originZ, g.spacing, g.heightBase, g.heightStep,
                                     job.sampleX + i * job.step, job.sampleZ + j * job.step, uint(h));
    // Over two steps also where the heightfield ends (the apron repeats its edge there), as on the CPU.
    float scale = g.heightStep / (2.0f * float(job.step) * g.spacing);
    float dx = (PageSample(pages, job.page, x + 1, z) - PageSample(pages, job.page, x - 1, z)) * scale;
    float dz = (PageSample(pages, job.page, x, z + 1) - PageSample(pages, job.page, x, z - 1)) * scale;
    float3 n = normalize(float3(-dx, 1.0f, -dz));
    vertices.Store4((job.slot * kTerrainNodeVertices + v) * 16u, uint4(asuint(p), TerrainEncodeNormal(n)));
}
