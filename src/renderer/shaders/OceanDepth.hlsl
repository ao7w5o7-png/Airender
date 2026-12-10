// The sea's depth map (docs/architecture.md §8.36, OceanShared.h's shallow water): a thread per texel of a level, the
// seabed's depth below the sea level from the terrain's height pages at the texel's centre: the page of the mip whose
// samples are about as wide as the texel, else of the finer mips, else of the coarser ones, whichever is resident first
// (the terrain streams them for its cut), bilinear between its samples.

#include "air/renderer/shader/OceanShared.h"
#include "air/renderer/shader/TerrainShared.h"

[[vk::push_constant]] ConstantBuffer<OceanDepthConstants> g : register(b0);

float PageHeight(ByteAddressBuffer pages, uint page, int x, int z)
{
    uint at = page * kTerrainPageBytes + uint((z + 1) * int(kTerrainPagePitch) + x + 1) * 2u;
    return g.heightBase + float((pages.Load(at & ~3u) >> ((at & 2u) * 8u)) & 0xFFFFu) * g.heightStep;
}

// The terrain's height at `xz` (its coordinates; clamped to the heightfield) from mip `mip`'s page there, when it is
// resident.
bool MipHeight(TerrainHeader h, ByteAddressBuffer pages, StructuredBuffer<uint> table, uint mip, float2 xz,
               out float height)
{
    height = 0.0f;
    float step = h.spacing * float(1u << mip);
    uint quads = max(h.quads >> mip, 1u);
    float2 s = clamp((xz - float2(h.originX, h.originZ)) / step, 0.0f, float(quads) - 1e-3f);
    uint perSide = TerrainPagesPerSide(h.quads, mip);
    uint2 tile = min(uint2(s) / kTerrainPageQuads, uint2(perSide - 1u, perSide - 1u));
    uint page = table[h.pageBase[mip] + tile.y * perSide + tile.x];
    if (page == kTerrainNoPage)
    {
        return false;
    }
    float2 local = s - float2(tile * kTerrainPageQuads);
    int2 i0 = int2(floor(local));
    float2 f = local - float2(i0);
    height = OceanBilerp(PageHeight(pages, page, i0.x, i0.y), PageHeight(pages, page, i0.x + 1, i0.y),
                         PageHeight(pages, page, i0.x, i0.y + 1), PageHeight(pages, page, i0.x + 1, i0.y + 1), f.x,
                         f.y);
    return true;
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    uint level = id.z;
    if (((g.levels >> level) & 1u) == 0u || id.x >= kOceanDepthResolution || id.y >= kOceanDepthResolution)
    {
        return;
    }
    ByteAddressBuffer info = ResourceDescriptorHeap[g.info];
    ByteAddressBuffer pages = ResourceDescriptorHeap[g.pages];
    StructuredBuffer<uint> table = ResourceDescriptorHeap[g.pageTable];
    RWTexture2DArray<float> depth = ResourceDescriptorHeap[g.depth];
    TerrainHeader h = info.Load<TerrainHeader>(0u);
    float texel = level == 0u ? g.texel : g.texel * kOceanDepthRatio;
    float2 origin = level == 0u ? g.origin.xy : g.origin.zw;
    float2 xz = origin + (float2(id.xy) + 0.5f) * texel;
    uint want = min(uint(max(floor(log2(texel / h.spacing)), 0.0f)), h.mips - 1u);
    float height = 0.0f;
    bool found = false;
    for (int finer = int(want); finer >= 0 && !found; --finer)
    {
        found = MipHeight(h, pages, table, uint(finer), xz, height);
    }
    for (uint coarser = want + 1u; coarser < h.mips && !found; ++coarser)
    {
        found = MipHeight(h, pages, table, coarser, xz, height);
    }
    depth[uint3(id.xy, level)] = found ? g.seaLevel - height : g.unknown;
}
