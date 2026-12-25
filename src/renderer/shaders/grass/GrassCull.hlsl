// The raster grass into mesh shader groups (GrassFrameShared.h, docs/architecture.md §8.31). kGrassCullBlades: a thread
// a patch of blades of every level's window around the camera. kGrassCullPlants: a thread a cell of every layer's
// window (GrassPlantShared.h), each of its places in turn. What the camera's frustum holds and the depth pyramid of
// what was drawn before does not hide becomes groups of its level of detail, a record each (GrassBlades.hlsl,
// GrassPlants.hlsl). kGrassCullArgs: the groups' dispatches.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/GrassFrameShared.h"

[[vk::push_constant]] ConstantBuffer<GrassCullConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "GrassPlant.hlsli"

// Whether something of the box can be seen: it touches the frustum, and its nearest depth lies before the farthest of
// the pyramid's over the pixels it covers.
bool BoxVisible(GrassFrame d, float3 lo, float3 hi)
{
    uint outside[5] = {0u, 0u, 0u, 0u, 0u};
    float2 least = float2(1e9f, 1e9f);
    float2 most = float2(-1e9f, -1e9f);
    float nearest = 1e9f; // view depth
    AIR_UNROLL
    for (uint k = 0u; k < 8u; ++k)
    {
        float4 q = GrassClip(d, float3((k & 1u) != 0u ? hi.x : lo.x, (k & 2u) != 0u ? hi.y : lo.y,
                                       (k & 4u) != 0u ? hi.z : lo.z));
        outside[0] += q.x < -q.w ? 1u : 0u;
        outside[1] += q.x > q.w ? 1u : 0u;
        outside[2] += q.y < -q.w ? 1u : 0u;
        outside[3] += q.y > q.w ? 1u : 0u;
        outside[4] += q.w <= 1e-4f ? 1u : 0u;
        nearest = min(nearest, q.w);
        float2 at = q.xy / max(q.w, 1e-4f);
        least = min(least, at);
        most = max(most, at);
    }
    if (outside[0] == 8u || outside[1] == 8u || outside[2] == 8u || outside[3] == 8u || outside[4] == 8u)
    {
        return false;
    }
    if (d.hzb == kInvalidIndex || nearest <= d.nearPlane)
    {
        return true;
    }
    // The rectangle in the depth's pixels (y down); mip m's texels cover 2^(m + 1) of them (RasterHzb.hlsl).
    float2 size = float2(d.hzbWidth, d.hzbHeight);
    float2 pixelLo = saturate(float2(least.x, -most.y) * 0.5f + 0.5f) * size;
    float2 pixelHi = saturate(float2(most.x, -least.y) * 0.5f + 0.5f) * size;
    float2 extent = pixelHi - pixelLo;
    uint level = uint(max(ceil(log2(max(max(extent.x, extent.y), 1.0f))) - 2.0f, 0.0f));
    level = min(level, d.hzbMips - 1u);
    uint2 levelSize = ((uint2(d.hzbWidth, d.hzbHeight) - 1u) >> (level + 1u)) + 1u;
    uint2 t0 = min(uint2(pixelLo) >> (level + 1u), levelSize - 1u);
    uint2 t1 = min(uint2(pixelHi) >> (level + 1u), levelSize - 1u);
    Texture2D<float> hzb = ResourceDescriptorHeap[d.hzb];
    float farthest = 1.0f; // reversed depth: the smallest is the farthest
    for (uint y = t0.y; y <= t1.y; ++y)
    {
        for (uint x = t0.x; x <= t1.x; ++x)
        {
            farthest = min(farthest, hzb.Load(int3(x, y, level)));
        }
    }
    return d.nearPlane / nearest >= farthest;
}

// Cell `index` of a square window counted from its middle outwards, ring by ring: what is near is drawn first and hides
// what lies behind it from the pixels' shading.
int2 RingCell(uint index)
{
    int ring = int(ceil(0.5f * (sqrt(float(index) + 1.0f) - 1.0f)));
    if (ring == 0)
    {
        return int2(0, 0);
    }
    int along = int(index) - (2 * ring - 1) * (2 * ring - 1);
    int side = along / (2 * ring);
    int at = along - side * 2 * ring - ring;
    return side == 0 ? int2(at, -ring) : (side == 1 ? int2(ring, at) : (side == 2 ? int2(-at, ring) : int2(-ring, -at)));
}

void CullBlades(uint id, GrassFrame d)
{
    uint perLevel = g.patches * g.patches;
    uint level = id / perLevel;
    if (level >= d.levels)
    {
        return;
    }
    float size = GrassPatchMetres(level);
    int2 patch = int2(floor(d.eye.xz / size)) + RingCell(id % perLevel);
    float2 lo = float2(patch) * size;
    float2 hi = lo + size;
    // The nearest its ground may lie decides how many blades it can have.
    float2 apart = max(max(lo - d.eye.xz, d.eye.xz - hi), 0.0f);
    float flat = length(apart);
    if (flat >= d.radius || ceil(GrassPatchBlades(d, level, flat, 1.0f)) <= 0.0f)
    {
        return;
    }
    // Its ground's heights and density over 3 x 3 points: room for what lies between them, for its blades, which rise
    // and lean out of the patch by up to the tallest one's height, and for their width.
    float low = 1e9f;
    float high = -1e9f;
    float density = 0.0f;
    float tall = 0.0f;
    float facing = 0.0f;
    for (uint k = 0u; k < 9u; ++k)
    {
        float2 xz = lo + size * 0.5f * float2(k % 3u, k / 3u);
        GrassGround ground = GrassGroundAt(d, xz);
        facing = max(facing, GrassFacing(d, ground.normal, float3(xz.x, ground.height, xz.y)));
        low = min(low, ground.height);
        high = max(high, ground.height);
        density = max(density, ground.density);
        tall = max(tall, ground.tall);
    }
    if (density <= 0.0f)
    {
        return;
    }
    float vertical = d.eye.y < low ? low - d.eye.y : max(d.eye.y - high, 0.0f);
    float distance = sqrt(flat * flat + vertical * vertical);
    uint count = uint(ceil(GrassPatchBlades(d, level, distance, saturate(1.1f * facing + 0.03f)) *
                           saturate(1.15f * density)));
    if (count == 0u)
    {
        return;
    }
    float slack = 0.15f + 0.35f * (high - low);
    float tallest = max(2.6f * d.height * tall, 1.25f * d.headsHeight); // a blade's, a flowering stem's (MakeGrassBlade)
    float reach = tallest + GrassWiden(d, 1.5f * d.width, distance + 1.5f * size);
    if (!BoxVisible(d, float3(lo.x - reach, low - slack, lo.y - reach),
                    float3(hi.x + reach, high + slack + tallest, hi.y + reach)))
    {
        return;
    }
    uint segments = GrassSegments(d, distance);
    uint perGroup = min(kGrassMaxVertices / (2u * segments + 1u), kGrassMaxTriangles / (2u * segments - 1u));
    uint groups = (count + perGroup - 1u) / perGroup;
    RWByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    uint first;
    args.InterlockedAdd(0u, groups, first);
    RWStructuredBuffer<uint2> records = ResourceDescriptorHeap[g.records];
    for (uint i = 0u; i < groups && first + i < kGrassMaxGroups; ++i)
    {
        uint blades = min(perGroup, count - i * perGroup);
        records[first + i] = uint2((uint(patch.x) & 0xFFFFu) | ((uint(patch.y) & 0xFFFFu) << 16u),
                                   (i * perGroup) | (blades << 9u) | (level << 16u) | (segments << 19u));
    }
}

void CullPlants(uint id, GrassFrame d)
{
    uint layer = 0u;
    GrassPlantLayer l = LoadGrassPlantLayer(d, 0u);
    while (layer + 1u < d.plantLayers && id >= l.firstCell + l.side * l.side)
    {
        ++layer;
        l = LoadGrassPlantLayer(d, layer);
    }
    uint at = id - l.firstCell;
    if (at >= l.side * l.side)
    {
        return;
    }
    int2 cell = int2(floor(d.eye.xz / l.cell)) - int(l.side / 2u) + int2(at % l.side, at / l.side);
    float2 lo = float2(cell) * l.cell;
    float2 hi = lo + l.cell;
    float flat = length(max(max(lo - d.eye.xz, d.eye.xz - hi), 0.0f));
    GrassPlantDetail most = GrassPlantDetailAt(l, flat);
    uint places = min(uint(ceil(most.places)), l.places);
    if (flat >= l.radius || places == 0u)
    {
        return;
    }
    // The cell's box, its ground's heights taken at its corners and middle.
    float low = 1e9f;
    float high = -1e9f;
    float density = 0.0f;
    float facing = 0.0f;
    for (uint k = 0u; k < 5u; ++k)
    {
        float2 xz = k == 4u ? 0.5f * (lo + hi) : lo + l.cell * float2(k & 1u, k >> 1u);
        GrassGround corner = GrassGroundAt(d, xz);
        facing = max(facing, GrassFacing(d, corner.normal, float3(xz.x, corner.height, xz.y)));
        low = min(low, corner.height);
        high = max(high, corner.height);
        density = max(density, corner.density);
    }
    GrassPlantTemplate first = LoadGrassPlantTemplate(d, l.firstTemplate);
    float tallest = 1.3f * first.height * l.maxScale;
    float slack = 0.2f + 0.5f * (high - low);
    if (density <= 0.0f || flat >= GrassPlantRadius(l, saturate(1.1f * facing + 0.03f)) ||
        !BoxVisible(d, float3(lo.x - tallest, low - slack, lo.y - tallest),
                                       float3(hi.x + tallest, high + slack + tallest, hi.y + tallest)))
    {
        return;
    }
    RWByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    RWStructuredBuffer<uint4> records = ResourceDescriptorHeap[g.records];
    for (uint i = 0u; i < places; ++i)
    {
        GrassPlant p = GrassPlantAt(d, l, layer, cell, i);
        if (!p.there)
        {
            continue;
        }
        GrassGround ground = GrassGroundAt(d, p.xz);
        GrassPlantTemplate t = LoadGrassPlantTemplate(d, p.shape);
        GrassStand s = GrassStandAt(d, l, t, p, i, ground);
        if (s.scale <= 0.01f * p.scale)
        {
            continue;
        }
        float reach = 1.15f * t.reach * s.scale + 0.7f * t.height * s.scale;
        if (!BoxVisible(d, s.root - float3(reach, 0.05f, reach),
                        s.root + float3(reach, 1.15f * t.height * s.scale, reach)))
        {
            continue;
        }
        uint quads = uint(ceil(s.quads));
        uint groups = (quads + kGrassGroupQuads - 1u) / kGrassGroupQuads;
        uint start;
        args.InterlockedAdd(4u, groups, start);
        for (uint j = 0u; j < groups && start + j < kGrassMaxGroups; ++j)
        {
            records[start + j] = uint4((uint(cell.x) & 0xFFFFu) | ((uint(cell.y) & 0xFFFFu) << 16u),
                                       i | (layer << 8u), j * kGrassGroupQuads,
                                       min(kGrassGroupQuads, quads - j * kGrassGroupQuads));
        }
    }
}

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    if (g.mode == kGrassCullArgs)
    {
        if (id.x == 0u)
        {
            RWByteAddressBuffer args = ResourceDescriptorHeap[g.args];
            uint2 count = min(args.Load2(0u), kGrassMaxGroups);
            args.Store3(kGrassArgsBlades,
                        uint3(min(count.x, kGrassGroupsX), (count.x + kGrassGroupsX - 1u) / kGrassGroupsX, 1u));
            args.Store3(kGrassArgsPlants,
                        uint3(min(count.y, kGrassGroupsX), (count.y + kGrassGroupsX - 1u) / kGrassGroupsX, 1u));
        }
        return;
    }
    GrassFrame d = LoadGrassFrame(g.grass, g.grassOffset);
    uint index = (group.y * 1024u + group.x) * 64u + thread;
    if (g.mode == kGrassCullBlades)
    {
        CullBlades(index, d);
    }
    else if (index < d.plantCells)
    {
        CullPlants(index, d);
    }
}
