// The terrain's virtual texture (docs/architecture.md §8.30): tiles of kTerrainBakeTile x kTerrainBakeTile texels of a
// clipmap level, a group each, baked from the material layers once so that shading samples it once. A texel's ground:
//   - its height and normal from the height page of the level's mip (the full resolution where the texels are finer
//     than the samples): the samples' smooth normals (central differences, as the vertices'), interpolated;
//   - the layers' weights: rock where it is steep, snow above the snow line on what is not too steep, scree above the
//     tree line and below cliffs, sand on a sea's beaches (below the shore line, §8.36), soil in hollows and patches,
//     grass elsewhere; where the terrain has a cover (TerrainCover), its map's shares for grass, rock, sand and snow
//     instead, soil and scree on the rest; noise breaks every border up, and the
//     layers' own heights sharpen the blend (a stone stands out of the grass around it);
//   - the layers' textures at the texel's footprint (their mips), each read at two scales against tiling; rock over
//     three planes on cliffs, where the ground's own projection would stretch it;
//   - their normal maps bent around the ground's normal.
// Output: sqrt(albedo) and roughness, the normal's x and z, the grass layer's share (where grass stands) and how deep
// the ground gives way under a foot (its layers' depths blended, over kTerrainDeformMax: TerrainDeform.hlsl presses it,
// TerrainShared.h).

#include "air/renderer/shader/TerrainShared.h"

[[vk::push_constant]] ConstantBuffer<TerrainBakeConstants> g : register(b0);

SamplerState gLinearClamp : register(s0);
SamplerState gLinearWrap : register(s2);

AIR_CONST uint kGrass = 0u;
AIR_CONST uint kSoil = 1u;
AIR_CONST uint kRock = 2u;
AIR_CONST uint kScree = 3u;
AIR_CONST uint kSnow = 4u;
AIR_CONST uint kSand = 5u;

// How deep each layer gives way under a foot (metres): fresh snow over the pack, soft soil, sand, the soil under grass;
// rock and scree hold.
static const float kLayerGives[kTerrainLayers] = {0.02f, 0.05f, 0.0f, 0.0f, 0.16f, 0.03f};

uint Hash(int2 c, uint seed)
{
    uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ (seed + 0x9e3779b9u) * 0xcb1ab31fu;
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    h *= 0x297a2d39u;
    h ^= h >> 15u;
    return h;
}

// Value noise in [-1, 1], smooth.
float Noise(float2 p, uint seed)
{
    float2 i = floor(p);
    float2 f = p - i;
    float2 u = f * f * (3.0f - 2.0f * f);
    int2 c = int2(i);
    float a = float(Hash(c, seed) >> 8u);
    float b = float(Hash(c + int2(1, 0), seed) >> 8u);
    float d = float(Hash(c + int2(0, 1), seed) >> 8u);
    float e = float(Hash(c + int2(1, 1), seed) >> 8u);
    return lerp(lerp(a, b, u.x), lerp(d, e, u.x), u.y) * (2.0f / 16777216.0f) - 1.0f;
}

float Fbm(float2 p, uint seed, uint octaves)
{
    float sum = 0.0f;
    float amplitude = 0.5f;
    for (uint o = 0u; o < octaves; ++o)
    {
        sum += amplitude * Noise(p, seed + o * 7919u);
        p = float2(p.x * 1.62f - p.y * 1.18f, p.x * 1.18f + p.y * 1.62f); // x2, turned
        amplitude *= 0.5f;
    }
    return sum;
}

// Sample (x, z) of a page (x and z in [-1, kTerrainPageQuads + 1]), in metres.
float PageHeight(ByteAddressBuffer pages, uint page, int x, int z)
{
    return g.heightBase + TerrainPageValue(pages, page, x, z) * g.heightStep;
}

// A layer's colour (linear albedo, roughness) and surface (tangent normal x and y, height, occlusion) at `uv`.
void LayerSample(uint layer, float2 uv, float lod, out float4 color, out float4 surface)
{
    Texture2DArray<float4> colors = ResourceDescriptorHeap[g.layerColor];
    Texture2DArray<float4> surfaces = ResourceDescriptorHeap[g.layerSurface];
    color = colors.SampleLevel(gLinearWrap, float3(uv, float(layer)), lod);
    surface = surfaces.SampleLevel(gLinearWrap, float3(uv, float(layer)), lod);
}

float LayerTile(uint layer)
{
    return layer < 4u ? g.layerTiles[0][layer] : g.layerTiles[1][layer - 4u];
}

// A layer over the ground's plane (x, z), at two scales (the second 2.7 times larger and turned): where the second's
// surface stands higher than the first's (raised by mix2, so that either prevails in patches) it shows, as one stone
// lies over another, rather than the two mixed; its colour, surface and normal in world space (bent around n).
void PlanarLayer(uint layer, float2 p, float texel, float3 n, float mix2, out float4 color, out float4 surface,
                 out float3 normal)
{
    float tile = LayerTile(layer);
    float lod = log2(max(texel / tile * float(g.layerSize), 1e-6f));
    float4 c1;
    float4 s1;
    LayerSample(layer, p / tile, lod, c1, s1);
    float2 q = float2(p.x * 0.8f - p.y * 0.6f, p.x * 0.6f + p.y * 0.8f) / (tile * 2.7f);
    float4 c2;
    float4 s2;
    LayerSample(layer, q + 0.37f, lod - log2(2.7f), c2, s2);
    float pick = saturate((s2.z - s1.z + 0.8f * (mix2 - 0.5f)) * 10.0f + 0.5f);
    color = lerp(c1, c2, pick);
    surface = lerp(s1, s2, pick);
    // Tangents along texture u (+x for the first scale, (0.8, -0.6) for the turned one), bitangents about n (texture
    // v: +z, (0.6, 0.8)).
    float2 d1 = s1.xy * 2.0f - 1.0f;
    float2 d2 = s2.xy * 2.0f - 1.0f;
    float3 t1 = normalize(float3(1.0f, 0.0f, 0.0f) - n * n.x);
    float3 t2 = normalize(float3(0.8f, 0.0f, -0.6f) - n * (0.8f * n.x - 0.6f * n.z));
    float3 n1 = t1 * d1.x + cross(t1, n) * d1.y + n * sqrt(saturate(1.0f - dot(d1, d1)));
    float3 n2 = t2 * d2.x + cross(t2, n) * d2.y + n * sqrt(saturate(1.0f - dot(d2, d2)));
    normal = normalize(lerp(n1, n2, pick));
}

// Rock over three planes, weighted by the normal's axes (cliffs), its normal maps blended so (whiteout).
void TriplanarLayer(uint layer, float3 p, float texel, float3 n, out float4 color, out float4 surface,
                    out float3 normal)
{
    float tile = LayerTile(layer);
    float lod = log2(max(texel / tile * float(g.layerSize), 1e-6f));
    float3 w = pow(abs(n), 4.0f);
    w /= w.x + w.y + w.z;
    float4 cx;
    float4 sx;
    float4 cy;
    float4 sy;
    float4 cz;
    float4 sz;
    LayerSample(layer, p.zy / tile, lod, cx, sx);
    LayerSample(layer, p.xz / tile, lod, cy, sy);
    LayerSample(layer, p.xy / tile + 0.5f, lod, cz, sz);
    color = cx * w.x + cy * w.y + cz * w.z;
    surface = sx * w.x + sy * w.y + sz * w.z;
    float2 dx = sx.xy * 2.0f - 1.0f;
    float2 dy = sy.xy * 2.0f - 1.0f;
    float2 dz = sz.xy * 2.0f - 1.0f;
    float3 tx = float3(dx + n.zy, abs(sqrt(saturate(1.0f - dot(dx, dx)))) * n.x);
    float3 ty = float3(dy + n.xz, abs(sqrt(saturate(1.0f - dot(dy, dy)))) * n.y);
    float3 tz = float3(dz + n.xy, abs(sqrt(saturate(1.0f - dot(dz, dz)))) * n.z);
    normal = normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
}

[numthreads(8, 8, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint index = group.y * 65535u + group.x;
    if (index >= g.tileCount)
    {
        return;
    }
    ByteAddressBuffer tiles = ResourceDescriptorHeap[g.tiles];
    ByteAddressBuffer info = ResourceDescriptorHeap[g.info];
    ByteAddressBuffer pages = ResourceDescriptorHeap[g.pages];
    uint2 tile = tiles.Load2(g.tileOffset + index * 8u);
    uint level = tile.x & 15u;
    uint page = tile.y & 0xFFFFFFu;
    uint mip = tile.y >> 24u;
    TerrainHeader h = info.Load<TerrainHeader>(0);
    int resolution = int(h.vtResolution);
    // The texel in the level's wrapped texture, and the world's texel it holds (its window's).
    int2 stored = int2(((tile.x >> 4u) & 0x3FFFu) * kTerrainBakeTile + thread.x,
                       (tile.x >> 18u) * kTerrainBakeTile + thread.y);
    int2 window = int2(h.vtWindow[2u * level], h.vtWindow[2u * level + 1u]);
    int2 texel = window + ((stored - window) & (resolution - 1));
    float size = h.vtTexel * float(1u << level);
    float2 xz = float2(h.originX, h.originZ) + (float2(texel) + 0.5f) * size;

    // The ground: the samples of the level's mip around the texel (clamped to the heightfield).
    float step = h.spacing * float(1u << mip);
    uint quads = max(h.quads >> mip, 1u);
    float2 s = clamp((xz - float2(h.originX, h.originZ)) / step, 0.0f, float(quads) - 1e-3f);
    uint perSide = TerrainPagesPerSide(h.quads, mip);
    float2 local = s - float2(min(uint2(s) / kTerrainPageQuads, perSide - 1u) * kTerrainPageQuads);
    int2 i0 = int2(floor(local));
    float2 f = local - float2(i0);
    float heights[4][4]; // samples i0 - 1 .. i0 + 2
    for (int j = 0; j < 4; ++j)
    {
        for (int i = 0; i < 4; ++i)
        {
            heights[j][i] = PageHeight(pages, page, i0.x - 1 + i, i0.y - 1 + j);
        }
    }
    float scale = 1.0f / (2.0f * step);
    float3 n = float3(0.0f, 0.0f, 0.0f);
    float height = 0.0f;
    float hollow = 0.0f; // how far the ground lies below its neighbours (metres)
    for (int c = 0; c < 4; ++c)
    {
        int ci = 1 + (c & 1);
        int cj = 1 + (c >> 1);
        float w = ((c & 1) != 0 ? f.x : 1.0f - f.x) * ((c >> 1) != 0 ? f.y : 1.0f - f.y);
        float dx = (heights[cj][ci + 1] - heights[cj][ci - 1]) * scale;
        float dz = (heights[cj + 1][ci] - heights[cj - 1][ci]) * scale;
        n += normalize(float3(-dx, 1.0f, -dz)) * w;
        height += heights[cj][ci] * w;
        hollow += (0.25f * (heights[cj][ci - 1] + heights[cj][ci + 1] + heights[cj - 1][ci] + heights[cj + 1][ci]) -
                   heights[cj][ci]) * w;
    }
    n = normalize(n);
    float3 p = float3(xz.x, height, xz.y);

    // The layers' weights.
    float broad = Fbm(xz / 61.0f, g.seed, 4);
    float patch = Fbm(xz / 13.0f, g.seed + 101u, 3);
    float fine = Noise(xz / 2.3f, g.seed + 211u);
    float slope = n.y + 0.04f * patch + 0.015f * fine;
    float weights[kTerrainLayers];
    // Snow lies on all but the steepest faces above the snow line, in patches near it.
    weights[kSnow] = smoothstep(g.snowLine - 70.0f, g.snowLine + 70.0f, height + 140.0f * broad + 25.0f * patch) *
                     smoothstep(0.5f, 0.68f, slope + 0.08f * patch);
    weights[kRock] = smoothstep(0.83f, 0.69f, slope) * (1.0f - weights[kSnow]);
    // Sand on a sea's beaches and shallows: below the shore line on what is not steep, its edge wandering.
    bool coast = g.seaLevel > -1e8f; // else no sea (-1e9, where the edges below would meet)
    weights[kSand] = coast ? smoothstep(g.shoreLine + 1.0f, g.shoreLine - 1.0f, height + 1.2f * patch + 0.4f * fine) *
                                 smoothstep(0.78f, 0.9f, slope) * (1.0f - weights[kRock])
                           : 0.0f;
    float alpine = smoothstep(g.treeLine - 160.0f, g.treeLine + 60.0f, height + 90.0f * broad);
    float talus = smoothstep(0.9f, 0.8f, slope) * saturate(0.55f + patch + 0.4f * fine);
    weights[kScree] = max(alpine * saturate(0.25f + 0.8f * patch), talus) * (1.0f - weights[kRock]) *
                      (1.0f - weights[kSnow]) * (1.0f - weights[kSand]);
    float soil = saturate(0.35f + 1.2f * patch + 0.5f * fine - 0.4f * broad) * 0.7f + saturate(hollow * 0.6f);
    // After rain, mud: soil over all but the grass's thickest patches, wetter in the hollows.
    float rain = g.mud * saturate(0.75f + 0.8f * patch + 0.6f * hollow);
    soil += 1.5f * rain;
    weights[kSoil] = saturate(soil - 0.35f) * (1.0f - weights[kRock]) * (1.0f - weights[kSnow]) *
                     (1.0f - weights[kScree]) * (1.0f - weights[kSand]);
    weights[kGrass] = (1.0f - weights[kSoil]) * (1.0f - weights[kRock]) * (1.0f - weights[kSnow]) *
                      (1.0f - weights[kScree]) * (1.0f - weights[kSand]) * (1.0f - alpine * 0.8f);
    float2 coverUv = float2(0.0f, 0.0f);
    float coverLod = 0.0f;
    if (g.cover != kTerrainNoCover)
    {
        // The cover's shares (TerrainCover), read at the texel's size, its mirror image beyond the map's sides; rock
        // also past some 60 degrees, where nothing else holds; soil and scree by the rules on what it leaves open.
        Texture2D<float4> cover = ResourceDescriptorHeap[g.cover];
        uint coverSize;
        uint coverHeight;
        cover.GetDimensions(coverSize, coverHeight);
        coverUv = (xz - float2(g.coverOriginX, g.coverOriginZ)) * g.coverScale;
        coverUv -= 2.0f * floor(coverUv * 0.5f);
        coverUv = select(coverUv > 1.0f, 2.0f - coverUv, coverUv);
        coverLod = max(log2(size * g.coverScale * float(coverSize)), 0.0f);
        float4 c = cover.SampleLevel(gLinearClamp, coverUv, coverLod);
        weights[kRock] = max(smoothstep(0.25f, 0.75f, c.g + 0.3f * patch + 0.12f * fine), smoothstep(0.55f, 0.42f, slope));
        weights[kSand] = smoothstep(0.3f, 0.7f, c.b + 0.15f * patch + 0.1f * fine) * (1.0f - weights[kRock]);
        float open = (1.0f - weights[kRock]) * (1.0f - weights[kSand]);
        weights[kGrass] = saturate(c.r + 0.2f * patch) * open;
        weights[kSnow] = saturate(c.a + 0.2f * patch) * open;
        float bare = open * (1.0f - max(weights[kGrass], weights[kSnow]));
        weights[kSoil] = saturate(soil - 0.35f) * bare;
        weights[kScree] = (1.0f - saturate(soil - 0.35f)) * bare;
    }

    // Keep meadow out of the swash, including the gaps where a steep
    // bank is already too rocky for sand. Coarser fragments collect on
    // sloping beaches. Leave broad flat sand flats intact.
    float swash = coast ? 1.0f - smoothstep(0.65f, 2.2f, height - g.seaLevel + 0.55f * patch + 0.17f * fine) : 0.0f;
    float shingle = swash * (1.0f - smoothstep(0.921f, 0.993f, n.y + 0.048f * patch + 0.014f * fine));
    weights[kScree] = max(weights[kScree], (shingle + swash * weights[kGrass]) * (1.0f - weights[kRock]));
    weights[kGrass] *= 1.0f - swash;
    weights[kSand] *= 1.0f - shingle;

    // Their textures; the blend sharpened by their heights (the scree's stones stand out of what lies around most).
    float mix2 = saturate(0.5f + 0.6f * patch);
    float4 colors[kTerrainLayers];
    float4 surfaces[kTerrainLayers];
    float3 normals[kTerrainLayers];
    float best = 0.0f;
    float scores[kTerrainLayers];
    for (uint layer = 0u; layer < kTerrainLayers; ++layer)
    {
        colors[layer] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        surfaces[layer] = float4(0.5f, 0.5f, 0.0f, 1.0f);
        normals[layer] = n;
        scores[layer] = 0.0f;
        if (weights[layer] <= 1e-3f)
        {
            continue;
        }
        if (layer == kRock)
        {
            TriplanarLayer(layer, p, size, n, colors[layer], surfaces[layer], normals[layer]);
        }
        else
        {
            PlanarLayer(layer, xz, size, n, mix2, colors[layer], surfaces[layer], normals[layer]);
        }
        scores[layer] = weights[layer] + surfaces[layer].z * (layer == kScree ? 1.0f : 0.6f);
        best = max(best, scores[layer]);
    }
    float sum = 0.0f;
    float blend[kTerrainLayers];
    for (uint k = 0u; k < kTerrainLayers; ++k)
    {
        blend[k] = weights[k] > 1e-3f ? max(scores[k] - best + 0.12f, 0.0f) : 0.0f;
        sum += blend[k];
    }
    float3 albedo = float3(0.0f, 0.0f, 0.0f);
    float roughness = 0.0f;
    float3 bent = float3(0.0f, 0.0f, 0.0f);
    float gives = 0.0f;
    bool covered = g.cover != kTerrainNoCover;
    for (uint m = 0u; m < kTerrainLayers; ++m)
    {
        float w = blend[m] / max(sum, 1e-6f);
        albedo += colors[m].rgb * w;
        roughness += colors[m].a * w;
        bent += normals[m] * w;
        gives += (covered && m == kSnow ? 0.04f : kLayerGives[m]) * w; // a cover's own fourth layer: a forest floor
    }
    // Variety over hundreds of metres: drier grass high up and in patches, lusher in hollows and elsewhere; the
    // rock's beds banded by height and its tone wandering; the ground's tone wandering. A cover's layers (photographs
    // of what its maps say lies there) keep their own colours but for the last.
    float meadow = Fbm(xz / 420.0f, g.seed + 401u, 3);
    float grass = blend[kGrass] / max(sum, 1e-6f);
    float grassShare = covered ? 0.0f : grass;
    float dry = saturate(0.4f + 0.7f * broad + 0.5f * meadow + 0.4f * saturate((height - 300.0f) / 600.0f) -
                         saturate(hollow * 0.8f));
    float lush = saturate(-0.2f - 0.9f * meadow + saturate(hollow * 0.8f)) * (1.0f - dry);
    albedo *= lerp(float3(1.0f, 1.0f, 1.0f), float3(1.28f, 1.1f, 0.62f), dry * 0.6f * grassShare);
    albedo *= lerp(float3(1.0f, 1.0f, 1.0f), float3(0.72f, 0.86f, 0.62f), lush * 0.7f * grassShare);
    float rockShare = covered ? 0.0f : (blend[kRock] + 0.6f * blend[kScree]) / max(sum, 1e-6f);
    float beds = sin(height / 13.0f + 5.0f * broad + 3.0f * Fbm(xz / 70.0f, g.seed + 503u, 2)) *
                 saturate(0.3f + Fbm(xz / 160.0f, g.seed + 509u, 2)); // in places, wavering
    float3 rockTone = lerp(float3(1.06f, 1.0f, 0.92f), float3(0.88f, 0.94f, 1.03f), saturate(0.5f + meadow));
    albedo *= lerp(float3(1.0f, 1.0f, 1.0f), rockTone * (0.95f + 0.06f * beds), rockShare);
    albedo *= 1.0f + 0.12f * Fbm(xz / 173.0f, g.seed + 307u, 3);
    if (g.coverColor != kTerrainNoCover)
    {
        // The cover's colour over tens of metres: the layers' colours scaled by it over the mean colour of the layers
        // the cover's shares put there (their weights as above without the noise; soil and scree halves of the rest),
        // so that a patch of soil stays browner than the grass around it while the region takes the map's colour.
        Texture2D<float4> cover = ResourceDescriptorHeap[g.cover];
        Texture2D<float4> colorMap = ResourceDescriptorHeap[g.coverColor];
        float4 c = cover.SampleLevel(gLinearClamp, coverUv, coverLod);
        float3 mapColor = colorMap.SampleLevel(gLinearClamp, coverUv, coverLod).rgb;
        float coverRock = smoothstep(0.25f, 0.75f, c.g);
        float coverSand = smoothstep(0.3f, 0.7f, c.b) * (1.0f - coverRock);
        float coverOpen = (1.0f - coverRock) * (1.0f - coverSand);
        float coverBare = coverOpen * (1.0f - max(c.r, c.a));
        float shares[kTerrainLayers];
        shares[kGrass] = c.r * coverOpen;
        shares[kSoil] = 0.5f * coverBare;
        shares[kRock] = coverRock;
        shares[kScree] = 0.5f * coverBare;
        shares[kSnow] = c.a * coverOpen;
        shares[kSand] = coverSand;
        Texture2DArray<float4> colors = ResourceDescriptorHeap[g.layerColor];
        float last = log2(float(g.layerSize));
        float3 expected = float3(0.0f, 0.0f, 0.0f);
        float total = 0.0f;
        for (uint e = 0u; e < kTerrainLayers; ++e)
        {
            expected += colors.SampleLevel(gLinearWrap, float3(0.5f, 0.5f, float(e)), last).rgb * shares[e];
            total += shares[e];
        }
        expected /= max(total, 1e-4f);
        albedo *= clamp(mapColor / max(expected, 1e-3f), 0.25f, 4.0f);
    }
    // Near a sea's level the ground is wet: darker and smoother (the waves' swash, the spray), under it soaked.
    float wet = coast ? smoothstep(g.seaLevel + 0.9f, g.seaLevel - 0.1f, height + 0.3f * patch + 0.15f * fine) : 0.0f;
    wet = max(wet, 0.82f * swash);
    albedo *= lerp(1.0f, 0.55f - 0.24f * shingle, wet);
    roughness = lerp(roughness, 0.35f, wet);
    // Mud: the soil soaked, its stones and grit under a dark brown film, glossy, and softer (a boot sinks deeper);
    // water standing in its hollows, a mirror over the mud.
    float soaked = saturate(1.3f * rain * blend[kSoil] / max(sum, 1e-6f));
    float3 mudColor = float3(0.075f, 0.055f, 0.04f) * (0.8f + 0.25f * patch + 0.1f * fine);
    albedo = lerp(albedo, mudColor, 0.92f * soaked);
    roughness = lerp(roughness, 0.24f + 0.12f * fine, soaked);
    bent = lerp(bent, n, 0.85f * soaked);
    float puddle = soaked * smoothstep(0.3f, 0.6f, 0.6f * patch + 1.5f * hollow + 0.2f * fine);
    albedo *= lerp(1.0f, 0.55f, puddle);
    roughness = lerp(roughness, 0.03f, puddle);
    bent = lerp(bent, n, puddle);
    gives += 0.04f * soaked;
    grass *= (1.0f - soaked) * (1.0f - wet);
    bent = normalize(bent);
    if (bent.y < 0.05f)
    {
        bent = n;
    }

    RWTexture2DArray<float4> outColor = ResourceDescriptorHeap[g.vtColor];
    RWTexture2DArray<float4> outNormal = ResourceDescriptorHeap[g.vtNormal];
    uint3 at = uint3(uint2(stored), level);
    outColor[at] = float4(sqrt(saturate(albedo)), saturate(roughness));
    outNormal[at] =
        float4(bent.x * 0.5f + 0.5f, bent.z * 0.5f + 0.5f, saturate(grass), saturate(gives / kTerrainDeformMax));
}
