// The sea at a hit or a point (docs/architecture.md §8.36), for the shaders that read it besides its vertices: the
// path tracer's surfaces (the rest point of a hit, its normal, slopes and foam at a pixel's footprint, its motion) and
// the dynamics' floating bodies (the surface's height). The fields are the cascades' (OceanShared.h), read through the
// header at the start of the sea's info buffer (InstanceData::indexBuffer of the instance with kInstanceOcean), with a
// wrapping linear sampler the includer passes: hardware trilinear filtering of the box-filtered mips is
// OceanSurface.hlsli's filtering, texel (u, v) of mip 0 at ((u + 0.5) / resolution, (v + 0.5) / resolution). Over a
// seabed every cascade is scaled by the shallow water's factors at the point, as the vertices are
// (OceanShallowFactors), and the surf adds foam.
//
// Coordinates are the sea's: x and z from the surface's anchor, y from the description's zero (the instance's
// translation, InstanceData::objectToWorld, adds the rest).
#ifndef AIR_RENDERER_OCEAN_SAMPLE_HLSLI
#define AIR_RENDERER_OCEAN_SAMPLE_HLSLI

#include "air/renderer/shader/OceanShared.h"
#include "air/renderer/shader/OceanFoam.h"
#include "air/renderer/shader/WakeShared.h"
#include "air/renderer/shader/TerrainAccess.hlsli"

OceanHeader OceanLoadHeader(ByteAddressBuffer info)
{
    return info.Load<OceanHeader>(0u);
}

// A slot's level: its word's (TerrainSlotWord), up to OceanSurface::kLevels.
uint OceanSlotLevel(uint word)
{
    return (word >> 4u) & 0xFFFu;
}

// The rest points (x, z: the grid points before the waves displace them) of a hit's triangle's vertices, `index` their
// places in the vertex pool (TerrainTriangleVertices): from the slot's sphere, centred on its node's square.
void OceanTriangleRest(ByteAddressBuffer info, uint primitive, uint3 index, out float2 r0, out float2 r1, out float2 r2)
{
    uint slot = primitive >> kClusterTriangleBits;
    float spacing = info.Load<OceanSurfaceConstants>(64u).spacing0 *
                    float(1u << OceanSlotLevel(TerrainHitWord(info, primitive)));
    float4 sphere = TerrainSlotSphere(info, slot);
    float2 origin = sphere.xz - 0.5f * float(kTerrainGrid) * spacing; // exact: multiples of the spacing
    uint3 local = index - slot * kTerrainNodeVertices;
    uint3 i = local % (kTerrainGrid + 1u);
    uint3 j = local / (kTerrainGrid + 1u);
    r0 = origin + float2(float(i.x), float(j.x)) * spacing;
    r1 = origin + float2(float(i.y), float(j.y)) * spacing;
    r2 = origin + float2(float(i.z), float(j.z)) * spacing;
}

// Cascade c's texture coordinates (and slice) at rest point `rest`.
float3 OceanTexcoord(OceanSurfaceConstants s, uint c, float2 rest)
{
    float scale = OceanComponent(s.texelScale, c);
    float2 u = float2(OceanComponent(s.texelOffsetX, c), OceanComponent(s.texelOffsetZ, c)) + rest * scale;
    float inverse = 1.0f / float(s.resolution);
    return float3(frac((u + 0.5f) * inverse), float(c));
}

// The mip of cascade c a footprint of `footprint` metres reads.
float OceanFootprintMip(OceanSurfaceConstants s, uint c, float footprint)
{
    return max(log2(max(footprint * OceanComponent(s.texelScale, c), 1e-6f)), 0.0f);
}

// The seabed's depth at a rest point from the depth map, and how much of it the map knows (OceanSurface.hlsli's
// OceanDepthAt, the same texels and weights).
float OceanSeabedDepth(OceanShallowConstants s, float2 rest, out float known, out float2 depthSlope)
{
    known = 0.0f;
    depthSlope = 0.0f;
    if (s.depthMap == kOceanNoDepth)
    {
        return 0.0f;
    }
    Texture2DArray<float> map = ResourceDescriptorHeap[NonUniformResourceIndex(s.depthMap)];
    float depth[2] = {0.0f, 0.0f};
    float cover[2] = {0.0f, 0.0f};
    float2 slope[2] = {float2(0, 0), float2(0, 0)};
    for (uint level = 0u; level < 2u; ++level)
    {
        uint x0;
        uint z0;
        float tu;
        float tv;
        cover[level] = OceanDepthPlace(s, level, rest.x, rest.y, x0, z0, tu, tv);
        if (cover[level] > 0.0f)
        {
            int4 at = int4(int(x0), int(z0), int(level), 0);
            float a = map.Load(at), b = map.Load(at + int4(1, 0, 0, 0));
            float c = map.Load(at + int4(0, 1, 0, 0)), d = map.Load(at + int4(1, 1, 0, 0));
            depth[level] = OceanBilerp(a, b, c, d, tu, tv);
            float texel = level == 0u ? s.depthTexel : s.depthTexel * kOceanDepthRatio;
            slope[level] = OceanDepthGradient(a, b, c, d, tu, tv, texel);
        }
    }
    known = cover[1];
    depthSlope = lerp(slope[1], slope[0], cover[0]);
    return depth[1] + (depth[0] - depth[1]) * cover[0];
}

float OceanSeabedDepth(OceanShallowConstants s, float2 rest, out float known)
{
    float2 unused;
    return OceanSeabedDepth(s, rest, known, unused);
}

// The shallow water's factors at a rest point (OceanShallowFactors), its depth and how near its waves are to breaking.
struct OceanShallow
{
    float4 vertical;
    float4 horizontal;
    float surf;
    float depth;
    float known;
    float calm;
};

OceanShallow OceanShallowAt(OceanHeader h, float2 rest, out float2 depthSlope)
{
    OceanShallow o;
    o.depth = OceanSeabedDepth(h.shallow, rest, o.known, depthSlope);
    o.calm = OceanLocalFactors(h.shallow, h.surface.cascades, rest.x, rest.y, o.depth, o.known,
                               o.vertical, o.horizontal, o.surf);
    return o;
}

OceanShallow OceanShallowAt(OceanHeader h, float2 rest)
{
    float2 unused;
    return OceanShallowAt(h, rest, unused);
}

// Value noise in [0, 1) over cascade c's texels in cells of 4 texels, periodic with the cascade's tile as its fields
// are: a pattern fixed to the water's rest points.
float OceanFoamNoise(OceanSurfaceConstants s, uint c, float2 rest, float2 basis)
{
    float2 u = (float2(OceanComponent(s.texelOffsetX, c), OceanComponent(s.texelOffsetZ, c)) +
                rest * OceanComponent(s.texelScale, c)) *
               0.25f;
    // Rotate the finer wake lattices away from the wave grid. An integer basis
    // maps each whole-tile change of floating origin to another whole tile.
    u = basis.x * u + basis.y * float2(-u.y, u.x);
    float2 i = floor(u);
    float2 f = u - i;
    f = f * f * (3.0f - 2.0f * f);
    uint wrap = max(s.resolution / 4u, 1u) - 1u; // the cells of a tile (a power of two) less 1
    uint2 cell = uint2(int2(i));
    float corners[4];
    [unroll]
    for (uint k = 0u; k < 4u; ++k)
    {
        uint2 at = (cell + uint2(k & 1u, k >> 1u)) & wrap;
        uint h = (at.x * 0x8da6b343u) ^ (at.y * 0xd8163841u) ^ (c * 0xcb1ab31fu);
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        h *= 0x846ca68bu;
        h ^= h >> 16u;
        corners[k] = float(h >> 8u) * (1.0f / 16777216.0f);
    }
    return lerp(lerp(corners[0], corners[1], f.x), lerp(corners[2], corners[3], f.x), f.y);
}

float OceanFoamNoise(OceanSurfaceConstants s, uint c, float2 rest)
{
    return OceanFoamNoise(s, c, rest, float2(1, 0));
}

// The foam's coverage from its amount (the cascades' foam and the surf's): fresh foam (1) covers all; fading, it breaks
// up into patches fixed to the water (two octaves of noise: cells of 4 texels of cascades 1 and 2, 1.3 m and 0.27 m)
// rather than turning grey, the coverage's mean over them about the amount; over a footprint wider than the patches,
// the amount itself.
float OceanFoamCoverage(OceanSurfaceConstants s, float amount, float2 rest, float footprint)
{
    uint coarse = min(1u, s.cascades - 1u);
    uint fine = min(2u, s.cascades - 1u);
    float near = saturate(1.5f - 2.0f * footprint * OceanComponent(s.texelScale, coarse) / 4.0f);
    if (near <= 0.0f)
    {
        return amount;
    }
    float detail = saturate(1.5f - 2.0f * footprint * OceanComponent(s.texelScale, fine) / 4.0f);
    float patches = 0.6f * (OceanFoamNoise(s, coarse, rest) - 0.5f);
    patches += detail > 0.0f ? 0.4f * detail * (OceanFoamNoise(s, fine, rest) - 0.5f) : 0.0f;
    // Stretched towards a uniform spread (the octaves' sum gathers about its mean), so that the mean holds.
    float threshold = saturate(0.5f + 1.8f * patches);
    float broken = saturate((amount - threshold) * 2.5f + 0.5f);
    return lerp(amount, broken, near);
}

// A broad, discontinuous front rolls towards smaller depths.
// Break it into tongues at metre scale
// and strands of draining water at decimetre scale. No extra textures.
float2 OceanBreaker(OceanHeader h, OceanShallow shallow, float2 rest, float2 displacement,
                    float crest, float pattern, float footprint)
{
    float exposure = shallow.known * (1.0f - smoothstep(0.08f, 0.65f, shallow.calm));
    exposure *= 1.0f - smoothstep(4.8f, 7.0f, shallow.depth);
    [branch]
    if (exposure <= 0.0f || shallow.surf <= 0.45f || dot(h.shallow.shelter.zw, h.shallow.shelter.zw) == 0.0f)
        return 0.0f;

    float2 p = rest + 0.66f * displacement + h.plainMaterial.xy;
    float set = OceanFoamNoise(h.surface, 0u, p) - 0.5f;
    uint tongue = min(1u, h.surface.cascades - 1u);
    uint strand = min(2u, h.surface.cascades - 1u);
    float roll = OceanFoamNoise(h.surface, tongue, p + float2(set, -set) * 1.4f) - 0.5f;
    float2 curl = p + 0.45f * float2(roll, set - roll);
    float detail = saturate(1.5f - footprint * OceanComponent(h.surface.texelScale, strand) * 0.71f);
    float vein = detail * (OceanFoamNoise(h.surface, strand, curl, float2(1, -1)) - 0.5f);
    float2 origin = rest - h.shallow.shelter.xy;
    float along = dot(origin, float2(-h.shallow.shelter.w, h.shallow.shelter.z));
    float group = sin(8.1f * along + h.surface.groupPhase + 1.6f * set);
    float phase = h.surface.breakerPhase + 1.24f * shallow.depth + 1.1f * group + 2.8f * set + 0.89f * roll;
    float lace = saturate(1.5f - 1.8f * footprint) * (roll * 0.91f + vein * 1.43f + 0.47f * (pattern - 0.5f));
    return OceanShoreWash(shallow.depth, shallow.surf, exposure, crest, phase, group, lace);
}

// A moving, world-aligned shallow-water patch. Only the carrier field lives on the coarse grid.
// Sample it at the displaced contact point, and stretch the finer foam along the local current.
float OceanWake(OceanHeader h, SamplerState linearWrap, float2 rest, float2 displacement, float footprint, float pattern,
                inout float3 normal, inout float variance, out float freshness, out float bubbles)
{
    freshness = bubbles = 0.0f;
    if (h.terrain[3] == 0u || footprint >= 1.5f)
        return 0.0f;
    float2 centre = asfloat(uint2(h.terrain[0], h.terrain[1]));
    float2 uv = 0.5f + (rest + displacement - centre) * asfloat(h.terrain[2]);
    [branch]
    if (any(abs(uv - 0.5f) >= 0.49f))
        return 0.0f;

    Texture2D<float4> field = ResourceDescriptorHeap[NonUniformResourceIndex(h.terrain[3] - 1u)];
    float4 flow = field.SampleLevel(linearWrap, uv, 0.0f);
    float energy = dot(flow.xyz, flow.xyz);
    [branch]
    if (energy < 1e-6f && flow.w < 0.001f)
        return 0.0f;

    // Use the same height as the moving mesh. Below a pixel the facets
    // contribute variance instead of flipping the reflected direction.
    float2 slope = float2(WakeHeight(field.SampleLevel(linearWrap, uv, 0.0f, int2(1, 0))) -
                          WakeHeight(field.SampleLevel(linearWrap, uv, 0.0f, int2(-1, 0))),
                          WakeHeight(field.SampleLevel(linearWrap, uv, 0.0f, int2(0, 1))) -
                          WakeHeight(field.SampleLevel(linearWrap, uv, 0.0f, int2(0, -1)))) / (2.0f * asfloat(h.terrain[4]));
    float resolved = 1.0f - smoothstep(0.10f, 0.54f, footprint);
    float steepness = dot(slope, slope);
    slope *= rsqrt(1.0f + 1.45f * steepness);
    normal.xz -= normal.y * resolved * slope;
    variance += (1.0f - resolved) * 0.32f * dot(slope, slope) + 0.006f * saturate(energy);
    normal = normalize(normal);
    float mass = saturate(flow.w) * (1.0f - smoothstep(0.5f, 1.5f, footprint));
    [branch]
    if (mass < 0.003f)
        return 0.0f;

    Texture2D<float4> airField = ResourceDescriptorHeap[NonUniformResourceIndex(h.terrain[5])];
    Texture2D<float4> tile = ResourceDescriptorHeap[NonUniformResourceIndex(h.terrain[6])];
    float3 air = airField.SampleLevel(linearWrap, uv, 0.0f).xyz;
    // All rotations map whole periods onto whole periods. Unwrap the tile
    // at the centre of the patch so neither scrolling nor rebasing swims.
    float2 phase = float2(h.terrain[7] & 65535u, h.terrain[7] >> 16) / 65536.0f;
    float2 parcel = rest - centre + 0.51f * displacement + h.plainMaterial.xy - 0.86f * air.xy;
    float2 p = 0.25f * parcel + phase;
    float4 rolls = tile.SampleLevel(linearWrap, p, 0.0f);
    float2 turn = float2(-p.y, p.x);
    float2 curl = 0.031f * (rolls.yx - 0.5f) - 0.03f * slope;
    float4 folds = tile.SampleLevel(linearWrap, 2.0f * turn + curl + 0.017f * flow.xy, 0.0f);
    float detail = 1.0f - smoothstep(0.045f, 0.19f, footprint);
    float fine = 1.0f - smoothstep(0.018f, 0.081f, footprint);
    float2 grains = 0.5f;
    [branch]
    if (fine > 0.0f)
        grains = tile.SampleLevel(linearWrap, p * 3.0f - turn * 2.0f + curl + 0.035f * folds.xy, 0.0f).xw;

    // Break up the surface into rafts. The thin edges perforate first.
    // Leave part of the blue-green cloud visible even under dense fresh film.
    float fold = rolls.x - 0.5f + 0.54f * (folds.y - 0.5f);
    float relief = 0.57f * fold + 0.28f * (rolls.y - 0.5f) + 0.18f * (pattern - 0.5f);
    float stretch = detail * (0.31f * (rolls.z - 0.5f) + 0.20f * (folds.z - 0.5f)) +
                    fine * (0.15f * (folds.w - 0.5f) + dot(grains - 0.5f, float2(0.19f, 0.10f)));
    float froth = saturate(mass * 0.9f + 0.15f * air.z + 0.16f * flow.z);
    float thickness = froth + detail * relief + stretch;
    float rafts = smoothstep(0.34f, 0.98f, thickness);
    float veil = saturate(2.35f * mass) * (0.012f * mass + 0.90f * rafts);
    // Distant footprints integrate holes and islands. Keep the same
    // nonlinear falloff as the resolved film when the parcel drains.
    float cover = lerp(mass * (0.10f + 0.73f * mass), veil, detail);
    bubbles = OceanWakePlume(air.z, fold) * (1.0f - smoothstep(0.5f, 1.5f, footprint));
    freshness = saturate(0.36f + 0.53f * froth + 0.24f * fold + 0.27f * stretch);
    // Small breaking faces catch light above the darker face of each roll.
    normal.xz += cover * detail * (0.24f * (folds.xy - 0.5f) + 0.10f * (rolls.xy - 0.5f));
    normal = normalize(normal);
    variance += 0.020f * cover + 0.003f * mass;
    return saturate(cover);
}

// The surface at a rest point, averaged over a footprint (metres; 0: the finest): its unit normal, the variance of the
// slopes the footprint averages away (along x and z summed: what widens a GGX lobe's alpha^2), the foam's coverage (the
// crests' and the surf's, OceanFoamCoverage) and albedo (OceanFoamAlbedo), the Jacobian of the averaged fields, and the
// seabed's depth under it (metres; 0 where no depth map knows it) and how near its waves are to breaking
// (OceanShallowFactors).
struct OceanShading
{
    float3 normal;
    float slopeVariance;
    OceanFilm film;
    float jacobian;
    float depth;
    float surf;
};

OceanShading OceanShade(OceanHeader h, SamplerState linearWrap, float2 rest, float footprint)
{
    Texture2DArray<float4> displacement = ResourceDescriptorHeap[NonUniformResourceIndex(h.displacement)];
    Texture2DArray<float4> derivatives = ResourceDescriptorHeap[NonUniformResourceIndex(h.derivatives)];
    Texture2DArray<float4> shading = ResourceDescriptorHeap[NonUniformResourceIndex(h.shading)];
    float2 depthSlope;
    OceanShallow shallow = OceanShallowAt(h, rest, depthSlope);
    float4 g = float4(0.0f, 0.0f, 0.0f, 0.0f); // hx, hz, Jxx, Jzz
    float jxz = 0.0f;
    float variance = 0.0f;
    float foam = 0.0f;
    float rise = 0.0f;   // the height above the mean level
    float2 horizontal = 0.0f;
    float sigma2 = 0.0f; // the heights' variance there
    float pattern = 0.5f; // the finest cascade's heights, in [0, 1]: what breaks the surf's foam up
    float last = float(h.surface.mips - 1u);
    for (uint c = 0u; c < h.surface.cascades; ++c)
    {
        float up = OceanComponent(shallow.vertical, c);
        float side = OceanComponent(shallow.horizontal, c);
        float sigma = OceanComponent(h.shallow.cascadeSigma, c) * up;
        sigma2 += sigma * sigma;
        float mip = OceanFootprintMip(h.surface, c, footprint);
        if (mip >= last)
        {
            // Wholly within the footprint: its slopes' variance and its foam's mean, from the 1 x 1 mip.
            float4 m = shading.SampleLevel(linearWrap, float3(0.5f, 0.5f, float(c)), last);
            variance += (m.x + m.y) * up * up;
            foam += m.w;
            continue;
        }
        float3 at = OceanTexcoord(h.surface, c, rest);
        float4 d = derivatives.SampleLevel(linearWrap, at, mip);
        float4 m = shading.SampleLevel(linearWrap, at, mip);
        float4 s = displacement.SampleLevel(linearWrap, at, mip);
        g += float4(d.x * up, d.y * up, d.z * side, d.w * side);
        jxz += s.w * side;
        rise += s.y * up;
        horizontal += s.xz * side;
        variance += (max(m.x - d.x * d.x, 0.0f) + max(m.y - d.y * d.y, 0.0f)) * up * up;
        foam += m.w;
        pattern = saturate(0.5f + 0.25f * s.y / max(OceanComponent(h.shallow.cascadeSigma, c), 1e-4f));
    }
    // Whitecaps are generated in the periodic open-sea fields. Scale their
    // local coverage with wind-wave energy before adding surf and prop wash.
    float wind = 1.0f - 0.79f * shallow.calm;
    foam *= wind * wind;
    OceanShading o;
    o.normal = normalize(OceanNormal(g.x, g.y, g.z, g.w, jxz));
    o.slopeVariance = variance;
    o.jacobian = OceanJacobian(g.z, g.w, jxz);
    o.depth = shallow.depth;
    o.surf = shallow.surf;
    float crest = saturate(0.25f + 0.5f * rise / max(sqrt(sigma2), 1e-3f));
    [branch]
    if (h.plainMaterial.w > 0.0f)
    {
        // Wind streaks follow the surface. A depth limit by itself cannot turn an entire
        // shoal white: concentrate the breaker on the spilling crest and leave only a
        // thin wash in the run-up. Filter the open film as its pores become subpixel.
        // A spreading patch of water is unlikely to spill. Prefer crests where
        // horizontal displacement is compressing the surface. Keep a thin film
        // in the trough after breaking instead of an entire white field.
        float breaking = saturate((shallow.surf - 0.8f) * 2.5f);
        float swash = saturate(1.0f - (shallow.depth + rise) / 0.4f) * shallow.known;
        float compression = 1.0f - smoothstep(0.60f, 1.02f, o.jacobian);
        float lip = smoothstep(0.50f, 0.98f, crest + 0.22f * (pattern - 0.5f));
        float wash = swash * (0.052f + 0.34f * crest);
        float aeration = 0.011f + (0.14f + 0.62f * compression) * lip;
        float amount = saturate(foam + (breaking * aeration + wash) * (0.24f + 0.76f * pattern));
        float water = 0.0f;
        [branch]
        if (amount > 0.001f)
        {
            float2 eddy = rest + h.plainMaterial.xy + 0.23f * o.normal.xz + 0.28f * horizontal;
            float broken = OceanFoamCoverage(h.surface, amount, eddy, footprint);
            water = lerp(amount, min(1.85f * amount, broken), saturate(1.0f - 3.0f * footprint));
        }
        float freshness, bubbles;
        float wake = OceanWake(h, linearWrap, rest, horizontal, footprint, pattern, o.normal, o.slopeVariance,
                               freshness, bubbles);
        float2 washFilm = OceanBreaker(h, shallow, rest, horizontal, crest, pattern, footprint);
        water += (1.0f - water) * washFilm.x;
        amount = max(amount, saturate(washFilm.x * 1.55f));
        float totalAir = bubbles + (1.0f - bubbles) * washFilm.y;
        o.film = OceanMixFilm(water, amount, wake, freshness, totalAir);
        o.film.path = OceanPlumePath(bubbles, totalAir);
        // Multiple scattering whitens the thick jet cores. The thin film
        // between them still lets through the colour of the aerated water.
        o.film.albedo = lerp(o.film.albedo, 0.22f + 0.39f * freshness, saturate(1.7f * wake));
        return o;
    }
    // The film travels with the orbit. Let a fraction lag behind the crest as it drains.
    float column = OceanVisibleColumn(shallow.depth, rise, depthSlope, horizontal);
    float2 surf = OceanSurfFilm(column, shallow.surf, shallow.known * (1.0f - shallow.calm), crest, o.jacobian, pattern);
    float amount = saturate(foam + surf.x);
    float2 raft = rest + (0.5f * surf.x) * horizontal;
    float white = OceanFoamCoverage(h.surface, amount, raft, footprint);
    o.film = OceanMixFilm(white, amount, 0.0f, 0.0f, surf.y);
    o.film.path = min(2.0f * column, 3.2f);
    return o;
}

// The variance of the slopes (both axes) at a rest point over a footprint, as OceanShade's slopeVariance: what a surface
// that shows the waves only down to that footprint leaves to its facets (OceanFacets.hlsli).
float OceanSlopeVariance(OceanHeader h, SamplerState linearWrap, float2 rest, float footprint)
{
    Texture2DArray<float4> derivatives = ResourceDescriptorHeap[NonUniformResourceIndex(h.derivatives)];
    Texture2DArray<float4> shading = ResourceDescriptorHeap[NonUniformResourceIndex(h.shading)];
    OceanShallow shallow = OceanShallowAt(h, rest);
    float variance = 0.0f;
    float last = float(h.surface.mips - 1u);
    for (uint c = 0u; c < h.surface.cascades; ++c)
    {
        float up = OceanComponent(shallow.vertical, c);
        float mip = OceanFootprintMip(h.surface, c, footprint);
        if (mip >= last)
        {
            float4 whole = shading.SampleLevel(linearWrap, float3(0.5f, 0.5f, float(c)), last);
            variance += (whole.x + whole.y) * up * up;
            continue;
        }
        float3 at = OceanTexcoord(h.surface, c, rest);
        float4 d = derivatives.SampleLevel(linearWrap, at, mip);
        float4 m = shading.SampleLevel(linearWrap, at, mip);
        variance += (max(m.x - d.x * d.x, 0.0f) + max(m.y - d.y * d.y, 0.0f)) * up * up;
    }
    return variance;
}

// The displacement (Dx, Dy, Dz) at a rest point over a footprint, of this frame's fields or the frame before's, scaled
// by the shallow water's factors there (OceanShallowAt).
float3 OceanDisplacementAt(OceanHeader h, SamplerState linearWrap, OceanShallow shallow, float2 rest, float footprint,
                           bool previous)
{
    Texture2DArray<float4> field = ResourceDescriptorHeap[NonUniformResourceIndex(previous ? h.previousDisplacement
                                                                                           : h.displacement)];
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float last = float(h.surface.mips - 1u);
    for (uint c = 0u; c < h.surface.cascades; ++c)
    {
        float mip = OceanFootprintMip(h.surface, c, footprint);
        if (mip < last)
        {
            float3 d = field.SampleLevel(linearWrap, OceanTexcoord(h.surface, c, rest), mip).xyz;
            float up = OceanComponent(shallow.vertical, c);
            float side = OceanComponent(shallow.horizontal, c);
            sum += float3(d.x * side, d.y * up, d.z * side);
        }
    }
    return sum;
}

// The rest point whose displaced point lies over `at` (x, z), by fixed-point steps (the horizontal displacement's
// slopes are well below 1 where the surface does not fold: each step shrinks the error by them); the shallow water's
// factors (which change slowly) those at `at`.
float2 OceanFindRest(OceanHeader h, SamplerState linearWrap, OceanShallow shallow, float2 at, float footprint)
{
    float2 rest = at;
    [unroll]
    for (uint k = 0u; k < 3u; ++k)
    {
        rest = at - OceanDisplacementAt(h, linearWrap, shallow, rest, footprint, false).xz;
    }
    return rest;
}

// Where the surface point at `position` (the sea's coordinates), resting at `rest`, was in the frame before: the waves
// moved it by this frame's displacement less the frame before's.
float3 OceanPreviousPosition(OceanHeader h, SamplerState linearWrap, float3 position, float2 rest, float footprint)
{
    OceanShallow shallow = OceanShallowAt(h, rest);
    float3 now = OceanDisplacementAt(h, linearWrap, shallow, rest, footprint, false);
    float3 prev = position + OceanDisplacementAt(h, linearWrap, shallow, rest, footprint, true) - now;
    if (h.terrain[3] != 0u && h.previousDisplacement != h.displacement)
    {
        float2 centre = asfloat(uint2(h.terrain[0], h.terrain[1]));
        float2 uv = 0.5f + (rest + now.xz - centre) * asfloat(h.terrain[2]);
        if (all(abs(uv - 0.5f) < 0.49f))
        {
            Texture2D<float4> field = ResourceDescriptorHeap[NonUniformResourceIndex(h.terrain[3] - 1u)];
            Texture2D<float4> air = ResourceDescriptorHeap[NonUniformResourceIndex(h.terrain[5])];
            float4 state = field.SampleLevel(linearWrap, uv, 0.0f);
            float dz = air.SampleLevel(linearWrap, uv, 0.0f).w - WakeHeight(state);
            prev.y += dz * (1.0f - smoothstep(0.32f, 1.25f, 0.5f * footprint));
        }
    }
    return prev;
}

// The surface's height (the sea's y) over point (x, z), as its vertices show the waves at a footprint of `footprint`,
// and how far the last frame moved the surface point there (`moved`, metres).
float OceanHeightAt(OceanHeader h, SamplerState linearWrap, float2 at, float footprint, out float3 moved)
{
    OceanShallow shallow = OceanShallowAt(h, at);
    float2 rest = OceanFindRest(h, linearWrap, shallow, at, footprint);
    float3 now = OceanDisplacementAt(h, linearWrap, shallow, rest, footprint, false);
    moved = now - OceanDisplacementAt(h, linearWrap, shallow, rest, footprint, true);
    return h.surface.seaLevel + now.y;
}

// The same with the surface's unit normal there (from the slopes at the rest point), for what floats on it.
float OceanSurfaceAt(OceanHeader h, SamplerState linearWrap, float2 at, float footprint, out float3 moved,
                     out float3 normal, out OceanShallow shallow, out float2 depthSlope)
{
    shallow = OceanShallowAt(h, at, depthSlope);
    // Above the run-up the field is flat in both frames. Skip the inverse orbit and every wave texture.
    [branch]
    if (all(shallow.vertical == 0.0f) && all(shallow.horizontal == 0.0f))
    {
        moved = 0.0f;
        normal = float3(0.0f, 1.0f, 0.0f);
        return h.surface.seaLevel;
    }
    float2 rest = OceanFindRest(h, linearWrap, shallow, at, footprint);
    // Height, motion and normal use the same coordinates and mip. Read the current displacement
    // once per cascade, including the cross derivative stored in its fourth channel.
    float3 now = 0.0f;
    float3 before = 0.0f;
    Texture2DArray<float4> previous = ResourceDescriptorHeap[NonUniformResourceIndex(h.previousDisplacement)];
    Texture2DArray<float4> displacement = ResourceDescriptorHeap[NonUniformResourceIndex(h.displacement)];
    Texture2DArray<float4> derivatives = ResourceDescriptorHeap[NonUniformResourceIndex(h.derivatives)];
    float4 g = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float jxz = 0.0f;
    float last = float(h.surface.mips - 1u);
    for (uint c = 0u; c < h.surface.cascades; ++c)
    {
        float mip = OceanFootprintMip(h.surface, c, footprint);
        if (mip < last)
        {
            float3 uv = OceanTexcoord(h.surface, c, rest);
            float4 d = derivatives.SampleLevel(linearWrap, uv, mip);
            float up = OceanComponent(shallow.vertical, c);
            float side = OceanComponent(shallow.horizontal, c);
            g += float4(d.x * up, d.y * up, d.z * side, d.w * side);
            float4 current = displacement.SampleLevel(linearWrap, uv, mip);
            float3 gain = float3(side, up, side);
            now += current.xyz * gain;
            before += previous.SampleLevel(linearWrap, uv, mip).xyz * gain;
            jxz += current.w * side;
        }
    }
    moved = now - before;
    normal = normalize(OceanNormal(g.x, g.y, g.z, g.w, jxz));
    return h.surface.seaLevel + now.y;
}

float OceanSurfaceAt(OceanHeader h, SamplerState linearWrap, float2 at, float footprint, out float3 moved,
                     out float3 normal)
{
    OceanShallow shallow;
    float2 slope;
    return OceanSurfaceAt(h, linearWrap, at, footprint, moved, normal, shallow, slope);
}

#endif
