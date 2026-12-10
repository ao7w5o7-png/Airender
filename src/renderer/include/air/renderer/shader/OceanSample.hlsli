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
float OceanSeabedDepth(OceanShallowConstants s, float2 rest, out float known)
{
    known = 0.0f;
    if (s.depthMap == kOceanNoDepth)
    {
        return 0.0f;
    }
    Texture2DArray<float> map = ResourceDescriptorHeap[NonUniformResourceIndex(s.depthMap)];
    float depth[2] = {0.0f, 0.0f};
    float cover[2] = {0.0f, 0.0f};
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
            depth[level] = OceanBilerp(map.Load(at), map.Load(at + int4(1, 0, 0, 0)), map.Load(at + int4(0, 1, 0, 0)),
                                       map.Load(at + int4(1, 1, 0, 0)), tu, tv);
        }
    }
    known = cover[1];
    return depth[1] + (depth[0] - depth[1]) * cover[0];
}

// The shallow water's factors at a rest point (OceanShallowFactors), its depth and how near its waves are to breaking.
struct OceanShallow
{
    float4 vertical;
    float4 horizontal;
    float surf;
    float depth;
    float known;
};

OceanShallow OceanShallowAt(OceanHeader h, float2 rest)
{
    OceanShallow o;
    o.depth = OceanSeabedDepth(h.shallow, rest, o.known);
    OceanShallowFactors(h.shallow, h.surface.cascades, o.depth, o.known, o.vertical, o.horizontal, o.surf);
    return o;
}

// Value noise in [0, 1) over cascade c's texels in cells of 4 texels, periodic with the cascade's tile as its fields
// are: a pattern fixed to the water's rest points.
float OceanFoamNoise(OceanSurfaceConstants s, uint c, float2 rest)
{
    float2 u = (float2(OceanComponent(s.texelOffsetX, c), OceanComponent(s.texelOffsetZ, c)) +
                rest * OceanComponent(s.texelScale, c)) *
               0.25f;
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

// The foam's albedo by its amount, which falls as it ages: thick fresh foam reflects 0.55 of the light, thin aged
// streaks 0.15, a whitecap 0.22 over its life (Whitlock et al. 1982, Koepke 1984). Water's foam layer reflects that on
// its lit side and lets the rest through (Water.hlsli).
float OceanFoamAlbedo(float amount)
{
    return lerp(0.15f, 0.55f, saturate(amount));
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
    float foam;
    float foamAlbedo;
    float jacobian;
    float depth;
    float surf;
};

OceanShading OceanShade(OceanHeader h, SamplerState linearWrap, float2 rest, float footprint)
{
    Texture2DArray<float4> displacement = ResourceDescriptorHeap[NonUniformResourceIndex(h.displacement)];
    Texture2DArray<float4> derivatives = ResourceDescriptorHeap[NonUniformResourceIndex(h.derivatives)];
    Texture2DArray<float4> shading = ResourceDescriptorHeap[NonUniformResourceIndex(h.shading)];
    OceanShallow shallow = OceanShallowAt(h, rest);
    float4 g = float4(0.0f, 0.0f, 0.0f, 0.0f); // hx, hz, Jxx, Jzz
    float jxz = 0.0f;
    float variance = 0.0f;
    float foam = 0.0f;
    float rise = 0.0f;   // the height above the mean level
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
        variance += (max(m.x - d.x * d.x, 0.0f) + max(m.y - d.y * d.y, 0.0f)) * up * up;
        foam += m.w;
        pattern = saturate(0.5f + 0.25f * s.y / max(OceanComponent(h.shallow.cascadeSigma, c), 1e-4f));
    }
    OceanShading o;
    o.normal = normalize(OceanNormal(g.x, g.y, g.z, g.w, jxz));
    o.slopeVariance = variance;
    o.jacobian = OceanJacobian(g.z, g.w, jxz);
    o.depth = shallow.depth;
    o.surf = shallow.surf;
    // The surf: where the waves grow too high for the water they break, foam on their crests and some between them;
    // where the water runs out on the shore, a line of it.
    float breaking = saturate((shallow.surf - 0.8f) * 2.5f);
    float crest = saturate(0.25f + 0.5f * rise / max(sqrt(sigma2), 1e-3f));
    float swash = saturate(1.0f - shallow.depth / 0.4f) * shallow.known;
    float surf = (breaking * (0.2f + 0.8f * crest * crest) + 0.8f * swash) * (0.35f + 0.65f * pattern);
    float amount = saturate(foam + surf);
    o.foam = OceanFoamCoverage(h.surface, amount, rest, footprint);
    o.foamAlbedo = OceanFoamAlbedo(amount);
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
    return position + OceanDisplacementAt(h, linearWrap, shallow, rest, footprint, true) -
           OceanDisplacementAt(h, linearWrap, shallow, rest, footprint, false);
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
                     out float3 normal)
{
    OceanShallow shallow = OceanShallowAt(h, at);
    float2 rest = OceanFindRest(h, linearWrap, shallow, at, footprint);
    float3 now = OceanDisplacementAt(h, linearWrap, shallow, rest, footprint, false);
    moved = now - OceanDisplacementAt(h, linearWrap, shallow, rest, footprint, true);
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
            jxz += displacement.SampleLevel(linearWrap, uv, mip).w * side;
        }
    }
    normal = normalize(OceanNormal(g.x, g.y, g.z, g.w, jxz));
    return h.surface.seaLevel + now.y;
}

#endif
