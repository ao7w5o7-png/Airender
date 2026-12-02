// Probe GI: every pixel's light from the screen probes (ProbeGiShared.h). The four probes of the tiles
// around the pixel, bilinearly, weighed by how close each lies to the pixel's plane and how alike their normals are
// (the surface's own, the depth buffer's, for the pixel as for the probes: ProbeFit.hlsli's SurfaceNormal), give its
// irradiance: the probes' harmonics summed by their weights and evaluated once, for the surface's normal, with the
// gradient of their luminance over the normal there (kGiNormalDetail: the composite moves the light to every pixel's
// own normal, a normal map's, by it: a texel here stands for 2 x 2 or 4 x 4 pixels, each with its own); and the
// specular light along its reflection (the probes' radiance convolved with a lobe as wide as its roughness: a rough
// lobe only; harmonics up to band 2 hold no sharp reflections). Where none fits (an edge, a small object between
// probes) the nearest probes that fit in the 3 x 3 tiles around, then the radiance cache's irradiance at the pixel.
//   GiConstants: input0 view depth, input1 normal + roughness, input2 the probes' rays (filtered, ProbeRayFilter.hlsl),
//   input3 probes, input4 harmonics, input6 the traced reflections (ReflectionResolve.hlsl; kInvalidIndex: none), input7
//   the tiles' adaptive probes (StructuredBuffer<uint4>, ProbeAdapt.hlsl; kInvalidIndex: none),
//   output irradiance (RWTexture2D<float4>, rgb: irradiance in nits * sr, a: 1 where one of the 4 probes around fitted,
//   0.75 where the search found one, 0 the cache),
//   input5 specular (RWTexture2D<float4>, rgb: radiance in nits), input8 the gradient (RWTexture2D<float4>, rgb: the
//   irradiance's luminance per unit of the normal). With kGiHalfRes a texel of the outputs per 2 x 2 pixels, the light
//   of its top left one.

#include "VoxelTrace.hlsli"
#include "ProbeFit.hlsli"
#include "ProbeRays.hlsli"
#include "ReflectionCommon.hlsli"
#include "GiOcclusion.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

static const float kSkyDepth = 65000.0f;
// Lobe samples per probe (4 measured alike, 0.13 ms more on sponza at 1920 x 1080). Rough lobes too: the harmonics'
// lobe was off there as well (cornell_box's specular light +14.5% against -5.9%).
static const uint kSpecularSamples = 2u;

// sum += sh * w: the probes' harmonics are summed and evaluated once (each holds for any normal, ProbeSh.hlsl).
void ShAdd(inout ProbeSh sum, ProbeSh sh, float w)
{
    sum.c0 += sh.c0 * w;
    sum.c1 += sh.c1 * w;
    sum.c2 += sh.c2 * w;
    sum.c3 += sh.c3 * w;
    sum.c4 += sh.c4 * w;
    sum.c5 += sh.c5 * w;
    sum.c6 += sh.c6 * w;
}

// The gradient over the normal of the harmonics' luminance at n (of ShBasis' polynomials in space): how the
// irradiance changes as the normal leans away from n, to the first order.
float3 ShLuminanceGradient(ProbeSh sh, float3 n)
{
    float l1 = Luminance(float3(sh.c0.w, sh.c1.x, sh.c1.y));
    float l2 = Luminance(float3(sh.c1.z, sh.c1.w, sh.c2.x));
    float l3 = Luminance(float3(sh.c2.y, sh.c2.z, sh.c2.w));
    float l4 = Luminance(sh.c3.xyz);
    float l5 = Luminance(float3(sh.c3.w, sh.c4.x, sh.c4.y));
    float l6 = Luminance(float3(sh.c4.z, sh.c4.w, sh.c5.x));
    float l7 = Luminance(float3(sh.c5.y, sh.c5.z, sh.c5.w));
    float l8 = Luminance(sh.c6);
    float3 gradient = 0.488603f * float3(l3, l1, l2);
    gradient += 1.092548f * (l4 * float3(n.y, n.x, 0.0f) + l5 * float3(0.0f, n.z, n.y) + l7 * float3(n.z, 0.0f, n.x));
    gradient += float3(0.0f, 0.0f, 6.0f * 0.315392f * l6 * n.z);
    gradient += 2.0f * 0.546274f * l8 * float3(n.x, -n.y, 0.0f);
    return gradient;
}

// The probe's radiance harmonics (its irradiance over the clamped cosine's bands) convolved with a lobe of
// zonal factors exp(-l^2 / 2s), s the Phong exponent of GGX roughness, evaluated along r.
float3 ShSpecular(ProbeSh sh, float3 r, float roughness)
{
    float alpha = max(roughness * roughness, 0.02f);
    float s = max(2.0f / (alpha * alpha) - 2.0f, 1.0f);
    float l1 = exp(-0.5f / s) / 2.0943951f;
    float l2 = exp(-2.0f / s) / 0.7853982f;
    float b[9];
    ShBasis(r, b);
    float3 c0 = sh.c0.xyz;
    float3 c1 = float3(sh.c0.w, sh.c1.x, sh.c1.y);
    float3 c2 = float3(sh.c1.z, sh.c1.w, sh.c2.x);
    float3 c3 = float3(sh.c2.y, sh.c2.z, sh.c2.w);
    float3 c4 = sh.c3.xyz;
    float3 c5 = float3(sh.c3.w, sh.c4.x, sh.c4.y);
    float3 c6 = float3(sh.c4.z, sh.c4.w, sh.c5.x);
    float3 c7 = float3(sh.c5.y, sh.c5.z, sh.c5.w);
    float3 c8 = sh.c6;
    float3 v = c0 * (b[0] / kPi) + (c1 * b[1] + c2 * b[2] + c3 * b[3]) * l1 +
               (c4 * b[4] + c5 * b[5] + c6 * b[6] + c7 * b[7] + c8 * b[8]) * l2;
    return max(v, 0.0f);
}


float2 HemiOctEncode(float3 v)
{
    v /= abs(v.x) + abs(v.y) + abs(v.z);
    return float2(v.x + v.y, v.x - v.y);
}

// The light a probe's rays (this frame's, filtered) saw arriving from `direction`, bilinear over its cells; false
// below its hemisphere.
bool ProbeRadiance(Texture2D<float4> rays, uint2 tile, Basis basis, float3 direction, out float3 radiance)
{
    radiance = float3(0.0f, 0.0f, 0.0f);
    float3 local = ToLocal(basis, direction);
    if (local.z <= 0.0f)
    {
        return false;
    }
    float2 uv = (HemiOctEncode(local) * 0.5f + 0.5f) * float(kScreenProbeTexels) - 0.5f;
    float2 base = floor(uv);
    float2 w1 = uv - base;
    for (uint k = 0u; k < 4u; ++k)
    {
        int2 corner = int2(k & 1u, k >> 1);
        int2 cell = clamp(int2(base) + corner, 0, int(kScreenProbeTexels) - 1);
        float2 wc = select(corner != 0, w1, 1.0f - w1);
        radiance += rays.Load(int3(tile * kScreenProbeTexels + uint2(cell), 0)).xyz * (wc.x * wc.y);
    }
    radiance /= kHalfLightScale;
    return true;
}

// The specular light along the pixel's GGX lobe from a probe's rays: kSpecularSamples directions drawn from the lobe
// (its visible normals), each the probe's light that way; where the lobe leaves the probe's hemisphere, the lobe of
// its harmonics. Rough reflections of the light around (the harmonics, up to band 2, blur everything narrower than
// about a radian).
float3 ProbeSpecular(Texture2D<float4> rays, uint2 tile, ScreenProbe probe, ProbeSh sh, Basis pixel, float3 wo,
                     float3 r, float roughness, float2 u)
{

    float alpha = max(roughness * roughness, 0.02f);
    Basis basis = MakeBasis(UnpackNormal(probe.normal));
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float found = 0.0f;
    for (uint k = 0u; k < kSpecularSamples; ++k)
    {
        float2 uk = frac(u + float2(0.7548776662f, 0.5698402910f) * float(k));
        float3 h = SampleGgxVndf(wo, alpha, uk);
        float3 l = reflect(-wo, h);
        float3 radiance;
        if (l.z > 0.0f && ProbeRadiance(rays, tile, basis, ToWorld(pixel, l), radiance))
        {
            sum += radiance;
            found += 1.0f;
        }
    }
    return found > 0.0f ? sum / found : ShSpecular(sh, r, roughness);
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    if (any(id.xy >= GiSize(f)))
    {
        return;
    }
    uint2 pixel = GiPixel(f, id.xy); // the pixel the texel stands for (kGiHalfRes)
    RWTexture2D<float4> irradianceOut = ResourceDescriptorHeap[g.output];
    RWTexture2D<float4> specularOut = ResourceDescriptorHeap[g.input5];
    RWTexture2D<float4> gradientOut = ResourceDescriptorHeap[g.input8];
    Texture2D<float> depth = ResourceDescriptorHeap[g.input0];
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.input1];
    StructuredBuffer<ScreenProbe> probes = ResourceDescriptorHeap[g.input3];
    StructuredBuffer<ProbeSh> harmonics = ResourceDescriptorHeap[g.input4];
    Texture2D<float4> rays = ResourceDescriptorHeap[g.input2];
    // The texel's depth and normal, its neighbours' depths (the surface's normal) and the four probes around, read
    // together. (Their harmonics too, whichever would fit: 5% slower, 128 bytes each for nothing where a probe does
    // not fit.)
    float z = depth.Load(int3(pixel, 0));
    float4 nr = normalRoughness.Load(int3(pixel, 0));
    float4 neighbours = NeighbourDepths(f, depth, int2(pixel));
    float2 tile = (float2(pixel) + 0.5f) / float(f.probeTile) - 0.5f;
    int2 base = int2(floor(tile));
    float2 w1 = tile - float2(base);
    ScreenProbe around[4];
    uint indices[4];
    [unroll] for (uint c = 0u; c < 4u; ++c)
    {
        int2 q = clamp(base + int2(c & 1u, c >> 1), int2(0, 0), int2(f.probesX - 1u, f.probesY - 1u));
        indices[c] = uint(q.y) * f.probesX + uint(q.x);
        around[c] = probes[indices[c]];
    }
    if (!(z < kSkyDepth) || z <= 0.0f)
    {
        irradianceOut[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        specularOut[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        gradientOut[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float3 view;
    float3 p = PixelPosition(f, pixel, z, view);
    float3 n = dot(nr.xyz, nr.xyz) > 0.0f ? normalize(nr.xyz) : -view;
    float3 r = reflect(view, n);
    float footprint = PixelFootprint(f, z);
    // The surface's own normal: the probes' (ProbePlace.hlsl), whatever a normal map does to each pixel's.
    float3 plane = WorldDirection(f, ViewSurfaceNormal(f, float2(pixel), ViewPosition(f, float2(pixel), z), z,
                                                       neighbours, ViewDirection(f, n)));
    // The normal the texel's light is kept for: the surface's with kGiNormalDetail (the pixels' come in when the
    // light is composed), else its pixel's.
    bool detail = (f.flags & kGiNormalDetail) != 0u;
    float3 at = detail ? plane : n;
    Basis pixelBasis = MakeBasis(n);
    float3 wo = ToLocal(pixelBasis, -view);
    wo.z = max(wo.z, 1e-4f);
    uint seed = Pcg(id.x + id.y * f.width ^ Pcg(f.frameIndex));
    float2 u = Rand2(seed);
    ProbeSh sum = (ProbeSh)0;
    float3 specular = float3(0.0f, 0.0f, 0.0f);
    float weight = 0.0f;
    bool lobes = (f.flags & kGiExternalSpecular) == 0u;
    for (uint k = 0u; k < 4u; ++k)
    {
        int2 corner = int2(k & 1u, k >> 1);
        int2 q = clamp(base + corner, int2(0, 0), int2(f.probesX - 1u, f.probesY - 1u));
        float2 wc = select(corner != 0, w1, 1.0f - w1);
        ScreenProbe probe = around[k];
        float w = wc.x * wc.y * FitWeight(p, plane, plane, footprint, probe);
        if (w <= 1e-4f)
        {
            continue;
        }
        ProbeSh sh = harmonics[indices[k]];
        ShAdd(sum, sh, w);
        if (lobes)
        {
            specular += ProbeSpecular(rays, uint2(q), probe, sh, pixelBasis, wo, r, nr.w, u) * w;
        }
        weight += w;
    }
    float fitted = 1.0f;
    if (weight <= 1e-3f && g.input7 != kInvalidIndex)
    {
        // The adaptive probes placed where the tiles' probes fit nothing (ProbeAdapt.hlsl), of this tile and the 8
        // around, by fit and distance in tiles.
        StructuredBuffer<uint4> headers = ResourceDescriptorHeap[g.input7];
        int2 own = int2(pixel / f.probeTile);
        sum = (ProbeSh)0;
        specular = float3(0.0f, 0.0f, 0.0f);
        weight = 0.0f;
        for (int k = 0; k < 9; ++k)
        {
            uint4 header = AdaptiveProbes(headers, f, own + int2(k % 3 - 1, k / 3 - 1));
            for (uint j = 0u; j < 4u; ++j)
            {
                if (header[j] == 0u)
                {
                    continue;
                }
                uint index = header[j] - 1u;
                ScreenProbe probe = probes[index];
                float2 at2 = float2(probe.pixel & 0xFFFFu, probe.pixel >> 16);
                float w = FitWeight(p, plane, plane, footprint, probe) /
                          (1.0f + length(at2 - float2(pixel)) / float(f.probeTile));
                if (w <= 1e-3f)
                {
                    continue;
                }
                ProbeSh sh = harmonics[index];
                ShAdd(sum, sh, w);
                if (lobes)
                {
                    specular += ProbeSpecular(rays, uint2(index % f.probesX, index / f.probesX), probe, sh, pixelBasis,
                                              wo, r, nr.w, u) * w;
                }
                weight += w;
            }
        }
    }
    if (weight <= 1e-3f)
    {
        // The probes around do not see this pixel's surface: the best fits nearby (a: 0.75).
        fitted = 0.75f;
        sum = (ProbeSh)0;
        specular = float3(0.0f, 0.0f, 0.0f);
        weight = 0.0f;
        for (int y = -1; y <= 2; ++y)
        {
            for (int x = -1; x <= 2; ++x)
            {
                int2 q = base + int2(x, y);
                if (any(q < 0) || q.x >= int(f.probesX) || q.y >= int(f.probesY))
                {
                    continue;
                }
                uint index = uint(q.y) * f.probesX + uint(q.x);
                ScreenProbe probe = probes[index];
                float w = FitWeight(p, plane, plane, footprint, probe);
                if (w <= 1e-3f)
                {
                    continue;
                }
                ProbeSh sh = harmonics[index];
                ShAdd(sum, sh, w);
                if (lobes)
                {
                    specular += ShSpecular(sh, r, nr.w) * w;
                }
                weight += w;
            }
        }
    }
    float3 irradiance;
    float3 gradient = float3(0.0f, 0.0f, 0.0f);
    if (weight <= 1e-3f)
    {
        // No probe at all: the radiance cache's irradiance (coarse; no gradient).
        fitted = 0.0f;
        irradiance = float3(0.0f, 0.0f, 0.0f);
        float3 cache;
        uint first = FindCascade(f, p, kCascadeMargin);
        float voxel = first < f.cascadeCount ? f.cascades[first].voxelSize : 0.1f;
        if (CacheIrradiance(f, p + plane * voxel, at, cache))
        {
            irradiance = cache;
            specular = lobes ? cache * kInvPi : float3(0.0f, 0.0f, 0.0f);
        }
        weight = 1.0f;
    }
    else
    {
        irradiance = max(ShEvaluate(sum, at), 0.0f) / weight;
        gradient = detail ? ShLuminanceGradient(sum, at) / weight : float3(0.0f, 0.0f, 0.0f);
    }
    specular /= weight;
    // Smooth surfaces: their own reflection rays (ReflectionResolve.hlsl), blended in from kMaxRoughnessToTrace down.
    float traced = ReflectionWeight(nr.w);
    if (traced > 0.0f && g.input6 != kInvalidIndex)
    {
        Texture2D<float4> reflections = ResourceDescriptorHeap[g.input6];
        float4 reflected = reflections.Load(int3(pixel, 0));
        if (reflected.w > 0.0f)
        {
            specular = lerp(specular, reflected.xyz / kHalfLightScale, traced);
        }
    }
    irradianceOut[id.xy] = float4(irradiance * kHalfLightScale, fitted);
    specularOut[id.xy] = float4(specular * kHalfLightScale, fitted);
    gradientOut[id.xy] = float4(gradient * kHalfLightScale, 0.0f);
}
