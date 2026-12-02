// Probe GI screen probes (ProbeGiShared.h): every probe's rays as spherical harmonics up to band 2 of the
// irradiance, by quadrature over the cells of its hemi-octahedral grid (each cell's light times its solid
// angle). The hemisphere below the probe's surface takes the light of the one above mirrored in it, as the
// path tracer's diffuse lobe does for shading normals that lean away from the surface (docs §8.2): pixels
// whose normals lean away from the probe's see a little of it. One group per probe.
//   GiConstants: input3 probes, rays (Texture2D<float4>), output (RWStructuredBuffer<ProbeSh>); with kGiOcclusion
//   input8 diffuse albedo, input10 specular albedo (Texture2D<float4>) and input9 the pixels' visibility
//   (Texture2D<float2>, GiOcclusion.hlsl).

#include "VoxelTrace.hlsli"
#include "ProbeRays.hlsli"
#include "GiOcclusion.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

static const uint kCells = kScreenProbeTexels * kScreenProbeTexels;
// The reduction's first stride: the largest power of two below kCells (which need not be one).
static const uint kFirstStride = kCells > 64u ? 64u : (kCells > 32u ? 32u : (kCells > 16u ? 16u : (kCells > 8u ? 8u : 4u)));

groupshared float gsSh[kCells][31]; // 27 SH terms, the cell's solid angle, the irradiance at the normal


float SphericalTriangleArea(float3 a, float3 b, float3 c)
{
    return 2.0f * atan2(abs(dot(a, cross(b, c))), 1.0f + dot(a, b) + dot(b, c) + dot(c, a));
}

float3 CellCorner(uint2 cell)
{
    return HemiOctDecode(float2(cell) / float(kScreenProbeTexels) * 2.0f - 1.0f);
}

float CellArea(uint2 cell)
{
    return SphericalTriangleArea(CellCorner(cell), CellCorner(cell + uint2(1, 0)), CellCorner(cell + uint2(1, 1))) +
           SphericalTriangleArea(CellCorner(cell), CellCorner(cell + uint2(1, 1)), CellCorner(cell + uint2(0, 1)));
}

[numthreads(kScreenProbeTexels, kScreenProbeTexels, 1)]
void Main(uint3 thread : SV_GroupThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    uint index = group.y * f.probesX + group.x;
    StructuredBuffer<ScreenProbe> probes = ResourceDescriptorHeap[g.input3];
    ScreenProbe probe = probes[index];
    Texture2D<float4> rays = ResourceDescriptorHeap[g.rays];
    float4 ray = rays.Load(int3(group.xy * kScreenProbeTexels + thread.xy, 0));
    ray.xyz /= kHalfLightScale;
    float3 n = UnpackNormal(probe.normal);
    float3 direction = ProbeRayDirection(MakeBasis(n), thread.xy, ProbeJitter(f, index).cell); // the trace's
    // kGiOcclusion: what the surroundings of the probe's pixel leave of its light (read here by the thread that
    // writes the harmonics, with the rays: not after the sums).
    float3 visible = float3(1.0f, 1.0f, 1.0f);
    if (lane == 0u && (f.flags & kGiOcclusion) != 0u && probe.depth > 0.0f)
    {
        Texture2D<float4> diffuse = ResourceDescriptorHeap[g.input8];
        Texture2D<float2> occlusion = ResourceDescriptorHeap[g.input9];
        Texture2D<float4> specular = ResourceDescriptorHeap[g.input10];
        uint2 pixel = uint2(probe.pixel & 0xFFFFu, probe.pixel >> 16);
        float3 albedo = diffuse.Load(int3(pixel, 0)).xyz + specular.Load(int3(pixel, 0)).xyz;
        visible = ProbeVisibility(f, occlusion, pixel, probe.depth, albedo);
    }

    float3 mirrored = direction - 2.0f * dot(direction, n) * n;
    float area = CellArea(thread.xy);
    float b[9];
    float bm[9];
    ShBasis(direction, b);
    ShBasis(mirrored, bm);
    [unroll] for (uint i = 0u; i < 9u; ++i)
    {
        float w = (b[i] + bm[i]) * area;
        gsSh[lane][i * 3u + 0u] = ray.x * w;
        gsSh[lane][i * 3u + 1u] = ray.y * w;
        gsSh[lane][i * 3u + 2u] = ray.z * w;
    }
    gsSh[lane][27] = area;
    float cosine = max(dot(direction, n), 0.0f) * area;
    gsSh[lane][28] = ray.x * cosine;
    gsSh[lane][29] = ray.y * cosine;
    gsSh[lane][30] = ray.z * cosine;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = kFirstStride; stride > 0u; stride >>= 1)
    {
        if (lane < stride && lane + stride < kCells)
        {
            [unroll] for (uint k = 0u; k < 31u; ++k)
            {
                gsSh[lane][k] += gsSh[lane + stride][k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        float scale = 2.0f * kPi / max(gsSh[0][27], 1e-6f); // the cells cover the hemisphere exactly
        float bands[9] = {kPi, 2.0943951f, 2.0943951f, 2.0943951f, 0.7853982f, 0.7853982f, 0.7853982f, 0.7853982f, 0.7853982f};
        float3 coefficients[9];
        [unroll] for (uint i = 0u; i < 9u; ++i)
        {
            coefficients[i] = float3(gsSh[0][i * 3u], gsSh[0][i * 3u + 1u], gsSh[0][i * 3u + 2u]) * (scale * bands[i]);
        }
        // The irradiance at the probe's own normal by quadrature of its rays is exact where harmonics up to band 2
        // are not (off by -7% to +13% for light from one direction): the difference goes into the constant term, so
        // that the harmonics give it at the probe's normal and every pass downstream evaluates them alone (their
        // sums over probes and frames stay harmonics).
        float3 exact = float3(gsSh[0][28], gsSh[0][29], gsSh[0][30]) * scale;
        ShBasis(n, b);
        float3 fitted = float3(0.0f, 0.0f, 0.0f);
        [unroll] for (uint j = 0u; j < 9u; ++j)
        {
            fitted += coefficients[j] * b[j];
        }
        coefficients[0] += (exact - fitted) / b[0];
        // kGiOcclusion: the light the open surface would get, as far as its pixel's surroundings (within the reach of
        // the pixels' occlusion) hid some of it; each pixel takes its own share again (GiComposite.hlsl).
        [unroll] for (uint k = 0u; k < 9u; ++k)
        {
            coefficients[k] /= visible;
        }
        RWStructuredBuffer<ProbeSh> output = ResourceDescriptorHeap[g.output];
        output[index] = ShPack(coefficients, probe.depth > 0.0f ? 1.0f : 0.0f);
    }
}
