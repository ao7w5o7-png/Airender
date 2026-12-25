// Offline training records for a short segment along a camera ray.
// Six pixels per record, with duplicate rows for the global camera jitter.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/CloudMarchShared.h"
[[vk::push_constant]] ConstantBuffer<CloudMarchConstants> g : register(b0);
#include "atmosphere/CloudMarch.hlsli"

float SegmentMass(float d, float nearFade)
{
    return d * lerp(0.055f + 0.105f * d, 1.0f, nearFade);
}

float SegmentSource(CloudData c, float3 p, float d, float b, float3 sun, float mu, float phase,
                    float rim, CloudScatterBasis basis)
{
    // Unit sun with a small sky fill. Use the same point model for the
    // reference quadrature and the one light query retained by the student.
    CloudAmbient ambient;
    ambient.up = 0.23f;
    ambient.down = 0.08f;
    return CumulusLight(c, p, d, b, sun, 1.0f, ambient, mu, phase, rim, 8u, 0.5f, true, 0.0f, basis).r;
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.layerWidth || id.y >= g.layerHeight)
    {
        return;
    }
    FrameData f = LoadFrame();
    CloudData c = f.clouds;
    float3 sun = f.sky.sunDirection;
    uint seed = Pcg((id.y / 2u) * (g.layerWidth / 6u) + id.x / 6u + asuint(sun.x));
    float u = Rand(seed);
    float2 uv = float2(u, Rand(seed));
    float h = Rand(seed);
    float2 xz = (uv - 0.5f) * c.tileSize + float2(c.baseOffsetX, c.baseOffsetZ);
    float3 p = float3(xz.x, c.bottom + h * (c.top - c.bottom), xz.y);
    p.y -= CloudAltitude(p) - p.y;
    float phi = 6.2831853f * Rand(seed);
    float y = 1.5f * Rand(seed) - 0.75f;
    float3 dir = float3(cos(phi), 0.0f, sin(phi)) * sqrt(1.0f - y * y) + float3(0.0f, y, 0.0f);
    float ratio = lerp(0.15f, 2.7f, Rand(seed));
    float len = ratio * c.sliceHeight;
    float fade = saturate(1.85f * Rand(seed) + ratio * 0.32f - 0.18f);
    float coverage = max(len * 1.25f / c.detailPeriod, 0.22f * pow(Rand(seed), 2.5f));
    float3 response = 1.0f - smoothstep(0.17f, 1.0f, coverage * float3(1.0f, 3.16f, 8.0f));
    float b0, b1;
    float d0 = CumulusDensity(c, p - 0.5f * len * dir, response, b0);
    float d1 = CumulusDensity(c, p + 0.5f * len * dir, response, b1);
    float3 record = 0.0f;
    if (d0 + d1 > 0.0f)
    {
        float mu = dot(dir, sun);
        float phase = CloudPhase(c, mu);
        float rim = HgPhase(0.48f, mu);
        CloudScatterBasis basis = CloudInscatterBasis(mu, phase, rim);
        float optical = len * c.extinction;
        float t = 1.0f;
        float integral = 0.0f;
        for (uint i = 0; i < 8u; ++i)
        {
            float3 q = p + ((float(i) + 0.5f) / 8.0f - 0.5f) * len * dir;
            float b;
            float d = CumulusDensity(c, q, response, b);
            if (d > 0.0f)
            {
                float tr = exp(-optical * SegmentMass(d, fade) / 8.0f);
                integral += t * (1.0f - tr) * SegmentSource(c, q, d, b, sun, mu, phase, rim, basis);
                t *= tr;
            }
        }
        // The first moment of a linear density profile moves the light
        // query toward the denser endpoint by at most one sixth of the span.
        float shift = (d1 - d0) / max(6.0f * (d0 + d1), 1e-4f);
        float center = SegmentSource(c, p + len * shift * dir, lerp(d0, d1, 0.5f + shift),
                                     lerp(b0, b1, 0.5f + shift), sun, mu, phase, rim, basis);
        float tau = optical * 0.5f * (SegmentMass(d0, fade) + SegmentMass(d1, fade));
        uint k = id.x % 6u;
        record = k == 0u ? float3(d0, d1, b0) :
                 k == 1u ? float3(b1, ratio, optical) :
                 k == 2u ? float3(response.yz, fade) :
                 k == 3u ? float3(tau, center, t) :
                 k == 4u ? float3(integral, 0.5f * mu + 0.5f, h) :
                           float3(sun.y, c.detailStrength, 1.0f);
    }
    RWTexture2D<float4> layer = ResourceDescriptorHeap[g.target];
    RWTexture2D<float> depth = ResourceDescriptorHeap[g.targetDepth];
    layer[id.xy] = float4(record / f.exposure, 0.0f);
    depth[id.xy] = 1.0f;
}
