// Light travelling through a tile of cumulus. The texture follows the base (x, z, altitude),
// so neither the view nor the wind enters the bake. Details finer than a voxel are resolved
// by the first few hundred metres of the march towards the sun.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/CloudMarchShared.h"

[[vk::push_constant]] ConstantBuffer<CloudMarchConstants> g : register(b0);

#include "CloudMarch.hlsli"

// Average over the moving erosion. Keep the soft ramp at the boundary: a point sample of
// sharpened density would cast hard shadows from a wisp smaller than a light voxel.
float LightMass(CloudData c, float2 uv, float height)
{
    float base = CloudBaseAtHeight(c, uv, height);
    float edge = c.detailStrength * 0.5f;
    return smoothstep(0.55f * edge, edge + 1.2f / c.sharpness, base);
}

float4 BakeLight(CloudData c, float3 sun, float3 uvw)
{
    float2 uv = uvw.xy;
    float thickness = c.top - c.bottom;
    float h = uvw.z * thickness;
    float scale = c.sliceHeight / 25.0f;
    float2 along = sun.xz / c.tileSize;
    float tau = 0.0f;
    // Resolve the first kilometre most closely. Cap the interval in the distance so that
    // even a low sun behind a separate bank casts a continuous shadow through clear air.
    float start = 0.0f;
    float step = 72.0f * scale;
    for (uint i = 0; i < 72u && sun.y > 0.0f && tau < 85.0f; ++i)
    {
        float t = start + step * 0.5f;
        float y = h + t * sun.y;
        if (y >= thickness)
        {
            break;
        }
        tau += LightMass(c, uv + along * t, y) * (step * c.extinction);
        start += step;
        step = min(step * 1.065f, 205.0f * scale);
    }

    float2 side = along * scale / max(length(sun.xz), 0.001f);
    float cover = 0.31f * LightMass(c, uv, h + 110.0f * scale) +
                  0.30f * LightMass(c, uv, h + 320.0f * scale) +
                  0.23f * LightMass(c, uv, h + 740.0f * scale) +
                  0.16f * LightMass(c, uv, h + 1540.0f * scale);
    float lower = 0.26f * LightMass(c, uv, h - 120.0f * scale) +
                  0.28f * LightMass(c, uv, h - 290.0f * scale) +
                  0.24f * LightMass(c, uv + side * 380.0f, h - 160.0f * scale) +
                  0.22f * LightMass(c, uv + side * 890.0f, h - 300.0f * scale);
    // Average outgoing energy, including the empty volume between lobes. The reciprocal
    // encoding gives the most precision to shallow optical depths, where the beam changes fast.
    float reflected = LightMass(c, uv, h) * (0.67f * exp(-0.21f * tau) + 0.33f * exp(-0.047f * tau));
    return float4(rcp(1.0f + 0.24f * tau), exp(-3.8f * cover), reflected, exp(-4.15f * lower));
}

static const uint kLightThreads = kCloudLightBlock * kCloudLightBlock * kCloudLightBlock;
groupshared float4 energy[kLightThreads];

[numthreads(kCloudLightBlock, kCloudLightBlock, kCloudLightBlock)]
void Main(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex, uint3 block : SV_GroupID)
{
    FrameData f = LoadFrame();
    float3 uvw = (float3(id) + 0.5f) / float3(kCloudLightSize, kCloudLightSize, kCloudLightSlices);
    float4 light = BakeLight(f.clouds, f.sky.sunDirection, uvw);
    RWTexture3D<unorm float4> volume = ResourceDescriptorHeap[g.target];
    volume[id] = light;

    // One 4 x 4 x 4 box average in the same dispatch. Only this level is needed for diffuse light.
    energy[lane] = light;
    GroupMemoryBarrierWithGroupSync();
    if (lane < 8u)
    {
        float4 sum = 0.0f;
        for (uint i = 0; i < kLightThreads; i += 8u)
        {
            sum += energy[lane + i];
        }
        energy[lane] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float4 total = 0.0f;
        for (uint j = 0; j < 8u; ++j)
        {
            total += energy[j];
        }
        RWTexture3D<unorm float4> bounce = ResourceDescriptorHeap[g.targetDepth];
        bounce[block] = total / float(kLightThreads);
    }
}
