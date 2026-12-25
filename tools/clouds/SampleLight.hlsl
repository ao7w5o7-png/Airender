// Offline training records. Compile this as CloudReconstruct in an isolated
// shader directory. Each group of six opaque sky pixels carries one record.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/CloudMarchShared.h"

[[vk::push_constant]] ConstantBuffer<CloudMarchConstants> g : register(b0);

#include "atmosphere/CloudMarch.hlsli"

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
    float detail = Rand(seed);
    float baseDensity;
    float density = CumulusDensity(c, p, float3(1.0f, detail, Rand(seed)), baseDensity);
    float3 record = 0.0f;
    if (density > 0.0f)
    {
        uv = CloudColumn(c, p);
        float reach = 10.0f * c.sliceHeight;
        float3 end = p + sun * reach;
        float endHeight = (CloudAltitude(end) - c.bottom) / (c.top - c.bottom);
        Texture3D<float4> light = ResourceDescriptorHeap[g.lightVolume];
        Texture3D<float4> bounce = ResourceDescriptorHeap[g.lightBounce];
        float4 a = light.SampleLevel(gLinearWrap, CloudLightCoord(uv, h, kCloudLightSlices), 0.0f);
        float4 b = light.SampleLevel(gLinearWrap, CloudLightCoord(CloudColumn(c, end), endHeight, kCloudLightSlices), 0.0f);
        if (endHeight >= 1.0f)
        {
            b = float4(1, 1, 0, 1);
        }
        const float slices = float(kCloudLightSlices / kCloudLightBlock);
        float4 n = bounce.SampleLevel(gLinearWrap, CloudLightCoord(uv, h, slices), 0.0f);
        float step = 0.64f * float(kCloudLightBlock) / float(kCloudLightSize);
        float hi = CloudLightCoord(uv, h + 0.86f / slices, slices).z;
        float lo = CloudLightCoord(uv, h - 0.42f / slices, slices).z;
        float wide = bounce.SampleLevel(gLinearWrap, float3(uv + float2(step, step), hi), 0.0f).b +
                     bounce.SampleLevel(gLinearWrap, float3(uv - float2(step, step), hi), 0.0f).b +
                     bounce.SampleLevel(gLinearWrap, float3(uv + float2(step, -step), lo), 0.0f).b +
                     bounce.SampleLevel(gLinearWrap, float3(uv - float2(step, -step), lo), 0.0f).b;
        float tau = CumulusSunDepth(c, p, density, sun, 8u, 0.5f);
        // The centre of interval four in the quadratic eight-step teacher.
        float probe = CumulusMeanDensity(c, p + sun * (reach * (20.5f / 64.0f)));
        float farDepth = (rcp(max(b.r, 0.04f)) - 1.0f) / 0.24f;
        float mass = saturate((tau - farDepth) / (c.extinction * reach));
        uint field = id.x % 6u;
        record = field == 0u ? a.rgb :
                 field == 1u ? float3(a.a, density, baseDensity) :
                 field == 2u ? float3(b.r, probe, b.b) :
                 field == 3u ? float3(h, n.rg) :
                 field == 4u ? float3(n.ba, sun.y) :
                               float3(mass, wide * 0.25f, reach * c.extinction);
    }
    RWTexture2D<float4> layer = ResourceDescriptorHeap[g.target];
    RWTexture2D<float> depth = ResourceDescriptorHeap[g.targetDepth];
    layer[id.xy] = float4(record / f.exposure, 0.0f);
    depth[id.xy] = 1.0f;
}
