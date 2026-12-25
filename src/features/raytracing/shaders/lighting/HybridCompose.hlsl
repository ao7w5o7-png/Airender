// Hybrid.DirectLight and Hybrid.Compose (docs/architecture.md §8.34): the hybrid's light into the
// frame's samples. HybridDirectLight (kHybridComposeSun) adds the sun's light (HybridSurfaces) times its denoised
// visibility: over the trace kernel's samples before ReSTIR's passes, the volumes' march and Frame.Resolve; in a
// frame of the hybrid's own after ReSTIR DI, when it also writes the first surface's direct light whole as a texture
// for the indirect light's passes, and (kHybridComposeAir) adds the air's light in front of the surfaces where the air
// is lit: the sun's part of the tables' light times the sun's visibility, the sky's part times the sky's, from
// HybridAirTemporal's cells around the pixel that hold its surface (bilinear weights). HybridCompose adds the indirect
// light's parts (HybridIndirect) in a frame of the hybrid's own, last, and their lobes to the denoiser's signals. The
// samples are sums over the frame's samples per pixel, so all of it counts that many times. Debug views 23 (the
// visibility the frame takes) and 24 (this frame's rays) replace the samples.

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "HybridShared.h"

[[vk::push_constant]] ConstantBuffer<HybridComposeConstants> g : register(b0);

AIR_CONST float kHalfMax = 65504.0f; // the largest finite half float

SamplerState gLinearClamp : register(s0);

float3 SkyTableLoad(uint texel)
{
    return float3(0.0f, 0.0f, 0.0f); // the sky's radiance is not read here
}

float4 AerialInscatterSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialInscatter];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

float4 AerialTransmittanceSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialTransmittance];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

#define AIR_SKY_AERIAL_PARTS 1
float4 AerialMultipleSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialMultiple];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

#include "air/renderer/shader/Camera.hlsli"
#include "air/renderer/shader/SkyLookup.hlsli"

// The relative difference of two view depths that still is the same surface's air (HybridAirTemporal's).
AIR_CONST float kAirDepthTolerance = 0.1f;

// The sun's and the sky's visibility of the air in front of the pixel's surface at view depth z: HybridAirTemporal's
// cells around the pixel (bilinear weights) that hold a surface at its depth; where none does, those that hold any;
// where none holds anything (a thin twig against the sky), the air is lit.
float2 AirVisibility(uint2 pixel, float z, uint2 size)
{
    Texture2D<float4> history = ResourceDescriptorHeap[g.airHistory];
    uint cell = g.airCell;
    uint2 cells = (size + cell - 1u) / cell;
    float2 at = (float2(pixel) + 0.5f - (float(cell / 2u) + 0.5f)) / float(cell);
    int2 base = int2(floor(at));
    float2 t = at - float2(base);
    float3 same = float3(0.0f, 0.0f, 0.0f); // visibility times weight, weight
    float3 near = float3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < 4u; ++i)
    {
        int2 tap = clamp(base + int2(i & 1u, i >> 1u), int2(0, 0), int2(cells) - 1);
        float4 h = history[uint2(tap)];
        if (!(h.z > 0.0f))
        {
            continue;
        }
        float w = ((i & 1u) != 0u ? t.x : 1.0f - t.x) * ((i >> 1u) != 0u ? t.y : 1.0f - t.y) + 1e-3f;
        near += float3(h.xy * w, w);
        if (abs(h.w - z) <= kAirDepthTolerance * max(h.w, z))
        {
            same += float3(h.xy * w, w);
        }
    }
    if (same.z > 0.0f)
    {
        return same.xy / same.z;
    }
    return near.z > 0.0f ? near.xy / near.z : float2(1.0f, 1.0f);
}

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    RWTexture2D<float4> frame = ResourceDescriptorHeap[g.frame];
    float spp = float(f.samplesPerPixel);
    float4 samples = frame[pixel];
    float3 light = float3(0.0f, 0.0f, 0.0f);
    if ((g.flags & kHybridComposeSun) != 0u)
    {
        Texture2D<float> visibilityTexture = ResourceDescriptorHeap[g.visibility];
        Texture2D<float4> sunLight = ResourceDescriptorHeap[g.sunLight];
        float visibility = saturate(visibilityTexture[pixel]);
        float4 sun = sunLight[pixel];
        light = sun.rgb * visibility;
        if ((g.flags & kHybridComposeAir) != 0u)
        {
            // The air in front (HybridSurfaces left it out): its share (sunLight's w: what the clouds in front let
            // through) of the tables' light, each part times where it is lit.
            float3 air = float3(0.0f, 0.0f, 0.0f);
            Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
            float z = depth[pixel];
            if (sun.w > 0.0f && z < kHybridSkyDepth)
            {
                float2 size = float2(f.width, f.height);
                float3 direction = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, size);
                float distance = z / max(dot(direction, f.camera.forward.xyz), 1e-6f);
                AerialParts parts = AerialPerspectiveParts(f.sky, direction, distance);
                float2 lit = AirVisibility(pixel, z, uint2(f.width, f.height));
                air = (parts.sun * lit.x + parts.sky * lit.y) * sun.w;
            }
            light += air;
            if (g.airLight != kInvalidIndex)
            {
                // a 0: the water kernel's pixel, whose air its readers take from the tables
                RWTexture2D<float4> airLight = ResourceDescriptorHeap[g.airLight];
                airLight[pixel] = sun.w >= 0.0f ? float4(min(air * f.exposure, kHalfMax), 1.0f) : 0.0f;
            }
        }
        if (g.direct != kInvalidIndex)
        {
            RWTexture2D<float4> direct = ResourceDescriptorHeap[g.direct];
            direct[pixel] = float4(min((samples.rgb / spp + light) * f.exposure, kHalfMax), f.exposure);
        }
        if (f.debugView == kDebugHybridVisibility || f.debugView == kDebugHybridRays)
        {
            float shown = visibility;
            if (f.debugView == kDebugHybridRays)
            {
                Texture2D<float2> rays = ResourceDescriptorHeap[g.rays];
                bool own = g.rate != 2u || all(pixel % 2u == HybridRateOffset(f.frameIndex));
                float ray = rays[g.rate == 2u ? pixel / 2u : pixel].x;
                shown = own ? max(ray, 0.0f) : 0.0f;
            }
            frame[pixel] = float4(float3(shown, shown, shown) * spp, samples.a);
            return;
        }
    }
    if (g.directIn != kInvalidIndex)
    {
        Texture2D<float4> directIn = ResourceDescriptorHeap[g.directIn];
        float4 d = directIn[pixel];
        frame[pixel] = float4(d.a > 0.0f ? d.rgb / d.a * spp : float3(0.0f, 0.0f, 0.0f), samples.a);
        return;
    }
    // The parts are exposed (HybridIndirect); a pixel without a ray (a 0: the sky, water, whose signals the paths
    // wrote) keeps its signal's ray length.
    if (g.indirectDiffuse != kInvalidIndex)
    {
        Texture2D<float4> part = ResourceDescriptorHeap[g.indirectDiffuse];
        float4 diffuse = part[pixel];
        light += diffuse.rgb / max(f.exposure, 1e-30f);
        if ((g.flags & kHybridComposeSignals) != 0u)
        {
            RWTexture2D<float4> signal = ResourceDescriptorHeap[g.diffuseSignal];
            float4 s = signal[pixel];
            signal[pixel] = float4(s.rgb + diffuse.rgb, diffuse.a > 0.0f ? diffuse.a : s.a);
        }
    }
    if (g.indirectSpecular != kInvalidIndex)
    {
        Texture2D<float4> part = ResourceDescriptorHeap[g.indirectSpecular];
        float4 specular = part[pixel];
        light += specular.rgb / max(f.exposure, 1e-30f);
        if ((g.flags & kHybridComposeSignals) != 0u)
        {
            RWTexture2D<float4> signal = ResourceDescriptorHeap[g.specularSignal];
            float4 s = signal[pixel];
            signal[pixel] = float4(s.rgb + specular.rgb, specular.a > 0.0f ? specular.a : s.a);
        }
    }
    frame[pixel] = float4(samples.rgb + light * spp, samples.a);
}
