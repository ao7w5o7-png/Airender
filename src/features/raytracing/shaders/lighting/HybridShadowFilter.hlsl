// Hybrid.ShadowFilter (docs/architecture.md §8.34): the sun's visibility filtered over the surface around
// each pixel, as far as its penumbra reaches. A blocker at distance d casts a penumbra d tan(theta) wide on each side
// of the shadow's edge (theta the disc's angular radius), stretched by 1 / cos to the sun on the receiver: the radius
// is a share of it (`strength`), in pixels at the pixel's depth, so a contact shadow stays sharp and a branch's shadow
// on the ground far below it smooth. A history of many frames is converged: the radius shrinks with it, so a still
// image keeps its penumbrae' widths. Taps on a Vogel disc turned per pixel and frame; weights by the tap's distance
// from the pixel's plane, its geometric normal, and how far its visibility is from the pixel's in the deviations of
// the pixel's history: noise is averaged, a thin shadow (a rod's, a twig's) is not spread into the light around it,
// whose pixels the filter leaves alone (settled). Pass 0 writes the visibility and the radius, pass 1 filters again at
// half the radius with other taps and writes the visibility the frame takes.

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "HybridShared.h"
#include "air/renderer/shader/Camera.hlsli"
#include "air/renderer/shader/RasterShadows.hlsli" // InterleavedGradientNoise, VogelDisc

[[vk::push_constant]] ConstantBuffer<HybridFilterConstants> g : register(b0);

// A tap is on the pixel's surface while its distance from the pixel's plane stays within this share of its distance
// from the pixel (about 6 degrees), plus a little per metre of depth.
AIR_CONST float kPlaneSlope = 0.1f;
AIR_CONST float kPlaneDepth = 0.002f;
AIR_CONST float kNormalPower = 8.0f;
// A tap this many of the pixel's deviations away from its visibility keeps exp(-1/2) of its weight.
AIR_CONST float kRangeDeviations = 2.0f;
// The least deviation a pixel's visibility is taken to have (its history's rays agreed, or are few).
AIR_CONST float kLeastDeviation = 0.02f;

float3 ViewPoint(FrameData f, uint2 pixel, float depth)
{
    float3 direction = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, float2(f.width, f.height));
    return direction * (depth / dot(direction, f.camera.forward.xyz));
}

// The input's visibility (x, < 0: none) and pass 0's radius (y) at a pixel.
float2 Input(uint2 pixel)
{
    if (g.pass == 0u)
    {
        Texture2D<float4> history = ResourceDescriptorHeap[g.input];
        return float2(history[pixel].x, 0.0f);
    }
    Texture2D<float2> input = ResourceDescriptorHeap[g.input];
    return input[pixel];
}

void Output(uint2 pixel, float visibility, float radius)
{
    if (g.pass == 0u)
    {
        RWTexture2D<float2> output = ResourceDescriptorHeap[g.output];
        output[pixel] = float2(visibility, radius);
    }
    else
    {
        RWTexture2D<float> output = ResourceDescriptorHeap[g.output];
        output[pixel] = visibility;
    }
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
    Texture2D<float> depthTexture = ResourceDescriptorHeap[g.depth];
    Texture2D<float2> normalTexture = ResourceDescriptorHeap[g.normal];
    float2 centre = Input(pixel);
    float depth = depthTexture[pixel];
    if (centre.x < 0.0f || !(depth < kHybridSkyDepth))
    {
        Output(pixel, g.pass == 0u ? -1.0f : 0.0f, 0.0f); // pass 1 leaves it out of its taps
        return;
    }
    float3 normal = HybridOctDecode(normalTexture[pixel]);
    Texture2D<float4> history = ResourceDescriptorHeap[g.history];
    float4 h = history[pixel];
    // The deviation of the visibility's estimate: its rays' spread over the rays in the history.
    float deviation = max(sqrt(max(h.y - h.x * h.x, 0.0f) / max(h.w, 1.0f)), kLeastDeviation);
    float range = -0.5f / (kRangeDeviations * kRangeDeviations * deviation * deviation);
    float radius;
    if (g.pass == 0u)
    {
        float cosSun = max(dot(normal, f.sky.sunDirection), 0.25f);
        float penumbra = h.z * g.sunTanRadius / cosSun; // metres on the receiver, each side of the edge
        float converged = lerp(1.0f, 0.35f, saturate((h.w - 1.0f) / 15.0f));
        radius = min(g.strength * converged * penumbra * g.pixelScale / depth, kHybridMaxFilterRadius);
        // Wholly lit or in shadow over a history of a few rays: nothing to filter.
        bool settled = h.w >= 4.0f && (h.x <= 0.0f || h.x >= 1.0f) && h.y - h.x * h.x <= 1e-3f;
        radius = settled ? 0.0f : radius;
    }
    else
    {
        radius = 0.5f * centre.y;
    }
    if (!(radius >= 0.5f))
    {
        Output(pixel, centre.x, radius);
        return;
    }
    float3 position = ViewPoint(f, pixel, depth);
    float angle = 6.28318531f * InterleavedGradientNoise(pixel + uint2(g.pass * 7u, g.pass * 13u), f.frameIndex);
    float sum = centre.x;
    float weights = 1.0f;
    for (uint i = 0u; i < g.taps; ++i)
    {
        float2 disc = VogelDisc(i, g.taps, angle);
        float2 offset = radius * disc;
        int2 q = int2(floor(float2(pixel) + 0.5f + offset));
        if (any(q < 0) || q.x >= int(f.width) || q.y >= int(f.height) || all(q == int2(pixel)))
        {
            continue;
        }
        float2 tap = Input(uint2(q));
        float d = depthTexture[uint2(q)];
        if (tap.x < 0.0f || !(d < kHybridSkyDepth))
        {
            continue;
        }
        float3 apart = ViewPoint(f, uint2(q), d) - position;
        if (abs(dot(normal, apart)) > kPlaneSlope * length(apart) + kPlaneDepth * depth)
        {
            continue;
        }
        float w = pow(saturate(dot(HybridOctDecode(normalTexture[uint2(q)]), normal)), kNormalPower);
        w *= exp(-2.0f * dot(disc, disc) + range * (tap.x - centre.x) * (tap.x - centre.x));
        sum += tap.x * w;
        weights += w;
    }
    Output(pixel, saturate(sum / weights), radius);
}
