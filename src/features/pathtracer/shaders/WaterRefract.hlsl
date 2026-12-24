// air-shader-target: cs_6_6
// PathTracer.WaterRefract (docs/architecture.md §8.37, pathtracer.waterRefract): with kFlagWaterRefract the water
// kernel ends a camera's path at its first vertex in clear water (a surface, or a point of the medium where the path
// scattered; Integrator.hlsli's WaterRefracts): x2 behind the camera's water surface, or x1 of a camera in water; it
// appends it after the reflection paths (WaterShared.h). Each is shaded here with the hybrid's world radiance cache,
// between its GI and its reflections (WaterHitShading.hlsli): the vertex's next event estimation through the water in
// straight lines, and the light beyond: x2's from its cell, which x2 trains, or a continuation where the cell does not
// know it yet; x1's from a continuation, which reads the cache where it ends (as the GI's rays do). Its light, times
// the path's weight, goes into the pixel's samples (in a frame of the hybrid's own also into the screen's light the
// reflections read), and the light beyond into the denoisers' signals by the lobe that reflects it (as the paths'
// signal vertex hands them over).
//   IndirectConstants: the cache's buffers; input0 the reflection paths' buffer (ByteAddressBuffer); light the
//   accumulation (RWTexture2D<float4>); output0 PathTracer.DirectLight (RWTexture2D<float4>: rgb / a the light in nits;
//   kInvalidIndex: none); diffuseSignal / specularSignal (RWTexture2D<float4>, kInvalidIndex: none).

#define AIR_PT_WATER 1
#include "IndirectCommon.hlsli"
#include "WaterHitShading.hlsli"
#include "WaterShared.h"

// The share of the vertices that train their cell (as many as the GI's hits at rate 1).
static const float kWaterTrainShare = 0.25f;

static const float kHalfMax = 65504.0f; // the largest finite half float

[numthreads(kWaterRefractGroupSize, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ByteAddressBuffer paths = ResourceDescriptorHeap[g.input0];
    if (id.x >= paths.Load(kWaterRefractCountOffset))
    {
        return;
    }
    FrameData f = LoadFrame();
    IndirectFrame q = LoadIndirectFrame();
    WaterRefraction r = paths.Load<WaterRefraction>(kWaterBranchesOffset + f.width * f.height * kWaterBranchSize +
                                                    id.x * kWaterRefractSize);
    uint2 pixel = uint2(r.pixel & 0x7FFFu, (r.pixel >> 16) & 0x3FFFu);
    bool first = (r.pixel & 0x40000000u) != 0u; // the camera's first vertex (the camera in water), else x2
    IntegratorParams params = MakeParams(f);
    params.waterCamera = kInvalidIndex; // (the paths start at their vertex in the water, not at the camera)
    // Behind a mirrored surface without a random choice: the pixel goes around the denoiser. The kernel left the whole
    // way to the vertex as its distance, for the footprint of its textures.
    bool steady = (r.pixel & 0x8000u) != 0u;
    params.sunCentre = steady;
    params.pixelSpread = steady ? FrameIntegratorParams(f).pixelSpread : 0.0f;
    uint seed = r.seed;
    float3 eye = f.camera.position.xyz;
    bool lightTree = (first ? 0u : 1u) < params.lightTreeBounces; // (as the kernel chose at that bounce)
    // A point of the medium (r.position), or a surface (the hit at r.position.x, the path's roughness r.position.y).
    bool scatters = (r.pixel & 0x80000000u) != 0u;
    HitInfo hit;
    hit.hit = !scatters;
    hit.t = r.position.x;
    hit.instance = r.instance;
    hit.primitive = r.primitive;
    hit.barycentrics = r.barycentrics;
    WaterVertexLight light = WaterVertexShade(params, q, eye, f.exposure, scatters, r.position, hit, r.direction,
                                              r.medium, r.position.y, lightTree, first, steady, kWaterTrainShare,
                                              seed);
    float3 sum = (light.direct + light.diffuse + light.specular) * r.weight;
    // The frame's firefly clamp, apart from the rest of the pixel's sample (as the reflection paths take it).
    float keep = FireflyKeep(f, sum);
    RWTexture2D<float4> accumulation = ResourceDescriptorHeap[g.light];
    accumulation[pixel] += float4(sum * keep, 0.0f);
    if (g.output0 != kInvalidIndex)
    {
        // Mode B: the screen's light (PathTracer.DirectLight, the mean of the pixel's samples times the exposure),
        // which the reflections read after this pass, so that their screen hits on the water take its light beyond.
        RWTexture2D<float4> surfaceLight = ResourceDescriptorHeap[g.output0];
        float4 shown = surfaceLight[pixel];
        float scale = keep * f.exposure / float(max(f.samplesPerPixel, 1u));
        surfaceLight[pixel] = float4(min(shown.rgb + sum * scale, kHalfMax), shown.a);
    }
    if (g.diffuseSignal != kInvalidIndex && !steady)
    {
        float scale = keep * f.exposure;
        float3 diffuse = light.diffuse;
        if ((f.flags & kFlagDirectSignals) != 0u)
        {
            diffuse += light.directDiffuse;
        }
        RWTexture2D<float4> diffuseSignal = ResourceDescriptorHeap[g.diffuseSignal];
        RWTexture2D<float4> specularSignal = ResourceDescriptorHeap[g.specularSignal];
        diffuseSignal[pixel] += float4(diffuse * r.weight * scale, 0.0f);
        specularSignal[pixel] += float4(light.specular * r.weight * scale, 0.0f);
    }
}
