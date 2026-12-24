// air-shader-target: cs_6_6
// PathTracer.Indirect.ReflectWater (docs/architecture.md §8.37, pathtracer.waterMirror): the mirror image in plain
// water (kWaterMirrorPlain: an opaque material with ripples, as a pond over a dark base), without a random choice, for
// a frame whose denoiser leaves it alone. One ray off the ripples the pixel resolves, turned by the pixel's share of
// the slopes it averages away (MirrorImage). What the ray meets is lit by the sun's centre and the world radiance
// cache's cells around it (SteadyShading.hlsli), the sky with the sun in it as the open sea shows them (OceanSky).
// IndirectReflect.hlsl leaves these pixels out, and their direct light keeps its diffuse part alone
// (HybridSurfaces.hlsli): the light goes to the frame's samples (WaterMirrorFilter.hlsl), through what lies in front,
// and none to the specular signal. One thread per pixel.
//   IndirectConstants: primaryHits, output0 / output1 the image and its lobes (RWTexture2D<float4>,
//   RWTexture2D<uint4>: WaterMirrorFilterConstants); the cache's buffers.

#define AIR_PT_WATER 1
#include "IndirectCommon.hlsli"
#include "SteadyShading.hlsli"

static const float kPlainWaterIor = 1.33f;

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    FrameData f = LoadFrame();
    IndirectFrame q = LoadIndirectFrame();
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    RWTexture2D<float4> image = ResourceDescriptorHeap[g.output0];
    PrimaryHit h = LoadPrimaryHit(g.primaryHits, pixel.y * f.width + pixel.x);
    if (h.instance == kInvalidIndex || (h.flags & kPrimaryHitWater) == 0u)
    {
        image[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    // The surface again, its normal unrounded (the stored one's steps show in a mirror).
    IntegratorParams params = FrameIntegratorParams(f);
    float3 view = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, float2(f.width, f.height));
    HitInfo hit;
    hit.hit = true;
    hit.t = h.distance;
    hit.instance = h.instance;
    hit.primitive = h.primitive;
    hit.barycentrics = h.barycentrics;
    Surface s = LoadSurface(hit, view, params, kSurfaceDetail);
    float3 ng = s.geometricNormal;
    float3 n = dot(s.shadingNormal, view) < 0.0f ? s.shadingNormal : ng;
    float3 diffuseAlbedo;
    float3 specularAlbedo;
    GuideAlbedos(s.material, saturate(-dot(n, view)), diffuseAlbedo, specularAlbedo);
    // Off the facets of the averaged ripples the eye sees, as water bodies' (Integrator.hlsli).
    float variance = min(0.04f, s.mirrorVariance);
    n = WaterLeaningNormal(n, -view, WaterFacets(saturate(-dot(n, view)), variance, kPlainWaterIor).y);
    float3 direction = reflect(view, n);
    direction = normalize(direction + max(0.0f, 0.001f - dot(direction, ng)) * ng); // not into its own triangle
    float3 origin = OffsetRayOrigin(s.position, ng);
    // Reflection doubles a small turn of the facet: the slopes' variance over both axes, half to each.
    float spread = min(0.19f, sqrt(2.0f * variance));
    uint seed = StreamSeed(pixel, f.frameIndex, kStreamReflect);
    image[pixel] = MirrorImage(f, q, params, pixel, origin, direction, h.distance, spread, ng, seed);
    RWTexture2D<uint4> lobes = ResourceDescriptorHeap[g.output1];
    lobes[pixel] = PackMirrorLobe(direction, spread, specularAlbedo * InFront(f, pixel, h.distance));
}
