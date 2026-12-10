// Shared by the hybrid's indirect passes (HybridIndirectShared.h, docs/architecture.md §8.35): their push constants,
// the integrator with inline ray queries and each pixel's first surface rebuilt from the kernel's PrimaryHit exactly
// as ReSTIR rebuilds it (ReSTIRCommon.hlsli's Receiver, compiled with these constants), the world radiance cache and
// the hit shading.
#ifndef AIR_PT_INDIRECT_COMMON_HLSLI
#define AIR_PT_INDIRECT_COMMON_HLSLI

#include "air/renderer/shader/SceneShared.h"
#include "HybridIndirectShared.h"
#include "PathTracerShared.h"
#include "ReSTIRShared.h"

// A pass with push constants of its own declares them first, the shared ones by IndirectConstants' names
// (IndirectReuseConstants), and defines AIR_PT_INDIRECT_CONSTANTS_DECLARED.
#ifndef AIR_PT_INDIRECT_CONSTANTS_DECLARED
[[vk::push_constant]] ConstantBuffer<IndirectConstants> g : register(b0);
#endif
#define AIR_PT_RESTIR_CONSTANTS_DECLARED 1
// The GI's ray flags (kIndirectTwoState, kIndirectTwoStateShadows), which the GI and Continue passes set (0 in the
// others): the queries over the scene take them (SceneAccess.hlsli's AIR_PT_RAY_FLAGS, AIR_PT_SHADOW_RAY_FLAGS).
static uint gIndirectRayFlags = 0u;
static uint gIndirectShadowFlags = 0u;
#define AIR_PT_RAY_FLAGS gIndirectRayFlags
#define AIR_PT_SHADOW_RAY_FLAGS gIndirectShadowFlags

// Sets the GI's ray flags from IndirectFrame::flags.
void SetIndirectRayFlags(uint flags)
{
    gIndirectRayFlags = (flags & kIndirectTwoState) != 0u ? kRayFlagForceTwoState : 0u;
    gIndirectShadowFlags = (flags & kIndirectTwoStateShadows) != 0u ? kRayFlagForceTwoState : 0u;
}
#include "ReSTIRCommon.hlsli"

#include "HitShading.hlsli"
#include "IndirectPixels.hlsli"

// Independent random streams of the passes (StreamSeed).
static const uint kStreamGi = 0x48474931u;
static const uint kStreamReflect = 0x48524631u;
static const uint kStreamUpsample = 0x48555031u;
static const uint kStreamContinue = 0x48434E31u;
static const uint kStreamReflectContinue = 0x48524331u;
static const uint kStreamLight = 0x484C5331u;
static const uint kStreamReuse = 0x48525531u;

IndirectFrame LoadIndirectFrame()
{
    ByteAddressBuffer buffer = ResourceDescriptorHeap[g.indirectData];
    return buffer.Load<IndirectFrame>(g.indirectOffset);
}

// A lobe's light over its albedo (0 without the lobe), as the kernel's views of the GI's lobes divide it.
float3 IndirectDemodulate(float3 light, float3 albedo)
{
    return select(albedo > 1e-3f, light / max(albedo, 1e-3f), float3(0.0f, 0.0f, 0.0f));
}

// Scales a sample's indirect light down to the frame's firefly clamp (exposed luminance), as the kernel clamps its
// paths' indirect light in real time (FrameData::fireflyClamp, 0: off).
float FireflyKeep(FrameData f, float3 light)
{
    float luminance = Luminance(light) * f.exposure;
    return f.fireflyClamp > 0.0f && luminance > f.fireflyClamp ? f.fireflyClamp / luminance : 1.0f;
}

// What lets a pixel's first surface at `distance` along its camera ray through to the camera: the air, and the
// real-time clouds' layer where the surface lies behind its front (kFlagCloudMaps), as the kernel scales its samples
// (AddCloudLayer).
float3 InFront(FrameData f, uint2 pixel, float distance)
{
    float2 size = float2(f.width, f.height);
    float2 pixelPos = float2(pixel) + 0.5f + f.jitter;
    float3 direction = CameraRayDirection(f.camera, pixelPos, size);
    float3 through = AerialPerspective(f.sky, direction, distance).transmittance;
    if ((f.flags & kFlagCloudMaps) != 0u)
    {
        float2 uv = pixelPos / size;
        Texture2D<float4> layer = ResourceDescriptorHeap[f.cloudLayer];
        Texture2D<float> front = ResourceDescriptorHeap[f.cloudDepth];
        through *= distance > front.SampleLevel(gLinearClamp, uv, 0.0f) ? layer.SampleLevel(gLinearClamp, uv, 0.0f).a
                                                                         : 1.0f;
    }
    return through;
}

// --- The emitters in the specular lobe (mode B without ReSTIR DI, kIndirectEmitterMis) -------------------------------
// A pixel's light sample (IndirectLight.hlsl) and its reflection ray (IndirectReflect.hlsl) both find the emitters its
// specular lobe reflects; the power heuristic shares them. The diffuse lobe's are the light sample's alone (the GI's
// rays leave the emitters out).

static const float kMirrorRoughness = 0.05f; // perceptual: smoother, the reflection ray takes the mirror direction

// How a pixel's reflection ray is drawn: none where its first surface is at least IndirectFrame::maxRoughness rough
// (the GI's ray carries its specular light) or has no specular lobe, the mirror direction below kMirrorRoughness, else
// from the GGX lobe's visible normals (SampleGgxVndf).
static const uint kReflectionNone = 0u;
static const uint kReflectionMirror = 1u;
static const uint kReflectionLobe = 2u;

uint ReflectionKind(Receiver r, IndirectFrame q, float3 specularAlbedo)
{
    float roughness = r.bsdf.material.roughness;
    return roughness >= q.maxRoughness || !any(specularAlbedo > 1e-3f) ? kReflectionNone
           : roughness < kMirrorRoughness                               ? kReflectionMirror
                                                                        : kReflectionLobe;
}

// The weight of a light sample's specular part in direction wiLocal, of density lightPdf (per unit solid angle),
// against the pixel's reflection ray: the power heuristic against the ray's density there, 0 for a mirror (its ray
// finds the emitter whole), 1 where no ray goes.
float LightSampleSpecularWeight(Receiver r, uint kind, float3 wiLocal, float lightPdf)
{
    if (kind == kReflectionNone || wiLocal.z <= 0.0f)
    {
        return 1.0f;
    }
    if (kind == kReflectionMirror)
    {
        return 0.0f;
    }
    return PowerHeuristic(lightPdf, GgxVndfReflectionPdf(r.bsdf.wo, normalize(r.bsdf.wo + wiLocal), r.bsdf.alpha));
}

// The density per unit solid angle of the pixel's light sample choosing the point of emitter `lightIndex` that a ray
// from the receiver's origin meets at `distance`, with cosine `lightCos` there (the light tree's choice from the
// receiver's position and shading normal, as IndirectLight.hlsl draws it, or the alias table's).
float LightSamplePdf(IntegratorParams params, Receiver r, uint lightIndex, float distance, float lightCos)
{
    LightTriangle light = LoadLight(lightIndex);
    float pmf = params.lightTreeBounces > 0u ? LightTreePmf(lightIndex, r.position, r.frame.n) : light.probability;
    return lightCos > 0.0f ? LightPdf(pmf, light.area, distance, lightCos) : 0.0f;
}

// LightSampleSpecularWeight's twin: the weight of the emitter `lightIndex` that the pixel's reflection ray (of kind
// kReflectionMirror or kReflectionLobe, density rayPdf) meets at `distance` with cosine `lightCos` there, against the
// light sample: the power heuristic, whole for a mirror (the light sample leaves it to the ray).
float ReflectionEmitterWeight(IntegratorParams params, Receiver r, uint kind, float rayPdf, uint lightIndex,
                              float distance, float lightCos)
{
    if (kind == kReflectionMirror)
    {
        return 1.0f;
    }
    return PowerHeuristic(rayPdf, LightSamplePdf(params, r, lightIndex, distance, lightCos));
}

// --- The GI's continuations (kIndirectDefer, IndirectContinuation) -------------------------------------------------

// A unit vector in 32 bits: octahedral (Cigolle et al. 2014), 16 bits a coordinate.
uint IndirectPackUnit(float3 n)
{
    float2 o = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0f)
    {
        o = (1.0f - abs(o.yx)) * select(o >= 0.0f, 1.0f, -1.0f);
    }
    uint2 u = uint2(round(saturate(o * 0.5f + 0.5f) * 65535.0f));
    return u.x | (u.y << 16);
}

float3 IndirectUnpackUnit(uint packed)
{
    float2 o = float2(float(packed & 0xFFFFu), float(packed >> 16)) * (2.0f / 65535.0f) - 1.0f;
    float3 n = float3(o, 1.0f - abs(o.x) - abs(o.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0f, -t, t);
    return normalize(n);
}

// A continuation's factors as half floats, and its kContinue* flags.
void IndirectPackFactors(inout IndirectContinuation c, float3 diffuse, float3 specular, float3 luminance, uint flags)
{
    c.diffuseXY = f32tof16(diffuse.x) | (f32tof16(diffuse.y) << 16);
    c.diffuseZSpecularX = f32tof16(diffuse.z) | (f32tof16(specular.x) << 16);
    c.specularYZ = f32tof16(specular.y) | (f32tof16(specular.z) << 16);
    c.luminanceXY = f32tof16(luminance.x) | (f32tof16(luminance.y) << 16);
    c.luminanceZFlags = f32tof16(luminance.z) | (flags << 16);
}

// What a continuation adds to its traced texel's light (queued: IndirectContinue.hlsl; the GI itself past the queue's
// capacity and with indirectDefer=0; the reflections at their pass's end), exposed as its pass writes the texel's:
// traced from its hit, its samples added to the cell it trains, its light through its factors with a firefly clamp of
// its own. The cosine's density is the traced direction's (its weight against next event estimation); its seed the
// texel's `stream` (kStreamContinue: the GI's continuations, kStreamReflectContinue: the reflections'). For a
// sample (AIR_PT_INDIRECT_SAMPLES) the first factor is the hit's BSDF in the continuation's direction and the
// luminance zero: `diffuse` is the light the hit sends towards the pixel's surface, unclamped.
void ContinuationLight(FrameData f, IndirectFrame q, IntegratorParams params, IndirectContinuation c, uint stream,
                       out float3 diffuse, out float3 specular)
{
    diffuse = float3(0.0f, 0.0f, 0.0f);
    specular = float3(0.0f, 0.0f, 0.0f);
    uint2 texel = uint2(c.texel & 0xFFFFu, c.texel >> 16);
    uint seed = StreamSeed(texel, f.frameIndex, stream);
    float3 direction = IndirectUnpackUnit(c.direction);
    float3 ng = IndirectUnpackUnit(c.geometricNormal);
    float pdf = dot(direction, c.normal) * kInvPi;
    if (!(pdf > 0.0f && dot(direction, ng) > 0.0f)) // rounded below the surface: no light, as ShadeHit has it
    {
        if (c.slot != kInvalidIndex)
        {
            CacheAddSample(q, c.slot, kCacheBeyond, float3(0.0f, 0.0f, 0.0f), f.exposure, seed);
        }
        return;
    }
    float weighed = pdf * c.continued;
    HitContinuation h = TraceContinuation(params, q, f.camera.position.xyz, OffsetRayOrigin(c.position, ng),
                                          direction, weighed, c.position, c.normal, seed);
    if (c.slot != kInvalidIndex && CacheAddSample(q, c.slot, kCacheBeyond, h.beyond, f.exposure, seed) &&
        any(h.emitted > 0.0f))
    {
        CacheAddLight(c.slot, kCacheEmitted, h.emitted, f.exposure, seed);
    }
    // The emitters and the sun it reached, as often as a hit continues; the light beyond where the cell does not give
    // it.
    float3 light = h.emitted / weighed;
    if (((c.luminanceZFlags >> 16) & kContinueBeyond) != 0u)
    {
        light += h.beyond / pdf;
    }
    float3 d = float3(f16tof32(c.diffuseXY), f16tof32(c.diffuseXY >> 16), f16tof32(c.diffuseZSpecularX));
    float3 s = float3(f16tof32(c.diffuseZSpecularX >> 16), f16tof32(c.specularYZ), f16tof32(c.specularYZ >> 16));
    float3 l = float3(f16tof32(c.luminanceXY), f16tof32(c.luminanceXY >> 16), f16tof32(c.luminanceZFlags));
    if (any(d + s > 0.0f) && any(light > 0.0f))
    {
        float luminance = dot(l, light) * f.exposure;
        float keep = f.fireflyClamp > 0.0f && luminance > f.fireflyClamp ? f.fireflyClamp / luminance : 1.0f;
        float3 scaled = light * (keep * f.exposure);
        diffuse = d * scaled;
        specular = s * scaled;
    }
}

// --- Sample reuse (IndirectReservoir) ----------------------------------------------------------------------------

// A reservoir unpacked: its sample (x2, its normal, the exposed light it sends towards the surfaces that see it), W per
// unit area at x2, its confidence M and kReservoir* flags.
struct IndirectSample
{
    float3 position;
    float W;
    float3 normal;
    float3 radiance;
    uint M;
    uint flags;
};

IndirectSample EmptyIndirectSample(uint confidence)
{
    IndirectSample s = (IndirectSample)0;
    s.normal = float3(0.0f, 0.0f, 1.0f);
    s.M = confidence;
    return s;
}

IndirectSample UnpackIndirectSample(IndirectReservoir r)
{
    IndirectSample s;
    s.position = r.position;
    s.W = r.weight;
    s.normal = IndirectUnpackUnit(r.normal);
    s.radiance = float3(f16tof32(r.radianceRG), f16tof32(r.radianceRG >> 16), f16tof32(r.radianceB));
    s.M = (r.radianceB >> kReservoirConfidenceShift) & kReservoirMaxConfidence;
    s.flags = r.radianceB & (kReservoirFixed | kReservoirSky);
    return s;
}

// Light as half floats: a sum past their range stays finite.
uint2 IndirectPackRadiance(float3 radiance)
{
    float3 c = clamp(radiance, 0.0f, 65504.0f);
    return uint2(f32tof16(c.r) | (f32tof16(c.g) << 16), f32tof16(c.b));
}

IndirectReservoir PackIndirectSample(IndirectSample s, uint receiver)
{
    IndirectReservoir r;
    r.position = s.position;
    r.weight = s.W;
    r.normal = IndirectPackUnit(s.normal);
    uint2 radiance = IndirectPackRadiance(s.radiance);
    r.radianceRG = radiance.x;
    r.radianceB = radiance.y | (min(s.M, kReservoirMaxConfidence) << kReservoirConfidenceShift) | s.flags;
    r.receiver = receiver;
    return r;
}

// A pixel's first surface as its reservoir keeps it for the next frame (IndirectReservoir::receiver): its distance from
// the eye (a half float), whether its GI drew from its whole BSDF (the half's sign bit: which target its samples have)
// and its shading normal; 0: none.
uint IndirectPackReceiver(float distance, bool wholeBsdf, float3 n)
{
    float2 o = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0f)
    {
        o = (1.0f - abs(o.yx)) * select(o >= 0.0f, 1.0f, -1.0f);
    }
    uint2 u = uint2(round(saturate(o * 0.5f + 0.5f) * 255.0f));
    return f32tof16(clamp(distance, 1e-3f, 65504.0f)) | (wholeBsdf ? 0x8000u : 0u) | (u.x << 16) | (u.y << 24);
}

float IndirectReceiverDistance(uint packed)
{
    return f16tof32(packed & 0x7FFFu);
}

bool IndirectReceiverWholeBsdf(uint packed)
{
    return (packed & 0x8000u) != 0u;
}

float3 IndirectReceiverNormal(uint packed)
{
    float2 o = float2(float((packed >> 16) & 0xFFu), float(packed >> 24)) * (2.0f / 255.0f) - 1.0f;
    float3 n = float3(o, 1.0f - abs(o.x) - abs(o.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0f, -t, t);
    return normalize(n);
}

#endif
