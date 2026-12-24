// The hybrid's reflections (HybridIndirectShared.h, docs/architecture.md §8.35): the specular light of every pixel.
// A surface smoother than IndirectFrame::maxRoughness draws a direction from its GGX lobe's visible normals (the
// kernel's SampleGgxVndf; the mirror direction below kMirrorRoughness, without noise). Smoother than screenRoughness,
// it is first marched over this frame's depth on screen (ScreenMarch.hlsli): a hit on a surface's front takes the
// light this frame shows there (its direct light without the air in front and without the surface's emission, plus
// the GI's diffuse light), faded towards the image's border into a traced ray's. Where the screen has no answer (the
// ray leaves the image, goes behind something or meets a back face) or the surface is rougher, a ray traced in the
// scene, its hit shaded by the hit shading (HitShading.hlsli). The light times the lobe's weight (the kernel's BSDF:
// fCos less its diffuse part, over the density) divided by the specular albedo is the pixel's estimate of what the
// kernel's view 17 shows. Rougher surfaces take the specular light their GI ray carried (drawn from the whole BSDF),
// or with kIndirectRoughCache the cache's light at the surface. One thread per pixel.
// The emitters a ray reaches (their light is the first surface's direct light) count only with kIndirectEmitterMis
// (mode B without ReSTIR DI): weighed against the pixel's light sample (IndirectLight.hlsl) by the power heuristic,
// whole for a mirror (IndirectCommon.hlsli's ReflectionEmitterWeight, beside the light sample's own weight,
// LightSampleSpecularWeight). Its rays are traced, never marched: the screen cannot tell an emitter the ray meets (the
// march's thickness let rays that pass a small bright emitter take its light, and veach_mis' smooth plates drew streaks
// below each light; its steps passed over many_lights' small lights, whose reflections then lacked their share). Not
// clamped as fireflies (direct light, as the kernel's) and kept out of the signals: added to the frame's samples
// through the air in front, times the sample count. Plain water shown as a mirror is IndirectReflectWater.hlsl's.
//   IndirectConstants: primaryHits, viewDepth, normalRoughness, diffuseAlbedo, emission, light (Texture2D<float4>, the
//   surfaces' direct light, rgb / a its mean in nits: mode A's frame samples, summed in rgb with their count in a, or
//   mode B's PathTracer.DirectLight, exposed with the exposure in a), input0 / input1 the GI's diffuse / specular light
//   at the render size (exposed, demodulated);
//   output0 the specular light / specular albedo (RWTexture2D<float4>: exposed, a the ray's length, 0: none; view
//   kIndirectViewSources: rgb where it came from), output1 with kIndirectEmitterMis the frame's samples
//   (RWTexture2D<float4>); the cache's buffers.

#include "IndirectCommon.hlsli"
#include "air/renderer/shader/ScreenMarch.hlsli"

static const float kEdgeFade = 0.05f;        // of the image's height: screen hits fade into traced rays towards it

// The light a pixel's surface reflects this frame, without the air in front of it and its own emission: its direct
// light (the surface light's mean less those: the air's light the frame took, where the air is lit, from g.airLight,
// else the tables'), plus the GI's diffuse light.
float3 ShownLight(FrameData f, uint2 texel, float sceneZ)
{
    Texture2D<float4> surfaceLight = ResourceDescriptorHeap[g.light];
    Texture2D<float4> diffuseAlbedo = ResourceDescriptorHeap[g.diffuseAlbedo];
    Texture2D<float4> gi = ResourceDescriptorHeap[g.input0];
    float4 value = surfaceLight.Load(int3(texel, 0));
    float3 direct = value.a > 0.0f ? value.rgb / value.a : float3(0.0f, 0.0f, 0.0f); // the mean
    float3 view = CameraRayDirection(f.camera, float2(texel) + 0.5f + f.jitter, float2(f.width, f.height));
    Aerial air = AerialPerspective(f.sky, view, sceneZ / max(dot(view, f.camera.forward.xyz), 1e-6f));
    float3 emitted = float3(0.0f, 0.0f, 0.0f); // through the air, like the samples
    if (g.emission != kInvalidIndex)
    {
        Texture2D<float4> emission = ResourceDescriptorHeap[g.emission];
        emitted = emission.Load(int3(texel, 0)).xyz / max(f.exposure, 1e-30f);
    }
    if (g.airLight != kInvalidIndex)
    {
        Texture2D<float4> airLight = ResourceDescriptorHeap[g.airLight];
        float4 lit = airLight.Load(int3(texel, 0));
        air.inscatter = lit.a > 0.0f ? lit.rgb / max(f.exposure, 1e-30f) : air.inscatter;
    }
    direct = max(direct - air.inscatter - emitted, 0.0f) / max(air.transmittance, 1e-4f);
    float3 diffuse = diffuseAlbedo.Load(int3(texel, 0)).xyz * gi.Load(int3(texel, 0)).xyz / max(f.exposure, 1e-30f);
    return direct + diffuse;
}

float3 SourceColor(uint source)
{
    switch (source)
    {
    case kSourceScreen: return float3(0.1f, 0.8f, 0.1f);
    case kSourceTraced: return float3(0.1f, 0.3f, 1.0f);
    case kSourceSky: return float3(0.9f, 0.1f, 0.1f);
    case kSourceGi: return float3(0.9f, 0.8f, 0.1f);
    case kSourceCache: return float3(0.8f, 0.2f, 0.9f);
    default: return float3(0.0f, 0.0f, 0.0f);
    }
}

// Group-shared memory the pass does not need: the driver schedules a compute shader that holds some otherwise, and this
// one then ran a quarter faster where rays meet much foliage (the woods: 1.03 -> 0.78 ms on an RTX 5070, the same from
// 256 bytes to 8 KB, 1.08 ms at 16 KB; IndirectGi ran slower so, 3.08 -> 3.19 ms). Measured: measure again on a change.
groupshared uint gScheduling[64];

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
    gScheduling[index] = pixel.x;
    FrameData f = LoadFrame();
    IndirectFrame q = LoadIndirectFrame();
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    RWTexture2D<float4> output = ResourceDescriptorHeap[g.output0];
    PrimaryHit h = LoadLitHit(g.primaryHits, pixel.y * f.width + pixel.x);
    if ((h.flags & kPrimaryHitWater) != 0u)
    {
        output[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    IntegratorParams params = MakeParams(f);
    Receiver r = LoadReceiver(h, f.camera.position.xyz, params);
    float4 result = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint source = kSourceNone;
    // The hit's continuation (HitShade::continues), traced last, when little else is live: traced right after its hit,
    // it kept the receiver's values in registers through its ray and its hit's shading, and fewer waves were in flight
    // through the whole pass (zorah's reflections took 1.03 ms instead of 0.81, docs/architecture.md §8.35).
    bool traces = false;
    IndirectContinuation pending = (IndirectContinuation)0;
    if (r.valid)
    {
        uint seed = StreamSeed(pixel, f.frameIndex, kStreamReflect);
        float roughness = r.bsdf.material.roughness;
        float3 diffuseAlbedo;
        float3 specularAlbedo;
        GuideAlbedos(r.bsdf.material, r.bsdf.wo.z, diffuseAlbedo, specularAlbedo);
        if (roughness >= q.maxRoughness)
        {
            if ((q.flags & kIndirectRoughCache) != 0u)
            {
                // The light arriving at the surface but its direct light (irradiance / pi), as the cache keeps it.
                float distance = length(r.position - f.camera.position.xyz);
                CacheCell cell = CacheLookup(q, r.position, r.ng, distance, Rand3(seed));
                result = float4(CacheBeyondEmitters(cell) * f.exposure, 0.0f); // (its light sample is whole)
                source = kSourceCache;
            }
            else
            {
                Texture2D<float4> giSpecular = ResourceDescriptorHeap[g.input1];
                result = giSpecular.Load(int3(pixel, 0));
                source = kSourceGi;
            }
        }
        else if (any(specularAlbedo > 1e-3f))
        {
            bool mirror = roughness < kMirrorRoughness;
            float3 hLocal = mirror ? float3(0.0f, 0.0f, 1.0f) : SampleGgxVndf(r.bsdf.wo, r.bsdf.alpha, Rand2(seed));
            float3 wiLocal = reflect(-r.bsdf.wo, hLocal);
            float3 weight = float3(0.0f, 0.0f, 0.0f);
            float pdf = 0.0f; // the ray's density (a mirror's: a delta)
            if (wiLocal.z > 0.0f)
            {
                if (mirror)
                {
                    weight = select(specularAlbedo > 1e-3f, 1.0f, 0.0f); // the lobe's light is the mirror image's
                }
                else
                {
                    BsdfEval e = EvaluateSurfaceBsdf(r.bsdf, r.ngLocal, wiLocal);
                    pdf = GgxVndfReflectionPdf(r.bsdf.wo, hLocal, r.bsdf.alpha);
                    weight = pdf > 0.0f ? IndirectDemodulate((e.fCos - e.fCosDiffuse) / pdf, specularAlbedo)
                                        : float3(0.0f, 0.0f, 0.0f);
                }
            }
            float3 wi = ToWorld(r.frame, wiLocal);
            if (any(weight > 0.0f) && dot(wi, r.ng) > 0.0f)
            {
                bool mis = (q.flags & kIndirectEmitterMis) != 0u; // traced, never marched
                float3 light = float3(0.0f, 0.0f, 0.0f);
                float3 emitted = float3(0.0f, 0.0f, 0.0f); // the emitters reached, weighed (kIndirectEmitterMis)
                float distance = 0.0f;
                float screen = 0.0f; // the screen's share of the light
                if (roughness < q.screenRoughness && (q.flags & kIndirectNoScreen) == 0u && !mis)
                {
                    Texture2D<float> depth = ResourceDescriptorHeap[g.viewDepth];
                    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.normalRoughness];
                    float2 size = float2(f.width, f.height);
                    float z = depth.Load(int3(pixel, 0));
                    float footprint = 2.0f * f.camera.position.w * z / float(f.height);
                    ScreenCamera camera;
                    camera.position = f.camera.position;
                    camera.forward = f.camera.forward;
                    camera.right = f.camera.right;
                    camera.up = f.camera.up;
                    ScreenRay ray = MarchScreen(camera, depth, r.position + r.ng * footprint, wi, pixel, size, q.steps,
                                                q.reach, q.thickness, kIndirectSkyDepth, Rand(seed));
                    if (ray.hit && dot(normalRoughness.Load(int3(ray.texel, 0)).xyz, wi) < 0.0f)
                    {
                        float sceneZ = depth.Load(int3(ray.texel, 0));
                        screen = ScreenBorderFade(ray.position, size, kEdgeFade);
                        light = ShownLight(f, ray.texel, sceneZ) * screen;
                        distance = length(PixelPosition(f, ray.texel, sceneZ) - r.position);
                        source = kSourceScreen;
                    }
                }
                if (screen < 1.0f)
                {
                    uint flags = (q.flags & kIndirectCacheDeep) != 0u ? kHitDeep : 0u;
                    HitShade s = ShadeHit(params, q, f.camera.position.xyz, f.exposure, r.origin, wi,
                                          f.regularization * roughness, flags, 1.0f, seed); // every hit trains
                    light += s.radiance * (1.0f - screen);
                    if (s.continues)
                    {
                        // Its light reaches the output through the lobe's weight (exposed, with a firefly clamp of its
                        // own; IndirectCommon.hlsli's ContinuationLight, below).
                        IndirectContinuation c;
                        c.position = s.continuePosition;
                        c.texel = pixel.x | (pixel.y << 16);
                        c.normal = s.continueNormal;
                        c.continued = s.continued;
                        c.direction = IndirectPackUnit(s.continueDirection);
                        c.geometricNormal = IndirectPackUnit(s.continueGeometricNormal);
                        c.slot = s.continueSlot;
                        float3 factor = weight * ((1.0f - screen) * s.continueWeight);
                        IndirectPackFactors(c, float3(0.0f, 0.0f, 0.0f), factor,
                                            float3(0.2126f, 0.7152f, 0.0722f) * specularAlbedo * factor,
                                            s.continueFlags);
                        pending = c;
                        traces = true;
                    }
                    if (mis && any(s.emission > 0.0f)) // (a traced ray alone: screen is 0)
                    {
                        emitted = s.emission * ReflectionEmitterWeight(params, r, mirror ? kReflectionMirror
                                                                                         : kReflectionLobe,
                                                                       pdf, s.lightIndex, s.distance, s.lightCos);
                    }
                    if (screen < 0.5f)
                    {
                        distance = s.distance;
                        source = s.hit ? kSourceTraced : kSourceSky;
                    }
                }
                float keep = FireflyKeep(f, weight * specularAlbedo * light);
                result = float4(weight * light * (keep * f.exposure), distance);
                if (any(emitted > 0.0f))
                {
                    RWTexture2D<float4> samples = ResourceDescriptorHeap[g.output1];
                    float4 sum = samples[pixel];
                    float3 reflected = weight * specularAlbedo * emitted * InFront(f, pixel, h.distance);
                    samples[pixel] = float4(sum.rgb + reflected * float(f.samplesPerPixel), sum.a);
                }
            }
        }
    }
    if (traces)
    {
        float3 unused; // the diffuse factor is zero
        float3 continuation;
        ContinuationLight(f, q, params, pending, kStreamReflectContinue, unused, continuation);
        result.rgb += continuation;
    }
    if (q.view == kIndirectViewSources)
    {
        result.xyz = SourceColor(source);
    }
    if (q.view == ~0u) // (never: it keeps gScheduling)
    {
        result.w = float(gScheduling[index ^ 1u]);
    }
    output[pixel] = result;
}
