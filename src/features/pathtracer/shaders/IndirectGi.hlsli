// The hybrid's GI (HybridIndirectShared.h, docs/architecture.md §8.35): a ray from the first surface of every traced
// pixel (IndirectFrame::rate), shaded where it hits by the hit shading (HitShading.hlsli: the hit's direct light, the
// light beyond it from the world radiance cache, which the hit trains; a miss sees the sky and the clouds). A surface
// smoother than IndirectFrame::maxRoughness draws the ray from its diffuse lobe (cosine weighted: its specular lobes
// are the reflections'); a rougher one from its whole BSDF (the kernel's SampleSurfaceBsdf), the ray's light then
// split by lobe as TracePath splits it. A thin leaf's share of the rays leaves from its other side, for the light that
// comes through it (LeafBehindShare). Each lobe's light is divided by its albedo (as the kernel's views 16 and 17
// divide it) and exposed. One thread per traced texel.
// IndirectGiSamples.hlsl (AIR_PT_INDIRECT_SAMPLES) writes the ray's sample instead, for the sample reuse
// (PathTracer.Indirect.Reuse, IndirectReuse.hlsl): its hit x2 (or the sky's point along it), x2's normal, the light the
// hit shading found leaving x2 towards the pixel's surface (exposed; a deferred continuation adds its part later), and
// W = 1 / the ray's density per unit area at x2. Its own shader, so that the GI without reuse compiles as it did.
//   IndirectConstants: primaryHits, the cache's buffers; output0 the diffuse light / diffuse albedo, output1 the
//   specular light / specular albedo (RWTexture2D<float4> at the traced size: rgb exposed, a the ray's length, 0: no
//   ray); with AIR_PT_INDIRECT_SAMPLES output0 the samples (RWStructuredBuffer<IndirectReservoir> at the traced size).

#ifndef AIR_PT_INDIRECT_GI_HLSLI
#define AIR_PT_INDIRECT_GI_HLSLI

#ifdef AIR_PT_INDIRECT_SAMPLES
#define AIR_PT_HIT_SAMPLE 1 // HitShade's normal and shifts: the samples' x2
#endif
#include "IndirectCommon.hlsli"
#include "TexelSequence.hlsli"

// Queues a continuation for PathTracer.Indirect.Continue (kIndirectDefer; input0 the queue, input1 its dispatch): one
// atomic per wave on the queue's count, and a thread group more in the dispatch for every kContinueGroup entries. False
// where the queue is full.
bool QueueContinuation(IndirectContinuation c, uint capacity)
{
    RWByteAddressBuffer queue = ResourceDescriptorHeap[g.input0];
    uint offset = WavePrefixCountBits(true);
    uint count = WaveActiveCountBits(true);
    uint first = 0u;
    if (WaveIsFirstLane())
    {
        queue.InterlockedAdd(0u, count, first);
    }
    uint index = WaveReadLaneFirst(first) + offset;
    if (index >= capacity)
    {
        return false;
    }
    queue.Store<IndirectContinuation>(kContinueHeader + index * kContinueStride, c);
    if (index % kContinueGroup == 0u)
    {
        RWByteAddressBuffer args = ResourceDescriptorHeap[g.input1];
        args.InterlockedAdd(0u, 1u);
    }
    return true;
}

[numthreads(8, 8, 1)]
void Main(uint2 id : SV_DispatchThreadID)
{
    FrameData f = LoadFrame();
    IndirectFrame q = LoadIndirectFrame();
    if (id.x >= q.traceWidth || id.y >= q.traceHeight)
    {
        return;
    }
    SetIndirectRayFlags(q.flags);
#ifndef AIR_PT_INDIRECT_SAMPLES
    RWTexture2D<float4> diffuseOut = ResourceDescriptorHeap[g.output0];
    RWTexture2D<float4> specularOut = ResourceDescriptorHeap[g.output1];
#endif
    uint2 pixel = TracedPixel(id, q.rate, f.frameIndex, f.width, f.height);
    PrimaryHit h = LoadLitHit(g.primaryHits, pixel.y * f.width + pixel.x);
    IntegratorParams params = MakeParams(f);
    Receiver r = LoadReceiver(h, f.camera.position.xyz, params);
    float4 diffuse = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 specular = float4(0.0f, 0.0f, 0.0f, 0.0f);
#ifdef AIR_PT_INDIRECT_SAMPLES
    IndirectSample sample = EmptyIndirectSample(r.valid ? 1u : 0u); // a strategy that found nothing still counts
    float samplePdf = 0.0f;                                         // the ray's, per unit solid angle
#endif
    if (r.valid)
    {
        uint seed = StreamSeed(pixel, f.frameIndex, kStreamGi);
#ifdef AIR_PT_INDIRECT_SAMPLES
        // For a filter of the reused light. Without the reuse the draws stay independent, as Ray Reconstruction wants
        // them.
        float2 u = TexelSequence(id.x, id.y, f.frameIndex);
#endif
        float roughness = r.bsdf.material.roughness;
        bool rough = roughness >= q.maxRoughness && (q.flags & kIndirectRoughCache) == 0u;
        float3 wiLocal;
        float3 diffuseWeight;
        float3 specularWeight;
        float pathRoughness;
        bool through = false;
#ifndef AIR_PT_INDIRECT_SAMPLES // (the reuse weighs its samples by the lit side's cosines)
        float behind =
            (q.flags & kIndirectNoLeaves) != 0u ? 0.0f : LeafBehindShare(r.bsdf.material, r.translucency);
        through = behind > 0.0f && Rand(seed) < behind;
#endif
        if (through)
        {
            BsdfSample bs = SampleLeafBehind(r.bsdf.material, r.translucency, r.ngLocal, Rand2(seed));
            wiLocal = bs.wi;
            diffuseWeight = bs.diffuseWeight;
            specularWeight = float3(0.0f, 0.0f, 0.0f);
            pathRoughness = f.regularization;
        }
        else if (rough)
        {
            float uLobe = Rand(seed);
#ifndef AIR_PT_INDIRECT_SAMPLES
            float2 u = Rand2(seed);
#endif
            BsdfSample bs = SampleSurfaceBsdf(r.bsdf, r.ngLocal, uLobe, u);
            wiLocal = bs.valid ? bs.wi : float3(0.0f, 0.0f, -1.0f);
            diffuseWeight = bs.valid ? bs.diffuseWeight : float3(0.0f, 0.0f, 0.0f);
            specularWeight = bs.valid ? bs.weight - bs.diffuseWeight : float3(0.0f, 0.0f, 0.0f);
#ifdef AIR_PT_INDIRECT_SAMPLES
            samplePdf = bs.valid ? bs.pdf : 0.0f;
#endif
            float share = saturate(Luminance(diffuseWeight) / max(Luminance(diffuseWeight + specularWeight), 1e-30f));
            pathRoughness = f.regularization * lerp(roughness, 1.0f, share);
        }
        else
        {
#ifndef AIR_PT_INDIRECT_SAMPLES
            float2 u = Rand2(seed);
#endif
            wiLocal = SampleCosineHemisphere(u);
            float pdf = wiLocal.z * kInvPi;
#ifdef AIR_PT_INDIRECT_SAMPLES
            samplePdf = pdf;
#endif
            BsdfEval e = EvaluateSurfaceBsdf(r.bsdf, r.ngLocal, wiLocal);
            diffuseWeight = pdf > 0.0f ? e.fCosDiffuse / pdf : float3(0.0f, 0.0f, 0.0f);
            specularWeight = float3(0.0f, 0.0f, 0.0f);
            pathRoughness = f.regularization;
        }
#ifndef AIR_PT_INDIRECT_SAMPLES
        diffuseWeight /= through ? behind : 1.0f - behind;
        specularWeight /= 1.0f - behind;
#endif
        float3 wi = ToWorld(r.frame, wiLocal);
        float3 rayOrigin = through ? OffsetRayOrigin(r.position, -r.ng) : r.origin;
        if (dot(wi, r.ng) * (through ? -1.0f : 1.0f) > 0.0f && any(diffuseWeight + specularWeight > 0.0f))
        {
            // A share of the hits trains the cache, as many a frame at every rate (all of them at rate 4): where every
            // pixel traces, the training's atomics on the cells cost more than the rays.
            uint flags = (q.flags & kIndirectCacheDeep) != 0u ? kHitDeep : 0u;
            HitShade s = ShadeHit(params, q, f.camera.position.xyz, f.exposure, rayOrigin, wi, pathRoughness, flags,
                                  float(q.rate) * 0.25f, seed);
#ifdef AIR_PT_INDIRECT_SAMPLES
            // x2's normal as the reservoir rounds it: W matches the cosine the reuse evaluates.
            float distance = s.hit ? s.distance : kIndirectSkyDistance;
            sample.normal = IndirectUnpackUnit(IndirectPackUnit(s.hit ? s.normal : -wi));
            float cos2 = dot(sample.normal, -wi);
            sample.position = r.origin + wi * distance;
            sample.radiance = s.radiance * f.exposure;
            sample.W = cos2 > 0.0f && samplePdf > 0.0f ? distance * distance / (samplePdf * cos2) : 0.0f;
            sample.flags = (s.hit ? 0u : kReservoirSky) | (s.hit && !s.shifts ? kReservoirFixed : 0u);
            if (s.continues)
            {
                // The continuation's light joins the sample's through the hit's BSDF (IndirectContinueSamples.hlsl);
                // where the queue is full, and with indirectDefer=0, the lane continues here.
                IndirectContinuation c;
                c.position = s.continuePosition;
                c.texel = id.x | (id.y << 16);
                c.normal = s.continueNormal;
                c.continued = s.continued;
                c.direction = IndirectPackUnit(s.continueDirection);
                c.geometricNormal = IndirectPackUnit(s.continueGeometricNormal);
                c.slot = s.continueSlot;
                IndirectPackFactors(c, s.continueWeight, float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f),
                                    s.continueFlags);
                if ((q.flags & kIndirectDefer) == 0u || !QueueContinuation(c, q.continueCapacity))
                {
                    float3 light;
                    float3 unused; // the specular factor is zero
                    ContinuationLight(f, q, params, c, kStreamContinue, light, unused);
                    sample.radiance += light;
                }
            }
#else
            float3 diffuseLight = diffuseWeight * s.radiance;
            float3 specularLight = specularWeight * s.radiance;
            float keep = FireflyKeep(f, diffuseLight + specularLight);
            float3 diffuseAlbedo;
            float3 specularAlbedo;
            GuideAlbedos(r.bsdf.material, r.bsdf.wo.z, diffuseAlbedo, specularAlbedo);
            float scale = keep * f.exposure;
            diffuse = float4(IndirectDemodulate(diffuseLight, diffuseAlbedo) * scale, s.distance);
            specular = float4(IndirectDemodulate(specularLight, specularAlbedo) * scale, rough ? s.distance : 0.0f);
            if (through && (q.flags & kIndirectExport) != 0u)
            {
                // Who looks for the lamps looks on the lit side: what a ray through a leaf finds of them counts, as
                // direct light (no firefly clamp). Under the kernel's paths (mode A) they have found it themselves.
                diffuse.rgb += IndirectDemodulate(diffuseWeight * s.emission, diffuseAlbedo) * f.exposure;
            }
            if (s.continues)
            {
                // The continuation's light reaches the outputs as the hit's own does: through the lobes' weights,
                // demodulated (with a firefly clamp of its own). Where the queue is full (a start, a camera that
                // jumped: every hit continues), and with indirectDefer=0, the lane continues here.
                IndirectContinuation c;
                c.position = s.continuePosition;
                c.texel = id.x | (id.y << 16);
                c.normal = s.continueNormal;
                c.continued = s.continued;
                c.direction = IndirectPackUnit(s.continueDirection);
                c.geometricNormal = IndirectPackUnit(s.continueGeometricNormal);
                c.slot = s.continueSlot;
                IndirectPackFactors(c, IndirectDemodulate(diffuseWeight * s.continueWeight, diffuseAlbedo),
                                    IndirectDemodulate(specularWeight * s.continueWeight, specularAlbedo),
                                    float3(0.2126f, 0.7152f, 0.0722f) * (diffuseWeight + specularWeight) *
                                        s.continueWeight,
                                    s.continueFlags);
                if ((q.flags & kIndirectDefer) == 0u || !QueueContinuation(c, q.continueCapacity))
                {
                    float3 moreDiffuse;
                    float3 moreSpecular;
                    ContinuationLight(f, q, params, c, kStreamContinue, moreDiffuse, moreSpecular);
                    diffuse.rgb += moreDiffuse;
                    specular.rgb += moreSpecular;
                }
            }
#endif
        }
    }
#ifdef AIR_PT_INDIRECT_SAMPLES
    RWStructuredBuffer<IndirectReservoir> samples = ResourceDescriptorHeap[g.output0];
    samples[id.y * q.traceWidth + id.x] = PackIndirectSample(sample, 0u);
#else
    diffuseOut[id] = diffuse;
    specularOut[id] = specular;
#endif
}

#endif
