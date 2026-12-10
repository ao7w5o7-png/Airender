// The GI's deferred continuations (HybridIndirectShared.h's IndirectContinuation, docs/architecture.md §8.35): the
// rays that continue from the GI's hits, to train their cells and, where a cell does not know its light yet, to bring
// the light beyond the hit, traced together after the GI. Inline in the GI, the few lanes of a wave that continued
// (11% of terrain_forest's hits with a still camera, 33% moving) held up the whole wave: nearly every wave had one.
// Each adds the light it brings to its traced texel's outputs (the GI wrote the rest) as HitShading.hlsli's ShadeHit
// adds it inline, with the firefly clamp on its own, and its samples to its cell (IndirectCommon.hlsli's
// ContinuationLight, which the GI runs itself for the lanes past the queue's capacity). One thread per queued
// continuation: the dispatch the GI counted. IndirectContinueSamples.hlsl (AIR_PT_INDIRECT_SAMPLES), after
// IndirectGiSamples.hlsl: the light goes into the texel's sample instead, through the hit's BSDF (the continuation's
// first factor there): the light the hit sends towards the pixel's surface.
//   IndirectConstants: input0 the queue (ByteAddressBuffer: its count, then the entries from kContinueHeader, at most
//   IndirectFrame::continueCapacity), the cache's buffers, output0 / output1 the traced diffuse and specular light
//   (RWTexture2D<float4>, the GI's outputs); with AIR_PT_INDIRECT_SAMPLES output0 the samples (RWStructuredBuffer<
//   IndirectReservoir>, the GI's).

#ifndef AIR_PT_INDIRECT_CONTINUE_HLSLI
#define AIR_PT_INDIRECT_CONTINUE_HLSLI

#include "IndirectCommon.hlsli"

[numthreads(kContinueGroup, 1, 1)]
void Main(uint id : SV_DispatchThreadID)
{
    ByteAddressBuffer queue = ResourceDescriptorHeap[g.input0];
    IndirectFrame q = LoadIndirectFrame();
    if (id >= min(queue.Load(0u), q.continueCapacity))
    {
        return;
    }
    IndirectContinuation c = queue.Load<IndirectContinuation>(kContinueHeader + id * kContinueStride);
    FrameData f = LoadFrame();
    SetIndirectRayFlags(q.flags);
    IntegratorParams params = MakeParams(f);
    float3 diffuse;
    float3 specular;
    ContinuationLight(f, q, params, c, diffuse, specular);
    if (any(diffuse + specular > 0.0f))
    {
        uint2 texel = uint2(c.texel & 0xFFFFu, c.texel >> 16);
#ifdef AIR_PT_INDIRECT_SAMPLES
        // diffuse: the light the hit sends towards the pixel's surface (ContinuationLight), into the texel's sample.
        RWStructuredBuffer<IndirectReservoir> samples = ResourceDescriptorHeap[g.output0];
        uint index = texel.y * q.traceWidth + texel.x;
        IndirectReservoir r = samples[index];
        float3 radiance = float3(f16tof32(r.radianceRG), f16tof32(r.radianceRG >> 16), f16tof32(r.radianceB));
        uint2 packed = IndirectPackRadiance(radiance + diffuse);
        r.radianceRG = packed.x;
        r.radianceB = (r.radianceB & 0xFFFF0000u) | packed.y;
        samples[index] = r;
#else
        RWTexture2D<float4> diffuseOut = ResourceDescriptorHeap[g.output0];
        RWTexture2D<float4> specularOut = ResourceDescriptorHeap[g.output1];
        float4 d = diffuseOut[texel];
        float4 s = specularOut[texel];
        diffuseOut[texel] = float4(d.rgb + diffuse, d.a);
        specularOut[texel] = float4(s.rgb + specular, s.a);
#endif
    }
}

#endif
