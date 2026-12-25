// The hybrid's GI at every pixel from the traced ones (IndirectGi.hlsl at IndirectFrame::rate 2 or 4;
// HybridIndirectShared.h, docs/architecture.md §8.35): the traced texels of the 3 x 3 blocks around a pixel, each
// weighed by how well its pixel's surface fits this pixel's (the distance from this pixel's plane, the normals), their
// demodulated light averaged (the pixel's own albedo multiplies it later: textures keep their detail). Each lobe only
// from the texels that estimated it: a pixel without a diffuse lobe (a metal) has no diffuse light to give, and a pixel
// smoother than IndirectFrame::maxRoughness no specular light (its ray drew from the diffuse lobe alone; Reflect gives
// its specular light); their zeros darkened the pixels around them. A pixel no such texel fits takes the nearest's;
// a pixel without the lobe gets none.
// Through DLSS the mean flickered least: a running mean of it over frames turned its noise
// into blotches that came and went (4.5 - 23 times the flickering pixels), and one texel drawn per pixel in
// proportion to its weight (the mean in expectation, noise from pixel to pixel) flickered on 85% of sponza's pixels
// at rate 4, against 7.7% with the mean.
// The interleaved short history (IndirectUpsampleConstants::surface): a pixel takes its own ray alone, this frame's
// or the previous frame's nearest to it on screen (within a pixel, its surface fitting this one's and having its
// lobes), as a ray per pixel at rate 1 gives noise from pixel to pixel, and the mean only where it has neither. A
// history blended into the mean instead flickered on 96% of sponza's pixels through DLSS at rate 2 (3.3% without:
// DLSS took the two frames' blotches for detail); interleaved, 0.57% (0.18% at rate 1).
// At IndirectFrame::rate 1 (Indirect.Keep: the first frame of a moving camera under kIndirectRateAuto, traced
// at rate 1) it only keeps the rays rate 2 would have traced and their surfaces, at rate 2's traced size, as the next
// frame's history (`diffuse` and `specular` are then that history's light).
// One thread per pixel; IndirectUpsampleConstants.

#include "air/renderer/shader/SceneShared.h"
#include "HybridIndirectShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "lighting/ReSTIRShared.h"

[[vk::push_constant]] ConstantBuffer<IndirectUpsampleConstants> g : register(b0);

#include "air/renderer/shader/Camera.hlsli"
#include "IndirectMotion.hlsli"
#include "IndirectPixels.hlsli"

// Whether the traced light left the pixel out (raster grass, LoadLitHit): it neither gets nor gives any.
bool CacheLit(FrameData f, uint2 pixel)
{
    StructuredBuffer<PrimaryHit> hits = ResourceDescriptorHeap[g.primaryHits];
    return (hits[pixel.y * f.width + pixel.x].flags & kPrimaryHitCacheLit) != 0u;
}

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    ByteAddressBuffer indirect = ResourceDescriptorHeap[g.indirectData];
    IndirectFrame q = indirect.Load<IndirectFrame>(g.indirectOffset);
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    Texture2D<float> depth = ResourceDescriptorHeap[g.viewDepth];
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.normalRoughness];
    Texture2D<float4> diffuseAlbedo = ResourceDescriptorHeap[g.diffuseAlbedo];
    Texture2D<float4> diffuseIn = ResourceDescriptorHeap[g.tracedDiffuse];
    Texture2D<float4> specularIn = ResourceDescriptorHeap[g.tracedSpecular];
    RWTexture2D<float4> diffuseOut = ResourceDescriptorHeap[g.diffuse];
    RWTexture2D<float4> specularOut = ResourceDescriptorHeap[g.specular];
    // The pixel this frame traced keeps its surface for the next frame's history (keeping rays: the pixel rate 2
    // would have traced).
    bool keep = q.rate == 1u;
    uint rate = keep ? 2u : q.rate;
    uint2 own = TracedTexel(pixel, rate);
    bool tracedHere = all(TracedPixel(own, rate, f.frameIndex, f.width, f.height) == pixel);
    bool interleaved = g.surface != kInvalidIndex;
    if (keep && !tracedHere)
    {
        return;
    }
    // The light's texel, from and to (keeping rays: the frame's at the pixel into the history's at the texel).
    uint2 from = keep ? pixel : own;
    uint2 to = keep ? own : pixel;
    float z = depth.Load(int3(pixel, 0));
    float4 nr = normalRoughness.Load(int3(pixel, 0));
    if (!(z > 0.0f && z < kIndirectSkyDepth) || dot(nr.xyz, nr.xyz) <= 0.0f || CacheLit(f, pixel))
    {
        if (interleaved && tracedHere)
        {
            RWTexture2D<float4> surfaceOut = ResourceDescriptorHeap[g.surface];
            surfaceOut[own] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        diffuseOut[to] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        specularOut[to] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float3 p = PixelPosition(f, pixel, z);
    float3 n = normalize(nr.xyz);
    float footprint = 2.0f * f.camera.position.w * z / float(f.height);
    float3 albedo = diffuseAlbedo.Load(int3(pixel, 0)).xyz;
    bool rough = nr.w >= q.maxRoughness;
    uint lobes = (any(albedo > 1e-3f) ? 1u : 0u) | (rough ? 2u : 0u);
    if (interleaved)
    {
        if (tracedHere)
        {
            RWTexture2D<float4> surfaceOut = ResourceDescriptorHeap[g.surface];
            surfaceOut[own] = float4(p, IndirectPackSurface(n, lobes));
            diffuseOut[to] = diffuseIn.Load(int3(from, 0)); // the GI wrote no light for a lobe it does not have
            specularOut[to] = specularIn.Load(int3(from, 0));
            return;
        }
        if (g.historyDiffuse != kInvalidIndex)
        {
            float4 guide = IndirectMotionGuide(g.motionVectors, pixel, f.motionDepth);
            Texture2D<float4> historySurface = ResourceDescriptorHeap[g.historySurface];
            float2 previous = float2(pixel) + 0.5f + guide.xy;
            float2 here = float2(pixel) + 0.5f + f.jitter;
            int2 at = int2(TracedTexel(uint2(clamp(previous, 0.0f, float2(f.width, f.height) - 1.0f)), q.rate));
            int2 lastTexel = int2(q.traceWidth, q.traceHeight) - 1;
            float best = 1.0f; // pixels
            float3 shift = g.originShift;
            if (guide.w > 0.0f)
            {
                // Translate the old footprint by the motion of its centre before the
                // current camera and plane tests. The old points alone trail the mover.
                float4 prior = IndirectPreviousPoint(f.previousCamera, float2(f.width, f.height), here, z, guide);
                shift += p - prior.xyz;
                if (!(prior.w > 0.0f))
                {
                    best = 0.0f;
                }
            }
            int2 found = int2(-1, -1);
            for (int dy = -1; dy <= 1; ++dy)
            {
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 texel = at + int2(dx, dy);
                    if (any(texel < 0) || any(texel > lastTexel))
                    {
                        continue;
                    }
                    float4 sq = historySurface.Load(int3(texel, 0));
                    if (sq.w < 1.0f || (lobes & ~IndirectUnpackLobes(sq.w)) != 0u)
                    {
                        continue;
                    }
                    float3 pq = sq.xyz + shift;
                    float far = length(CameraProject(f.camera, pq, 1.0f, float2(f.width, f.height)) - here);
                    if (far < best && abs(dot(pq - p, n)) < 0.02f * z + 2.0f * footprint &&
                        dot(n, IndirectUnpackNormal(sq.w)) > 0.9f)
                    {
                        best = far;
                        found = texel;
                    }
                }
            }
            if (found.x >= 0)
            {
                Texture2D<float4> historyDiffuse = ResourceDescriptorHeap[g.historyDiffuse];
                Texture2D<float4> historySpecular = ResourceDescriptorHeap[g.historySpecular];
                float4 d = historyDiffuse.Load(int3(found, 0));
                float4 s = historySpecular.Load(int3(found, 0));
                diffuseOut[pixel] = float4(select(albedo > 1e-3f, d.xyz * g.historyScale, float3(0.0f, 0.0f, 0.0f)),
                                           d.w);
                specularOut[pixel] = rough ? float4(s.xyz * g.historyScale, s.w) : float4(0.0f, 0.0f, 0.0f, 0.0f);
                return;
            }
        }
    }
    int2 centre = int2(TracedTexel(pixel, q.rate));
    int2 last = int2(q.traceWidth, q.traceHeight) - 1;
    // Per lobe (x diffuse, y specular): the weighed sums, and the nearest texel that has the lobe.
    float4 diffuseSum = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 specularSum = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float2 weightSum = float2(0.0f, 0.0f);
    float2 nearest = float2(1e30f, 1e30f);
    float4 nearestDiffuse = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 nearestSpecular = float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            int2 texel = centre + int2(dx, dy);
            if (any(texel < 0) || any(texel > last))
            {
                continue;
            }
            uint2 traced = TracedPixel(uint2(texel), q.rate, f.frameIndex, f.width, f.height);
            float zq = depth.Load(int3(traced, 0));
            float4 nrq = normalRoughness.Load(int3(traced, 0));
            if (!(zq > 0.0f && zq < kIndirectSkyDepth) || dot(nrq.xyz, nrq.xyz) <= 0.0f || CacheLit(f, traced))
            {
                continue;
            }
            // IndirectGi.hlsl's lobes: a diffuse one where the albedo is (IndirectDemodulate), a specular one where
            // the ray drew from the whole BSDF.
            float2 lobes = float2(any(diffuseAlbedo.Load(int3(traced, 0)).xyz > 1e-3f) ? 1.0f : 0.0f,
                                  nrq.w >= q.maxRoughness ? 1.0f : 0.0f);
            if (!any(lobes > 0.0f))
            {
                continue;
            }
            float4 d = diffuseIn.Load(int3(texel, 0));
            float4 s = specularIn.Load(int3(texel, 0));
            float3 pq = PixelPosition(f, traced, zq);
            float plane = abs(dot(pq - p, n));
            float far = length(pq - p);
            if (lobes.x > 0.0f && far < nearest.x)
            {
                nearest.x = far;
                nearestDiffuse = d;
            }
            if (lobes.y > 0.0f && far < nearest.y)
            {
                nearest.y = far;
                nearestSpecular = s;
            }
            float w = saturate(1.0f - plane / (0.02f * z + 2.0f * footprint)) *
                      pow(saturate(dot(n, normalize(nrq.xyz))), 8.0f);
            diffuseSum += d * (w * lobes.x);
            specularSum += s * (w * lobes.y);
            weightSum += w * lobes;
        }
    }
    float4 d = weightSum.x > 0.0f ? diffuseSum / weightSum.x : nearestDiffuse;
    float4 s = weightSum.y > 0.0f ? specularSum / weightSum.y : nearestSpecular;
    // A lobe the pixel does not have gets no light, as IndirectGi.hlsl writes it at a traced pixel (and as the debug
    // views' references demodulate it).
    diffuseOut[pixel] = float4(select(albedo > 1e-3f, d.xyz, float3(0.0f, 0.0f, 0.0f)), d.w);
    specularOut[pixel] = rough ? s : float4(0.0f, 0.0f, 0.0f, 0.0f);
}
