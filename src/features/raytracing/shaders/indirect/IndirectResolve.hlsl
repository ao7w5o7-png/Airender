// air-shader-target: cs_6_6
// Indirect.Resolve (HybridIndirectSettings::reuseHalf, docs/architecture.md §8.35): every pixel's GI from
// the final reservoirs Indirect.Reuse resampled at half the resolution (IndirectFrame::rate 4: a texel's
// surface one of its 2 x 2 pixels, in turn). A pixel takes the samples of 4 texels on a spiral around it, turned at
// random per pixel and frame, whose surfaces are its own's alike (their planes within two of its footprints, their
// normals within the reuse's angle, the lobe its GI drew from; where none is, the 3 x 3 around its own texel, then the
// 2 x 2 around it with any sample) and evaluates each at its own surface (its BSDF, its normal map: the full
// resolution's detail), times the sample's W. No visibility: the texels' surfaces lie within a few pixels of it.
// A sample far from its texel is reconnected: its light comes from its point (x2). Such samples are weighed against
// each other by the balance heuristic over the taps' densities at x2 (SampleGeometry), so that a point one tap's
// surface reaches and the others do not counts whole from it, and none counts more than kMaxGain times what it does at
// its own texel. A near one (FarShare: a corner's other wall, a leaf's neighbour) is the light its texel sees in that
// direction, taken along it at the pixel's surface, a plain share of the taps': reconnected, the pixel's distance to x2
// made a small part of the texel's, and single samples lit dots brighter than anything around them. Accumulating
// (kIndirectAccumulate) every sample is reconnected and none bounded. What no tap reaches the pixel misses: a canopy
// showed 5 - 10% darker. Demodulated per lobe and exposed as IndirectReuse.hlsl writes its light (a: the samples'
// distance), the firefly clamp on the sum.
//   IndirectReuseConstants: primaryHits, history (StructuredBuffer<IndirectHistory>, this frame's final reservoirs at
//   the traced size), diffuse / specular (RWTexture2D<float4> at the render size).

#include "air/renderer/shader/SceneShared.h"
#include "HybridIndirectShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "lighting/ReSTIRShared.h"

[[vk::push_constant]] ConstantBuffer<IndirectReuseConstants> g : register(b0);
#define AIR_PT_INDIRECT_CONSTANTS_DECLARED 1

#include "IndirectCommon.hlsli"
#include "IndirectReuse.hlsli"
#include "ResolveWeight.hlsli"

// A texel's surface counts where its plane lies within kPlaneFootprints of the pixel's footprints and its normal within
// kNormalThreshold's angle (the reuse's), with the same lobe.
static const float kPlaneFootprints = 2.0f;
// The near field of taps on surfaces of any kind (none of the pixel's alike): the 2 x 2 texels' spacing, in the pixel's
// footprints, not the gap between the surfaces. A thin bar took the light of the wall far behind it.
static const float kUnlikeReach = 4.0f;
static const uint kMaxTaps = 9u;
// The taps: kResolveTaps texels on a spiral around the pixel's centre in the traced image (radii 0.4, 1.4, 2.0 and 2.5
// texels, golden angles apart), turned at random per pixel and frame.
static const uint kResolveTaps = 4u;
// Their offsets before the turn: radius pow(i, 0.666) + 0.4, angle i times the golden angle.
static const float2 kResolveSpiral[kResolveTaps] = {float2(0.400000f, 0.000000f),
                                                 float2(-1.032316f, 0.945686f),
                                                 float2(0.173686f, -1.979061f),
                                                 float2(1.508053f, 1.966988f)};

struct Resolved
{
    float3 shaded;
    float3 diffuse;
    float distance;
    float weight; // the MIS weights' sum (the distance's mean)
};

// Adds a sample's light at the pixel's surface by its share (a dark one adds neither light nor distance).
void AddSample(inout Resolved s, ReusePoint p, float W, float share, float gain, float distance)
{
    if (p.target > 0.0f)
    {
        s.shaded += share * gain * W * p.value;
        s.diffuse += share * gain * W * p.diffuse;
        s.distance += share * distance;
        s.weight += share;
    }
}

struct Tap
{
    float3 position; // the texel's surface
    float3 normal;   // its shading normal
    uint texel;      // into the reservoirs
};

// Whether a texel's surface is the pixel's alike (`alike` false: any surface with a sample), and the tap.
bool TakeTexel(StructuredBuffer<IndirectHistory> reservoirs, IndirectFrame q, int2 texel, Receiver r, bool wholeBsdf,
               float footprint, bool alike, out Tap t)
{
    t = (Tap)0;
    if (any(texel < 0) || texel.x >= int(q.traceWidth) || texel.y >= int(q.traceHeight))
    {
        return false;
    }
    t.texel = uint(texel.y) * q.traceWidth + uint(texel.x);
    IndirectHistory e = reservoirs[t.texel];
    uint receiver = e.reservoir.receiver;
    if (receiver == 0u || IndirectReceiverWholeBsdf(receiver) != wholeBsdf)
    {
        return false;
    }
    t.position = e.receiverPosition;
    t.normal = IndirectReceiverNormal(receiver);
    return !alike || (abs(dot(t.position - r.position, r.ng)) <= kPlaneFootprints * footprint &&
                      dot(t.normal, r.frame.n) >= kNormalThreshold);
}

// A sample's light on the surface `r` from the direction the sample's own surface (its point and normal) found it in,
// turned as that surface's normal turns into this one's: EvaluateReuse with the distance and the cosines its W counts.
ReusePoint EvaluateAlong(Receiver r, bool wholeBsdf, IndirectSample y, float3 position, float3 normal)
{
    ReusePoint p = (ReusePoint)0;
    float3 toX2 = y.position - position;
    float dist2 = dot(toX2, toX2);
    if (!(y.W > 0.0f) || !(dist2 > 0.0f))
    {
        return p;
    }
    float3 wi = toX2 * rsqrt(dist2);
    float cos2 = -dot(wi, y.normal);
    float3 turned = normalize(TurnDirection(wi, normal, r.frame.n));
    if (dot(turned, r.ng) <= 0.0f || !(cos2 > 0.0f))
    {
        return p;
    }
    BsdfEval e = EvaluateSurfaceBsdf(r.bsdf, r.ngLocal, ToLocal(r.frame, turned));
    float3 arriving = y.radiance * (cos2 / dist2);
    p.diffuse = e.fCosDiffuse * arriving;
    p.value = wholeBsdf ? e.fCos * arriving : p.diffuse;
    p.target = Luminance(p.value);
    return p;
}

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    FrameData f = LoadFrame();
    IndirectFrame q = LoadIndirectFrame();
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    IntegratorParams params = MakeParams(f);
    PrimaryHit h = LoadLitHit(g.primaryHits, pixel.y * f.width + pixel.x);
    Receiver r = LoadReceiver(h, f.camera.position.xyz, params);
    float4 diffuse = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 specular = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (r.valid)
    {
        float roughness = r.bsdf.material.roughness;
        bool wholeBsdf = roughness >= q.maxRoughness && (q.flags & kIndirectRoughCache) == 0u;
        float footprint = max(2.0f * f.camera.position.w * h.distance / float(f.height), 1e-4f);
        StructuredBuffer<IndirectHistory> reservoirs = ResourceDescriptorHeap[g.history];
        // The taps on a spiral around the pixel's centre in the traced image (texel t covers pixels 2t and 2t + 1),
        // turned at random per pixel and frame, whose surfaces are alike; where none is, the 3 x 3 texels around its
        // own; where none of those is, the 2 x 2 around its centre with any sample. The 2 x 2 alike texels around the
        // centre (bilinear) served the same pixels from the same texels every frame: their noise was the texels'
        // blurred, blotches 4 - 8 pixels wide that NRD keeps as signal (sponza's flickering pixels 5.9% through RELAX,
        // 4.7% with the spiral).
        float2 centre = (float2(pixel) + 0.5f) * 0.5f - 0.5f;
        int2 base = int2(floor(centre));
        Tap taps[kMaxTaps];
        uint count = 0u;
        bool alike = true;
        {
            uint seed = StreamSeed(pixel, f.frameIndex, kStreamResolve);
            float turnSin;
            float turnCos;
            sincos(Rand(seed) * 6.2831853f, turnSin, turnCos);
            for (uint i = 0u; i < kResolveTaps; ++i)
            {
                float2 o = kResolveSpiral[i];
                int2 texel = int2(floor(centre + float2(o.x * turnCos - o.y * turnSin, o.x * turnSin + o.y * turnCos) +
                                        0.5f));
                bool again = false;
                for (uint j = 0u; j < count; ++j)
                {
                    again = again || taps[j].texel == uint(texel.y) * q.traceWidth + uint(texel.x);
                }
                Tap t;
                if (!again && TakeTexel(reservoirs, q, texel, r, wholeBsdf, footprint, true, t))
                {
                    taps[count++] = t;
                }
            }
        }
        for (uint pass = 0u; pass < 2u && count == 0u; ++pass)
        {
            alike = pass == 0u;
            uint n = pass == 0u ? 9u : 4u;
            int2 corner = pass == 0u ? int2(pixel / 2u) - 1 : base;
            int width = pass == 0u ? 3 : 2;
            for (uint i = 0u; i < n; ++i)
            {
                Tap t;
                if (TakeTexel(reservoirs, q, corner + int2(int(i) % width, int(i) / width), r, wholeBsdf, footprint,
                              alike, t))
                {
                    taps[count++] = t;
                }
            }
        }
        // Each tap's sample at the pixel's surface, weighed against the others' surfaces by the balance heuristic: the
        // samples of a surface come from its hemisphere (their density about its cosine towards them), so a direction
        // only one tap's surface sees counts whole from it, and one all see a share from each. Averaged instead, the
        // directions the pixel sees and a neighbour does not (leaves of other tilts, normal maps) went missing: a
        // canopy 5 - 10% darker.
        Resolved s = (Resolved)0;
        float reach = 0.0f;
        for (uint k = 0u; k < count && (q.flags & kIndirectAccumulate) == 0u; ++k)
        {
            reach = max(reach, length(taps[k].position - r.position));
        }
        reach = alike ? reach : min(reach, kUnlikeReach * footprint);
        for (uint i = 0u; i < count; ++i)
        {
            IndirectSample y = UnpackIndirectSample(reservoirs[taps[i].texel].reservoir);
            float far = FarShare(length(y.position - taps[i].position), reach);
            float own = 0.0f;
            float all = 0.0f;
            for (uint j = 0u; j < count && far > 0.0f; ++j)
            {
                float c = SampleGeometry(taps[j].position, taps[j].normal, y.position, y.normal);
                own = j == i ? c : own;
                all += c;
            }
            float here = SampleGeometry(r.position, r.frame.n, y.position, y.normal);
            float2 shares = ResolveShares(far, count, own, all, (q.flags & kIndirectAccumulate) != 0u ? 0.0f : here);
            // Along its direction: the tap's own light from there, on the pixel's surface turned to the tap's, what a
            // filter of the light would take, bounded where the distances to the point are not. Then reconnected.
            float gain = alike ? HorizonGain(dot(r.frame.n, r.ng), dot(taps[i].normal, r.ng)) : 1.0f;
            if (shares.x > 0.0f)
            {
                AddSample(s, EvaluateAlong(r, wholeBsdf, y, taps[i].position, taps[i].normal), y.W, shares.x, gain,
                          SampleDistance(r, y));
            }
            if (shares.y > 0.0f)
            {
                AddSample(s, EvaluateReuse(r, wholeBsdf, y), y.W, shares.y, 1.0f, SampleDistance(r, y));
            }
        }
        if (s.weight > 0.0f)
        {
            float3 shaded = s.shaded;
            float3 shadedDiffuse = s.diffuse;
            float distance = s.distance / s.weight;
            if (all(isfinite(shaded)))
            {
                float3 diffuseAlbedo;
                float3 specularAlbedo;
                GuideAlbedos(r.bsdf.material, r.bsdf.wo.z, diffuseAlbedo, specularAlbedo);
                float luminance = Luminance(shaded); // exposed
                float keep = f.fireflyClamp > 0.0f && luminance > f.fireflyClamp ? f.fireflyClamp / luminance : 1.0f;
                diffuse = float4(IndirectDemodulate(shadedDiffuse * keep, diffuseAlbedo), distance);
                specular = wholeBsdf
                               ? float4(IndirectDemodulate((shaded - shadedDiffuse) * keep, specularAlbedo), distance)
                               : float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
    RWTexture2D<float4> diffuseOut = ResourceDescriptorHeap[g.diffuse];
    RWTexture2D<float4> specularOut = ResourceDescriptorHeap[g.specular];
    diffuseOut[pixel] = diffuse;
    specularOut[pixel] = specular;
}
