// air-shader-target: cs_6_6
// PathTracer.Indirect.Resolve (HybridIndirectSettings::reuseHalf, docs/architecture.md §8.35): every pixel's GI from
// the final reservoirs PathTracer.Indirect.Reuse resampled at half the resolution (IndirectFrame::rate 4: a texel's
// surface one of its 2 x 2 pixels, in turn). A pixel takes the samples of 4 texels on a spiral around it, turned at
// random per pixel and frame, whose surfaces are its own's alike (their planes within two of its footprints, their
// normals within the reuse's angle, the lobe its GI drew from; where none is, the 3 x 3 around its own texel, then the
// 2 x 2 around it with any sample) and evaluates each at its own surface (its BSDF, its normal map: the full
// resolution's detail), times the sample's W. No visibility: the texels' surfaces lie within a few pixels of it. The taps' samples are weighed against each other by the balance
// heuristic over their surfaces' densities at the sample's point (each surface's cosine towards it, x2's cosine back,
// over the squared distance: a cosine draw in area measure), so that a point one tap's surface reaches and the others
// do not counts whole from it. What no tap reaches the pixel misses: the near field its own rays would find (a leaf's
// neighbours), which a canopy showed 5 - 10% darker. Demodulated per lobe and exposed as IndirectReuse.hlsl writes its
// light (a: the samples' distance), the firefly clamp on the sum.
//   IndirectReuseConstants: primaryHits, history (StructuredBuffer<IndirectHistory>, this frame's final reservoirs at
//   the traced size), diffuse / specular (RWTexture2D<float4> at the render size).

#include "air/renderer/shader/SceneShared.h"
#include "HybridIndirectShared.h"
#include "PathTracerShared.h"
#include "ReSTIRShared.h"

[[vk::push_constant]] ConstantBuffer<IndirectReuseConstants> g : register(b0);
#define AIR_PT_INDIRECT_CONSTANTS_DECLARED 1

#include "IndirectCommon.hlsli"
#include "IndirectReuse.hlsli"

// A texel's surface counts where its plane lies within kPlaneFootprints of the pixel's footprints and its normal within
// kNormalThreshold's angle (the reuse's), with the same lobe.
static const float kPlaneFootprints = 2.0f;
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
    PrimaryHit h = LoadPrimaryHit(g.primaryHits, pixel.y * f.width + pixel.x);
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
            uint n = pass == 0u ? 9u : 4u;
            int2 corner = pass == 0u ? int2(pixel / 2u) - 1 : base;
            int width = pass == 0u ? 3 : 2;
            for (uint i = 0u; i < n; ++i)
            {
                Tap t;
                if (TakeTexel(reservoirs, q, corner + int2(int(i) % width, int(i) / width), r, wholeBsdf, footprint,
                              pass == 0u, t))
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
        for (uint i = 0u; i < count; ++i)
        {
            IndirectSample y = UnpackIndirectSample(reservoirs[taps[i].texel].reservoir);
            ReusePoint p = EvaluateReuse(r, wholeBsdf, y);
            if (!(p.target > 0.0f))
            {
                continue;
            }
            float own = 0.0f;
            float all = 0.0f;
            for (uint j = 0u; j < count; ++j)
            {
                float3 toX2 = y.position - taps[j].position;
                float d2 = max(dot(toX2, toX2), 1e-12f);
                float3 wi = toX2 * rsqrt(d2);
                float c = max(dot(taps[j].normal, wi), 0.0f) * max(-dot(y.normal, wi), 0.0f) / d2;
                own = j == i ? c : own;
                all += c;
            }
            float m = all > 0.0f ? own / all : 0.0f;
            s.shaded += m * y.W * p.value;
            s.diffuse += m * y.W * p.diffuse;
            s.distance += m * SampleDistance(r, y);
            s.weight += m;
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
