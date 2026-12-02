// Screen-space reflections: every smooth pixel's reflected light from the rays around it (SsrTrace.hlsl), at full
// resolution: the 3 x 3 half resolution rays around, each a sample of this pixel's lobe towards the point it hit (its
// light as seen from here; a ray that took the fallback a direction), weighed by this pixel's lobe density that way
// over the density the ray was drawn with (Stachowiak 2015) and by how well its pixel's surface fits this one's
// (plane, normal). Mirror-like pixels reuse rays without the density ratio, which is all but zero off the mirror
// direction. The rays count as far as enough of them fit the pixel (kFullSupport): smooth pixels scattered among
// rough ones (gold thread in a curtain) trace a ray only on the frames their turn comes and find one or two rays
// around, some frames none; that estimate of one sample, bright or dark by the frame, flashed (sponza through dlss,
// a still camera, `aircli flicker`: the spots of the displayed frame that change from frame to frame or slowly
// 258 -> 120, 111 without any rays; where the rays are dense, material_grid and cornell_box, their light against
// the path tracer's changed by a hundredth).
//   SsrConstants: depth, normalRoughness, input0 the rays' light (Texture2D<float4>), input1 their directions
//   (Texture2D<uint>), output0 the reflected light (RWTexture2D<float4>: rgb times kSsrLightScale, a how far the
//   rays are to be taken for it, the rest the fallback: 0 where none fitted).

#include "SsrCommon.hlsli"

// The rays that fit a pixel (by plane and normal, of the 9 around) from which their light is taken whole: all of
// them; fewer: in proportion, the rest the fallback.
static const float kFullSupport = 9.0f;

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    SsrFrame f = LoadFrame();
    if (id.x >= f.width || id.y >= f.height)
    {
        return;
    }
    RWTexture2D<float4> output = ResourceDescriptorHeap[g.output0];
    Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.normalRoughness];
    float z = depth.Load(int3(id.xy, 0));
    float4 nr = normalRoughness.Load(int3(id.xy, 0));
    if (!IsSurface(z) || TracedWeight(f, nr.w) <= 0.0f || dot(nr.xyz, nr.xyz) <= 0.0f)
    {
        output[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    Texture2D<float4> light = ResourceDescriptorHeap[g.input0];
    Texture2D<uint> directions = ResourceDescriptorHeap[g.input1];
    float3 view;
    float3 p = PixelPosition(f, id.xy, z, view);
    float3 n = normalize(nr.xyz);
    Basis basis = MakeBasis(n);
    float3 wo = ToLocal(basis, -view);
    wo.z = max(wo.z, 1e-4f);
    float alpha = Alpha(nr.w);
    bool mirror = nr.w < kMirrorRoughness;
    float footprint = PixelFootprint(f, z);
    int2 half = int2((f.width + 1u) / 2u, (f.height + 1u) / 2u);
    int2 centre = int2(id.xy / 2u);
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float weight = 0.0f;
    float support = 0.0f;
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = centre + int2(dx, dy);
            if (any(q < 0) || any(q >= half))
            {
                continue;
            }
            float4 s = light.Load(int3(q, 0));
            if (s.w < 0.0f)
            {
                continue;
            }
            uint2 pixel = min(TracedPixel(uint2(q), f.frameIndex), uint2(f.width - 1u, f.height - 1u));
            float zq = depth.Load(int3(pixel, 0));
            float4 nrq = normalRoughness.Load(int3(pixel, 0));
            float3 viewQ;
            float3 pq = PixelPosition(f, pixel, zq, viewQ);
            float3 nq = normalize(nrq.xyz);
            float plane = abs(dot(pq - p, n));
            float w = saturate(1.0f - plane / (0.02f * z + 2.0f * footprint)) * pow(saturate(dot(n, nq)), 16.0f);
            if (w <= 0.0f)
            {
                continue;
            }
            float3 ray = UnpackDirection(directions.Load(int3(q, 0)));
            float3 toHit = s.w >= kSsrFarHit ? ray : pq + ray * s.w - p;
            float3 l = ToLocal(basis, normalize(toHit));
            if (l.z <= 0.0f)
            {
                continue;
            }
            support += w;
            if (!mirror)
            {
                // This pixel's lobe density towards the hit over the density the ray was drawn with at its pixel.
                Basis basisQ = MakeBasis(nq);
                float3 woQ = ToLocal(basisQ, -viewQ);
                woQ.z = max(woQ.z, 1e-4f);
                float drawn = GgxVndfReflectionPdf(woQ, ToLocal(basisQ, ray), Alpha(nrq.w));
                w *= GgxVndfReflectionPdf(wo, l, alpha) / max(drawn, 1e-6f);
            }
            sum += s.xyz * w;
            weight += w;
        }
    }
    output[id.xy] =
        weight > 0.0f ? float4(sum / weight, saturate(support / kFullSupport)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
}
