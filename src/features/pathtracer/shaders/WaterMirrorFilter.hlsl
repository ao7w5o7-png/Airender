// air-shader-target: cs_6_6
// PathTracer.WaterMirror.Means, .Filter (docs/architecture.md §8.37, pathtracer.waterMirror): the mirror image of the
// water shown without a random choice, each pixel's mean over the pixels around it as wide as the ripples smear the
// image, but for the sky, of which each shows its own (MirrorLobe.hlsli), times what it counts at the pixel, into the
// frame's samples. Two steps: the mean of the 16 turns of the lobe in the pixels next to each, then those means over
// half the lobe's width, each ray and mean by how much of it this pixel's own lobe holds. No history: a frame's image
// is its own, and nothing trails behind the moving water. One thread per pixel; a step before them empties the image,
// for a pass that writes the water's pixels alone.

#include "air/renderer/shader/SceneShared.h"
#include "MirrorLobe.hlsli"
#include "WaterShared.h"

[[vk::push_constant]] ConstantBuffer<WaterMirrorFilterConstants> g : register(b0);

static const float kHalfMax = 65504.0f; // the largest finite half float

MirrorLobe LobeAt(uint4 packed, int2 pixel)
{
    float3 view = normalize(g.corner + float(pixel.x) * g.right + float(pixel.y) * g.down);
    return MirrorLobeOf(view, MirrorLobeDirection(packed), MirrorLobeSpread(packed));
}

// The rays around a pixel whose own image is `width` pixels wide, each by its MirrorShare and MirrorReuse.
struct Around
{
    float3 hits; // the light of those that met a thing
    float hitShares;
    float3 skies; // of those that left
    float skyShares;
};

Around RaysAround(Texture2D<float4> image, int2 pixel, float width)
{
    Texture2D<uint4> lobes = ResourceDescriptorHeap[g.lobes];
    MirrorLobe lobe = LobeAt(lobes[pixel], pixel);
    Around r = (Around)0;
    int reach = MirrorSmear(width) > 0.0f ? kMirrorFilterReach : 0;
    for (int y = -reach; y <= reach; ++y)
    {
        for (int x = -reach; x <= reach; ++x)
        {
            int2 at = pixel + int2(x, y);
            if (any(at < 0) || at.x >= int(g.width) || at.y >= int(g.height))
            {
                continue;
            }
            float4 there = image[at];
            float share = there.a != 0.0f ? MirrorShare(x, y, min(width, abs(there.a) - 1.0f)) : 0.0f;
            if (share > 0.0f && any(at != pixel))
            {
                share *= MirrorReuse(MirrorTurn(uint(at.x), uint(at.y)),
                                     MirrorPlace(lobe, MirrorLobeDirection(lobes[at])));
            }
            if (there.a > 0.0f)
            {
                r.skies += share * there.rgb;
                r.skyShares += share;
            }
            else
            {
                r.hits += share * there.rgb;
                r.hitShares += share;
            }
        }
    }
    return r;
}

// The image at `pixel`, whose own ray brought `own`.
float3 SpreadImage(Texture2D<float4> image, int2 pixel, float4 own, float width, uint4 packed)
{
    Texture2D<uint4> lobes = ResourceDescriptorHeap[g.lobes];
    MirrorLobe lobe = LobeAt(packed, pixel);
    Texture2D<float4> means = ResourceDescriptorHeap[g.means];
    float4 sum = means[pixel];
    float shares = 1.0f;
    float3 skies = float3(0.0f, 0.0f, 0.0f);
    float skyShares = 0.0f;
    float reach = MirrorTapReach(width);
    if (reach > 0.5f) // else every tap rounds to the pixel
    {
        float2 up = float2(g.right.y, g.down.y); // the world's on the screen; any for a camera that looks along it
        up = dot(up, up) > 1e-12f ? normalize(up) : float2(0.0f, -1.0f);
        float2 side = float2(-up.y, up.x) * min(lobe.deviation.x / lobe.deviation.y, 1.0f);
        for (uint i = 0u; i < kMirrorTaps; ++i)
        {
            float2 tap = MirrorTap(i);
            int2 at = pixel + int2(round(reach * (tap.x * side + tap.y * up)));
            if (any(at < 0) || at.x >= int(g.width) || at.y >= int(g.height))
            {
                continue;
            }
            float4 there = image[at];
            if (there.a == 0.0f)
            {
                continue; // no water
            }
            float2 apart = MirrorPlace(lobe, MirrorLobeDirection(lobes[at]));
            float share = MirrorTapShare(length(tap), width, abs(there.a) - 1.0f, apart);
            if (share > 0.0f)
            {
                sum += share * means[at];
                shares += share;
                if (there.a > 0.0f)
                {
                    skies += share * there.rgb;
                    skyShares += share;
                }
            }
        }
    }
    sum /= shares;
    if (own.a > 0.0f)
    {
        return MirrorMean(sum.rgb, sum.a, own.rgb);
    }
    if (sum.a >= 1.0f)
    {
        return sum.rgb;
    }
    if (skyShares <= 0.0f)
    {
        Around r = RaysAround(image, pixel, width);
        skies = r.skies;
        skyShares = r.skyShares;
    }
    return skyShares > 0.0f ? MirrorMean(sum.rgb, sum.a, skies / skyShares) : sum.rgb / max(sum.a, 1e-3f);
}

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    if (pixel.x >= g.width || pixel.y >= g.height)
    {
        return;
    }
    if (g.step == kMirrorStepClear)
    {
        RWTexture2D<float4> empty = ResourceDescriptorHeap[g.image];
        empty[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    Texture2D<float4> image = ResourceDescriptorHeap[g.image];
    float4 own = image[pixel];
    float width = abs(own.a) - 1.0f; // 0 in the texture: no mirrored water
    if (width < 0.0f)
    {
        return;
    }
    if (g.step == kMirrorStepMeans)
    {
        Around r = RaysAround(image, int2(pixel), width);
        RWTexture2D<float4> means = ResourceDescriptorHeap[g.means];
        means[pixel] = float4(r.hits, r.hitShares) / (r.hitShares + r.skyShares);
        return;
    }
    Texture2D<uint4> lobes = ResourceDescriptorHeap[g.lobes];
    uint4 packed = lobes[pixel];
    float3 light = SpreadImage(image, int2(pixel), own, width, packed) * MirrorLobeWeight(packed);
    RWTexture2D<float4> samples = ResourceDescriptorHeap[g.samples];
    samples[pixel] += float4(light * g.toSamples, 0.0f);
    if (g.surfaceLight != kInvalidIndex)
    {
        // Mode B: the light the reflections' screen hits read (WaterRefract.hlsl).
        RWTexture2D<float4> surfaceLight = ResourceDescriptorHeap[g.surfaceLight];
        float4 shown = surfaceLight[pixel];
        surfaceLight[pixel] = float4(min(shown.rgb + light, kHalfMax), shown.a);
    }
}
