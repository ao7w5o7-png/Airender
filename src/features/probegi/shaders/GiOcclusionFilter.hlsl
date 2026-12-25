// Probe GI: the pixels' short-range occlusion (GiOcclusion.hlsl) as the composite and the probes read it: each texel's
// visibility averaged with those of the 5 x 5 texels around it on its surface (by view depth). A texel's visibility is
// its slices' over frames, a direction of 16 a frame, and what is left of the directions' differences in it differs
// from texel to texel (each takes another of the pattern's directions); under a moving camera, whose texels' histories
// are short, that came through as the light of leaves jumping from one frame to the next (sponza's potted plant,
// moving sideways 1.2 cm a frame, the irradiance view: 16 x 16 blocks that changed by more than a level over 8 frames
// 129 -> 90; the lit frame through dlss 52 -> 36, ray traced 50), for 2% of the irradiance's local contrast (the
// detail slope over 4 views 0.533 -> 0.522). Averaged where it is used instead (the composite's 5 x 5 texels around a
// pixel), the same at four times the reads.
//   GiConstants: input0 the occlusion (Texture2D<float4>: r visibility, g view depth, -1: the sky), output the
//   filtered (RWTexture2D<float2>: visibility, view depth).

#include "GiOcclusion.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

static const int kRadius = 2; // texels each way

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    int2 size = int2(OcclusionSize(f));
    if (any(int2(id.xy) >= size))
    {
        return;
    }
    Texture2D<float4> occlusion = ResourceDescriptorHeap[g.input0];
    RWTexture2D<float2> output = ResourceDescriptorHeap[g.output];
    float2 own = occlusion.Load(int3(id.xy, 0)).xy;
    if (own.y <= 0.0f)
    {
        output[id.xy] = own;
        return;
    }
    float tolerance = 0.02f * own.y + 4.0f * PixelFootprint(f, own.y);
    float sum = 0.0f;
    float weight = 0.0f;
    for (int y = -kRadius; y <= kRadius; ++y)
    {
        for (int x = -kRadius; x <= kRadius; ++x)
        {
            int2 q = clamp(int2(id.xy) + int2(x, y), int2(0, 0), size - 1);
            float2 t = occlusion.Load(int3(q, 0)).xy;
            if (t.y > 0.0f)
            {
                float w = saturate(1.0f - abs(t.y - own.y) / tolerance);
                sum += t.x * w;
                weight += w;
            }
        }
    }
    output[id.xy] = float2(weight > 0.0f ? sum / weight : own.x, own.y);
}
