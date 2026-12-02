// Screen-space reflections: the resolved light (SsrResolve.hlsl; the fallback as far as too few rays fitted) blended
// into a history that follows the surface (the motion vectors, where last frame's view depth there is the surface's),
// clipped to the resolved light's 3 x 3 neighbourhood (mean +- a few deviations, more for rough surfaces, whose
// light changes less with the view): a reflection moves over its surface as the camera moves, and an unclipped
// history trailed it. This frame's light comes in a step at a time (kStep) where it is far brighter than what the
// pixel kept and than what its whole neighbourhood shows: one ray of a rough lobe that met a sunlit floor among
// eight that did not shone 20% of its light for a frame, and the clip took it away again the next (the gold
// thread of sponza's curtains flashed to 4 times its light every few frames); light the whole neighbourhood shows
// comes in at once.
//   SsrConstants: depth, normalRoughness, motion, irradiance, input0 the resolved light (Texture2D<float4>),
//   input1 last frame's history (Texture2D<float4>, kInvalidIndex: none), output0 this frame's (RWTexture2D<float4>:
//   rgb times kSsrLightScale, a the view depth, 0: no specular light kept).

#include "SsrCommon.hlsli"

static const float kDepthTolerance = 0.02f; // relative
static const float kClipMirror = 1.0f;     // deviations the history may lie from the mean, smooth surfaces
static const float kClipRough = 3.0f;      // at maxRoughness
// This frame's light at most this many times the brighter of the light kept and the neighbourhood's (its mean less
// a deviation: what all of it shows).
static const float kStep = 2.0f;

SamplerState gLinearClamp : register(s0); // the device's static samplers

float3 Current(SsrFrame f, Texture2D<float4> resolved, int2 pixel)
{
    float4 r = resolved.Load(int3(pixel, 0));
    return lerp(Fallback(f, uint2(pixel)) * kSsrLightScale, r.xyz, r.w);
}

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
    Texture2D<float4> resolved = ResourceDescriptorHeap[g.input0];
    float3 current = Current(f, resolved, int2(id.xy));
    float3 result = current;
    if (f.history != 0u && g.input1 != 0xFFFFFFFFu)
    {
        float2 size = float2(f.width, f.height);
        Texture2D<float2> motion = ResourceDescriptorHeap[g.motion];
        float2 previous = float2(id.xy) + 0.5f + motion.Load(int3(id.xy, 0));
        if (all(previous >= 0.0f) && all(previous < size))
        {
            Texture2D<float4> history = ResourceDescriptorHeap[g.input1];
            float3 view;
            float3 p = PixelPosition(f, id.xy, z, view);
            float expected = CameraProject(f.previousCamera, p, size).z;
            float pastZ = history.Load(int3(uint2(previous), 0)).w;
            if (abs(pastZ - expected) < kDepthTolerance * expected + 2.0f * PixelFootprint(f, expected))
            {
                float3 past = history.SampleLevel(gLinearClamp, previous / size, 0.0f).xyz;
                float3 m1 = float3(0.0f, 0.0f, 0.0f);
                float3 m2 = float3(0.0f, 0.0f, 0.0f);
                for (int dy = -1; dy <= 1; ++dy)
                {
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        int2 q = clamp(int2(id.xy) + int2(dx, dy), int2(0, 0), int2(size) - 1);
                        float3 c = Current(f, resolved, q);
                        m1 += c;
                        m2 += c * c;
                    }
                }
                m1 /= 9.0f;
                float3 sigma = sqrt(max(m2 / 9.0f - m1 * m1, 0.0f));
                float k = lerp(kClipMirror, kClipRough, saturate(nr.w / max(f.maxRoughness, 1e-3f)));
                past = clamp(past, m1 - k * sigma, m1 + k * sigma);
                float limit = kStep * max(Luminance(past), Luminance(max(m1 - sigma, 0.0f)));
                float luminance = Luminance(current);
                if (luminance > limit && limit > 0.0f)
                {
                    current *= limit / luminance;
                }
                result = lerp(past, current, f.historyBlend);
            }
        }
    }
    output[id.xy] = float4(result, z);
}
