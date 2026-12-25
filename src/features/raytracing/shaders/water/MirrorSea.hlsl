// Restore only this frame's mirror rays after reconstruction. The layer
// packs radiance times footprint weight. Zero alone denotes a solid or sky.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"

SamplerState gLinearClamp : register(s0);
[[vk::push_constant]] ConstantBuffer<MirrorSeaConstants> g : register(b0);

// Quadratic B-spline over the three gradient cells straddling the pixel.
float3 CellWeights(float t)
{
    float a = .5f * (1.f - t) * (1.f - t);
    float b = .5f * t * t;
    return float3(a, 1.f - a - b, b);
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.width || id.y >= g.height)
        return;
    Texture2D<float4> layer = ResourceDescriptorHeap[g.layer];
    float2 size = float2(g.renderWidth, g.renderHeight);
    float2 p = (float2(id.xy) + .5f) * size / float2(g.width, g.height) - float2(g.jitterX, g.jitterY);
    float2 base = floor(p - .5f);
    float2 uv = (base + 1.f) / size;
    // Interpolate the binary mask separately from the encoded footprint.
    // Gather order is lower left, lower right, upper right, upper left.
    float4 alpha = layer.GatherAlpha(gLinearClamp, uv);
    if (!any(alpha > 0.f))
        return;
    float2 t = frac(p - .5f);
    float4 mask = step(.25f, alpha);
    float coverage = lerp(lerp(mask.w, mask.z, t.x), lerp(mask.x, mask.y, t.x), t.y);
    if (coverage <= .001f)
        return;
    float mean = lerp(lerp(alpha.w, alpha.z, t.x), lerp(alpha.x, alpha.y, t.x), t.y) / coverage;
    float spread = saturate(2.f * (1.f - mean));

    // Estimate the orientation of the reflected edges in perceptual light.
    // Reject cells containing land, sky or a hull. Their black placeholder
    // in the layer says nothing about the direction of a wave.
    const float3 luma = float3(.2126f, .7152f, .0722f);
    int2 last = int2(size) - 1;
    float light[4][4];
    [unroll]
    for (int j = 0; j < 4; ++j)
    {
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            float4 tap = layer[clamp(int2(base) + int2(i, j) - 1, 0, last)];
            float y = dot(tap.rgb, luma);
            light[j][i] = tap.a > .25f ? sqrt(max(0.f, y) / max(tap.a, .5f)) : -1.f;
        }
    }

    // Accumulate the symmetric structure tensor (xx, xy, yy). The mixed
    // difference catches a checkerboard whose first derivatives cancel.
    float3 wx = CellWeights(t.x), wy = CellWeights(t.y);
    float3 tensor = 0.f;
    float energy = 0.f;
    [unroll]
    for (int y = 0; y < 3; ++y)
    {
        [unroll]
        for (int x = 0; x < 3; ++x)
        {
            float a = light[y][x], b = light[y][x + 1], c = light[y + 1][x], d = light[y + 1][x + 1];
            float w = min(min(a, b), min(c, d)) < 0.f ? 0.f : wx[x] * wy[y];
            float gx = b - a + d - c, gy = c - a + d - b;
            float crossDiff = a - b - c + d;
            tensor += w * (float3(gx * gx, gx * gy, gy * gy) + .25f * crossDiff * crossDiff * float3(1, 0, 1));
            energy += w * (a * a + b * b + c * c + d * d);
        }
    }

    // Use the trace-normalized tensor directly as an elliptical Gaussian
    // metric. For a line its eigenvalues are 1 across the edge and 0 along
    // it. Where there is no dominant direction, suppress isolated glints.
    // The coefficients are inverse variances scaled by log2(e) / 2.
    float trace = tensor.x + tensor.z;
    tensor /= max(trace, 1e-8f);
    float detail = smoothstep(.006f, .145f, trace / (energy + .0001f));
    float disorder = saturate(4.f * (tensor.x * tensor.z - tensor.y * tensor.y));
    float normal = lerp(2.60f, 1.26f, detail);
    float tangent = lerp(normal, lerp(.55f, .35f, spread), detail);
    float3 metric = float3(1, 0, 1) * tangent + tensor * ((normal - tangent) * (1.f - .76f * disorder));

    float4 sea = 0.f;
    [unroll]
    for (int j = -2; j <= 3; ++j)
    {
        [unroll]
        for (int i = -2; i <= 3; ++i)
        {
            if ((i == -2 || i == 3) && (j == -2 || j == 3))
                continue;
            float2 delta = float2(i, j) - t;
            float q = dot(metric, float3(delta.x * delta.x, 2.f * delta.x * delta.y, delta.y * delta.y));
            float4 tap = layer[clamp(int2(base) + int2(i, j), 0, last)];
            // A sunlit facet must not flood the dark side of a reflected edge.
            // Apply the same influence to radiance and weight so a uniform
            // patch retains its scene-linear value at any exposure.
            float y = dot(tap.rgb, luma);
            float influence = rsqrt(1.f + 3.f * max(0.f, y) / max(tap.a, .5f));
            sea += (exp2(-q) * influence) * tap;
        }
    }

    // Resolve supplies an unreflected backdrop under the mirror. Only a
    // fractional silhouette can admit that colour, never solid water.
    RWTexture2D<float4> output = ResourceDescriptorHeap[g.output];
    float3 color = sea.rgb / max(sea.a, .00001f);
    if (coverage < 1.f)
        color = lerp(output[id.xy].rgb, color, coverage);
    output[id.xy] = float4(color, 1.f);
}
