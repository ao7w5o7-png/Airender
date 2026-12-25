// The real-time clouds' layer at the render's size (docs/architecture.md §8.19): the pixels this frame
// marched (CloudMarch.hlsl, one per block) blend into their history, the others follow theirs back
// to the previous frame along the depth the clouds' light comes from, clamped to the march's
// neighbourhood where parallax may have brought other clouds into view. Newly
// exposed edges use the current march, without resampling the volume.

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/CloudMarchShared.h"

[[vk::push_constant]] ConstantBuffer<CloudMarchConstants> g : register(b0);

#include "CloudMarch.hlsli"

static const float kCloudFreshBlend = 0.5f; // weight of a newly marched pixel against its history
static const float3 kCloudLuma = float3(0.2126f, 0.7152f, 0.0722f);

// The march undersamples a grazing silhouette. Estimate its tangent from the
// transmission gradient, or from radiance where two lit lobes overlap. Use the
// same positive weights for premultiplied light and transmission to avoid halos.
float4 FilterCloudEdge(Texture2D<float4> marched, float2 uv, float2 texel, float4 center)
{
    float2 r = 0.75f * texel;
    float4 a = marched.SampleLevel(gLinearClamp, uv - r, 0.0f);
    float4 b = marched.SampleLevel(gLinearClamp, uv + float2(r.x, -r.y), 0.0f);
    float4 c = marched.SampleLevel(gLinearClamp, uv + float2(-r.x, r.y), 0.0f);
    float4 d = marched.SampleLevel(gLinearClamp, uv + r, 0.0f);
    float4 avg = (a + b + c + d) * 0.25f;
    float4 dx = 0.5f * ((b - a) + (d - c));
    float4 dy = 0.5f * ((c - a) + (d - b));
    float2 opacity = float2(dx.a, dy.a);
    float2 light = float2(dot(dx.rgb, kCloudLuma), dot(dy.rgb, kCloudLuma)) /
                   (1.0f + dot(avg.rgb + center.rgb, kCloudLuma));
    float2 grad = dot(opacity, opacity) > dot(light, light) ? opacity : light;
    float magnitude = dot(grad, grad);
    float edge = smoothstep(0.008f, 0.16f, magnitude);
    // At isolated peaks opposite gradients cancel. Reduce one-texel speckles
    // without filtering low-contrast variations in the body.
    float peak = smoothstep(0.17f, 0.55f, abs(avg.a - center.a));
    float4 result = lerp(center, avg, 0.42f * peak * (1.0f - edge));
    float4 lo = min(center, min(min(a, b), min(c, d)));
    float4 hi = max(center, max(max(a, b), max(c, d)));
    if (edge > 0.0f)
    {
        float2 tangent = float2(-grad.y, grad.x) * rsqrt(max(magnitude, 1e-6f)) * texel;
        float4 nearPair = marched.SampleLevel(gLinearClamp, uv - 0.65f * tangent, 0.0f) +
                          marched.SampleLevel(gLinearClamp, uv + 0.65f * tangent, 0.0f);
        float4 farPair = marched.SampleLevel(gLinearClamp, uv - 1.3f * tangent, 0.0f) +
                         marched.SampleLevel(gLinearClamp, uv + 1.3f * tangent, 0.0f);
        result = lerp(result, center * 0.28f + nearPair * 0.24f + farPair * 0.12f, edge);
        if (CloudCameraMoving())
        {
            // Counter the widening of a bright moving edge between rays. Limit
            // the correction to the footprint already sampled for the tangent.
            result = lerp(result, clamp(result + (result - avg) * 0.30f, lo, hi), edge);
        }
    }
    return result;
}

// Catmull-Rom keeps a drifting silhouette from blurring a little more on each reprojection.
// Fold the two central weights on each axis into one bilinear sample.
float4 SampleCloudCubic(Texture2D<float4> history, float2 position, float2 size, bool fiveTaps)
{
    float2 center = floor(position - 0.5f) + 0.5f;
    float2 f = position - center;
    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);
    float2 w12 = w1 + w2;
    float2 p0 = (center - 1.0f) / size;
    float2 p3 = (center + 2.0f) / size;
    float2 p12 = (center + w2 / w12) / size;
    float4 centerTap = history.SampleLevel(gLinearClamp, p12, 0.0f);
    float4 x = history.SampleLevel(gLinearClamp, float2(p0.x, p12.y), 0.0f) * w0.x +
               history.SampleLevel(gLinearClamp, float2(p3.x, p12.y), 0.0f) * w3.x;
    float4 y = history.SampleLevel(gLinearClamp, float2(p12.x, p0.y), 0.0f) * w0.y +
               history.SampleLevel(gLinearClamp, float2(p12.x, p3.y), 0.0f) * w3.y;
    if (fiveTaps)
    {
        // Add the two 1D filters, counting their shared centre once. This keeps
        // constant colour and either axis exact with five taps instead of nine.
        return x + y + centerTap * (w12.x + w12.y - 1.0f);
    }
    float4 sum = x * w12.y + y * w12.x + centerTap * (w12.x * w12.y);
    sum += history.SampleLevel(gLinearClamp, float2(p0.x, p0.y), 0.0f) * (w0.x * w0.y);
    sum += history.SampleLevel(gLinearClamp, float2(p3.x, p0.y), 0.0f) * (w3.x * w0.y);
    sum += history.SampleLevel(gLinearClamp, float2(p0.x, p3.y), 0.0f) * (w0.x * w3.y);
    sum += history.SampleLevel(gLinearClamp, float2(p3.x, p3.y), 0.0f) * (w3.x * w3.y);
    return sum;
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.layerWidth || id.y >= g.layerHeight)
    {
        return;
    }
    FrameData f = LoadFrame();
    Texture2D<float4> marched = ResourceDescriptorHeap[g.marched];
    Texture2D<float2> marchedDepth = ResourceDescriptorHeap[g.marchedDepth];
    float2 offset = CloudPixelOffset();
    int2 cell = int2(id.xy / kCloudStride);
    int2 last = int2(g.width, g.height) - 1;
    float proximity = 0.0f;
    bool fresh = !CloudCameraMoving() && all(float2(id.xy % kCloudStride) == offset);
    if (CloudCameraMoving())
    {
        // Centre the clipping neighbourhood on the nearest ray, including
        // across a wrap of the projected grid by one block.
        cell = int2(floor((float2(id.xy) - offset) / float(g.stride) + 0.5f));
        // A ray near this pixel carries more new information than the
        // interpolated value halfway between two rays.
        float2 delta = float2(id.xy) - offset - float2(clamp(cell, int2(0, 0), last)) * float(g.stride);
        proximity = exp2(-0.69f * dot(delta, delta));
    }
    // This frame's march around the pixel: upsampled (march texel i is layer pixel stride * i + offset) and
    // its neighbourhood's range.
    float2 uv = ((float2(id.xy) - offset) / float(g.stride) + 0.5f) / float2(g.width, g.height);
    float4 current = fresh ? marched[uint2(min(cell, last))] : marched.SampleLevel(gLinearClamp, uv, 0.0f);
    float2 depths = fresh ? marchedDepth[uint2(min(cell, last))] : marchedDepth.SampleLevel(gLinearClamp, uv, 0.0f);
    float depth = depths.x;
    float spread = 0.0f;
    float4 bilinear = current;
    if (CloudCameraMoving())
    {
        // Undo the opacity weighting after bilinear interpolation. A clear
        // ray's arbitrary fallback depth must not drag the silhouette with it.
        // Follow the nearer part of the light, which translation carries
        // furthest (CloudFrontDepth), and note how far apart its parts drift.
        float2 moments = depths / CloudDepthWeight(current.a);
        depth = CloudFrontDepth(moments.x, moments.y);
        spread = CloudDepthSpread(moments.x, moments.y);
    }
    // Even an untraced deck pixel needs current light during translation.
    // Preserve the stationary deck's full cubic filter and Bayer accumulation.
    bool filterMotion = CloudCameraMoving() || f.clouds.cumulus != 0u;
    if (filterMotion)
    {
        // Give a traced subpixel more weight while converging. Only the new
        // samples are filtered, so stationary detail does not blur each frame.
        float weight = fresh && g.history != kInvalidIndex ? 0.38f : 1.0f;
        weight *= 1.0f - (0.52f + 0.23f * g.interleave) * proximity;
        float2 marchSize = float2(g.width, g.height);
        current = lerp(current, FilterCloudEdge(marched, uv, rcp(marchSize), current), weight);
    }
    float4 result = current;
    if (g.history != kInvalidIndex)
    {
        float2 size = float2(f.width, f.height);
        float3 d = CameraRayDirection(f.camera, float2(id.xy) + 0.5f, size);
        // Where the clouds there were last frame, before the wind carried them on.
        float3 wind = float3(g.windStepX, 0.0f, g.windStepZ);
        float3 before = Xyz(f.camera.position) + d * depth - wind;
        float2 previous = CameraProject(f.previousCamera, before, 1.0f, size);
        if (all(previous >= 0.0f) && all(previous < size))
        {
            float4 lo = current;
            float4 hi = current;
            for (int dy = -1; dy <= 1; ++dy)
            {
                for (int dx = -1; dx <= 1; ++dx)
                {
                    float4 n = marched[uint2(clamp(cell + int2(dx, dy), int2(0, 0), last))];
                    lo = min(lo, n);
                    hi = max(hi, n);
                }
            }
            if (CloudCameraMoving())
            {
                // Use the same cubic filter on the moving grid and its history.
                // Bound the correction by traced neighbours so ringing cannot
                // turn a transparent gap into a false opaque edge.
                float2 marchSize = float2(g.width, g.height);
                float4 cubic = SampleCloudCubic(marched, uv * marchSize, marchSize, true);
                current = clamp(current + (cubic - bilinear) * (0.85f + 0.04f * g.interleave), lo, hi);
            }
            // Keep sub-block features while still. During motion even an untraced pixel needs new light,
            // particularly when the old depth belongs to a different cloud behind the visible one.
            float2 farPrevious = CameraProject(f.previousCamera, d, 0.0f, size);
            float parallax = length(previous - farPrevious);
            Texture2D<float4> history = ResourceDescriptorHeap[g.history];
            float4 sampled = SampleCloudCubic(history, previous, size, filterMotion);
            float replace = 0.0f;
            if (filterMotion)
            {
                Texture2D<float> historyDepth = ResourceDescriptorHeap[g.historyDepth];
                float old = historyDepth.SampleLevel(gLinearClamp, previous / size, 0.0f);
                float expected = length(before - Xyz(f.previousCamera.position));
                float mismatch = CloudDepthMismatch(old, expected);
                float motion = max(g.viewMotion, length(previous - (float2(id.xy) + 0.5f)));
                // Depth alone is ambiguous at a translucent silhouette. Reject changes
                // of opacity too, including a newly revealed patch of sky.
                float reject = max(smoothstep(0.04f, 0.22f, mismatch),
                                   smoothstep(0.09f, 0.32f, abs(current.a - sampled.a)));
                float moving = smoothstep(0.04f, 0.65f, motion + parallax);
                // A turn can carry a perfectly aligned edge many pixels. Only the
                // depth-dependent part of its displacement risks a parallax trail.
                float translation = smoothstep(0.1f, 1.5f, parallax);
                // Let the fine fringe converge through a turn. Keep the stronger
                // refresh and rejection rates where translation reveals new cloud.
                float refresh = lerp(0.12f, 0.16f, translation);
                replace = max(moving * max(refresh, lerp(0.18f, 1.0f, translation) * reject),
                              smoothstep(1.5f, kCloudHistoryLimit, parallax));
                if (CloudCameraMoving())
                {
                    // Compare the history with the range of the rays around the pixel rather than with their
                    // interpolation: a thin edge that moved by a fraction of a pixel stays within it, newly
                    // uncovered sky and a cloud that moved on do not. Translation alone does not invalidate a
                    // matching layer (CloudMarchShared.h).
                    float conflict =
                        CloudHistoryConflict(current.a, sampled.a, lo.a, hi.a, dot(sampled.rgb, kCloudLuma),
                                             dot(lo.rgb, kCloudLuma), dot(hi.rgb, kCloudLuma), mismatch);
                    // Below a tenth of a pixel of parallax a turn keeps the stationary tests. A cloud that moved on
                    // conflicts at any parallax: the pixel it left sees past it to a depth near the horizon.
                    replace = CloudMovingReplace(replace, conflict, parallax, proximity, g.interleave);
                    // Preserve fine detail between nearby samples during turns.
                    // Fall back to the normal rejection rate for local parallax.
                    float reuse = g.interleave * (1.0f - translation);
                    // Resolve the new grid quickly at the start of a turn, then
                    // reduce variations from alternating subpixel locations.
                    float settled = smoothstep(3.0f, 10.0f, g.panFrames);
                    float refreshPan = lerp(0.04f + 0.34f * proximity, 0.006f + 0.096f * proximity, settled);
                    replace = lerp(max(replace, 0.11f), refreshPan, reuse);
                }
                // The history drifts from the light it holds: translation moves the distances that light comes
                // from apart, and the history follows the base density while the detail eroding its fringes moves
                // on over it. Bound the trail that leaves (CloudMarchShared.h).
                float2 slipped = CameraProject(f.previousCamera, before - CloudDetailSlip(wind), 1.0f, size);
                replace = max(replace, CloudDriftRefresh(parallax * spread, length(slipped - previous)));
            }
            float clip = max(replace, saturate((parallax - 0.25f) / 0.75f));
            float4 past = lerp(sampled, clamp(sampled, lo, hi), clip);
            result = lerp(past, current, lerp(fresh ? kCloudFreshBlend : 0.0f, 1.0f, replace));
            result.rgb = max(result.rgb, 0.0f);
            result.a = saturate(result.a);
        }
    }
    RWTexture2D<float4> layer = ResourceDescriptorHeap[g.target];
    RWTexture2D<float> layerDepth = ResourceDescriptorHeap[g.targetDepth];
    layer[id.xy] = result;
    layerDepth[id.xy] = depth;
}
