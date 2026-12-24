// TAA's fast history (Taa.hlsli): the frame blended into its reprojected last value by fastBlend. A
// still pixel's history is clipped only to a wide box around the frame's own samples, widened by the
// pixel's temporal deviation, which leaves the skewed noise of a still image alone; a moving one's as
// tightly as the result's would be, so that what moved away leaves no trail for the result to follow
// once the camera stops. Its alpha keeps the mean of the frames' squared luminance over the result's
// longer window (blend), for their temporal deviation; it starts over where the colour was clipped.

#include "Taa.hlsli"

static const float kFastClip = 3.0f; // deviations of a still pixel's samples

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.width || id.y >= g.height)
    {
        return;
    }
    RWTexture2D<float4> fast = ResourceDescriptorHeap[g.fastResult];
    Neighbourhood n = Gather(id.xy);
    float luma = Luma(n.current);
    float4 output = float4(n.current, luma * luma);
    bool reuse = g.fastHistory != kInvalidIndex && n.onScreen;
    if (g.depthResult != kInvalidIndex)
    {
        Texture2D<float> guide = ResourceDescriptorHeap[g.viewDepth];
        RWTexture2D<float> result = ResourceDescriptorHeap[g.depthResult];
        float depth = clamp(guide[n.center], 0.0f, kSkyDepth);
        reuse = reuse && g.depthHistory != kInvalidIndex;
        if (reuse)
        {
            // The guide describes the jittered camera ray. Test the unjittered colour footprint at
            // the output resolution, including when many output pixels share the same render sample.
            float2 pixel = float2(n.center) + 0.5f + float2(g.jitterX, g.jitterY);
            float2 ndc = (pixel / float2(g.renderWidth, g.renderHeight) * 2.0f - 1.0f) * float2(1.0f, -1.0f);
            float2 range = g.motionDepth != 0u ? MotionDepthRange(depth, n.depthDelta)
                                              : HistoryDepthRange(depth, ndc, g.previousZ);
            Texture2D<float> previous = ResourceDescriptorHeap[g.depthHistory];
            // Centre the gather on the exact 2 x 2 block. Hardware subpixel rounding at a texel centre
            // could otherwise choose a different block from the one used for the bilinear weights.
            float2 size = float2(g.width, g.height);
            float2 at = n.previous * size - 0.5f;
            float2 corner = floor(at);
            float4 taps = previous.GatherRed(gLinearClamp, (corner + 1.0f) / size);
            n.thin = n.thin || (!n.passed && StaysThin(taps, at - corner, n.rest));
            if (n.thin)
            {
                // (Before water too, which the next jitter shows between the blades.)
                taps = ThinHistory(taps, range);
            }
            else if ((g.motionDepth & kSeaMotionDepth) != 0u)
            {
                taps = HistoryOnSurface(taps, n.water);
                // At grazing angles successive jittered rays can hit different crests.
                // Only other water can pass here, even at an occluding silhouette.
                if (n.water && range.x <= range.y)
                {
                    float spread = smoothstep(15.0f, 60.0f, depth);
                    range *= float2(1.0f - 0.48f * spread, 1.0f + 0.92f * spread);
                }
            }
            reuse = HistoryVisible(taps, at - corner, range);
        }
        if ((g.motionDepth & kSeaMotionDepth) != 0u)
            depth = CoastalDepth(depth, n.water);
        if (g.motionDepth != 0u)
            depth = ThinDepth(depth, n.thin);
        // The second pass shares this decision without repeating the projection and four depth tests.
        result[id.xy] = reuse ? depth : -depth;
    }
    if (reuse)
    {
        Texture2D<float4> history = ResourceDescriptorHeap[g.fastHistory];
        float4 past = SampleCatmullRom(history, n.previous, float2(g.width, g.height));
        // The box takes the pixel's temporal variance too: a pixel that sees a bright sample now and
        // then has a quiet neighbourhood in most frames, which would clip that sample's light away.
        float l = Luma(past.rgb);
        float temporal = max(past.a - l * l, 0.0f);
        float3 still = kFastClip * sqrt(n.deviation * n.deviation + temporal) + 1e-4f * n.mean.x;
        // Test in the clip box's colour space. Round trips through YCoCg need not be bit exact.
        float3 halfWidth = lerp(still, g.clip * n.deviation, n.moving);
        float3 historyY = ToYCoCg(past.rgb);
        bool kept = all(abs(historyY - n.mean) <= halfWidth);
        float3 clipped = FromYCoCg(clamp(historyY, n.mean - halfWidth, n.mean + halfWidth));
        output.rgb = lerp(max(clipped, 0.0f), n.current, n.blend.y);
        output.a = kept ? lerp(past.a, luma * luma, n.blend.x) : luma * luma;
    }
    fast[id.xy] = StochasticHalf(output, id.xy);
}
