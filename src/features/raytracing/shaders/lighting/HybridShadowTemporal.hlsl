// Hybrid.ShadowTemporal (docs/architecture.md §8.34): the sun's visibility accumulated over frames along the
// surfaces' motion. Last frame's history is read where this pixel's point was (HybridSurfaces' motion), from the taps
// around it that held the same surface (depth in that view, normal: one texel at rest, else Catmull-Rom where all did,
// else those of the bilinear 2 x 2), and takes this frame's ray, up to maxHistory rays (8 frames while the surface
// moves across the screen). A pixel at rest (the camera and its point still) holds the mean over its footprint instead,
// whatever surfaces the frame's jitter puts its samples on: a canopy's leaves and the sky between them, grass blades
// and the ground. A ray counts by its sample's sun light against the history's mean of it, so that the visibility times
// each sample's light is on average the mean of their products, also where the lit samples are the bright ones. A
// history the rays around the pixel (counted so too) depart from (a shadow that moved, a leaf blown into the sun) is
// clamped to the range they show and keeps few frames; one they agree with is kept as it is. Visibility, not light: the
// textures and normal detail the sun's light shows stay out of it, sharp. Writes visibility, its second moment, the
// blocker distance and the rays in the history, and the mean sun light of those rays.

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "HybridShared.h"

[[vk::push_constant]] ConstantBuffer<HybridTemporalConstants> g : register(b0);

AIR_CONST float kDepthTolerance = 0.03f; // relative difference of a surface's depths that still is the same surface
AIR_CONST float kNormalTolerance = 0.8f; // cosine between the normals of one surface's samples
// The frames a stale history keeps once clamped: the next rays take over within a few frames.
AIR_CONST float kStaleFrames = 2.0f;
// The frames a history keeps at most while its surface moves across the screen (more than kStillMotion pixels a
// frame). Read between texels, a thin shadow loses contrast every frame (no interpolation keeps a line a pixel wide),
// which the rays make up only at the history's pace: with 32 frames a rod's shadow on a floor faded while the camera
// moved, and it and the shadows' edges were still soft 30 frames after it stopped.
AIR_CONST float kMovingFrames = 8.0f;
AIR_CONST float kStillMotion = 0.1f;
// A pixel whose point moved less than this (pixels a frame) under a camera that stayed where it was (stillFrames)
// rests: last frame's texel there saw the same footprint. Its history is the mean of the footprint's samples,
// whichever surface each hit: tested sample by sample, the frame's jitter moved a still camera's samples across thin
// leaves', twigs' and blades' edges, the test failed, and the pixel started again from one binary ray (terrain_forest
// flickered 9 points more than under the kernel's sun). Only a depth far from the other (a mountain behind a twig,
// HybridSameFootprint) starts it again. A history from before the camera stopped that holds another surface than this
// frame's sample counts as stillFrames frames at most: kept whole, a move's last few rays of one surface stayed in a
// footprint's mean for tens of frames, and the image 30 frames after a flight departed from a still camera's twice as
// far (sponza's plants).
AIR_CONST float kRestingMotion = 0.01f;

// The weights of the 4 taps around a fraction f along an axis: Catmull-Rom (Keys' cubic, a = -1/2). It reproduces
// quadratics, so a history read through it does not spread frame after frame; bilinear taps add f (1 - f) of a
// pixel's variance a frame, and over a move a 32-frame history blurred the shadows' edges by about 2 pixels, which
// stayed for as many frames after the camera stopped.
float4 CatmullRomWeights(float f)
{
    float f2 = f * f;
    float f3 = f2 * f;
    return float4(-0.5f * f3 + f2 - 0.5f * f, 1.5f * f3 - 2.5f * f2 + 1.0f, -1.5f * f3 + 2.0f * f2 + 0.5f * f,
                  0.5f * f3 - 0.5f * f2);
}

// Whether last frame's texel `tap` held this pixel's surface (the point's depth in that view, the normal; at rest its
// footprint: HybridSameFootprint, or the sky over which its history was kept) and a visibility; `h` its history,
// `strict` whether it held the very surface (as when moving).
bool SameSurface(int2 tap, uint2 size, float depth, float3 normal, bool resting, out float4 h, out bool strict)
{
    h = float4(-1.0f, 0.0f, 0.0f, 0.0f);
    strict = false;
    if (any(tap < 0) || any(tap >= int2(size)))
    {
        return false;
    }
    Texture2D<float> previousDepth = ResourceDescriptorHeap[g.previousDepth];
    Texture2D<float2> previousNormal = ResourceDescriptorHeap[g.previousNormal];
    Texture2D<float4> previousHistory = ResourceDescriptorHeap[g.previousHistory];
    h = previousHistory[uint2(tap)];
    float d = previousDepth[uint2(tap)];
    strict = h.x >= 0.0f && abs(d - depth) <= kDepthTolerance * depth &&
             dot(HybridOctDecode(previousNormal[uint2(tap)]), normal) >= kNormalTolerance;
    if (resting)
    {
        return h.x >= 0.0f && (HybridSameFootprint(d, depth) || !(d < kHybridSkyDepth));
    }
    return strict;
}

// This frame's ray at `pixel`, and whether one was traced there this frame (at rate 2 one pixel of each block is).
bool OwnRay(uint2 pixel, uint frame, out float2 ray)
{
    Texture2D<float2> rays = ResourceDescriptorHeap[g.rays];
    if (g.rate == 2u)
    {
        ray = rays[pixel / 2u];
        return all(pixel % 2u == HybridRateOffset(frame));
    }
    ray = rays[pixel];
    return true;
}

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frameData = ResourceDescriptorHeap[g.frameData];
    FrameData f = frameData[g.frameSlot];
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    Texture2D<float> depthTexture = ResourceDescriptorHeap[g.depth];
    Texture2D<float2> normalTexture = ResourceDescriptorHeap[g.normal];
    Texture2D<float4> motionTexture = ResourceDescriptorHeap[g.motion];
    Texture2D<float2> rays = ResourceDescriptorHeap[g.rays];
    RWTexture2D<float4> history = ResourceDescriptorHeap[g.history];
    RWTexture2D<float> sunMeanOut = ResourceDescriptorHeap[g.sunMean];
    float depth = depthTexture[pixel];
    float4 motion = motionTexture[pixel];
    float2 ray;
    bool own = OwnRay(pixel, f.frameIndex, ray);
    bool past = g.previousHistory != kInvalidIndex;
    bool resting = past && g.stillFrames > 0u && dot(motion.xy, motion.xy) <= kRestingMotion * kRestingMotion;
    // An untraced pixel with no incident surface light cannot use a neighbour's
    // visibility. Otherwise a back face can acquire a bright history between rays.
    bool unlit = own ? ray.x < 0.0f : motion.w <= 0.0f;
    if (!(depth < kHybridSkyDepth) || unlit)
    {
        // The sky, or no sun on this side of the surface: nothing to add. A pixel at rest keeps its history for the
        // samples of its footprint the sun reaches (a canopy's leaves against the sky between them).
        float4 kept = float4(-1.0f, 0.0f, 0.0f, 0.0f);
        float keptSun = 0.0f;
        if (resting)
        {
            Texture2D<float4> previousHistory = ResourceDescriptorHeap[g.previousHistory];
            Texture2D<float> previousSunMean = ResourceDescriptorHeap[g.previousSunMean];
            kept = previousHistory[pixel];
            keptSun = previousSunMean[pixel];
        }
        history[pixel] = kept;
        sunMeanOut[pixel] = keptSun;
        return;
    }
    float3 normal = HybridOctDecode(normalTexture[pixel]);
    uint2 size = uint2(f.width, f.height);
    bool movers = (f.flags & kFlagRasterMovers) != 0u;
    float4 previous = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float pastWeight = 0.0f;
    float previousSun = 0.0f;
    bool footprint = false;
    // At rest the current pixel centre maps onto itself. Sample jitter belongs to
    // the footprint, not the velocity. Interpolating even tiny projection errors
    // here slowly diffuses a still edge and needlessly loads fifteen more texels.
    [branch]
    if (resting)
    {
        bool strict;
        bool jittered = any(f.jitter != 0.0f);
        if (SameSurface(int2(pixel), size, motion.z, normal, jittered, previous, strict))
        {
            Texture2D<float> previousSunMean = ResourceDescriptorHeap[g.previousSunMean];
            previousSun = previousSunMean[pixel];
            pastWeight = 1.0f;
            footprint = !strict;
            // A settled open patch with no known blocker and a matching ray
            // needs only the light and sample count update.
            if (strict && previous.x == 1.0f && previous.y == 1.0f && previous.z == 0.0f && previous.w >= 4.0f && own &&
                ray.x == 1.0f)
            {
                previous.w = min(previous.w + 1.0f, float(g.maxHistory));
                previousSun = lerp(previousSun, HybridCappedLight(motion.w, previousSun), rcp(previous.w));
                history[pixel] = previous;
                sunMeanOut[pixel] = previousSun;
                return;
            }
        }
    }

    // The rays around the pixel on its surface (3 x 3 pixels, or blocks at rate 2; at rest those over its footprint, as
    // its history): their mean and deviation bound a stale history, and where the pixel has no ray of its own this
    // frame (rate 2) and no history they stand for it. Each is also measured against last frame's history where its
    // point was (along each tap's own motion): rays are draws of the visibility their histories estimate, so their sum
    // departs from the histories' by its deviation at most a few times, unless what casts the shadow moved
    // (HybridIsStale). At rest a ray counts there by its sample's light over its history's mean of it, whose
    // expectation is the history (HybridLightShare), and the range is the light-weighted rays': plain rays of one
    // surface each against a footprint's light-weighted mean called the meadow's histories stale, clamped them towards
    // this frame's blade or ground, and darkened it by 0.9%. The deviation counts the rays' spread, or the visibility's
    // over the history's frames where that is larger, and the histories' own (a short history is a rough estimate, and
    // one of a few rays that agreed is not yet certain): HybridDepartureVariance. A range from a few binary rays alone,
    // which often all agree by chance, clamped a thin shadow (a rod's high above the floor, a twig's) away to the light
    // around it.
    const int radius = 1;
    uint2 raySize = g.rate == 2u ? (size + 1u) / 2u : size;
    uint2 rayPixel = g.rate == 2u ? pixel / 2u : pixel;
    float sum = 0.0f;
    float sumSquares = 0.0f;
    float weights = 0.0f;
    float count = 0.0f;
    float blocker = 0.0f;
    float blockers = 0.0f;
    float departure = 0.0f;
    float variance = 0.0f;
    uint2 offset = g.rate == 2u ? HybridRateOffset(f.frameIndex) : uint2(0u, 0u);
    for (int y = -radius; y <= radius; ++y)
    {
        for (int x = -radius; x <= radius; ++x)
        {
            int2 q = int2(rayPixel) + int2(x, y);
            if (any(q < 0) || any(q >= int2(raySize)))
            {
                continue;
            }
            uint2 at = g.rate == 2u ? min(uint2(q) * 2u + offset, size - 1u) : uint2(q);
            float2 r = rays[uint2(q)];
            float d = depthTexture[at];
            float4 tapMotion = motionTexture[at];
            // Keep the vote on one moving surface. A shoe can be almost
            // coplanar with the ground while moving several pixels per frame.
            float2 relative = tapMotion.xy - motion.xy;
            bool near = resting ? HybridSameFootprint(d, depth)
                                : abs(d - depth) <= kDepthTolerance * depth &&
                                      dot(HybridOctDecode(normalTexture[at]), normal) >= kNormalTolerance;
            if (r.x < 0.0f || !near || (movers && dot(relative, relative) > 1.0f))
            {
                continue;
            }
            // Last frame's history where the ray's point was, and at rest the mean light of its rays, which caps the
            // light this ray counts by (HybridCappedLight).
            float4 h = float4(-1.0f, 0.0f, 0.0f, 0.0f);
            float lightMean = 0.0f;
            if (past)
            {
                Texture2D<float4> previousHistory = ResourceDescriptorHeap[g.previousHistory];
                int2 was = int2(floor(float2(at) + 0.5f + tapMotion.xy));
                if (all(was >= 0) && all(was < int2(size)))
                {
                    h = previousHistory[uint2(was)];
                    [branch]
                    if (resting && h.x >= 0.0f)
                    {
                        Texture2D<float> previousSunMean = ResourceDescriptorHeap[g.previousSunMean];
                        lightMean = previousSunMean[uint2(was)];
                    }
                }
            }
            // Moving, the rays are of the pixel's surface, whose light differs little: they count alike (fewer loads).
            float light = 1.0f;
            [branch]
            if (resting)
            {
                light = HybridCappedLight(max(tapMotion.w, 1e-6f), lightMean);
            }
            sum += light * r.x;
            sumSquares += light * r.x * r.x;
            weights += light;
            count += 1.0f;
            if (r.y > 0.0f)
            {
                blocker += r.y;
                blockers += 1.0f;
            }
            if (h.w >= 1.0f && h.x >= 0.0f)
            {
                float frames = max(h.w, 1.0f);
                float likely = (h.x * frames + 0.5f) / (frames + 1.0f); // never quite 0 or 1 after a few frames
                float share = resting ? HybridLightShare(light, lightMean) : 1.0f;
                departure += share * r.x - h.x;
                variance += max(share * share, 1.0f) *
                            HybridDepartureVariance(likely, max(h.y - h.x * h.x, 0.0f), frames, g.sunRays);
            }
        }
    }
    float mean = weights > 0.0f ? sum / weights : 0.0f;
    float deviation = weights > 0.0f ? sqrt(max(sumSquares / weights - mean * mean, 0.0f)) : 1.0f;
    bool stale = HybridIsStale(departure, variance);

    // Last frame's history where the point was, from the taps that held its surface: through Catmull-Rom's 4 x 4 where
    // all of them did (clamped to the 2 x 2 around the point: no ringing at a shadow's edge), else bilinear over those
    // of the 2 x 2 that did. Moving, the rays count alike.
    [branch]
    if (past && !resting)
    {
        // Where the pixel was: a history holds the mean of its pixel's jittered rays (over its footprint), so it is
        // read along the motion alone. Read where each frame's jitter put the point, it was resampled between texels
        // every frame, a still camera's too, and its taps blurred the shadows over the frames it spans.
        float2 st = float2(pixel) + motion.xy;
        float2 base = floor(st);
        float2 fraction = st - base;
        float4 inner[4];
        bool whole = true;
        for (uint k = 0u; k < 4u; ++k)
        {
            float w = ((k & 1u) != 0u ? fraction.x : 1.0f - fraction.x) *
                      ((k >> 1u) != 0u ? fraction.y : 1.0f - fraction.y);
            float4 h;
            bool strict;
            int2 tap = int2(base) + int2(k & 1u, k >> 1u);
            bool same = SameSurface(tap, size, motion.z, normal, false, h, strict);
            inner[k] = h;
            whole = whole && same;
            if (same && w > 0.0f)
            {
                previous += h * w;
                pastWeight += w;
            }
        }
        if (whole && pastWeight > 1e-3f)
        {
            float4 wx = CatmullRomWeights(fraction.x);
            float4 wy = CatmullRomWeights(fraction.y);
            float4 cubic = float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint y = 0u; y < 4u && whole; ++y)
            {
                for (uint x = 0u; x < 4u; ++x)
                {
                    float4 h;
                    bool strict;
                    if ((x == 1u || x == 2u) && (y == 1u || y == 2u))
                    {
                        h = inner[(x - 1u) + 2u * (y - 1u)];
                    }
                    else if (!SameSurface(int2(base) + int2(x, y) - 1, size, motion.z, normal, false, h, strict))
                    {
                        whole = false;
                        break;
                    }
                    cubic += h * (wx[x] * wy[y]);
                }
            }
            if (whole)
            {
                float4 lowest = min(min(inner[0], inner[1]), min(inner[2], inner[3]));
                float4 highest = max(max(inner[0], inner[1]), max(inner[2], inner[3]));
                float4 bilinear = previous / pastWeight;
                previous = clamp(cubic, lowest, highest);
                previous.w = bilinear.w; // the frames in it
                pastWeight = 1.0f;
            }
        }
    }
    float frames = 0.0f;
    float visibility = 0.0f;
    float moment = 0.0f;
    float distance = 0.0f;
    float sunMean = 0.0f;
    if (pastWeight > 1e-3f)
    {
        previous /= pastWeight;
        frames = dot(motion.xy, motion.xy) > kStillMotion * kStillMotion ? min(previous.w, kMovingFrames) : previous.w;
        // A sliver of surviving bilinear support near a disocclusion cannot
        // carry a full history. This also limits inherited blocker distances.
        frames *= pastWeight;
        if (footprint)
        {
            frames = min(frames, float(g.stillFrames)); // another surface's rays from before the camera stopped
        }
        visibility = previous.x;
        moment = previous.y;
        distance = previous.z;
        sunMean = resting ? previousSun : motion.w;
        // The receiver's velocity cannot track its moving caster. A coherent
        // sweep can make the *old* variance large enough to defeat the usual
        // clamp. Require the pixel's own ray and a statistically significant,
        // same-direction shift in its neighbourhood before resetting it.
        float change = ray.x - visibility;
        bool sweep = movers && own && abs(change) > 0.25f && change * departure > 0.0f &&
                     abs(mean - visibility) > 0.35f && abs(mean - ray.x) < 0.34f &&
                     abs(departure) > 2.25f * sqrt(variance + 0.5f);
        if (sweep)
        {
            frames = 0.0f;
            distance = 0.0f;
            sunMean = motion.w;
        }
        else if (stale && count > 0.0f)
        {
            // Clamped to this frame's range: what changed shows at once. The second moment keeps its variance. At rest
            // the range spans the history's own rays too (HybridClampDeviation), and the history starts again only
            // where the clamp moved it or the rays departed far (HybridRestarts).
            float width = HybridClampDeviation(deviation, moment - visibility * visibility, resting);
            float clamped = clamp(visibility, mean - g.clampSigma * width, mean + g.clampSigma * width);
            if (HybridRestarts(abs(clamped - visibility), departure, variance, resting))
            {
                frames = min(frames, kStaleFrames);
            }
            moment += clamped * clamped - visibility * visibility;
            visibility = clamped;
        }
    }
    if (own && ray.x >= 0.0f)
    {
        // At rest the ray counts by its sample's sun light (HybridRayWeight, up to HybridCappedLight): a plain mean
        // over a footprint of sunlit blades and the ground in their shade multiplied the blades' light by the ground's
        // visibility too (terrain_forest's 16 x 16 blocks up to 7% darker and 5% brighter than their rays). Moving, the
        // history holds one surface, whose rays count alike.
        frames = min(frames + 1.0f, float(g.maxHistory));
        float alpha = 1.0f / frames;
        if (resting)
        {
            float light = HybridCappedLight(motion.w, sunMean); // against the mean before this ray
            sunMean = lerp(sunMean, light, alpha);
            alpha = HybridRayWeight(light, sunMean, frames);
        }
        else
        {
            sunMean = motion.w;
        }
        visibility = lerp(visibility, ray.x, alpha);
        moment = lerp(moment, ray.x * ray.x, alpha);
    }
    else if (frames == 0.0f && count > 0.0f)
    {
        // A sparse fill smooths the first few frames. Give it half the weight of
        // one traced sample and no vote in the stale-history test until observed.
        frames = 0.5f;
        visibility = mean;
        moment = sumSquares / weights;
        sunMean = motion.w;
    }
    else if (frames == 0.0f)
    {
        history[pixel] = float4(-1.0f, 0.0f, 0.0f, 0.0f); // nothing known: no sun here, or no ray yet
        sunMeanOut[pixel] = 0.0f;
        return;
    }
    // The blocker distance follows the rays that were stopped around the pixel.
    if (blockers > 0.0f)
    {
        float local = blocker / blockers;
        distance = distance > 0.0f ? lerp(distance, local, rcp(clamp(frames, 1.0f, 4.0f))) : local;
    }
    // Rounded to its half floats at random (HybridRoundToHalf; interleaved gradient noise moved every frame), so that
    // the history keeps its mean.
    float2 noise = float2(pixel) + 5.588238f * float(f.frameIndex % 64u);
    float u = frac(52.9829189f * frac(dot(noise, float2(0.06711056f, 0.00583715f))));
    float keptVisibility = HybridRoundToHalf(saturate(visibility), u);
    float keptMoment = HybridRoundToHalf(max(moment, 0.0f), frac(u + 0.5f));
    history[pixel] = float4(keptVisibility, keptMoment, distance, frames);
    sunMeanOut[pixel] = sunMean;
}
