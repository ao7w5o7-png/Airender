// Probe GI: the pixels' light over frames (ProbeGiShared.h). Each pixel follows its surface back into last
// frame's result (motion vectors, bilinear over the four texels there whose depth and normal match the
// surface's), and blends this frame's in: 1 / n over the first frames of a history, then at least
// GiFrame::temporalBlend where the pixel moves a pixel or more, GiFrame::staticBlend where it stays (the probes
// sit at another pixel of their tiles every frame, and the light a pixel interpolates between them changes with
// them: a longer history averages more of their places). The surface's normal is the depth buffer's
// (ProbeFit.hlsli's SurfaceNormal: the light is kept for it, GiGather), which the frame's jitter does not move as it
// does a normal map's. Where none of the four texels shows the pixel's surface (a texel stands for 2 x 2 or 4 x 4
// pixels, and at an edge the jitter moves its sample from one surface to the other and back: its history was the
// other surface's every time, and it started over each frame: blocks of pixels flickering along every edge, relief
// and leaf, 3 times the frame-to-frame change of a ray traced frame's 16 x 16 blocks) the nearest texel of the 3 x 3
// around that does lends its history. A pixel without any starts over. Where the blend is
// 2% or more (a young history, a moving pixel) this frame's irradiance is first averaged over the pixel's surface
// around it, on a disk of 24 pixels, wider for a larger blend: a moving camera's histories are short (what comes
// into view, the blend that keeps lag down), and the probes' error, spatially correlated over tiles, came through
// as blotches (sponza moving sideways 3 cm a frame at 8% a frame, against a still camera's: error between 16 x 16
// blocks 3.5% -> 2.3%, grain within them 0.93% -> 0.50%; the pass 0.3 ms at 1280 x 720). The disk let the moving
// blend come down to 3%: a surface's change from one frame to the next (motion compensated) 0.27% -> 0.11%, its
// 90th percentile 1.9% -> 1.0%, in the darkest quarter 1.5% -> 0.7%.
//   GiConstants: input0 view depth, input1 normal + roughness, input2 motion vectors, input3 this frame's
//   irradiance, input4 its specular, input5 last frame's irradiance (a: frames of history), input6 last
//   frame's specular, input7 last frame's surfaces (rgb normal, a view depth), input8 this frame's gradient
//   (GiGather), input9 last frame's; output irradiance, rays its specular, counters its surfaces, input10 its
//   gradient (RWTexture2D<float4> each). With kGiHalfRes the light and surfaces have a texel per
//   2 x 2 pixels (GiCommon.hlsli GiPixel), the depth, normals and motion a pixel each.

#include "GiOcclusion.hlsli"
#include "ReflectionCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

static const float kSkyDepth = 65000.0f;
// The longest history counted: a blend of 1 / kMaxHistory at least (the lighter preset's staticBlend 0.0025).
static const float kMaxHistory = 512.0f;
static const float kUnfittedBlend = 0.25f;
static const float kTracedSpecularBlend = 0.25f;
static const uint kSpatialSamples = 12u;
// The disk's radius in pixels up to blend kSpatialBlend (a moving pixel's), beyond it growing as the square root of
// the blend (the noise a blend lets through), at most kSpatialMaxRadius; none below kSpatialLeastBlend (a still
// pixel's long history).
static const float kSpatialRadius = 24.0f;
static const float kSpatialBlend = 0.08f;
static const float kSpatialMaxRadius = 32.0f;
static const float kSpatialLeastBlend = 0.02f;
// The least cosine between a texel's surface normal and the pixel's (0.9 -> 0.8: a move's error against a still
// camera there 0.214 -> 0.198, a still camera's flickering pixels alike: the lighter preset 6788 -> 6594, the full
// one 7616 -> 6862 / 7109; 0.6 made them worse, 7410 -> 8017).
static const float kHistoryNormal = 0.8f;
// The same at a quarter of the size, where the texels' samples lie 4 pixels apart: on curved and bumpy surfaces
// (fluted columns, mouldings, leaves) their normals differ by more than 0.9 allowed, and under a moving camera 3.7%
// of the pixels lent or restarted their history every frame (at half the size 2.4%): patches of light that jumped as
// the camera moved (sponza moving sideways 1.2 cm a frame, the editor's 1.5 m/s; 16 x 16 blocks whose change over
// 8 frames, motion compensated, exceeds a level of 255 through dlss: 76 -> 22, at half the size 13, ray traced 10;
// a still camera's flickering pixels 9651 -> 7742; a move's error against a still camera there 0.216 -> 0.175).
static const float kHistoryNormalQuarter = 0.6f;

// Whether the surface `held` (normal, view depth) a texel stood for last frame, at its sample there (pixel `heldPixel`
// with last frame's jitter), still shows within a pixel of this frame's sample at `pixel`: one of the 3 x 3 pixels
// around lies in its plane, near its point. So it does at an edge the frame's jitter moves the sample across, under a
// still camera or a slowly moving one; not where the camera moved a near object off what lies behind it.
bool HeldSurfaceStays(GiFrame f, Texture2D<float> depth, int2 pixel, uint2 heldPixel, float4 held, float step)
{
    float2 screen = float2(f.width, f.height);
    float3 ray = CameraRay(f.previousCamera, float2(heldPixel) + 0.5f + f.previousJitter, screen);
    float3 heldPoint =
        f.previousCamera.position.xyz + ray * (held.w / max(dot(ray, f.previousCamera.forward.xyz), 1e-6f));
    int2 last = int2(f.width, f.height) - 1;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            uint2 q = uint2(clamp(pixel + int2(x, y), int2(0, 0), last));
            float zq = depth.Load(int3(q, 0));
            if (!(zq < kSkyDepth) || zq <= 0.0f)
            {
                continue;
            }
            float3 view;
            float3 offset = PixelPosition(f, q, zq, view) - heldPoint;
            float footprint = PixelFootprint(f, zq);
            if (abs(dot(offset, held.xyz)) <= 0.02f * zq + 2.0f * step * footprint &&
                length(offset) <= 0.02f * zq + (2.0f + step) * footprint)
            {
                return true;
            }
        }
    }
    return false;
}

// Last frame's light of a texel whose surface's normal was `keptFor`, for this texel's normal n: at a quarter of the
// size taken at n by its gradient (IrradianceAtNormal: the looser matches' normals part far; a still camera's
// flickering pixels 8271 -> 7846 with it); at half the size as it is (taken at n there too, the frames' jitter of the
// normal came through as flicker: 7410 -> 8036 flickering pixels).
float3 HistoryAtNormal(GiFrame f, float3 light, float3 gradient, float3 keptFor, float3 n)
{
    if ((f.flags & kGiNormalDetail) == 0u || GiStep(f) <= 2u)
    {
        return light;
    }
    return IrradianceAtNormal(light, gradient, keptFor, n);
}
// A history a neighbouring texel lends counts this many frames at most: it is that texel's light, a few pixels away.
static const float kLentHistory = 64.0f;
// Frames in a row a still texel keeps the surface it stood for while its sample shows another (the jitter's cycle).
static const float kHeldFrames = 32.0f;

// This frame's irradiance and gradient averaged over the pixel's surface around it: kSpatialSamples texels on a disk
// of `radius` pixels, turned at random every frame, weighed by how close each lies to the pixel's plane and how
// alike its normal is.
void SpatialLight(GiFrame f, int2 texel, float3 p, float3 n, float radius, inout uint seed, inout float3 irradiance,
                  inout float3 gradient)
{
    Texture2D<float> depth = ResourceDescriptorHeap[g.input0];
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.input1];
    Texture2D<float4> irradianceNow = ResourceDescriptorHeap[g.input3];
    Texture2D<float4> gradientNow = ResourceDescriptorHeap[g.input8];
    float footprint = PixelFootprint(f, depth.Load(int3(GiPixel(f, uint2(texel)), 0))) * float(GiStep(f));
    int2 size = int2(GiSize(f));
    radius /= float(GiStep(f));
    float3 sum = irradiance;
    float3 sumGradient = gradient;
    float weight = 1.0f;
    float turn = Rand(seed) * 6.2831853f;
    for (uint k = 0u; k < kSpatialSamples; ++k)
    {
        float angle = turn + 2.3999632f * float(k);
        float2 offset = float2(cos(angle), sin(angle)) * radius * sqrt((float(k) + 0.5f) / float(kSpatialSamples));
        int2 q = texel + int2(round(offset));
        if (any(q < 0) || any(q >= size))
        {
            continue;
        }
        uint2 at = GiPixel(f, uint2(q));
        float zq = depth.Load(int3(at, 0));
        if (!(zq < kSkyDepth) || zq <= 0.0f)
        {
            continue;
        }
        float3 view;
        float3 offsetWorld = PixelPosition(f, at, zq, view) - p;
        float tolerance = 0.05f * length(offsetWorld) + 2.0f * footprint;
        // The neighbour's own normal is a normal map's: on the pixel's plane it may lean from the surface's.
        float3 m = normalRoughness.Load(int3(at, 0)).xyz;
        float similar = dot(m, m) > 0.0f ? saturate(dot(n, normalize(m))) : 0.0f;
        float w = saturate(1.0f - abs(dot(offsetWorld, n)) / tolerance) * (similar * similar);
        if (w > 0.0f)
        {
            sum += irradianceNow.Load(int3(q, 0)).xyz * w;
            sumGradient += gradientNow.Load(int3(q, 0)).xyz * w;
            weight += w;
        }
    }
    irradiance = sum / weight;
    gradient = sumGradient / weight;
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    int2 size = int2(GiSize(f));
    if (any(int2(id.xy) >= size))
    {
        return;
    }
    uint2 pixel = GiPixel(f, id.xy); // the pixel the texel stands for (kGiHalfRes)
    float step = float(GiStep(f));
    float historyNormal = step > 2.0f ? kHistoryNormalQuarter : kHistoryNormal;
    Texture2D<float> depth = ResourceDescriptorHeap[g.input0];
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.input1];
    Texture2D<float4> irradianceNow = ResourceDescriptorHeap[g.input3];
    Texture2D<float4> specularNow = ResourceDescriptorHeap[g.input4];
    Texture2D<float4> gradientNow = ResourceDescriptorHeap[g.input8];
    RWTexture2D<float4> irradianceOut = ResourceDescriptorHeap[g.output];
    RWTexture2D<float4> specularOut = ResourceDescriptorHeap[g.rays];
    RWTexture2D<float4> surfaceOut = ResourceDescriptorHeap[g.counters];
    RWTexture2D<float4> gradientOut = ResourceDescriptorHeap[g.input10];
    float z = depth.Load(int3(pixel, 0));
    float4 e = irradianceNow.Load(int3(id.xy, 0));
    float4 s = specularNow.Load(int3(id.xy, 0));
    float3 gradient = gradientNow.Load(int3(id.xy, 0)).xyz;
    float4 nr = normalRoughness.Load(int3(pixel, 0));
    float4 neighbours = NeighbourDepths(f, depth, int2(pixel)); // read with the rest: the surface's normal
    if (!(z < kSkyDepth) || z <= 0.0f)
    {
        irradianceOut[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        specularOut[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        surfaceOut[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        gradientOut[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float3 view;
    float3 p = PixelPosition(f, pixel, z, view);
    float3 shading = dot(nr.xyz, nr.xyz) > 0.0f ? normalize(nr.xyz) : -view;
    // The normal the light is kept for (GiGather): the surface's with kGiNormalDetail.
    float3 n = shading;
    if ((f.flags & kGiNormalDetail) != 0u)
    {
        n = WorldDirection(f, ViewSurfaceNormal(f, float2(pixel), ViewPosition(f, float2(pixel), z), z, neighbours,
                                                ViewDirection(f, shading)));
    }
    float3 history = float3(0.0f, 0.0f, 0.0f);
    float3 historySpecular = float3(0.0f, 0.0f, 0.0f);
    float3 historyGradient = float3(0.0f, 0.0f, 0.0f);
    float frames = 0.0f;
    float leastBlend = f.temporalBlend;
    if ((f.flags & kGiHistory) != 0u && g.input5 != kInvalidIndex)
    {
        Texture2D<float2> motion = ResourceDescriptorHeap[g.input2];
        leastBlend = lerp(f.staticBlend, f.temporalBlend, saturate(length(motion.Load(int3(pixel, 0)))));
        Texture2D<float4> irradiancePast = ResourceDescriptorHeap[g.input5];
        Texture2D<float4> specularPast = ResourceDescriptorHeap[g.input6];
        Texture2D<float4> surfacePast = ResourceDescriptorHeap[g.input7];
        Texture2D<float4> gradientPast = ResourceDescriptorHeap[g.input9];
        float2 screen = float2(f.width, f.height);
        float expected = CameraProject(f.previousCamera, p, screen).z;
        // Where this pixel's sample was last frame, in last frame's texel grid (its samples at the texel
        // centres plus its jitter; a texel's at its top left pixel's).
        float2 previous = (float2(pixel) + f.jitter + motion.Load(int3(pixel, 0)) - f.previousJitter) / step;
        float2 base = floor(previous);
        float2 w1 = previous - base;
        // A surface seen at a grazing angle changes its depth quickly from one pixel to the next.
        float facing = lerp(0.25f, 1.0f, saturate(dot(n, -view)));
        float tolerance = (0.02f * expected + 2.0f * step * PixelFootprint(f, z)) / facing;
        float weight = 0.0f;
        float4 sum = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float3 sumSpecular = float3(0.0f, 0.0f, 0.0f);
        float3 sumGradient = float3(0.0f, 0.0f, 0.0f);
        for (uint k = 0u; k < 4u; ++k)
        {
            int2 corner = int2(k & 1u, k >> 1);
            int2 texel = int2(base) + corner;
            if (any(texel < 0) || any(texel >= size))
            {
                continue;
            }
            float4 surface = surfacePast.Load(int3(texel, 0));
            if (surface.w <= 0.0f || abs(surface.w - expected) > tolerance || dot(surface.xyz, n) < historyNormal)
            {
                continue;
            }
            float2 wc = select(corner != 0, w1, 1.0f - w1);
            float w = wc.x * wc.y;
            float4 past = irradiancePast.Load(int3(texel, 0));
            float3 pastGradient = gradientPast.Load(int3(texel, 0)).xyz;
            past.xyz = HistoryAtNormal(f, past.xyz, pastGradient, surface.xyz, n);
            sum += past * w;
            sumSpecular += specularPast.Load(int3(texel, 0)).xyz * w;
            sumGradient += pastGradient * w;
            weight += w;
        }
        if (weight > 0.05f)
        {
            history = sum.xyz / weight;
            historySpecular = sumSpecular / weight;
            historyGradient = sumGradient / weight;
            frames = sum.w / weight;
        }
        else
        {
            int2 centre = int2(round(previous));
            // A pixel that stands still and whose texel stood for another surface last frame: at an edge the frame's
            // jitter moves the texel's sample from one face to the other and back (the phases repeat), and each time
            // the texel took a neighbour's history of that face, or none: its light went between the two faces'
            // every few frames, a dot around the sample on every edge. It keeps the surface it stood for and its light
            // instead, this frame's sample left out, until the sample is back on it; for kHeldFrames frames in a row
            // at most (the jitter's cycle), then it takes the new surface. (Sponza through dlss, a still camera, the
            // lighter preset, `aircli flicker`: the pixels that change from frame to frame or slowly 5886 -> 2683,
            // an upper gallery's 553 -> 11, a relief's 370 -> 0; a camera moving 1 mm a frame, the second
            // difference of 16 x 16 blocks 0.043 -> 0.035.
            // Changing the pixel the texel stands for instead, to one of its block that still shows the surface, or
            // to the block's nearest and farthest on a checkerboard, did not help: an edge's two faces differ by
            // their normals, not by their depths.)
            // Only while the surface it stood for still shows within a pixel of its sample (HeldSurfaceStays): a
            // moving camera shifts a near object over what lies behind it, whose pixels barely move (under half a
            // pixel a frame far away) and whose texels stood for the object last frame; they kept its light for up
            // to kHeldFrames frames, blocks of it trailing every column the camera passed (sponza's upper gallery
            // moving sideways 1.2 cm a frame). Held under a still camera only, the edges' dots came back as the
            // camera moved slowly.
            int2 own = clamp(centre, int2(0, 0), size - 1);
            float4 heldSurface = surfacePast.Load(int3(own, 0));
            float4 heldGradient = gradientPast.Load(int3(own, 0)); // a: the frames it has been kept
            if (heldSurface.w > 0.0f && heldGradient.a < kHeldFrames && length(motion.Load(int3(pixel, 0))) < 0.5f &&
                HeldSurfaceStays(f, depth, int2(pixel), GiPixel(f, uint2(own)), heldSurface, step))
            {
                irradianceOut[id.xy] = irradiancePast.Load(int3(own, 0));
                specularOut[id.xy] = float4(specularPast.Load(int3(own, 0)).xyz, 1.0f);
                gradientOut[id.xy] = float4(heldGradient.xyz, heldGradient.a + 1.0f);
                surfaceOut[id.xy] = heldSurface;
                return;
            }
            // None of the four shows this surface: the texel of the 3 x 3 around that fits it best lends its history.
            float best = 1.0f;
            int2 lender = int2(-1, -1);
            for (int y = -1; y <= 1; ++y)
            {
                for (int x = -1; x <= 1; ++x)
                {
                    int2 texel = centre + int2(x, y);
                    if (any(texel < 0) || any(texel >= size))
                    {
                        continue;
                    }
                    float4 surface = surfacePast.Load(int3(texel, 0));
                    float cosine = dot(surface.xyz, n);
                    float misfit = abs(surface.w - expected) / tolerance + (1.0f - cosine) / (1.0f - historyNormal);
                    if (surface.w > 0.0f && cosine >= historyNormal && misfit < best)
                    {
                        best = misfit;
                        lender = texel;
                    }
                }
            }
            if (lender.x >= 0)
            {
                float4 lent = irradiancePast.Load(int3(lender, 0));
                historyGradient = gradientPast.Load(int3(lender, 0)).xyz;
                history = HistoryAtNormal(f, lent.xyz, historyGradient, surfacePast.Load(int3(lender, 0)).xyz, n);
                historySpecular = specularPast.Load(int3(lender, 0)).xyz;
                frames = min(lent.w, kLentHistory);
            }
        }
    }
    frames = min(frames + 1.0f, kMaxHistory);
    float blend = max(1.0f / frames, leastBlend);
    if (e.w < 0.5f && frames > 1.0f)
    {
        // No probe fitted this pixel (the radiance cache's coarse light stands in): its history is the better
        // estimate, and this frame's moves it less.
        blend *= kUnfittedBlend;
    }
    uint seed = Pcg(id.y * f.width + id.x) ^ Pcg(f.frameIndex);
    float dither = Rand(seed);
    float3 now = e.xyz;
    if (blend >= kSpatialLeastBlend)
    {
        // A short or fast history lets this frame's noise through: average it over the surface around first.
        float radius = min(kSpatialRadius * sqrt(max(blend, kSpatialBlend) / kSpatialBlend), kSpatialMaxRadius);
        SpatialLight(f, int2(id.xy), p, n, radius, seed, now, gradient);
    }
    float3 irradiance = lerp(history, now, blend);
    // Traced reflections move with what they reflect, not with the surface: a shorter history (ReflectionCommon.hlsli).
    float3 specular = lerp(historySpecular, s.xyz, max(blend, ReflectionWeight(nr.w) * kTracedSpecularBlend));
    irradianceOut[id.xy] = float4(RoundToHalf(irradiance, dither), frames);
    specularOut[id.xy] = float4(RoundToHalf(specular, dither), 1.0f);
    gradientOut[id.xy] = float4(RoundToHalf(lerp(historyGradient, gradient, blend), dither), 0.0f);
    surfaceOut[id.xy] = float4(n, z);
}
