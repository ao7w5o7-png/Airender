// The hybrid frame's direct light (docs/architecture.md §8.34): data shared by C++ and HLSL. HybridDirect.h
// describes the passes.
#ifndef AIR_PT_HYBRID_SHARED_H
#define AIR_PT_HYBRID_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// HybridSurfaceConstants::flags.
// The frame is the hybrid's own: the trace kernel does not run, and the surface pass writes what its first vertex
// would have (the guides, the emission guide, the primary hits, the signals) and the frame's samples: the camera rays'
// misses, the surfaces' emission, the air and the clouds in front.
AIR_CONST uint kHybridOwnFrame = 1u;
// With kHybridOwnFrame and without ReSTIR DI: one light sample per pixel for the emissive triangles (the light tree's,
// or the power-proportional table's), with its shadow ray.
AIR_CONST uint kHybridLightSample = 2u;
// With kHybridOwnFrame under real-time volumes: the frame's samples carry their first hit's distance in a, which the
// march reads (kFlagVolumeMarch), not the sample count.
AIR_CONST uint kHybridMarch = 4u;
// With kHybridOwnFrame under kFlagAirShadows: the frame's samples leave the air's light in front of the surfaces out,
// and sunLight's w holds the share of it the frame takes (what the clouds in front let through; 0: none, the sky and
// the water kernels' pixels). PathTracer.HybridAirRays measures where the air is lit, PathTracer.HybridAirTemporal
// keeps it over frames and PathTracer.HybridDirectLight adds the air's light where it is lit (docs/architecture.md
// §8.9).
AIR_CONST uint kHybridAirLater = 8u;
// kHybridOwnFrame: the raster grass takes its indirect light from the world radiance cache's cells under it
// (Grass.Indirect), not from rays of its own (kPrimaryHitCacheLit).
AIR_CONST uint kHybridGrassCache = 16u;

// HybridComposeConstants::flags.
AIR_CONST uint kHybridComposeSignals = 1u; // add the indirect parts' lobes to the denoiser's signals
// PathTracer.HybridDirectLight: add the sun's light times its visibility (debug views 23 and 24 show the visibility);
// without it the pass adds the indirect parts alone (PathTracer.HybridCompose).
AIR_CONST uint kHybridComposeSun = 2u;
// With kHybridComposeSun: add the air's light where it is lit (kHybridAirLater; HybridAirTemporal's history).
AIR_CONST uint kHybridComposeAir = 4u;

// The visibility filters' view depth where the camera ray leaves the scene (as the guides' viewDepth).
AIR_CONST float kHybridSkyDepth = 65504.0f;
// The largest radius of the visibility's spatial filter, pixels.
AIR_CONST float kHybridMaxFilterRadius = 32.0f;

// PathTracer.HybridSurfaces: the scene as TraceConstants binds it (SceneAccess.hlsli's hooks), the visibility buffer,
// and what it writes (bindless indices; kInvalidIndex: not wanted).
struct HybridSurfaceConstants
{
    uint frameData; // StructuredBuffer<FrameData>
    uint frameSlot;
    uint tlas;
    uint instances;
    uint materials;
    uint lights;
    uint instanceLights;
    uint lightTree;
    uint bsdfLut;
    uint skyTable;
    uint rasterVisibility; // Texture2D<uint2>: PrimaryRaster's visibility buffer (RasterHit.hlsli)
    uint flags;            // kHybrid*
    // RWTexture2D<float4>: the sun's light the first surface reflects towards the camera were nothing in the sun's way
    // (rgb, nits, through the air and the clouds in front of it).
    uint sunLight;
    // RWTexture2D<float4>: where the sun's shadow rays start (xyz, off the side of the surface the sun lights), w 1
    // where the sun reaches it (0: no sun there, or the sky).
    uint rayOrigins;
    uint depth;  // RWTexture2D<float>: view depth (kHybridSkyDepth: the sky)
    uint normal; // RWTexture2D<float2>: the geometric normal facing the camera, octahedral (HybridOctEncode)
    // RWTexture2D<float4>: xy where the point was in the frame before minus where it is (pixels), z its view depth
    // then, w the sun's light there (sunLight's luminance times the exposure: the visibility's history weighs its rays
    // by it).
    uint motion;
    // kHybridOwnFrame: the frame's samples (RWTexture2D<float4>: the accumulation, or the march's input) and what the
    // trace kernel's first vertex writes, as TraceConstants names them.
    uint frame;
    uint diffuseAlbedo;
    uint specularAlbedo;
    uint normalRoughness;
    uint viewDepth;
    uint motionVectors;
    uint emission;
    uint primaryHits; // RWStructuredBuffer<PrimaryHit>
    uint diffuseSignal;
    uint specularSignal;
    // StructuredBuffer<uint>: the water the camera is in (WaterCamera.hlsl; kInvalidIndex: none) when the water kernels
    // run, whose pixels' light is theirs (docs/architecture.md §8.37); kInvalidIndex when they do not.
    uint waterCamera;
    uint grassRecords; // Texture2D<uint4>: what the pixels show of the raster grass (GrassRecord.hlsli); kInvalidIndex:
                       // none
    uint grassSky;     // Grass.Sky: RWStructuredBuffer<GrassSkyLight>
};

// The light of the open sky for the raster grass (GrassSky.hlsli), nits.
struct GrassSkyLight
{
    float4 radiance[9]; // the upper hemisphere's without the sun's disc, in spherical harmonics
    float4 sun;         // the sun's irradiance over pi on level ground nothing shades
};

// PathTracer.HybridSunRays: rays from rayOrigins towards the sun's disc.
struct HybridRayConstants
{
    uint frameData;
    uint frameSlot;
    uint tlas;
    uint instances;
    uint materials;
    uint lights;
    uint instanceLights;
    uint lightTree;
    uint bsdfLut;
    uint skyTable;
    uint rayOrigins; // Texture2D<float4>
    // RWTexture2D<float2>: the share of the rays that reach the sun, and the mean distance at which the others were
    // stopped (0: none was).
    uint visibility;
    uint rays; // per pixel, through a Fibonacci lattice over the disc shifted per pixel and frame
    uint rate; // 1: every pixel every frame; 2: one pixel of each 2 x 2 (in turn over 4 frames), at the block's index
    // Under grass (FrameData::grass), for the blades' contact shadows: Texture2D<float> HybridSurfaces' view depth and
    // Texture2D<uint2> PrimaryRaster's visibility buffer; kInvalidIndex: no grass.
    uint depth;
    uint rasterVisibility;
    // Texture2D<float>: the sun's share as its shadow maps have it (VirtualShadowLight.hlsl; GrassLight.hlsl's alone
    // where only the grass has any), less than 0 where rays must tell; kInvalidIndex: they do everywhere.
    uint shares;
};

// VirtualShadow.Light: the sun's share of every first surface, from its virtual shadow maps.
struct VirtualShadowLightConstants
{
    uint frameData;
    uint frameSlot;
    uint sunShadows; // VirtualShadowMaps::Output
    uint sunShadowOffset;
    uint rayOrigins; // Texture2D<float4>, Texture2D<float>, Texture2D<float2>: HybridSurfaces'
    uint depth;
    uint normal;
    // Texture2D<uint4>: the raster grass's records, kInvalidIndex: none; Texture2D<float>: its shares
    // (GrassLight.hlsl), kInvalidIndex: rays find them.
    uint grassRecords;
    uint grassLight;
    uint shares; // RWTexture2D<float>
};

// PathTracer.HybridShadowTemporal: last frame's visibility along the surfaces' motion, and this frame's rays.
struct HybridTemporalConstants
{
    uint frameData;
    uint frameSlot;
    uint rays;  // Texture2D<float2>: HybridSunRays' output (at the rate's resolution)
    uint depth; // this frame's guides (HybridSurfaceConstants)
    uint normal;
    uint motion;
    uint previousDepth; // last frame's guides and history; kInvalidIndex: none (a reset)
    uint previousNormal;
    uint previousHistory; // Texture2D<float4>
    uint history;         // RWTexture2D<float4>: visibility, its second moment, the blocker distance, the rays in it
    uint rate;            // HybridRayConstants::rate
    uint maxHistory;      // rays (at rate 2 a pixel takes one every 4 frames)
    // A history the rays around the pixel depart from is clamped to their mean +- this many deviations.
    float clampSigma;
    uint sunRays;         // HybridRayConstants::rays
    uint previousSunMean; // Texture2D<float>: last frame's sunMean (kInvalidIndex with previousHistory)
    uint sunMean; // RWTexture2D<float>: the mean sun light (HybridSurfaceConstants::motion's w) of the rays in it
    // The frames the camera has stood where it stood the frame before, this one included (0: it moved, or no history):
    // its pixels rest, and a history from before, where it holds another surface, counts as so many frames at most.
    uint stillFrames;
    uint pad0;
    uint pad1;
    uint pad2;
};

// PathTracer.HybridAirRays and PathTracer.HybridAirTemporal (kHybridAirLater): where the air in front of the surfaces
// is lit, over cells of `cell` x `cell` pixels (docs/architecture.md §8.9).
struct HybridAirConstants
{
    uint frameData;
    uint frameSlot;
    uint tlas;
    uint instances;
    uint materials;
    uint lights;
    uint instanceLights;
    uint lightTree;
    uint bsdfLut;
    uint skyTable;
    uint cell;     // pixels on a cell's side: one of them traces a frame, in turn (HybridAirPixel)
    uint depth;    // Texture2D<float>: HybridSurfaces' view depth (kHybridSkyDepth: the sky)
    uint sunLight; // Texture2D<float4>: HybridSurfaces' sun light, w the share of the air's light the frame takes
    // HybridAirRays: RWTexture2D<float4>, a cell's rays: the sun's and the sky's visibility, the pixel's view depth, 1
    // (all 0: the pixel takes no air's light); HybridAirTemporal: Texture2D<float4>, them.
    uint rays;
    uint motion;          // Texture2D<float4>: HybridSurfaces' motion (HybridAirTemporal)
    uint previousHistory; // Texture2D<float4>: last frame's history (kInvalidIndex: none)
    // RWTexture2D<float4>: the sun's and the sky's visibility over the cell's frames, their count, the view depth of
    // the cell's centre pixel they stand for (0: none, no surface there).
    uint history;
    uint maxFrames;    // frames the history spans at most while the camera stands still
    uint movingFrames; // and while it moves
    uint stillFrames;  // HybridTemporalConstants::stillFrames
};

// PathTracer.HybridShadowFilter: the spatial filter, in two passes.
struct HybridFilterConstants
{
    uint frameData;
    uint frameSlot;
    // Pass 0: Texture2D<float4> (the temporal history); pass 1: Texture2D<float2> (pass 0's visibility and radius).
    uint input;
    uint output; // pass 0: RWTexture2D<float2>; pass 1: RWTexture2D<float> (the visibility the frame takes)
    uint depth;
    uint normal;
    uint pass;
    uint taps;
    float strength;     // the radius's share of the penumbra (pathtracer.hybridShadowFilter); 0: none
    float sunTanRadius; // tan of the sun disc's angular radius
    float pixelScale;   // pixels per metre at a view depth of 1 m: height / (2 tan(fov / 2))
    uint history;       // Texture2D<float4>: the temporal history (the deviation of each pixel's visibility)
};

// PathTracer.HybridDirectLight and PathTracer.HybridCompose: the hybrid's light into the frame's samples, the sun's
// (kHybridComposeSun) or the indirect parts.
struct HybridComposeConstants
{
    uint frameData;
    uint frameSlot;
    uint frame;      // RWTexture2D<float4>: the frame's samples
    uint sunLight;   // Texture2D<float4>, with kHybridComposeSun
    uint visibility; // Texture2D<float>: denoised, with kHybridComposeSun
    uint rays;       // Texture2D<float2>: this frame's rays (debug view), with kHybridComposeSun
    uint rate;
    uint flags; // kHybridCompose*
    // With kHybridComposeSun, RWTexture2D<float4> (kInvalidIndex: none): the first surface's direct light once the
    // sun's is in, for the indirect light's passes (the reflections' hits): rgb the frame's samples' mean (emission,
    // the sky where the ray left, the emitters' light, the sun's) exposed (times FrameData::exposure: nits overflowed
    // half floats at the sun's disc and its glints), a the exposure, so that rgb / a is the light in nits (as the
    // frame's samples are read: their sum over their count).
    uint direct;
    // Without kHybridComposeSun, Texture2D<float4> (kInvalidIndex: none): that texture, shown instead of the frame's
    // samples (debug view kDebugHybridDirect: the light as the indirect light's passes read it).
    uint directIn;
    // The indirect light's parts (HybridIndirect), Texture2D<float4> each: the light the first surface reflects towards
    // the camera through its diffuse base and through its specular lobes (rgb, exposed, through the air in front), a
    // the length of the lobe's ray (0: none); kInvalidIndex: none.
    uint indirectDiffuse;
    uint indirectSpecular;
    uint diffuseSignal; // RWTexture2D<float4>, with kHybridComposeSignals
    uint specularSignal;
    // With kHybridComposeAir: Texture2D<float> HybridSurfaces' view depth, Texture2D<float4> HybridAirTemporal's
    // history (cells of airCell pixels on a side), and RWTexture2D<float4> the air's light the pass adds (rgb, exposed
    // as `direct`; kInvalidIndex: not wanted), which the reflections' hits take out of `direct` again.
    uint depth;
    uint airHistory;
    uint airCell;
    uint airLight;
};

// PathTracer.HybridShadowTemporal's staleness test: the variance of a pixel's departure from its history (this frame's
// visibility, the mean of `rays` rays, less the history's) were nothing in the sun's way to have moved. The rays'
// binomial spread about the visibility `likely` the history estimates, or the spread the visibility showed over the
// history's frames where that is larger (`spread`, its second moment's variance: the grass's contact march decides all
// of a pixel's rays at once, so their count does not narrow it there), and the history's own error over its `frames`.
AIR_INLINE float HybridDepartureVariance(float likely, float spread, float frames, uint rays)
{
    return max(likely * (1.0f - likely) / float(max(rays, 1u)), spread) * (1.0f + 1.0f / max(frames, 1.0f));
}

// Whether the rays around a pixel depart from their histories by more than 3 deviations (`departure` the sum of their
// departures, `variance` the sum of their variances): then what casts the shadow moved. Never within half a pixel's
// visibility: a single pixel's flip is not enough, whatever the rays (with 4 rays a tolerance that shrank with them
// clamped terrain_forest's histories to its grass's marched contact shadows every frame).
AIR_INLINE bool HybridIsStale(float departure, float variance)
{
    return abs(departure) > 3.0f * sqrt(variance + 0.25f);
}

// The most a sample's sun light counts for over the mean light of a history's rays (HybridCappedLight).
AIR_CONST float kHybridLightRatio = 2.0f;

// The sun light `sun` a sample's ray counts by in a history whose rays' mean light is `sunMean` (0: none yet): at most
// kHybridLightRatio times that mean. Weighed by its light alone, a history holds the rays of its few brightest samples:
// under a grazing sun the slopes of a normal map turned towards it take tens of times the mean light of a roof's
// footprint, its visibility came from a few binary rays, and the roof of prop_world's well speckled (0.40% of the
// pixels flickered with a cap of 4, 0.21 - 0.27% with 2 over runs, as with rays that count alike). Where those
// samples' visibility is the others' (a normal map's slopes see the sun past the same geometry) the cap costs nothing;
// where few samples take the light and see the sun more often than the others it darkens them a little:
// terrain_forest's meadow 0.1% (its darkest 16 x 16 blocks 2.6%, 1.2% with a cap of 4).
AIR_INLINE float HybridCappedLight(float sun, float sunMean)
{
    return sunMean > 0.0f ? min(sun, kHybridLightRatio * sunMean) : sun;
}

// The weight of a ray in a history of `frames` rays (this one's included) whose samples' mean sun light is `sunMean`
// (this one's included): its sample's light `sun` (HybridCappedLight) over the history's, so that the history is the
// mean of its rays weighed by their samples' light. Times each sample's light, it gives the mean of their products,
// also where a pixel's samples hit surfaces of other light and visibility (sunlit grass blades and the ground in their
// shade).
AIR_INLINE float HybridRayWeight(float sun, float sunMean, float frames)
{
    return sunMean > 0.0f ? min(sun / (sunMean * frames), 1.0f) : 1.0f / frames;
}

// The share of a history's light a sample of `sun` light (HybridCappedLight) carries (its rays had the mean `sunMean`):
// a ray times it is a draw of the history (the light-weighted mean of its rays), which HybridIsStale's departure
// counts. Plain rays of each surface of a footprint (sunlit blades, the ground in their shade) depart from it by their
// light's covariance with their visibility, and the test called still histories stale. The departure's variance takes
// the history's (HybridDepartureVariance) times the share's square, not less than once: a dim sample's ray is still a
// binary draw, and a bright one's weighs as much more.
AIR_INLINE float HybridLightShare(float sun, float sunMean)
{
    return sunMean > 0.0f ? sun / sunMean : 1.0f;
}

// The deviation a stale history is clamped within (times clampSigma, around the mean of the rays around it): the rays'
// own, and at rest, where the history is the mean over the pixel's footprint, at least one and a half times the spread
// of the rays in it (`historySpread`, its second moment less its mean's square). The pixels share the jitter, so the
// nine rays of a frame can all land on the ground between the blades, agree, and say nothing of the footprint's sunlit
// blades: clamped to their range alone, the meadow's histories fell to the ground's shade and climbed back over the
// frames after. A history whose rays agreed (a lit pixel that a shadow now covers) is still clamped to the new rays at
// once.
AIR_INLINE float HybridClampDeviation(float raysDeviation, float historySpread, bool resting)
{
    return resting ? max(raysDeviation, 1.5f * sqrt(max(historySpread, 0.0f))) : raysDeviation;
}

// Whether a stale history starts again (keeps its last frames only, and so follows the rays): moving, always; at rest
// where the clamp moved it (by `moved`, more than 0.05) or its rays departed twice as far as HybridIsStale asks. A
// history started again takes the next frames' rays with large weights, and the frames that called it stale by chance
// (their rays agreed on the ground between the blades) chose those rays: the meadow's histories followed them down.
AIR_INLINE bool HybridRestarts(float moved, float departure, float variance, bool resting)
{
    return !resting || moved > 0.05f || HybridIsStale(0.5f * departure, variance);
}

// Whether two samples of a pixel at rest, at view depths `a` and `b`, lie on its footprint, whose history is one mean:
// within a factor of two of each other, whichever came first. Only a depth far from the other (a mountain behind a
// twig) starts the history again. Measured against this frame's sample's depth alone, a far sample took on a near one's
// history while a near one after a far one started again, so the far samples showed some of the near ones' visibility:
// distant canopies in front of farther ones settled up to 6% darker than their rays (16 x 16 blocks), now 2%.
AIR_INLINE bool HybridSameFootprint(float a, float b)
{
    return abs(a - b) <= 0.5f * max(a, b);
}

// `x` (not negative) as one of the two half floats around it, the upper with the probability that makes their mean x
// (`u` uniform in [0, 1)): the history's visibility and its second moment are kept in half floats, whose steps are
// 2^-11 below 1. A long history's step towards a ray of 1, (1 - v) / n, falls under half of that once v passes
// 1 - 2^-12 n, and rounded to the nearest it was lost, so a lit pixel whose rays now and then missed the sun (a blade's
// march) settled below them: terrain_forest's meadow 0.7% darker than its rays after 256 frames, distant canopies 0.5%.
AIR_INLINE float HybridRoundToHalf(float x, float u)
{
    int binade = max(int(asuint(x) >> 23u) - 127, -14);   // halves below 2^-14 are subnormal, a step of 2^-24
    float step = asfloat(uint(binade - 10 + 127) << 23u); // the halves' step there: 10 bits below the binade's
    float lower = floor(x / step) * step;
    return u * step < x - lower ? lower + step : lower;
}

#ifdef __cplusplus
static_assert(sizeof(HybridSurfaceConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(HybridRayConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(VirtualShadowLightConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(HybridTemporalConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(HybridFilterConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(HybridAirConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(HybridComposeConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::pt::gpu
#else
// A unit vector in the octahedral map (Cigolle et al. 2014), as two floats in [-1, 1].
float2 HybridOctEncode(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.xy;
    if (n.z < 0.0f)
    {
        p = (1.0f - abs(p.yx)) * select(p >= 0.0f, 1.0f, -1.0f);
    }
    return p;
}

float3 HybridOctDecode(float2 p)
{
    float3 n = float3(p.x, p.y, 1.0f - abs(p.x) - abs(p.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0f, -t, t);
    return normalize(n);
}

// HybridRayConstants::rate 2: the pixel of each 2 x 2 block whose ray this frame traces, in turn.
uint2 HybridRateOffset(uint frame)
{
    const uint2 kOrder[4] = {uint2(0u, 0u), uint2(1u, 1u), uint2(1u, 0u), uint2(0u, 1u)};
    return kOrder[frame % 4u];
}

// The pixel of a cell of the air's rays (HybridAirConstants::cell pixels on a side) that traces in `frame`: each in
// turn, over cell x cell frames, in the order of a Bayer matrix (the first four spread over the cell as
// HybridRateOffset's are).
uint2 HybridAirPixel(uint frame, uint cell)
{
    if (cell <= 1u)
    {
        return uint2(0u, 0u);
    }
    uint2 coarse = HybridRateOffset(frame);
    if (cell == 2u)
    {
        return coarse;
    }
    uint2 fine = HybridRateOffset(frame / 4u);
    return min(coarse * (cell / 2u) + fine * max(cell / 4u, 1u), uint2(cell - 1u, cell - 1u));
}
#endif

#endif
