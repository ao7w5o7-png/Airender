// The mirror image of rippled water without a random choice (docs/architecture.md §8.37), shared by C++ and HLSL. The
// ripples a pixel averages away turn its mirror ray by a lobe of angles, which one ray cannot show: neighbouring pixels
// caught unrelated points of what the water mirrors, a grain that moved with the ripples. The 16 pixels of each 4 x 4
// take one turn each of a fixed set, the same in every frame, and a pixel shows the mean of the pixels around it
// (WaterMirrorFilter.hlsl), in which every turn counts alike wherever the pixel lies in the tile. Sixteen turns show an
// edge 16 times, in steps as wide as they lie apart, and a small bright thing as squares that flash: the means of the
// tiles over half the lobe's width around smooth both, and widen the lobe by 3%. Where the water around leans another
// way, its rays count what this pixel's own lobe would send there: the ripples the pixels resolve still cut a lamp's
// image into streaks, which a plain mean ran together into one white column.
#ifndef AIR_PT_MIRROR_LOBE_HLSLI
#define AIR_PT_MIRROR_LOBE_HLSLI

#include "air/renderer/shader/HlslCompat.h"
#ifndef __cplusplus
#include "PackUnit.hlsli"
#endif

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// The filter reaches this many pixels each way. Its outer ones count half: two that lie a tile apart take one turn.
AIR_CONST int kMirrorFilterReach = 2;

// The turns, pairs of normal numbers: a spiral of golden angles with the normal distribution's radii, moved and
// scaled to mean 0 and covariance 1, in an order whose every 2 x 2 and 3 x 3 pixels have means near 0 too.
AIR_CONST float kMirrorTurns[32] = {
    0.09927f,  -0.45842f, 1.33046f,  0.56233f,  -1.63769f, -0.84694f, -0.32192f, 0.33960f,  // the tile's first row
    -1.33942f, 0.47237f,  -0.84888f, -0.10854f, 0.32318f,  0.10066f,  2.13862f,  -0.16879f, // its second
    0.51870f,  0.63626f,  0.73243f,  -1.11370f, -1.35135f, 1.66034f,  -0.53491f, -0.89122f, // its third
    -0.33435f, -2.39032f, -0.25275f, 0.98764f,  0.90511f,  -0.32326f, 0.57348f,  1.54199f,  // its last
};

// The turn of the pixel (x, y), in standard deviations of the lobe along two axes.
AIR_INLINE float2 MirrorTurn(uint x, uint y)
{
    uint i = 2u * ((y & 3u) * 4u + (x & 3u));
    return float2(kMirrorTurns[i], kMirrorTurns[i + 1u]);
}

// The share of their `deviation` that the slopes keep in the plane of sight, of the facets an eye sees around the one
// it sees at the cosine `cosine` (Water.hlsli WaterFacets; within 10%): a grazing sight sees none that lean away.
AIR_INLINE float MirrorSeenShare(float deviation, float cosine)
{
    return cosine / sqrt(max(cosine * cosine + 2.0f * deviation * deviation, 1e-12f));
}

// How far a facet seen at the cosine `cosine` rolls towards the eye, so that one turned away from it is just seen (the
// ripples' normals roll the same way, Integrator.hlsli's LoadSurface).
AIR_INLINE float MirrorRoll(float cosine)
{
    return 0.5f * (sqrt(cosine * cosine + 0.0016f) - cosine);
}

// The axis of the lobe's first turns, across the plane of sight: of the eye's ray `view` and the facet it sees.
AIR_INLINE float3 MirrorAxis(float3 view, float3 facet)
{
    float3 across = cross(view, facet);
    if (dot(across, across) < 1e-6f)
    {
        across = cross(facet, abs(facet.x) < 0.7f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f));
    }
    return normalize(across);
}

// The ray of the pixel (x, y) in a lobe `spread` wide (an angle) about `direction`, in which a surface of normal `ng`
// mirrors the eye's ray `view`: off the facet between the two, turned by the pixel's turn.
AIR_INLINE float3 MirrorRay(float3 view, float3 direction, float3 ng, float spread, uint x, uint y)
{
    if (!(spread > 0.0f))
    {
        return direction;
    }
    // Reflection doubles a small turn of the facet. Across the plane of sight it turns by all its slopes, in it by
    // those the eye sees; the set's one turn far out leans towards the eye, as the few steep ones it sees do.
    float3 facet = normalize(direction - view);
    float3 across = MirrorAxis(view, facet);
    float seen = -dot(view, facet);
    float2 turn = MirrorTurn(x, y) * (0.5f * spread);
    turn.y *= MirrorSeenShare(0.5f * spread, seen);
    float3 n = normalize(facet + across * turn.x + cross(facet, across) * turn.y);
    // Turned away from the eye it rolls back, by no more than its turn asks for: the facet itself is seen, and rolling
    // it too would lift a grazing sight's whole image off the line where it touches the water.
    n = normalize(n - max(MirrorRoll(-dot(view, n)) - MirrorRoll(seen), 0.0f) * view);
    float3 ray = reflect(view, n);
    // One that would enter the surface is mirrored again, as the next ripple does.
    return normalize(ray - 2.0f * min(dot(ray, ng), 0.0f) * ng);
}

// How many pixels wide a lobe of `spread` (an angle) smears the image of a point `beyond` metres past the mirror for an
// eye `before` metres in front of it, a pixel `pixelAngle` wide: nothing where they touch, the lobe's whole width for
// the sky.
AIR_INLINE float MirrorWidth(float spread, float before, float beyond, float pixelAngle)
{
    return spread * (beyond / max(before + beyond, 1e-6f)) / max(pixelAngle, 1e-6f);
}

// How far the filter spreads an image `width` pixels wide over the pixels around: 0 not at all, 1 as far as it reaches.
AIR_INLINE float MirrorSmear(float width)
{
    return saturate((width - 0.5f) / 1.5f);
}

// The rays of MirrorRay's lobe about `direction` as angles along the turns' two axes, across the plane of sight and in
// it. Across, a turn about the sight's axis moves the ray by its sine alone.
struct MirrorLobe
{
    float3 direction;
    float3 across;
    float3 along;
    float2 deviation;
};

AIR_INLINE MirrorLobe MirrorLobeOf(float3 view, float3 direction, float spread)
{
    float3 facet = normalize(direction - view);
    float seen = max(-dot(view, facet), 0.02f);
    float width = max(spread, 1e-4f);
    MirrorLobe lobe;
    lobe.direction = direction;
    lobe.across = MirrorAxis(view, facet);
    lobe.along = cross(direction, lobe.across);
    lobe.deviation = float2(width * seen, width * MirrorSeenShare(0.5f * width, seen));
    return lobe;
}

// Where the ray `direction` lies in the lobe, in its deviations along the turns' axes.
AIR_INLINE float2 MirrorPlace(MirrorLobe lobe, float3 direction)
{
    float3 apart = direction - lobe.direction;
    return float2(dot(apart, lobe.across) / lobe.deviation.x, dot(apart, lobe.along) / lobe.deviation.y);
}

// What another pixel's ray counts here, of the turn `turn` in its own lobe, whose middle lies at `apart` in this one's
// (MirrorPlace): as much more or less as this lobe sends rays there, 1 where the water between them is level.
AIR_INLINE float MirrorReuse(float2 turn, float2 apart)
{
    float2 place = turn + apart;
    return min(exp(0.5f * (dot(turn, turn) - dot(place, place))), 4.0f);
}

// What a pixel `x` and `y` pixels away counts in the mean, its image and this one's `width` pixels wide or more (the
// narrower's: a thing the water touches keeps its edge). The pixel itself counts 1.
AIR_INLINE float MirrorShare(int x, int y, float width)
{
    int reachX = x < 0 ? -x : x;
    int reachY = y < 0 ? -y : y;
    if (reachX + reachY == 0)
    {
        return 1.0f;
    }
    float edge = (reachX == kMirrorFilterReach ? 0.5f : 1.0f) * (reachY == kMirrorFilterReach ? 0.5f : 1.0f);
    return edge * MirrorSmear(width);
}

// The tiles' means a pixel takes in besides its own.
AIR_CONST uint kMirrorTaps = 12u;

// Where the mean `i` of kMirrorTaps lies, in an even spiral over the unit disc.
AIR_INLINE float2 MirrorTap(uint i)
{
    float r = sqrt((float(i) + 0.5f) / float(kMirrorTaps));
    float a = 2.39996323f * float(i); // the golden angle
    return float2(r * cos(a), r * sin(a));
}

// How far the taps reach in an image `width` pixels wide (a deviation), along the sight.
AIR_INLINE float MirrorTapReach(float width)
{
    return 0.5f * width;
}

// What the mean at a tap counts that lies `r` of the reach from a pixel whose image is `width` pixels wide, its own
// `there`: nothing where it is less than half as wide, the edge of a thing nearer the water. `apart`: how far apart the
// middles of the two lobes lie (MirrorPlace), over level water half a deviation at most.
AIR_INLINE float MirrorTapShare(float r, float width, float there, float2 apart)
{
    return there > 0.0f ? saturate(2.0f - r * width / there) * exp(-dot(apart, apart) / (2.0f * 0.6f * 0.6f)) : 0.0f;
}

// The image at a pixel: `hits` the mean light of the rays around it that met a thing, those that left counted as
// black, over the share `covered` of the `sky`. The sky's light is the whole lobe's already: a pixel whose own ray left
// keeps its own, sharp as its wave.
AIR_INLINE float3 MirrorMean(float3 hits, float covered, float3 sky)
{
    return hits + (1.0f - covered) * sky;
}

#ifndef __cplusplus
// A pixel of WaterMirrorFilterConstants::lobes: the lobe's middle and width, and what its image counts at the pixel.
uint4 PackMirrorLobe(float3 direction, float spread, float3 weight)
{
    uint3 w = f32tof16(weight);
    return uint4(IndirectPackUnit(direction), f32tof16(spread), w.x | (w.y << 16), w.z);
}

float3 MirrorLobeDirection(uint4 packed)
{
    return IndirectUnpackUnit(packed.x);
}

float MirrorLobeSpread(uint4 packed)
{
    return f16tof32(packed.y);
}

float3 MirrorLobeWeight(uint4 packed)
{
    return f16tof32(uint3(packed.z & 0xFFFFu, packed.z >> 16, packed.w));
}
#endif

#ifdef __cplusplus
} // namespace air::pt::gpu
#endif

#endif
