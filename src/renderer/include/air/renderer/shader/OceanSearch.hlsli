// Where a ray crosses the sea's waves (docs/architecture.md §8.36), shared by C++ and HLSL: the search OceanField.hlsli
// runs over the cascades' textures, and the tests over waves they know (Ocean_RaysFindTheWaves). The includer defines,
// before including this file,
//   void OceanSearchStart(float2 rest)
// called once, before the first read, with a point near where the ray may cross (what changes slowly over the sea, its
// shallow water's factors, is taken there), and
//   float3 OceanSearchDisplacement(float2 rest, float footprint)
// how far the waves carry the surface's point from its place at rest, averaged over `footprint` metres.
#ifndef AIR_RENDERER_OCEAN_SEARCH_HLSLI
#define AIR_RENDERER_OCEAN_SEARCH_HLSLI

#include "air/renderer/shader/HlslCompat.h"

// The points a ray's height above the waves is taken at: at its start, to know on which side of them it lies; along it;
// and to narrow a crossing down.
AIR_CONST uint kOceanSearchStart = 3u;
AIR_CONST uint kOceanSearchSteps = 6u;
AIR_CONST uint kOceanSearchNarrowing = 3u;

// A ray steeper than the waves crosses their surface once: at kOceanSearchSteep and more a few steps from the mean level
// find where, and one that left the surface at kOceanSearchLeaves does not meet it again (docs/architecture.md §8.36).
AIR_CONST uint kOceanSearchDirect = 4u;
AIR_CONST float kOceanSearchSteep = 0.4f; // the sine of its climb
AIR_CONST float kOceanSearchLeaves = 0.25f;

AIR_CONST float kOceanSearchFootprint = 1.0f / 32.0f; // of the distance, as a path's further hits (LoadSurface)
AIR_CONST float kOceanSearchFinest = 0.02f;           // metres: no wave of the cascades is shorter
AIR_CONST float kOceanSearchFarthest = 30000.0f;      // metres: beyond, a ray along the level finds none
AIR_CONST float kOceanSearchCalm = 0.05f;             // metres the slab reaches at least: a sea without waves
AIR_CONST float kOceanSearchOnSurface = 4.0f;         // pixels off the fields' surface its triangles may lie

// The sea's ray and what it finds.
struct OceanSearch
{
    float3 origin;    // in the waves' coordinates
    float3 direction; // of length 1
    float farthest;   // metres along it
    float level;      // the mean surface's height
    float reach;      // how far the waves rise and fall from it at most
    float pixel;      // the size of a pixel at the origin, metres
    float side;       // of the surface, if it starts on it: 1 the air, -1 the water, 0 not known
    bool any;         // whether there is a crossing is enough, not where
    bool started;     // `start` is known, from another ray of this origin
    float2 start;     // OceanCrossing::start
};

struct OceanCrossing
{
    bool found;
    bool below;  // met from the water
    float t;     // metres along the ray
    float2 rest; // the surface's point there, at rest
    bool started; // the ray began among the waves, and
    float2 start; // the waves carry the surface sideways this far there: a read or two less for the next ray
};

// The waves lie within a slab about the mean level. The ray's points in it are averaged over a footprint that grows
// with their distance, so that far off the surface is the flat one: from outside of the slab they lie evenly, from
// inside denser near the start. Between the first two on different sides of the waves the crossing is narrowed down.
// A ray that leaves the sea's surface itself starts on its triangles, a little off the fields': within a few pixels'
// size of these it starts on them, on the side it leaves for, or on the one the caller knows: a mirror's ray that dips
// under the waves beside its start has met them there, as it meets the triangles, and has not left into the water. A
// point in the water finds the surface over it however near. With no pixel's size a ray starts on it nowhere.
//
// One loop with one read of the waves for steep rays and flat ones: the search is inlined wherever a shader traces.
AIR_INLINE OceanCrossing FindOceanCrossing(OceanSearch s)
{
    OceanCrossing r;
    r.found = false;
    r.below = false;
    r.t = 0.0f;
    r.rest = float2(0.0f, 0.0f);
    r.started = false;
    r.start = float2(0.0f, 0.0f);
    if (s.side * s.direction.y >= kOceanSearchLeaves)
    {
        return r; // steeply off the surface, into its own side
    }
    float above = s.origin.y - s.level;
    float reach = max(s.reach, kOceanSearchCalm);
    float outside = abs(above) - reach;
    if (outside >= 0.0f && above * s.direction.y >= 0.0f)
    {
        return r; // out of the slab, and not towards it
    }
    float rising = s.direction.y > 0.0f ? 1.0f : -1.0f;
    float slope = 1.0f / max(abs(s.direction.y), 1e-6f);
    float enter = max(outside, 0.0f) * slope;
    float leave = min((reach - rising * above) * slope, min(s.farthest, kOceanSearchFarthest));
    if (enter >= leave)
    {
        return r;
    }
    // The mean level's crossing, or a little way along a ray that hardly climbs or falls.
    float level = clamp(-rising * above * slope, enter, min(leave, enter + 32.0f * reach));
    OceanSearchStart(float2(s.origin.x + s.direction.x * level, s.origin.z + s.direction.z * level));

    bool steep = abs(s.direction.y) >= kOceanSearchSteep;
    uint starting = outside < 0.0f ? (s.started ? 1u : kOceanSearchStart) : 0u;
    float finest = max(2.0f * s.pixel, kOceanSearchFinest);
    float stride = (leave - enter) / float(kOceanSearchSteps);
    float ratio = 1.0f;
    float side = above > 0.0f ? 1.0f : -1.0f;
    float shift = 0.0f;
    bool on = false;
    bool crossed = false;
    float before = enter;
    float clearBefore = side * reach;
    float after = leave;
    float clearAfter = 0.0f;
    uint walked = 0u;
    uint narrowed = 0u;
    // How far the waves carry the surface sideways here: a step nearer each time.
    float2 drift = s.started && !steep ? s.start : float2(0.0f, 0.0f);
    float t = steep ? level : (starting > 0u ? 0.0f : enter + stride);
    uint points = steep ? kOceanSearchDirect : starting + kOceanSearchSteps + kOceanSearchNarrowing;
    for (uint i = 0u; i < points && !r.found; ++i)
    {
        float3 p = s.origin + s.direction * t;
        float2 place = float2(p.x, p.z);
        float3 d = OceanSearchDisplacement(place - drift, max(finest, t * kOceanSearchFootprint));
        drift = float2(d.x, d.z);
        float clear = p.y - (s.level + d.y) - shift;
        r.rest = place - drift;
        r.t = t;
        if (steep)
        {
            // Where the ray is at the height the waves have here; behind its start it has left them already.
            float at = t;
            float next = (s.level + d.y - s.origin.y) / s.direction.y;
            t = max(next, 0.0f);
            // (a step shorter than a quarter of the footprint: it has arrived)
            if (i + 1u == points || (i > 0u && abs(t - at) < 0.25f * max(finest, at * kOceanSearchFootprint)))
            {
                float beyond = kOceanSearchOnSurface * s.pixel * (s.side * rising < 0.0f ? -1.0f : 1.0f);
                r.found = next * abs(s.direction.y) > beyond && next < s.farthest;
                r.t = t;
                r.rest = float2(s.origin.x + s.direction.x * t, s.origin.z + s.direction.z * t) - drift;
                side = -rising;
                break;
            }
        }
        else if (i < starting)
        {
            if (i + 1u == starting)
            {
                r.started = true;
                r.start = drift;
                on = abs(clear) < kOceanSearchOnSurface * s.pixel;
                if (on && s.side == 0.0f && abs(s.direction.y) >= kOceanSearchLeaves)
                {
                    break;
                }
                shift = on ? clear : 0.0f;
                side = on && s.side != 0.0f ? s.side : (clear > 0.0f ? 1.0f : -1.0f);
                clearBefore = on ? 0.0f : clear;
                t = min(max(2.0f * finest, on ? 0.0f : 0.5f * abs(clear)), leave);
                ratio = pow(leave / t, 1.0f / float(kOceanSearchSteps - 1u));
            }
        }
        else
        {
            side = on && s.side == 0.0f && walked == 0u ? (clear > 0.0f ? 1.0f : -1.0f) : side;
            ++walked;
            if (clear * side <= 0.0f)
            {
                after = t;
                clearAfter = clear;
                crossed = true;
            }
            else
            {
                before = t;
                clearBefore = clear;
            }
            if (crossed)
            {
                // Where the line through the two heights meets the surface, next from the side that falls on.
                r.found = s.any || narrowed == kOceanSearchNarrowing;
                float part = clearBefore - clearAfter;
                t = lerp(before, after, abs(part) > 1e-6f ? clamp(clearBefore / part, 0.02f, 0.98f) : 0.5f);
                ++narrowed;
            }
            else if (walked == kOceanSearchSteps)
            {
                break;
            }
            else
            {
                t = min(starting > 0u ? t * ratio : t + stride, leave);
            }
        }
    }
    r.below = side < 0.0f;
    return r;
}

#endif
