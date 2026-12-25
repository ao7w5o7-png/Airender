// How the raster grass's stems and leaves that are thinner than a pixel are drawn (docs/architecture.md §8.31). Only
// scalars: the tests include it as C++ (GrassTests.cpp).
#ifndef AIR_PT_GRASS_THIN_HLSLI
#define AIR_PT_GRASS_THIN_HLSLI

#include "air/renderer/shader/HlslCompat.h"

// The share of a sward's blades that are drawn at a distance: `full`, the full distance over it; `narrow`, a blade's own
// width over the one it is drawn with; `pixels`, how many of them it is long; `facing`, the cosine between the look and
// the ground's normal; `reach`, how many times as far they may stand for a look from above.
float GrassKept(float full, float narrow, float pixels, float facing, float reach)
{
    float hide = narrow * saturate(3.0f * facing) * saturate(pixels * pixels / 16.0f);
    return min(max(full * full, min(hide, reach * reach * full * full)), narrow);
}

// Of stems and leaves drawn as wide as a pixel allows, `share` of which width is their own, so many are left out that
// the others cover what all of them would: how much of the width one takes whose chance (0 - 1, a hash's) is `chosen`.
// It narrows before it goes.
float GrassThinned(float share, float chosen)
{
    float ramp = max(min(0.1f * share, 1.0f - share), 1e-6f);
    return saturate((share + ramp - chosen) / (2.0f * ramp));
}

// How far a leaf stands for many around it, `own` of whose drawn width is its own.
float GrassManyLeaves(float own)
{
    return saturate(1.0f - own / 0.65f);
}

// How much of the sun a place on a leaf gets where `share` of its light comes through the leaves above: all of it or
// none, in flecks along the leaf. `here`, `next`: the chances (0 - 1, a hash's) of the stretch the place lies in and of
// the one after, `along`: how far through its stretch it is.
float GrassFleck(float share, float here, float next, float along)
{
    float edge = saturate((along - 0.6f) / 0.4f);
    return lerp(here < share ? 1.0f : 0.0f, next < share ? 1.0f : 0.0f, edge * edge * (3.0f - 2.0f * edge));
}

#endif
