// A crowd of particles too large to draw (docs/architecture.md §8.44, Crowds): how many are drawn for all of them, and
// what one that is drawn has to be for those that are not. Shared by C++ and HLSL (the tests check it against numbers;
// the including code chooses the namespace).
//
// Which are drawn, each particle keeps to for its life, by a random number of its own: a crowd gets coarser, neither
// torn nor restless. Those that are hide as much as all did: as much of what lies behind them, and with it as much of
// their light, which their optical depth divided by their share does not (one that is opaque is no more so for that).
#ifndef AIR_PARTICLE_CROWD_HLSLI
#define AIR_PARTICLE_CROWD_HLSLI

#include "air/renderer/shader/HlslCompat.h"

// How many particles are drawn at most, with room for `capacity`: each by a random number of its own, so that four times
// the spread of their number is left free (of very little room not all).
AIR_INLINE float MostSeen(uint capacity)
{
    float room = float(capacity);
    return max(room - 4.0f * sqrt(room), 0.25f * room);
}

// The room the crowds have beside `others`, which are all drawn.
AIR_INLINE uint RoomBeside(uint others, uint capacity)
{
    return capacity - min(others, capacity - 1u);
}

// Of `seen` particles the camera sees the share that is drawn.
AIR_INLINE float SeenShare(uint seen, uint capacity)
{
    return min(MostSeen(capacity) / max(float(seen), 1.0f), 1.0f);
}

// A particle is drawn for others by a random number of its own from [0, 1): of so large a share of them how much is there
// of it. All or nothing, but in a narrow stretch between the two: as the share changes none comes or goes at once.
AIR_INLINE float DrawnOf(float random, float share)
{
    return share < 1.0f ? saturate((share - random) / (0.25f * share * (1.0f - share) + 1e-9f)) : 1.0f;
}

// and what that comes to on average.
AIR_INLINE float MeanDrawn(float share)
{
    return share * (1.0f - 0.125f * (1.0f - share));
}

// What drawing a splat costs is counted in entries of the smallest tiles' sorted lists, one for each it touches. A tile's
// soft ones (Particles.Soft) are looked through until nothing shines through them any more: of thicker ones it takes no
// more than of those of kFaint, so each costs less, but no less than its own entries in the lists of larger tiles. And
// nobody sees one of many that are fainter than kFaint: those of one optical depth of kFaint cost what one does, as it
// can be drawn for all of them (FaintShare). This is what an entry of a splat costs whose box is `extent` tiles wide or
// high; `hides` is how far others can hide it (Hidden; 0 of one that is not soft).
AIR_CONST float kFaint = 0.1f;
AIR_INLINE float CostOfEntry(float opacity, float hides, float extent)
{
    float least = lerp(1.0f, 0.25f, saturate(extent - 2.0f));
    return opacity < kFaint ? opacity / kFaint : lerp(1.0f, max(kFaint / opacity, least), hides);
}

// How far others can hide a splat that begins so far from the eye, `thickness` deep: not at all where the eye is in it,
// for those around the eye all begin there and none lies behind another; as any from a quarter of its depth on.
AIR_INLINE float Hidden(float away, float thickness)
{
    return saturate(4.0f * away / thickness);
}

// Of the faint ones, which touch `faint` tiles where there is room for `budget` entries of theirs, the share drawn.
AIR_INLINE float FaintShare(float faint, float budget, float opacity)
{
    return opacity < kFaint && faint > budget ? max(budget / faint, opacity / kFaint) : 1.0f;
}

// The splats of a frame, binned by what each costs: from 2^bin on to twice that. What they take together, in units of
// 2^shift entries (what they cost, or less where something hides a part of one); and how many they are, in 64ths, each
// as much as it takes of what it costs.
AIR_CONST uint kCostBins = 18u;
AIR_CONST float kCostParts = 64.0f;
struct CrowdCosts
{
    uint entries[kCostBins];
    uint parts[kCostBins];
};

// The most that any may cost for all of them to take no more than `budget` entries: who costs less is drawn, of those
// that cost more so many that they take as much as if each cost that. So a crowd of large ones that fill the view thins
// out itself, not the few sparks before it.
AIR_INLINE float MostCost(CrowdCosts c, uint shift, float budget)
{
    uint parts = 0u;
    AIR_UNROLL for (uint i = 0u; i < kCostBins; ++i)
    {
        parts += c.parts[i];
    }
    float most = 0.0f;
    float taken = 0.0f; // by those of the bins before
    bool found = false;
    AIR_UNROLL for (uint bin = 0u; bin < kCostBins; ++bin)
    {
        if (!found)
        {
            most = parts > 0u ? (budget - taken) * kCostParts / float(parts) : 1e30f;
            found = most < float(2u << bin);
        }
        taken += float(c.entries[bin]) * float(1u << shift);
        parts -= c.parts[bin];
    }
    return found ? most : 1e30f;
}

// Each splat is drawn or not by its own random number: the room for those that take `budget` entries on average, a tenth
// more and four times the spread of splats with nine entries each.
AIR_INLINE float RoomFor(float budget)
{
    return 1.1f * budget + 12.0f * sqrt(budget);
}

// How much a splat of so much optical depth through its middle hides on the whole: a disc that thins evenly with the
// area around its middle.
AIR_INLINE float CoverOf(float tau)
{
    return tau > 0.01f ? 1.0f - (1.0f - exp(-tau)) / tau : tau * (0.5f - tau * (1.0f / 6.0f));
}

// The optical depth of one that hides so much (a fit: 1% off at most for depths up to 3, 3% up to 10).
AIR_INLINE float DepthOfCover(float cover)
{
    return 2.0f * cover / (1.0f - cover) *
           (1.0f - cover * (1.0f / 3.0f + cover * (1.0f / 9.0f + cover * (1.0f / 18.0f))));
}

// What a splat of the optical depth `tau` has to be where a share like it is drawn for all: thicker, and where that does
// not do, larger by the factor (of its area) returned.
AIR_CONST float kThickest = 3.0f; // as good as opaque: thicker ones hide little more
AIR_INLINE float Thicken(AIR_INOUT(float) tau, float share)
{
    float thickest = max(tau, kThickest);
    float most = CoverOf(thickest);
    float wanted = CoverOf(tau) / share;
    tau = wanted < most ? DepthOfCover(wanted) : thickest;
    return max(wanted / most, 1.0f);
}

#endif
