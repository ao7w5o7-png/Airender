// What a particle brings into its gas volume (ParticleGasShared.h, docs/architecture.md §8.39): the smoke it carries,
// evenly over its life, heat, and a push that drives the gas towards the particle's own motion. Shared by C++ and HLSL
// (the tests feed a grid on the CPU).
//
// Its amounts are of the particle's, not of a cell's: they go into the cells around its way through the step under a
// kernel as wide as it is, whose weights add up to one over the cells they reach. So as much arrives in large cells as
// in small ones, at any frame rate and whatever the ground cuts off; what lies beyond the box's open sides is gone.
//
// The including code defines, before it includes this:
//   bool GasGround(int x, int y, int z)                 the cell lies in the ground
//   void GasFeed(uint cell, uint channel, int amount)   adds to a cell's kGasFed integers, in any order
#ifndef AIR_RENDERER_PARTICLE_GAS_FEED_HLSLI
#define AIR_RENDERER_PARTICLE_GAS_FEED_HLSLI

#include "air/renderer/shader/ParticleGasShared.h"
#include "air/renderer/shader/ParticleShared.h"

AIR_CONST float kGasNarrowest = 1.5f; // cells: a kernel's radius, for a particle smaller than the cells can hold,
AIR_CONST float kGasWidest = 16.0f;   // and for one so large that it would reach too many of them
AIR_CONST float kGasFarthest = 16.0f; // cells: the way in a step a kernel is drawn out along
AIR_CONST float kGasMost = 8.0f;      // of density, heat or push, into a cell from one particle and step

// What a particle gives in a step.
struct GasGift
{
    float3 from; // cells, from the box's lowest corner: its way
    float radius;
    float3 to;
    float density; // of one cell that got it all; so are the others
    float3 motion; // m/s x push
    float heat;
    float push;
};

// How much of the dt seconds up to the age `age` a particle lived.
AIR_INLINE float GasSeconds(float age, float dt, float lifetime)
{
    return max(min(age, lifetime) - max(age - dt, 0.0f), 0.0f);
}

// `size`: its radius now, metres; `life`: the seconds it gives its smoke in (its lifetime; ParticleLookData::forever for
// one that stays, which then goes on); `seconds`: of this step (GasSeconds).
AIR_INLINE GasGift MakeGasGift(ParticleEmitterData e, ParticleGasData gas, float3 position, float3 velocity, float size,
                               float life, float seconds)
{
    float perCell = 1.0f / (gas.cell * gas.cell * gas.cell);
    float3 way = velocity * (seconds / gas.cell);
    GasGift g;
    g.to = (position - gas.corner) * (1.0f / gas.cell);
    g.from = g.to - way * min(kGasFarthest / max(length(way), 1e-6f), 1.0f);
    g.radius = clamp(size / gas.cell, kGasNarrowest, kGasWidest);
    g.density = e.gasDensity * gas.perExtinction * (seconds / life) * perCell;
    g.heat = e.gasHeat * seconds * perCell;
    g.push = e.gasPush * seconds * perCell;
    g.motion = velocity * g.push;
    return g;
}

// The kernel at a cell's centre, before its sum is made one: (1 - d^2)^2 of the distance to the particle's way.
AIR_INLINE float GasKernel(GasGift g, float3 at)
{
    float3 way = g.to - g.from;
    float3 d = at - g.from;
    d = d - way * saturate(dot(d, way) / max(dot(way, way), 1e-8f));
    float w = max(1.0f - dot(d, d) / (g.radius * g.radius), 0.0f);
    return w * w;
}

// Rounds an amount down and hands what is left on to the next cell: in all, no more than one unit goes astray, and
// which way is chance (`rest` starts as a random number in [0, 1)).
AIR_INLINE int GasWhole(float amount, AIR_INOUT(float) rest)
{
    float sum = amount + rest;
    float whole = floor(sum);
    rest = sum - whole;
    return int(whole);
}

// The cells whose centres the kernel may reach, in rows along x; none if it misses the box.
struct GasReach
{
    int x0;
    int y0;
    int z0;
    int x1;
    int rowsY; // of the rows in a layer
    int rows;
};
AIR_INLINE GasReach MakeGasReach(ParticleGasData gas, GasGift g)
{
    GasReach r;
    r.x0 = int(ceil(min(g.from.x, g.to.x) - g.radius - 0.5f));
    r.y0 = max(int(ceil(min(g.from.y, g.to.y) - g.radius - 0.5f)), 0); // (the box stands on a floor)
    r.z0 = int(ceil(min(g.from.z, g.to.z) - g.radius - 0.5f));
    r.x1 = int(floor(max(g.from.x, g.to.x) + g.radius - 0.5f));
    int y1 = int(floor(max(g.from.y, g.to.y) + g.radius - 0.5f));
    int z1 = int(floor(max(g.from.z, g.to.z) + g.radius - 0.5f));
    bool misses = r.x1 < 0 || y1 < 0 || z1 < 0 || r.x0 >= int(gas.cellsX) || r.y0 >= int(gas.cellsY) ||
                  r.z0 >= int(gas.cellsZ);
    r.rowsY = max(y1 - r.y0 + 1, 0);
    r.rows = misses ? 0 : r.rowsY * max(z1 - r.z0 + 1, 0);
    return r;
}

// A particle feeds its gas in kGasParts parts, each every so many-th row, side by side: a wide kernel has thousands of
// cells. First each adds up its cells' weights; the parts' sum in all makes the kernel one.
AIR_INLINE float GasOpen(GasGift g, GasReach r, uint part)
{
    float sum = 0.0f;
    for (int row = int(part); row < r.rows; row += int(kGasParts))
    {
        int y = r.y0 + row % r.rowsY;
        int z = r.z0 + row / r.rowsY;
        for (int x = r.x0; x <= r.x1; ++x)
        {
            float w = GasKernel(g, float3(float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f));
            if (w > 0.0f && !GasGround(x, y, z))
            {
                sum += w;
            }
        }
    }
    return sum;
}

// `open`: the sum of the parts' GasOpen; `random`: the particle's and step's, in [0, 1).
AIR_INLINE void FeedGas(ParticleGasData gas, GasGift g, GasReach r, uint part, float open, float random)
{
    if (open <= 0.0f)
    {
        return; // buried
    }
    float share = 1.0f / open;
    float rest = random + float(part) * 0.61803399f; // the parts' remainders spread evenly
    rest -= floor(rest);
    float restDensity = rest;
    float restHeat = rest;
    float restPush = rest;
    float restX = rest;
    float restY = rest;
    float restZ = rest;
    int nx = int(gas.cellsX);
    int ny = int(gas.cellsY);
    for (int row = int(part); row < r.rows; row += int(kGasParts))
    {
        int y = r.y0 + row % r.rowsY;
        int z = r.z0 + row / r.rowsY;
        if (y >= ny || z < 0 || z >= int(gas.cellsZ))
        {
            continue;
        }
        for (int x = max(r.x0, 0); x <= min(r.x1, nx - 1); ++x)
        {
            float w = share * GasKernel(g, float3(float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f));
            if (!(w > 0.0f) || GasGround(x, y, z))
            {
                continue;
            }
            uint cell = uint(x + nx * (y + ny * z));
            if (g.density != 0.0f)
            {
                GasFeed(cell, 0u, GasWhole(clamp(w * g.density, -kGasMost, kGasMost) * kGasFedUnits, restDensity));
            }
            if (g.heat != 0.0f)
            {
                GasFeed(cell, 1u, GasWhole(clamp(w * g.heat, -kGasMost, kGasMost) * kGasFedUnits, restHeat));
            }
            if (g.push > 0.0f)
            {
                float held = min(kGasMost / (w * g.push), 1.0f) * w; // the velocities in the push's proportion
                GasFeed(cell, 2u, GasWhole(held * g.push * kGasFedUnits, restPush));
                GasFeed(cell, 3u, GasWhole(held * g.motion.x * kGasFedMotionUnits, restX));
                GasFeed(cell, 4u, GasWhole(held * g.motion.y * kGasFedMotionUnits, restY));
                GasFeed(cell, 5u, GasWhole(held * g.motion.z * kGasFedMotionUnits, restZ));
            }
        }
    }
}

#endif
