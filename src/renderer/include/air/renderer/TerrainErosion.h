#pragma once

// The procedural terrain's erosion (docs/architecture.md §8.30): rivers cutting valleys into an uplifted grid by the
// stream power law, hillslopes creeping and collapsing to their talus angle. Made of float arithmetic, sqrt and the
// portable powers alone, so that every platform erodes the built-in world to the same bits (Scene.h).

#include "air/core/Types.h"

#include <span>
#include <vector>

namespace air::renderer
{

struct TerrainErosion
{
    u32 steps = 80;
    float erodibility = 1.4f; // the stream power law's K dt a step (rivers lower by K dt A^m S, A the area drained)
    float concavity = 0.3f;   // its m: the smaller, the steeper large rivers are against small ones
    float talusRise = 0.6f;   // how much steeper slopes may stand from talusHeight up (rock faces) than low down
    float talusHeight = 900.0f;
    float creep = 0.03f; // hillslope diffusion a step: of the 4 neighbours' difference
};

// The steepest slope (a tangent) that stands above ground at height `below` where the talus angle's tangent is
// `talus`: steeper higher up.
float TerrainSteepestSlope(float talus, float below, const TerrainErosion& settings);

// A priority flood from the border (Barnes, Lehman and Mulla, 2014) over side x side heights (x fastest): every
// depression filled, each point raised to at least `lift` above the neighbour it was reached from, and `order` the
// points from the border inwards, each after every lower neighbour (so after its receiver). The border stays.
void FillTerrainDepressions(std::vector<float>& heights, u32 side, float lift, std::vector<u32>& order);

struct ErodedTerrain
{
    std::vector<float> heights;
    std::vector<float> area; // square metres each point drains (its own included)
};

// `heights` (side x side points, x fastest, `spacing` metres apart) raised by `uplift` (metres a step) and eroded,
// no slope steeper than TerrainSteepestSlope of `talus` towards a point's receiver: the border is the base level and
// stays. Its parallel parts gather per point: the same bits for any number of threads.
ErodedTerrain ErodeTerrain(std::vector<float> heights, std::span<const float> uplift, std::span<const float> talus,
                           u32 side, float spacing, const TerrainErosion& settings);

} // namespace air::renderer
