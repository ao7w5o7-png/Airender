#pragma once

// A coast for the procedural world (Terrain.h's ProceduralTerrain, docs/architecture.md §8.30, §8.36): the land falls
// to a sea along a coastline across the world, wandering through bays and around headlands, and (`island`) near the
// world's edges, so that the land never ends above the water. Where the land is low a beach slopes into the water, a
// sandbar off it, and a bank rises behind it; where hills or mountains meet the sea they end in cliffs over a rocky
// shore, the land above them falling to their edge; under the water the shallows fall to the seabed, quickly under
// cliffs. Deterministic, like the world: every value depends only on the place in the whole world.

#include "air/core/Types.h"

namespace air::renderer
{

struct TerrainCoast
{
    bool enabled = false;
    float seaLevel = 28.0f; // the sea's height (metres, as the terrain's heights: the plains lie about 8 m above it)
    float heading = 225.0f; // where the open sea lies, degrees from +x towards +z (the plains' side)
    float offset = 500.0f;  // the coastline's mean distance from the world's centre towards the sea (metres)
    float depth = 24.0f;    // the seabed's depth below the sea far out (at most seaLevel: heights stay above zero)
    float shelf = 2800.0f;  // metres from the coastline to where a sandy seabed reaches that depth
    float island = 1100.0f; // the coastline's mean distance from the world's edges (metres; 0: the land reaches them)
    bool operator==(const TerrainCoast&) const = default;
};

// The coast's shape at a place, from noise: smooth over tens of metres, so that the generator computes it on a coarse
// grid and interpolates it (bilinearly) for every sample.
struct CoastPlace
{
    float distance = -1e9f; // metres from the coastline, positive seawards
    float platform = 0.0f;  // metres of rocky shore before a cliff's face
    float cliff = 0.0f;     // the highest cliff's height (metres above the sea)
    float bed = 0.0f;       // the seabed's and the beach's undulation (metres)
    float sand = 0.0f;      // seawards: the depth of a sandy seabed here (metres below the sea), and a rocky one's
    float rock = 0.0f;
};

// At world position (x, z) (metres from the centre of a world `worldSize` metres a side).
CoastPlace CoastPlaceAt(const TerrainCoast& coast, float x, float z, float worldSize, u32 seed);
CoastPlace CoastMix(const CoastPlace& a, const CoastPlace& b, float t);

// The height of the ground at a place where the land without the sea would be `land` metres high.
float CoastHeight(const TerrainCoast& coast, const CoastPlace& place, float land);

} // namespace air::renderer
