#pragma once

// What grows on a scene's ground beside its instances (docs/architecture.md §8.31): grass wherever a material lets it
// grow (Material::grass: on a terrain where its grass layer lies), and plants of several kinds that stand in it. The
// raster grass (pathtracer.grass) makes all of it around the camera each frame: no scene holds a blade, and rays see
// the ground under it. The wind of the scene's dynamics moves it, what walks and rolls presses it down.

#include "air/core/Types.h"
#include "air/renderer/shader/HlslCompat.h"

#include <vector>

namespace air::renderer
{

// The forms a plant can take. Each is made by the program in a few variants (GrassPlants.cpp).
enum class GroundPlantForm : u32
{
    Panicle,   // a grass's flowering stems with loose, drooping heads
    Spike,     // ... with dense heads like brushes
    Feather,   // feather grass: long silver awns that stream in the wind
    Daisy,     // white rays about a yellow disc
    Buttercup, // branched stems with small open flowers, yellow
    Sage,      // upright spikes of small flowers, violet
    Herb,      // broad leaves close to the ground
    Shrub,     // a small bush of many thin stems
    Spray,     // a loose cloud of tiny flowers on branched stems, yellow-green
    Tuft,      // a bunch of stiff narrow leaves that spread from its foot
    Count,
};

struct GroundPlant
{
    GroundPlantForm form = GroundPlantForm::Panicle;
    float density = 1.0f;    // plants per square metre where they stand densest
    float height = 0.6f;     // metres: the mean plant's (a herb's: its leaves' length)
    float patchSize = 16.0f; // metres across the patches they grow in
    float patchShare = 1.0f; // of the ground those patches cover (1: everywhere)
    float distance = 0.0f;   // metres around the camera they are drawn to on a flat look, from above twice as far (but
                             // shrubs); 0: as their size asks for
    // The albedo of its flowers (a grass: its heads; a herb, a tuft, a shrub: its leaves), its stems and other leaves
    // taking the sward's colours; negative: the form's own.
    hlsl::float3 color = {-1.0f, -1.0f, -1.0f};
    bool operator==(const GroundPlant&) const = default;
};

struct GroundCover
{
    // The sward: its mean blade, how many of them, and how much it differs from place to place.
    float density = 600.0f; // blades per square metre, all of them near the camera (at most 2040)
    float height = 0.3f;    // metres: the mean blade's
    float width = 0.006f;   // metres: the mean blade's at its base
    float tussock = 0.5f;   // how far the blades gather in tussocks (0: evenly spread)
    float arch = 0.5f;      // how far they bend over by themselves (0: they stand; 1: many lie over)
    float gaps = 0.0f;      // how far it opens to the ground between its clumps, a metre or two across (0: closed)
    float variety = 0.5f; // how far height, colour and dryness wander over the meadow's patches (0: the same all over)
    // Its colours: a fresh leaf's albedo, how far that takes the hue of the ground below (a turf's own colour), and a
    // dry leaf's with the share of dry ones.
    hlsl::float3 fresh = {0.075f, 0.13f, 0.03f};
    float groundTint = 1.0f;
    hlsl::float3 dry = {0.34f, 0.26f, 0.13f};
    float dryness = 0.1f;
    float gloss = 1.0f; // how far its leaves' skins mirror the light: a fresh leaf's as 1, matt ones as 0
    // What stands in it (at most gpu::kGrassMaxPlantLayers kinds, GrassPlantShared.h).
    std::vector<GroundPlant> plants;
    bool operator==(const GroundCover&) const = default;
};

} // namespace air::renderer
