#pragma once

// What makes a scene's sea (Ocean.h, docs/architecture.md §8.36), how the GPU side makes it from frame to frame and
// what it reports: apart from Ocean.h so that Scene.h can take them without the spectrum's declarations.

#include "air/core/Types.h"
#include "air/renderer/shader/OceanShared.h"

#include <array>
#include <string>

namespace air::renderer
{

// A swell: waves made by a distant storm, long and regular, arriving from far away (a narrow JONSWAP of its own).
struct OceanSwell
{
    float height = 0.0f;  // significant wave height (metres; 0: none)
    float period = 10.0f; // seconds, at its peak
    float heading = 0.0f; // where it travels to, degrees from +x towards +z
    float spread = 24.0f; // the exponent s of its cos^2s(theta / 2) spreading: larger is narrower
    bool operator==(const OceanSwell&) const = default;
};

// What makes the waves of a sea.
struct OceanWaves
{
    // The wind 10 m above the sea (m/s) and where it blows to (degrees from +x towards +z, as Wind::heading).
    float windSpeed = 8.0f;
    float windHeading = 0.0f;
    float fetch = 100e3f;    // metres of open water upwind (the sea's development: 100 km, a 10 m/s sea 2 m high)
    float depth = 0.0f;      // metres, for the dispersion and the spectrum's depth limit (0: deep water)
    float choppiness = 1.0f; // of the horizontal displacement that sharpens the crests (0: none)
    u64 seed = 1;
    OceanSwell swell;
    bool operator==(const OceanWaves&) const = default;
};

// How the cascades sample the spectrum.
struct OceanCascades
{
    u32 count = 4;        // 1 - kOceanMaxCascades
    u32 resolution = 256; // points a side (a power of two, kOceanMinResolution - kOceanMaxResolution)
    // Tile sizes (metres), largest first, sharing no periods. The band of cascade c + 1 starts where it holds
    // kBandWaves waves a tile; cascade 0 holds everything longer, the last everything shorter down to its grid's
    // limit.
    std::array<float, gpu::kOceanMaxCascades> tiles = {503.0f, 85.7f, 17.3f, 3.71f};
    bool operator==(const OceanCascades&) const = default;
    static constexpr float kBandWaves = 6.0f;
};

// The wind 10 m above the sea from the wind at `height` metres (Wind::speed is at 2 m): the logarithmic profile over
// open water (roughness length 0.2 mm).
float OceanWindAt10m(float speed, float height = 2.0f);

// Optional ellipse of reduced wind chop around a sheltered anchorage.
// The offshore vector has length 1/reach in metres. Alongshore reach is 2.78 times that.
struct OceanBasin
{
    float x = 0, z = 0, offshoreX = 0, offshoreZ = 0;
    bool operator==(const OceanBasin&) const = default;

    hlsl::float4 Relative(double anchorX, double anchorZ) const
    {
        return {float(x - anchorX), float(z - anchorZ), offshoreX, offshoreZ};
    }
};

// A scene's sea (SceneDesc::sea, docs/architecture.md §8.36): where its surface lies, its waves and how the cascades
// sample them, what its surface is made of.
struct OceanDesc
{
    // A pair of mesh intervals per 12.5 cm wake cell. Coarser levels still
    // follow the projected displacement error and the fixed cluster budget.
    static constexpr float kDefaultSpacing = 1.0f / 16.0f;
    bool enabled = false;
    float level = 0.0f; // the mean surface's height (metres)
    // The waves: the scene's wind (SceneDesc::dynamics.wind, at 2 m) sets their wind where it blows (OceanWindAt10m).
    OceanWaves waves;
    OceanCascades cascades;
    u32 material = 0;                // SceneDesc::materials: the surface's
    float spacing = kDefaultSpacing; // of the finest nodes' vertices (metres, a power of two)
    OceanBasin basin;
    bool operator==(const OceanDesc&) const = default;
};

// What is wrong with a sea's description (empty: nothing): the cascades' counts and sizes, the waves' ranges.
std::string ValidateOcean(const OceanDesc& desc);

// How the sea is made from frame to frame (Scene::SetOceanSettings).
struct OceanSettings
{
    u32 maxNodes = 8192;    // clusters at once (slots: vertices and CLAS)
    float lodScale = 1.0f;  // times the clustered meshes' pixel error (ClusterSettings), for the sea's cut
    double startTime = 0.0; // the sea's time at its first frame (seconds; set before it)
    // The foam (Ocean_WhitecapsCoverTheShareTheWindBreaks: with these, whitecaps cover the share of the sea observed
    // at winds of 7 to 12 m/s): seconds it takes to fade to 1/e, and how fast breaking crests make it (per second, for
    // each spread of its cascade's Jacobian, Ocean::FoamGain, the Jacobian lies below the threshold).
    float foamLifetime = 2.0f;
    float foamRate = 12.0f;
    // With SceneDesc::firstMoverWake enabled, select the hull by offset from firstMover.
    // An offset outside moverCount disables its wake. Unpowered floats make pressure waves only.
    u32 wakeMover = 0;
    bool wakePropellers = true;
    float wakeScale = 1.0f; // hull dimensions relative to the six-metre reference hull
    bool operator==(const OceanSettings&) const = default;
};

struct OceanStats
{
    u32 nodes = 0;         // in the cut
    u32 levels[25] = {};   // of them per level
    u32 flatLevel = 0;     // the first level without waves (its nodes are made once)
    u32 madeThisFrame = 0; // nodes whose vertices were made
    u32 clasThisFrame = 0; // nodes whose CLAS were instantiated: those made, or all when rays ask for them anew
    u32 entered = 0;       // of them, nodes new to the cut (or with another template)
    u32 leftThisFrame = 0; // slots their nodes left: they rest
    u32 restingSlots = 0;
    u32 visited = 0; // nodes the cut tested
    u32 forced = 0;  // splits its restriction added
    u32 triangles = 0;
    bool simulated = false; // the cascades were made again
    bool built = false;     // the cluster BLAS was built again
    bool anchorMoved = false;
    bool seabed = false; // a depth map of the terrain under the sea shapes the waves (shallow water)
    u32 depthBaked = 0;  // its levels baked this frame
    double time = 0.0;
    double anchorX = 0.0; // the surface's anchor, in the scene's coordinates (as the waves' phases)
    double anchorZ = 0.0;
    float lodScale = 1.0f;          // the memory-driven scale of the cut's pixel error (NextClusterLodScale)
    float windSpeed = 0.0f;         // at 10 m
    float significantHeight = 0.0f; // of the waves the cascades hold (4 sqrt of their variance)
    float cpuMs = 0.0f;             // the frame thread's time in the sea's passes
    u64 vertexPoolBytes = 0;
    u64 clasPoolBytes = 0;
    u64 blasBytes = 0;
    u64 textureBytes = 0;
};

} // namespace air::renderer
