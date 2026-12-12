#pragma once

// Fog (docs/architecture.md §8.38): media in the air between the surfaces that scatter and absorb light, so that the
// sun's light shows in shafts where the scene shadows it (god rays) and lamps glow in cones. A scene's fog is a
// height fog over all of it (a layer of a density that falls off above a height, patchy, drifting with the wind),
// local fog volumes (boxes and ellipsoids: a bank in a hollow, mist over a pond) and fluids: boxes whose density a
// simulation moves (smoke or fog that rises, sinks, drifts with the wind and swirls round the bodies that pass through
// it; FluidScene). All of them are media of shader/FogShared.h, which the path tracer tracks when it accumulates (the
// reference: every scattering order, every light, exact) and lights in froxels in real time.

#include "air/core/Types.h"
#include "air/renderer/shader/FogShared.h"
#include "air/renderer/shader/HlslCompat.h"

#include <vector>

namespace air::renderer
{

// Fog over the whole scene: its density per metre is `density` at `height` and below, and falls off by e every
// `falloff` metres above it.
struct FogLayer
{
    bool enabled = false;
    float density = 0.01f;    // extinction per metre at `height` and below (visibility about 3 / density metres)
    float height = 0.0f;      // metres (world y)
    float falloff = 25.0f;    // metres
    float albedo = 0.95f;     // single scattering
    float anisotropy = 0.6f;  // Henyey-Greenstein g: > 0 scatters forwards (bright towards the sun)
    float noise = 0.5f;       // 0 - 1: how much the density varies, between 1 - noise and 1 + noise times
    float noiseScale = 40.0f; // metres: the size of its patches

    bool operator==(const FogLayer&) const = default;
};

enum class FogShape : u8
{
    Box,
    Ellipsoid,
};

// A bank of fog: a box or an ellipsoid of `size` (metres along its own x, y, z), centred on `position`, turned by
// `yaw` degrees about the vertical; its density fades in over `edge` metres from its surface.
struct FogVolume
{
    bool enabled = true;
    FogShape shape = FogShape::Box;
    hlsl::float3 position = {0.0f, 0.0f, 0.0f};
    hlsl::float3 size = {20.0f, 4.0f, 20.0f};
    float yaw = 0.0f;
    float density = 0.1f; // extinction per metre inside
    float edge = 2.0f;    // metres
    float albedo = 0.95f;
    float anisotropy = 0.5f;
    float noise = 0.5f;
    float noiseScale = 6.0f;

    bool operator==(const FogVolume&) const = default;
};

// Where a fluid takes in smoke or fog: a sphere that adds density and heat at a rate, and pushes.
struct FluidSource
{
    hlsl::float3 position = {0.0f, 0.0f, 0.0f};
    float radius = 0.5f;      // metres
    float rate = 1.0f;        // density added per second at its centre (the fluid's density saturates at 1)
    float temperature = 1.0f; // heat added per second (warmer than the air rises: buoyancy)
    hlsl::float3 velocity = {0.0f, 0.0f, 0.0f}; // m/s it pushes the fluid at

    bool operator==(const FluidSource&) const = default;
};

// A box of `size` metres, its bottom centred on `position`, whose density a simulation on the GPU moves (FluidScene,
// docs/architecture.md §8.39): an incompressible flow on cells of a grid `resolution` cells along its longest side,
// carrying density and heat, lifted by buoyancy, weighed down by its density, dragged by the scene's wind, curled by
// vorticity confinement and pushed by the dynamics' bodies (the walker's feet, balls). Its floor and the terrain under
// it are walls; its other faces are open.
struct Fluid
{
    bool enabled = true;
    hlsl::float3 position = {0.0f, 0.0f, 0.0f};
    hlsl::float3 size = {16.0f, 6.0f, 16.0f};
    u32 resolution = 64;  // cells along the longest side (8 - 256)
    float density = 1.0f; // extinction per metre at density 1
    float albedo = 0.9f;
    float anisotropy = 0.3f;
    float buoyancy = 2.0f;     // m/s^2 per unit of heat
    float weight = 0.0f;       // m/s^2 per unit of density, downwards (cold fog sinks and pools: > 0)
    float vorticity = 2.0f;    // confinement's strength (keeps the small eddies)
    float dissipation = 0.05f; // of the density per second
    float cooling = 0.5f;      // of the heat per second
    float windDrag = 0.5f;     // per second: how fast the flow takes the scene's wind's velocity
    bool bodies = true;        // the dynamics' bodies push it
    float initialDensity =
        0.0f; // density the box starts with, in a layer over the ground (a third of the box, at most 1.2 m)
    std::vector<FluidSource> sources;

    bool operator==(const Fluid&) const = default;
};

// What the fluids' simulation did in the last frame (Scene::GetFluidStats).
struct FluidStats
{
    u32 fluids = 0;         // simulated
    u32 cells = 0;          // over all of them
    u32 steps = 0;          // this frame
    u32 iterations = 0;     // of the pressure's solve, per step
    bool simulated = false; // the device runs them (their shaders are there)
};

struct Fog
{
    FogLayer layer;
    std::vector<FogVolume> volumes;
    std::vector<Fluid> fluids;
    // How fast the media's noise drifts with the scene's wind (Dynamics::wind), times its velocity.
    float drift = 1.0f;

    bool Any() const
    {
        if (layer.enabled && layer.density > 0.0f)
        {
            return true;
        }
        for (const FogVolume& v : volumes)
        {
            if (v.enabled && v.density > 0.0f)
            {
                return true;
            }
        }
        for (const Fluid& f : fluids)
        {
            if (f.enabled && f.density > 0.0f)
            {
                return true;
            }
        }
        return false;
    }
    bool operator==(const Fog&) const = default;
};

// A fluid's cells: `resolution` along its box's longest side, each side at least 4 (cellSize: metres).
void FluidCells(const Fluid& fluid, u32& x, u32& y, u32& z, float& cellSize);

// The media of `fog` (shader/FogShared.h) in the table's order, positions less (originX, originY, originZ) (the render
// origin): the layer, the enabled volumes, then the enabled fluids' boxes (their `texture` kInvalidIndex: the caller
// gives them their densities' grid), at most gpu::kMaxFogMedia. `fluids`: false leaves the fluids out (the CPU
// reference, which has none).
std::vector<gpu::FogMedium> MakeFogMedia(const Fog& fog, double originX, double originY, double originZ, bool fluids);

// The fluid each kFogGrid medium of MakeFogMedia came from (its index in fog.fluids), in their order.
std::vector<u32> FogMediaFluids(const Fog& fog);

} // namespace air::renderer
