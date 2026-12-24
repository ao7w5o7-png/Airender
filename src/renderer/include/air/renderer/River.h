#pragma once

// Running water (docs/architecture.md §8.43): the steady flow of a river, a brook or a pond they pass through, over a
// bed given as heights on a grid, solved when the scene is made; the mesh of its surface, and the map of its currents
// (FlowMap.h) that the water's shading takes its waves and its foam from (Material::flow).
//
// The flow is the shallow water equations' (depth averaged, Manning's friction) on a staggered grid: the surface's
// gradient implicitly with volumes that never fall below none (Casulli 1990, 2009), the momentum carried
// semi-Lagrangian, a face's depth that of the side the water comes from (Stelling and Duinmeijer 2003), so that water
// spills over sills, runs dry and wets its banks. It is run until it stands still, on grids of four and two times the
// cells' size first.

#include "air/renderer/FlowMap.h"
#include "air/renderer/SceneDesc.h"

#include <span>
#include <vector>

namespace air::renderer
{

// A cell no water enters.
inline constexpr float kRiverWall = 1e9f;

// Heights on a grid over x and z: cell (i, j)'s centre at origin + (i, j) cell, x fastest.
struct RiverGrid
{
    hlsl::float2 origin = {0.0f, 0.0f}; // metres along x and z
    float cell = 0.125f;
    u32 width = 0;
    u32 height = 0;
    std::vector<float> values;

    size_t Index(u32 x, u32 z) const { return size_t(z) * width + x; }
};

// The highest of the triangles that face up over each cell's centre from `low` to `high` (x and z), kRiverWall where
// there is none: a ground's mesh, a stone in the river, as its bed.
RiverGrid MakeRiverBed(std::span<const float3> positions, std::span<const u32> indices, hlsl::float2 low,
                       hlsl::float2 high, float cell);

// Where water comes in: this much of it, over the disc.
struct RiverSource
{
    hlsl::float2 position = {0.0f, 0.0f};
    float radius = 1.0f;
    float discharge = 0.0f; // m^3/s
};

// Where it leaves: the surface over the disc is held at `level`.
struct RiverOutlet
{
    hlsl::float2 position = {0.0f, 0.0f};
    float radius = 1.0f;
    float level = 0.0f;
};

struct RiverDesc
{
    RiverGrid bed;
    std::vector<RiverSource> sources;
    std::vector<RiverOutlet> outlets; // one at least, or the water would rise for ever
    // The level the flow starts from: the hollows below it that a source or an outlet lies in, filled.
    float level = 0.0f;
    // Manning's roughness, s/m^(1/3): 0.03 clean earth, 0.035 gravel, 0.05 stones and weed.
    float manning = 0.035f;
    // How long it runs before it is taken as steady, seconds of a brook's own time (its pools settle sooner than real
    // ones): some tens for the water to pass through and as many for what it stirred to die away.
    float seconds = 100.0f;
};

struct RiverFlow
{
    RiverGrid level;                    // the surface's height; the bed's where it is dry
    std::vector<float> depth;           // metres; 0: dry
    std::vector<hlsl::float2> velocity; // m/s along x and z, at the cells' centres
    std::vector<float> foam;            // coverage 0 - 1: made where the water breaks, carried on, dying away
    float inflow = 0.0f;                // m^3/s the sources give
    float outflow = 0.0f;               // m^3/s that leave through the outlets
};

RiverFlow SolveRiver(const RiverDesc& desc);

// The flow's surface as a sheet that reaches a little into its banks (they cut it where they rise through it), its
// triangles facing up. Triangles of `spacing` cells.
Mesh MakeRiverMesh(std::string name, const RiverFlow& flow, u32 spacing = 1);

// The currents as the water's shading reads them (FlowMap.h), carried on into the banks.
FlowMap MakeFlowMap(std::string name, const RiverFlow& flow);

// Adds the river to the scene: its mesh, its flow map, and an instance of `water` (a material of the scene's, copied
// with its flow set). Returns the instance's index.
u32 AddRiver(SceneDesc& scene, std::string name, const RiverFlow& flow, const Material& water);

} // namespace air::renderer
