#pragma once

// The currents of running water on a grid (docs/architecture.md §8.43), which the shading of a water material reads its
// waves and its foam from (Material::flow, shader/FlowWaves.hlsli). SolveRiver (River.h) makes one; so may a painted or
// recorded current.

#include "air/core/Types.h"
#include "air/renderer/shader/FlowShared.h"
#include "air/renderer/shader/HlslCompat.h"

#include <string>
#include <vector>

namespace air::renderer
{

struct FlowMap
{
    std::string name;
    hlsl::float2 origin = {0.0f, 0.0f}; // texel (0, 0)'s centre, metres along the mesh's x and z
    float cell = 0.125f;                // metres from texel to texel
    u32 width = 0;
    u32 height = 0;
    std::vector<gpu::FlowTexel> texels; // x fastest

    bool operator==(const FlowMap&) const = default;
};

// A texel: velocity in m/s along x and z, depth in metres, the root mean square slope of the waves that stand in the
// current, and the foam's coverage.
gpu::FlowTexel MakeFlowTexel(hlsl::float2 velocity, float depth, float waves, float foam);

// The map as the shaders read it (gpu::FlowHeader, then the texels).
std::vector<u32> FlowMapWords(const FlowMap& map);

} // namespace air::renderer
