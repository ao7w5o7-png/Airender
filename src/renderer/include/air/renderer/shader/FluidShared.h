// The fluids' simulation on the GPU (FluidScene, FluidStep.hlsl, docs/architecture.md §8.39), shared by C++ and HLSL
// (see HlslCompat.h). A fluid is a box of cells (x fastest), its velocity (m/s), density (0 - 1) and heat on the cells'
// centres; one step advects them (semi-Lagrangian), adds the forces, confines the vorticity and projects the velocity
// onto a divergence-free one (Jacobi iterations of the pressure's Poisson equation).
#ifndef AIR_RENDERER_FLUID_SHARED_H
#define AIR_RENDERER_FLUID_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kMaxFluidSources = 8u;
AIR_CONST uint kFluidGroup = 4u; // threads a group along each axis
// The walker's legs in the fluid (FluidStep: its feet's colliders stand for them), metres.
AIR_CONST float kFluidLegLength = 0.85f;
AIR_CONST float kFluidLegRadius = 0.12f;

// FluidConstants::mode: the passes of a step, in order (kFluidJacobi `iterations` times).
AIR_CONST uint kFluidInit = 0u;       // the start: still air, the initial density in the lowest third
AIR_CONST uint kFluidAdvect = 1u;     // velocity and scalars carried back along the flow, the forces added
AIR_CONST uint kFluidCurl = 2u;       // the vorticity
AIR_CONST uint kFluidConfine = 3u;    // vorticity confinement's force
AIR_CONST uint kFluidDivergence = 4u; // the velocity's divergence
AIR_CONST uint kFluidJacobi = 5u;     // one iteration of the pressure
AIR_CONST uint kFluidProject = 6u;    // the pressure's gradient taken out of the velocity
AIR_CONST uint kFluidOutput = 7u;     // the density for the fog (FogMedium kFogGrid)

struct FluidSourceData
{
    float3 position; // cells, from the box's lowest corner
    float radius;    // cells
    float3 velocity; // m/s
    float rate;      // density per second at the centre
    float temperature;
    float pad0;
    float pad1;
    float pad2;
};

// A fluid's step, uploaded per frame (FluidConstants::frameData at frameOffset).
struct FluidFrame
{
    uint cellsX;
    uint cellsY;
    uint cellsZ;
    float cellSize; // metres
    float3 corner;  // the box's lowest corner relative to the render origin (the colliders' frame)
    float dt;       // seconds
    float3 wind;    // m/s
    float windDrag; // per second
    float buoyancy;
    float weight;
    float vorticity;
    float dissipation;
    float cooling;
    uint colliderCount; // 0: no bodies this frame
    uint sourceCount;
    float initialDensity;
    FluidSourceData sources[kMaxFluidSources];
};

struct FluidConstants
{
    uint frameData; // ByteAddressBuffer holding the FluidFrame at frameOffset
    uint frameOffset;
    uint mode;
    uint colliders;   // StructuredBuffer<Collider> (DynamicsShared.h)
    uint velocityIn;  // Texture3D<float4>
    uint velocityOut; // RWTexture3D<float4>
    uint scalarIn;    // Texture3D<float2>: density, heat
    uint scalarOut;   // RWTexture3D<float2>
    uint pressureIn;  // Texture3D<float>
    uint pressureOut; // RWTexture3D<float>
    uint divergence;  // RWTexture3D<float> / Texture3D<float>
    uint curl;        // RWTexture3D<float4> / Texture3D<float4>
    uint floor;       // Texture2D<float>: per column, the ground's height above the box's floor in cells
    uint densityOut;  // RWTexture3D<float>
    uint pad0;
    uint pad1;
};

#ifdef __cplusplus
static_assert(sizeof(FluidSourceData) == 48);
static_assert(sizeof(FluidFrame) == 80 + 48 * kMaxFluidSources);
static_assert(sizeof(FluidConstants) <= 128);
} // namespace air::gpu
#endif

#endif
