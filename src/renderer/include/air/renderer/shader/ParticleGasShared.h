// The particles' gas volumes on the GPU (renderer::ParticleGas, ParticleGasScene, docs/architecture.md §8.39), shared
// by C++ and HLSL (see HlslCompat.h). A gas is a box of cells (x fastest), its velocity (m/s), density (0 - 1) and heat
// on the cells' centres; one step advects them (semi-Lagrangian), adds the forces and what the particles brought
// (ParticleGasFeed.hlsli), confines the vorticity and projects the velocity onto a divergence-free one (red-black
// successive over-relaxation).
#ifndef AIR_RENDERER_PARTICLE_GAS_SHARED_H
#define AIR_RENDERER_PARTICLE_GAS_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kGasGroup = 4u; // threads a group along each axis
// The walker's legs in the gas (ParticleGasStep: its feet's colliders stand for them), metres.
AIR_CONST float kGasLegLength = 0.85f;
AIR_CONST float kGasLegRadius = 0.12f;

// GasConstants::mode: the passes of a step, in order (two colours per pressure sweep).
AIR_CONST uint kGasInit = 0u;       // the start: still air, the initial density in the lowest third
AIR_CONST uint kGasClear = 1u;      // nothing fed yet, before the particles bring what they do
AIR_CONST uint kGasAdvect = 2u;     // velocity and scalars carried back along the flow, the forces added
AIR_CONST uint kGasCurl = 3u;       // the vorticity
AIR_CONST uint kGasConfine = 4u;    // vorticity confinement's force
AIR_CONST uint kGasDivergence = 5u; // the velocity's divergence
AIR_CONST uint kGasPressure = 6u;   // one colour of the pressure grid
AIR_CONST uint kGasProject = 7u;    // the pressure's gradient taken out of the velocity

// What the particles bring in a step gathers per cell in kGasFed integers, which add up to the same in whatever order
// they come: density, heat, push (its rate x the time), and the push's velocities in proportion.
AIR_CONST uint kGasFed = 6u;
AIR_CONST uint kGasParts = 64u;               // the threads that feed one particle's cells (a group)
AIR_CONST float kGasFedUnits = 65536.0f;      // of density, heat and push
AIR_CONST float kGasFedMotionUnits = 4096.0f; // of the velocities, m/s

// What a step counts in a gas for the CPU to read back, kGasCounts words: the sums of its density and heat in units of
// GasFrame::countUnits (the heat's an integer of either sign, kGasHeatUnits times coarser), then the bits of its
// largest density and of the largest difference of its flow from the wind.
AIR_CONST uint kGasCounts = 4u;
AIR_CONST float kGasHeatUnits = 16.0f;

// The same six neighbours always have the opposite colour. A solid neighbour has zero stored
// pressure and contributes the centre pressure instead, so remove it from the diagonal.
AIR_INLINE float GasRelax(float oldPressure, float sum, float rhs, float inverseDiagonal)
{
    return oldPressure + 1.45f * ((sum - rhs) * inverseDiagonal - oldPressure);
}

// Distance vector from the swept centre of a sphere, or a vertical leg of the given length.
// First project in the horizontal plane. If outside the leg span, use the nearer end's sweep.
AIR_INLINE float3 GasSweep(float3 offset, float3 travel, float leg)
{
    float lateral = travel.x * travel.x + travel.z * travel.z;
    float t = saturate((offset.x * travel.x + offset.z * travel.z) / max(lateral, 1e-8f));
    float y = clamp(offset.y - t * travel.y, 0.0f, leg);
    float3 delta = offset - float3(0.0f, y, 0.0f);
    return delta - travel * saturate(dot(delta, travel) / max(dot(travel, travel), 1e-8f));
}

// A cell takes in a share of what the particles brought it: its density saturates at 1, and the push takes its flow
// towards the mean of the push's velocities, the closer the stronger it is.
AIR_INLINE void TakeInGas(float density, float heat, float push, float3 motion, float share, AIR_INOUT(float2) scalars,
                          AIR_INOUT(float3) velocity)
{
    scalars.x = clamp(scalars.x + share * density, 0.0f, 1.0f);
    scalars.y += share * heat;
    if (push > 0.0f)
    {
        velocity = lerp(velocity, motion * (1.0f / push), 1.0f - exp(-share * push));
    }
}

// What a 16-bit float keeps of a value, up or down by chance (`random` in [0, 1)) so that it is right on average. A
// store alone rounds towards 0, which took 2% of a gas away in a second of 144 steps; to the nearest, faint smoke that
// loses less than half a unit a step would never go.
AIR_INLINE float GasKept(float value, float random)
{
    uint exponent = max((asuint(value) >> 23u) & 0xffu, 113u); // a half's smallest is 2^-14, denormals below
    float unit = asfloat((exponent - 10u) << 23u);
    return floor(value / unit + random) * unit;
}

// A gas's step, uploaded per frame (GasConstants::frameData at frameOffset).
struct GasFrame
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
    float initialDensity;
    float fedShare;    // of what the particles brought in the frame, what each of its steps takes in
    uint fedOffset;    // bytes: the first cell's in GasConstants::fed
    uint countOffset;  // bytes: the gas's counts in GasConstants::counts
    float countUnits;  // of a cell's density
    float initialWind; // the share of the wind the air starts with
    uint seed;         // of the step's random numbers
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GasConstants
{
    uint frameData; // ByteAddressBuffer holding the GasFrame at frameOffset
    uint frameOffset;
    uint mode;
    uint colliders;   // StructuredBuffer<Collider> (DynamicsShared.h)
    uint velocityIn;  // Texture3D<float4>
    uint velocityOut; // RWTexture3D<float4>
    uint scalarIn;    // Texture3D<float2>: density, heat
    uint scalarOut;   // RWTexture3D<float2>
    uint pressure;    // RWTexture3D<float> during the solve, Texture3D<float> during projection
    uint colour;
    uint divergence;  // float2: right hand side and inverse diagonal
    uint curl;        // RWTexture3D<float4> / Texture3D<float4>
    uint ground;      // Texture2D<float>: per column, the ground's height above the box's floor in cells
    uint densityOut;  // RWTexture3D<float>
    float secondsAgo; // end of this substep relative to the colliders at frame end
    uint fed;         // ByteAddressBuffer (kGasClear: RW) of what the particles brought, 0xffffffff: nothing
    uint counts;      // RWByteAddressBuffer, 0xffffffff: not counted
};

// Feeding: a group per slot of the frame's `smoking` runs (ParticleConstants).
struct GasFeedConstants
{
    uint frameData; // ByteAddressBuffer holding the ParticleFrame at frameOffset
    uint frameOffset;
    uint first;
    uint count;
    uint groups;
    uint states; // StructuredBuffer<ParticleState>
    uint fed;    // RWByteAddressBuffer
    uint pad0;
};

#ifdef __cplusplus
static_assert(sizeof(GasFrame) == 112);
static_assert(sizeof(GasConstants) == 68);
static_assert(sizeof(GasFeedConstants) == 32);
} // namespace air::gpu
#endif

#endif
