// The water's data shared by C++ and HLSL (docs/architecture.md §8.37; see air/renderer/shader/HlslCompat.h).
#ifndef AIR_PT_WATER_SHARED_H
#define AIR_PT_WATER_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// PathTracer.WaterCamera (WaterCamera.hlsl): finds the water the camera is in before the trace, which reads it
// (TraceConstants::waterCamera). The scene's buffers are those the integrator's hooks read, under the trace's names
// (SceneAccess.hlsli takes them from the push constants).
struct WaterCameraConstants
{
    uint frameData; // StructuredBuffer<FrameData>: the camera
    uint frameSlot;
    uint tlas;
    uint instances;      // StructuredBuffer<InstanceData>
    uint materials;      // StructuredBuffer<MaterialData>
    uint lights;         // StructuredBuffer<LightTriangle>
    uint bsdfLut;        // StructuredBuffer<float>
    uint instanceLights; // StructuredBuffer<uint>
    uint lightTree;      // StructuredBuffer<LightTreeNode>
    uint skyTable;       // StructuredBuffer<float>
    uint textureSets;    // StructuredBuffer<TextureSetData>: the ray passes the holes of cutouts
    uint result;         // RWStructuredBuffer<uint>: [0] the camera's water, kInvalidIndex in the air
    uint branches;       // RWByteAddressBuffer: the reflection paths' buffer (below), its header set here; or
                         // kInvalidIndex
};

// The reflection paths' buffer (PathTracer.WaterBranches, raw): with PathTracerSettings::waterBranchPass the first
// water surface of the trace's camera rays leaves its reflection path (kFlagWaterSplit) here, one a pixel, for
// PathTracer.WaterBranch (PathTracerWaterBranch.hlsl) to trace after it. The trace's water kernel and that pass bind it
// as TraceConstants::waterCamera, so its header holds the camera's water too.
AIR_CONST uint kWaterCameraOffset = 0u;      // uint: the camera's water, kInvalidIndex in the air
AIR_CONST uint kWaterBranchCountOffset = 4u; // uint: the paths appended
AIR_CONST uint kWaterBranchArgsOffset = 16u; // uint3: PathTracer.WaterBranch's thread groups (DispatchIndirect)
AIR_CONST uint kWaterBranchesOffset = 64u;   // WaterBranch[]
AIR_CONST uint kWaterBranchSize = 64u;
AIR_CONST uint kWaterBranchGroupSize = 64u; // PathTracer.WaterBranch's threads a group

// A reflection path for PathTracer.WaterBranch: where it starts and what its light counts at its pixel.
struct WaterBranch
{
    float3 origin; // the ray's origin at the surface
    float pdf;     // of the sample that chose its direction (MIS at its first vertex)
    float3 direction;
    uint medium;   // the water it starts in (kInvalidIndex: the air)
    float3 weight; // the path's weight at its pixel, times what the air and clouds in front of the surface let through
    uint pixel;    // x | y << 16, bit 31: the surface's vertex chose its lights with the light tree
    float3 vertex; // the surface's point (the light tree's view of it)
    uint seed;     // the pixel's random sequence where the trace left it
};

// With kFlagWaterRefract the buffer holds the camera's paths at their first vertex in clear water too (behind the water
// surface they went through, or the first of a camera in water; Integrator.hlsli's WaterRefracts), for
// PathTracer.WaterRefract (WaterRefract.hlsl): after the reflection paths (from kWaterBranchesOffset + width x height x
// kWaterBranchSize), counted and dispatched as they are.
AIR_CONST uint kWaterRefractCountOffset = 8u; // uint: the vertices appended
AIR_CONST uint kWaterRefractArgsOffset = 32u; // uint3: PathTracer.WaterRefract's thread groups (DispatchIndirect)
AIR_CONST uint kWaterRefractSize = 64u;
AIR_CONST uint kWaterRefractGroupSize = 64u;

// A camera's path at its first vertex in the water: what its light counts at its pixel and where the path stands, a
// point of the medium where it scattered or a surface's hit.
struct WaterRefraction
{
    float3 direction; // of the ray that reached the vertex
    uint pixel;       // x | y << 16, bit 31: a point of the medium; bit 30: the camera's first vertex (in water)
    float3 weight;    // the path's throughput there, times what the air and clouds in front of the water let through
    uint seed;        // its own random sequence
    float3 position;  // the medium's point; at a surface: the hit's distance, the path's roughness (Regularize), 0
    uint medium;      // the water the vertex is in
    uint instance;    // the surface's hit (HitInfo)
    uint primitive;
    float2 barycentrics;
};

#ifdef __cplusplus
static_assert(sizeof(WaterCameraConstants) == 52);
static_assert(sizeof(WaterBranch) == kWaterBranchSize);
static_assert(sizeof(WaterRefraction) == kWaterRefractSize);
static_assert(sizeof(WaterCameraConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::pt::gpu
#endif

#endif
