// The water's data shared by C++ and HLSL (docs/architecture.md §8.37; see air/renderer/shader/HlslCompat.h).
#ifndef AIR_PT_WATER_SHARED_H
#define AIR_PT_WATER_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// Water.Camera (WaterCamera.hlsl): finds the water the camera is in before the trace, which reads it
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

// The reflection paths' buffer (PathTracer.WaterBranches, raw): with RaytracerSettings::waterBranchPass the first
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
    // The water it starts in (kInvalidIndex: the air); a mirror ray's with kWaterMirrorCache: what the pixel shows of
    // the light that falls on the surface from the sky and its surroundings (PackShares), Water.Mirror's.
    uint medium;
    float3 weight; // the path's weight at its pixel, times what the air and clouds in front of the surface let through
    uint pixel;    // x | y << 16; bit 31: the surface's vertex chose its lights with the light tree
    float3 vertex; // the surface's point (the light tree's view of it); a mirror ray's: the surface's normal
    uint seed;     // the pixel's random sequence where the trace left it
};

// Three shares of light, each 0 to 1, in 32 bits: 9 bits each and the power of two that scales them (5 bits).
AIR_INLINE uint PackShares(float3 shares)
{
    float3 c = min(max(shares, float3(0.0f, 0.0f, 0.0f)), float3(1.0f, 1.0f, 1.0f));
    float most = max(c.x, max(c.y, c.z));
    if (!(most > 1e-8f))
    {
        return 0u;
    }
    float exponent = clamp(floor(log2(most)) + 1.0f, -26.0f, 1.0f);
    float3 steps = c * pow(2.0f, 9.0f - exponent);
    // NOLINTBEGIN(bugprone-incorrect-roundings): never negative, and HLSL has no lround
    uint x = min(uint(steps.x + 0.5f), 511u);
    uint y = min(uint(steps.y + 0.5f), 511u);
    uint z = min(uint(steps.z + 0.5f), 511u);
    // NOLINTEND(bugprone-incorrect-roundings)
    return x | (y << 9) | (z << 18) | (uint(exponent + 26.0f) << 27);
}

AIR_INLINE float3 UnpackShares(uint packed)
{
    float scale = pow(2.0f, float(packed >> 27) - 35.0f);
    return float3(float(packed & 511u), float((packed >> 9) & 511u), float((packed >> 18) & 511u)) * scale;
}

// With kFlagWaterRefract the buffer holds the camera's paths at their first vertex in clear water too (behind the water
// surface they went through, or the first of a camera in water; Integrator.hlsli's WaterRefracts), for
// Water.Refract (WaterRefract.hlsl): after the reflection paths (from kWaterBranchesOffset + width x height x
// kWaterBranchSize), counted and dispatched as they are.
AIR_CONST uint kWaterRefractCountOffset = 8u; // uint: the vertices appended
AIR_CONST uint kWaterRefractArgsOffset = 32u; // uint3: Water.Refract's thread groups (DispatchIndirect)
AIR_CONST uint kWaterRefractSize = 64u;
AIR_CONST uint kWaterRefractGroupSize = 64u;

// A camera's path at its first vertex in the water: what its light counts at its pixel and where the path stands, a
// point of the medium where it scattered or a surface's hit.
struct WaterRefraction
{
    float3 direction; // of the ray that reached the vertex
    // x | y << 16, bit 31: a point of the medium; bit 30: the camera's first vertex (in water); bit 15: behind water
    // shown without a random choice (kWaterMirror*).
    uint pixel;
    float3 weight;   // the path's throughput there, times what the air and clouds in front of the water let through
    uint seed;       // its own random sequence
    float3 position; // the medium's point; at a surface: the hit's distance, the path's roughness (Regularize), 0
    uint medium;     // the water the vertex is in
    uint instance;   // the surface's hit (HitInfo)
    uint primitive;
    float2 barycentrics;
};

// The mirror image of the water shown without a random choice (WaterMirrorFilter.hlsl).
struct WaterMirrorFilterConstants
{
    // Texture2D<float4> at the render size: rgb the light the pixel's mirror ray brings, exposed; a: 1 + how many
    // pixels wide the image is smeared there (MirrorWidth), negative where the ray met a thing, 0 where there is no
    // such water. RWTexture2D in kMirrorStepClear.
    uint image;
    uint lobes; // Texture2D<uint4>: where the pixel mirrors and what the image counts there (PackMirrorLobe)
    // Texture2D<float4>, RWTexture2D in kMirrorStepMeans: each pixel's mean of the rays around it (rgb the light of
    // those that met a thing, a their share).
    uint means;
    uint samples;      // RWTexture2D<float4>: the frame's samples
    uint surfaceLight; // RWTexture2D<float4>: the first surfaces' exposed light, which takes it too; or kInvalidIndex
    float toSamples;   // from exposed light to the samples' sum: the samples per pixel over the exposure
    uint unused0;
    uint unused1;
    // The camera's ray through a pixel: corner + x * right + y * down, not normalized.
    float3 corner;
    uint width;
    float3 right;
    uint height;
    float3 down;
    uint step; // kMirrorStep*
};
AIR_CONST uint kMirrorStepClear = 0u;  // empties the image
AIR_CONST uint kMirrorStepMeans = 1u;  // the means of the rays around each pixel
AIR_CONST uint kMirrorStepSpread = 2u; // their mean over the ripples' lobe, into the samples

#ifdef __cplusplus
static_assert(sizeof(WaterCameraConstants) == 52);
static_assert(sizeof(WaterMirrorFilterConstants) == 80);
static_assert(sizeof(WaterBranch) == kWaterBranchSize);
static_assert(sizeof(WaterRefraction) == kWaterRefractSize);
static_assert(sizeof(WaterCameraConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::pt::gpu
#endif

#endif
