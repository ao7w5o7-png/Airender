// What the scene's own clustered plants sway by in a frame (PlantSway.hlsli, docs/architecture.md §8.31): the maps of
// the wind and of what pressed plants down, which the raster grass makes and bends by as well. Apart from the grass's
// own structures (GrassFrameShared.h), so that a change of the grass does not compile again the passes that draw and
// hit those plants, the ray tracing libraries among them. Shared by C++ and HLSL.
#ifndef AIR_PT_PLANT_SWAY_SHARED_H
#define AIR_PT_PLANT_SWAY_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// The maps lie around the camera, addressed by world texel modulo their size (they scroll without copies).
AIR_CONST uint kGrassWindSize = 128u;   // the wind's: texels along a side of each level
AIR_CONST uint kGrassWindLevels = 5u;   // level l's texels are 2^l times level 0's
AIR_CONST float kGrassWindTexel = 0.5f; // metres, level 0's
AIR_CONST uint kTrampleMapSize = 512u;  // what pressed the plants down
AIR_CONST float kTrampleMapTexel = 0.125f;

// Seconds after which the plants' time starts over: whole cycles of every frequency they sway at.
AIR_CONST float kGrassTimeWrap = 64.0f;

struct PlantSwayFrame
{
    float3 eye;     // the maps lie around it
    float windMost; // m/s: the plants give way to no stronger gusts
    int originX;    // the render origin's whole metres (GrassFrame::originX)
    int originZ;
    uint windMap;       // Texture2DArray<float4>: xy the wind the plants feel (m/s along x, z), zw the frame before
    uint trampleMap;    // Texture2D<float4>: xy where they are pressed to (length 0 - 1), zw the frame before
    float time;         // seconds, wrapping at kGrassTimeWrap
    float previousTime; // the frame before's (may lie before 0)
    uint trodden;       // 1: something pressed plants down lately, the trample map is not empty
    uint pad0;
};

#ifdef __cplusplus
static_assert(sizeof(PlantSwayFrame) == 48);
} // namespace air::pt::gpu
#endif

#endif
