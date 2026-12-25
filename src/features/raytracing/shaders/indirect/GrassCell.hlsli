// Where a pixel of the raster grass asks the world radiance cache for its light and looks it up (GrassAsk.hlsl,
// GrassIndirect.hlsl, docs/architecture.md §8.31): at the ground it stands on. Needs IndirectCommon.hlsli.
#ifndef AIR_PT_GRASS_CELL_HLSLI
#define AIR_PT_GRASS_CELL_HLSLI

#include "air/renderer/shader/GrassFrameShared.h"
#include "air/renderer/shader/GrassGround.hlsli"

static const uint kStreamGrass = 0x48475231u;

struct GrassCell
{
    float3 position;
    float3 normal;
    float distance; // from the camera
    float3 jitter;  // the pixel's (CacheKeyAt), the same in both passes: it shows a cell it may have asked for
    float height;   // the blades', metres
    uint seed;      // of what else the pixel draws
};

GrassCell GrassCellAt(FrameData f, uint2 pixel, float3 direction, float distance)
{
    GrassFrame d = LoadGrassFrame(f.grass.frame, f.grass.frameOffset);
    float3 eye = f.camera.position.xyz;
    float3 p = eye + direction * distance;
    GrassGround ground = GrassGroundAt(d, p.xz);
    GrassCell c;
    c.position = float3(p.x, ground.density > 0.0f ? min(ground.height, p.y) : p.y, p.z);
    c.normal = ground.normal;
    c.distance = length(c.position - eye);
    c.height = d.height;
    c.seed = StreamSeed(pixel, f.frameIndex, kStreamGrass);
    c.jitter = Rand3(c.seed);
    return c;
}

#endif
