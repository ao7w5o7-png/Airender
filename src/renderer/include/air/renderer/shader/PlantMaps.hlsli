// The maps around the camera of the wind and of what pressed the plants down (PlantSwayShared.h, docs/architecture.md
// §8.31), read by the raster grass (GrassGround.hlsli) and by the scene's own clustered plants (PlantSway.hlsli). The
// including shader declares the sampler gLinearWrap (register s2).
#ifndef AIR_PT_PLANT_MAPS_HLSLI
#define AIR_PT_PLANT_MAPS_HLSLI

#include "air/renderer/shader/PlantSwayShared.h"

uint GrassHash(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// The finest level of a map of `levels` levels of `size` texels, level 0's `texel` metres wide, whose window about the
// camera holds xz with the filter's texels to spare; `levels`: none does.
uint PlantMapLevelAt(float3 eye, float2 xz, uint size, float texel, uint levels)
{
    float2 away = abs(xz - eye.xz);
    float r = max(away.x, away.y) / ((0.5f * float(size) - 2.0f) * texel);
    return r <= 1.0f ? 0u : min(uint(ceil(log2(r))), levels);
}

// The wind the plants feel there, metres per second along x and z, this frame and the frame before.
void PlantWindAt(uint windMap, float3 eye, float2 xz, out float2 now, out float2 before)
{
    uint level = min(PlantMapLevelAt(eye, xz, kGrassWindSize, kGrassWindTexel, kGrassWindLevels), kGrassWindLevels - 1u);
    Texture2DArray<float4> map = ResourceDescriptorHeap[windMap];
    float extent = kGrassWindTexel * float(1u << level) * float(kGrassWindSize);
    float4 v = map.SampleLevel(gLinearWrap, float3(xz / extent, float(level)), 0.0f);
    now = v.xy;
    before = v.zw;
}

// Where the plants there are pressed to (horizontal, length 0 - 1), this frame and the frame before.
void PlantPressedAt(uint trampleMap, float3 eye, float2 xz, out float2 now, out float2 before)
{
    now = float2(0.0f, 0.0f);
    before = float2(0.0f, 0.0f);
    if (PlantMapLevelAt(eye, xz, kTrampleMapSize, kTrampleMapTexel, 1u) >= 1u)
    {
        return;
    }
    Texture2D<float4> map = ResourceDescriptorHeap[trampleMap];
    float4 v = map.SampleLevel(gLinearWrap, xz / (kTrampleMapTexel * float(kTrampleMapSize)), 0.0f);
    now = v.xy;
    before = v.zw;
}

#endif
