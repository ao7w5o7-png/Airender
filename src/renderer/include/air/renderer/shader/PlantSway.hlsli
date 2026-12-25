// The scene's own clustered plants (kInstanceSways, renderer::PlantSway: trees, shrubs, patches of meadow) in the
// frame's wind, and in what walked through them (PlantMotion.hlsli, docs/architecture.md §8.31). The camera's raster
// draws them so (RasterClusters.hlsli; RasterCull.hlsl allows for it) and its hits find the triangle again where it was
// drawn (RasterHit.hlsli). Rays keep them at rest: a hit's light is computed where its point rests, and only what the
// camera sees moves. The including shader declares the sampler gLinearWrap (register s2) and includes SceneShared.h.
#ifndef AIR_PT_PLANT_SWAY_HLSLI
#define AIR_PT_PLANT_SWAY_HLSLI

#include "air/renderer/shader/PlantMaps.hlsli"
#include "air/renderer/shader/PlantMotion.hlsli"

PlantSwayFrame LoadPlantSway(uint buffer, uint offset)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[buffer];
    return data.Load<PlantSwayFrame>(offset);
}

PlantStand PlantStandOf(PlantSwayFrame d, InstanceData instance)
{
    PlantStand s;
    s.foot = float3(instance.objectToWorld0.w, instance.objectToWorld1.w, instance.objectToWorld2.w) +
             instance.previousToWorld0.xyz;
    s.height = instance.previousToWorld0.w;
    s.give = instance.previousToWorld1.x;
    // By its place in the world to a quarter of a metre: the same wherever the render origin goes.
    int2 place = int2(floor(s.foot.xz * 4.0f + 0.5f)) + 4 * int2(d.originX, d.originZ);
    uint h = GrassHash(uint(place.x) * 0x8da6b343u ^ GrassHash(uint(place.y) * 0xd8163841u + 0x9e3779b9u));
    s.phase = float(h >> 8u) * (1.0f / 16777216.0f);
    s.tree = saturate(0.5f * s.height - 0.75f);
    return s;
}

// How far the point is from where it rests, this frame and the frame before.
void PlantOffsets(PlantSwayFrame d, PlantStand s, float3 rest, out float3 now, out float3 before)
{
    float2 wind;
    float2 windBefore;
    PlantWindAt(d.windMap, d.eye, rest.xz, wind, windBefore);
    float2 pressed;
    float2 pressedBefore;
    PlantPressedAt(d.trampleMap, d.eye, rest.xz, pressed, pressedBefore);
    now = PlantOffset(s, rest, wind, pressed, d.time, d.windMost);
    before = PlantOffset(s, rest, windBefore, pressedBefore, d.previousTime, d.windMost);
}

// PlantReach under the frame's wind.
float PlantReachNow(PlantSwayFrame d, PlantStand s, float top)
{
    return PlantReach(s, top, d.windMost, d.trodden != 0u);
}

#endif
