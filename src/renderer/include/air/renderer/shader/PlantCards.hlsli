// Plant cards (renderer::PlantCards, docs/architecture.md §8.42): a card triangle's micromap and the records of what it
// stands for, read from its material's table (ForestShared.h) a word at a time through the hook
//   uint PlantCardLoad(uint table, uint byteOffset)
// (the GPU's, below: a ByteAddressBuffer whose bindless index is MaterialData::plantCards; the CPU reference's:
// ReferenceScene.h). A card triangle's vertices carry kPlantCardMarker in v and the card triangle in u.
#ifndef AIR_PT_PLANT_CARDS_HLSLI
#define AIR_PT_PLANT_CARDS_HLSLI

#include "air/renderer/shader/ForestShared.h"

#ifndef __cplusplus
uint PlantCardLoad(uint table, uint byteOffset)
{
    ByteAddressBuffer words = ResourceDescriptorHeap[NonUniformResourceIndex(table)];
    return words.Load(byteOffset);
}
#endif

// Whether texture coordinates (interpolated, or a vertex's) mark a card triangle.
bool IsPlantCardUv(float2 uv) { return uv.y < 0.5f * kPlantCardMarker; }

// Whether card triangle `card` of `table` is opaque at `barycentrics` (of its vertices 1 and 2): its micromap's state
// there, which traversal reads where the device has opacity micromaps.
bool PlantCardOpaque(uint table, uint card, float2 barycentrics)
{
    uint entry = kPlantCardTableHeader + 16u * min(card, PlantCardLoad(table, 0u) - 1u);
    uint micro = OpacityMicroTriangleIndex(barycentrics, PlantCardLoad(table, entry + 12u) & 255u);
    uint bits = PlantCardLoad(table, PlantCardLoad(table, entry + 8u) + 4u * (micro >> 5u));
    return ((bits >> (micro & 31u)) & 1u) != 0u;
}

// What card triangle `card` of `table` shows at a hit's barycentrics from its front (the side its winding faces) or its
// back: false where the hit's fragment holds no records (a hit on a micro-triangle's edge that the micromap placed in a
// neighbour of another fragment).
bool PlantCardLookup(uint table, uint card, float2 barycentrics, bool front, AIR_OUT(PlantCardRecord) record)
{
    uint entry = kPlantCardTableHeader + 16u * min(card, PlantCardLoad(table, 0u) - 1u);
    uint fragment = OpacityMicroTriangleIndex(barycentrics, (PlantCardLoad(table, entry + 12u) >> 8u) & 255u);
    uint mask = PlantCardLoad(table, entry) + 8u * (fragment >> 5u);
    uint pair = PlantCardRecordIndex(PlantCardLoad(table, mask), PlantCardLoad(table, mask + 4u),
                                     PlantCardLoad(table, entry + 4u), fragment & 31u);
    record.normal = 0u;
    record.uv = 0u;
    if (pair == ~0u)
    {
        return false;
    }
    uint at = PlantCardLoad(table, 4u) + 16u * pair + (front ? 0u : 8u);
    record.normal = PlantCardLoad(table, at);
    record.uv = PlantCardLoad(table, at + 4u);
    return true;
}

// A record's normal in the world: the card's frame from the hit triangle's corners (t along its first edge, the normal
// of its winding, b = n x t), as the cards were made (renderer::MakePlantCards).
float3 PlantCardWorldNormal(PlantCardRecord record, float3 p0, float3 p1, float3 p2)
{
    float3 t = normalize(p1 - p0);
    float3 n = normalize(cross(p1 - p0, p2 - p0));
    float3 b = cross(n, t);
    float3 local = PlantDecodeCardRecordNormal(record.normal);
    return normalize(t * local.x + b * local.y + n * local.z);
}

#endif
