// A hit on the terrain (docs/architecture.md §8.30; InstanceData::flags & kInstanceTerrain), for every shader that
// reads a hit's triangle: its vertices in the vertex pool (InstanceData::vertexBuffer, a ByteAddressBuffer of
// TerrainVertex) through its slot's template in the info buffer (InstanceData::indexBuffer). `primitive` is
// ClusterHitPrimitive's: the slot (its CLAS's geometry index) << kClusterTriangleBits | the triangle in its CLAS, in
// the template's order.
#ifndef AIR_RENDERER_TERRAIN_ACCESS_HLSLI
#define AIR_RENDERER_TERRAIN_ACCESS_HLSLI

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/TerrainShared.h"

// The slot's node's sphere (centre, radius) in the terrain's coordinates, for culling (TerrainHeader::boundsOffset).
float4 TerrainSlotSphere(ByteAddressBuffer info, uint slot)
{
    return asfloat(info.Load4(info.Load(kTerrainBoundsField) + slot * 16u));
}

// How far the slot's surface may lie from the one it replaced (TerrainSlotWord), in metres.
float TerrainSlotChange(uint word)
{
    return f16tof32(word >> 16u);
}

// The slot's word (TerrainSlotWord: its template and its node's level).
uint TerrainHitWord(ByteAddressBuffer info, uint primitive)
{
    return info.Load(kTerrainSlotOffset + (primitive >> kClusterTriangleBits) * 4u);
}

// Triangle `index` of template `mask` (TerrainSlotMask): its three vertices within the node.
uint3 TerrainTemplateTriangle(ByteAddressBuffer info, uint mask, uint index)
{
    return ClusterLoadTriangle(info, kTerrainTemplateOffset + mask * kTerrainTemplateBytes + index * 3u);
}

// The triangle's three vertices: their indices in the vertex pool.
uint3 TerrainTriangleVertices(ByteAddressBuffer info, uint primitive)
{
    uint3 corners = TerrainTemplateTriangle(info, TerrainSlotMask(TerrainHitWord(info, primitive)), primitive & 0xFFu);
    return (primitive >> kClusterTriangleBits) * kTerrainNodeVertices + corners;
}

TerrainVertex TerrainLoadVertex(ByteAddressBuffer vertices, uint index)
{
    uint4 w = vertices.Load4(index * 16u);
    TerrainVertex v;
    v.position = asfloat(w.xyz);
    v.normal = w.w;
    return v;
}

#endif
