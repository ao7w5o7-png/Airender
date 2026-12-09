// Reading a resident cluster's geometry from the geometry pool (the layout ClusterShared.h describes), for every
// shader that reads clustered triangles: the path tracer's hits (SceneAccess.hlsli), the raster's and the virtual
// shadow maps' mesh shaders (RasterClusters.hlsl, VirtualShadowDraw.hlsli: they hand their cutout tests the texture
// coordinates, so that no pixel shader reads the pool), the mirrors' alpha test and the dynamics' traces.
#ifndef AIR_RENDERER_CLUSTER_ACCESS_HLSLI
#define AIR_RENDERER_CLUSTER_ACCESS_HLSLI

#include "air/renderer/shader/ClusterShared.h"

// Three uint8 vertex indices at byte `at` of `buffer`: a cluster's triangle, or a terrain template's
// (TerrainAccess.hlsli).
uint3 ClusterLoadTriangle(ByteAddressBuffer buffer, uint at)
{
    uint2 words = buffer.Load2(at & ~3u);
    uint shift = (at & 3u) * 8u;
    uint bits = shift == 0u ? words.x : (words.x >> shift) | (words.y << (32u - shift));
    return uint3(bits & 0xFFu, (bits >> 8u) & 0xFFu, (bits >> 16u) & 0xFFu);
}

// The vertices (within the cluster) of its triangle `index`: three uint8 indices.
uint3 ClusterTriangleVertices(ByteAddressBuffer pool, ClusterSlotData s, uint index)
{
    return ClusterLoadTriangle(pool, s.indexOffset + index * 3u);
}

// The texture coordinates of the cluster's vertex `v` (ClusterUvRange, then a uint per vertex, right after its
// vertices); 0 for a cluster without (kClusterUvs).
float2 ClusterVertexUv(ByteAddressBuffer pool, ClusterSlotData s, uint v)
{
    if (!ClusterHasUvs(s.counts))
    {
        return float2(0.0f, 0.0f);
    }
    uint at = (s.vertexOffset + ClusterVertexCount(s.counts)) * 16u;
    float4 words = asfloat(pool.Load4(at));
    ClusterUvRange range;
    range.offset = words.xy;
    range.scale = words.zw;
    return ClusterDecodeUv(range, pool.Load(at + 16u + v * 4u));
}

// The texture coordinates of the cluster's vertices `corners`, as ClusterVertexUv's.
void ClusterTriangleUvs(ByteAddressBuffer pool, ClusterSlotData s, uint3 corners, out float2 uv[3])
{
    uv[0] = float2(0.0f, 0.0f);
    uv[1] = float2(0.0f, 0.0f);
    uv[2] = float2(0.0f, 0.0f);
    if (!ClusterHasUvs(s.counts))
    {
        return;
    }
    uint at = (s.vertexOffset + ClusterVertexCount(s.counts)) * 16u;
    float4 words = asfloat(pool.Load4(at));
    ClusterUvRange range;
    range.offset = words.xy;
    range.scale = words.zw;
    uv[0] = ClusterDecodeUv(range, pool.Load(at + 16u + corners.x * 4u));
    uv[1] = ClusterDecodeUv(range, pool.Load(at + 16u + corners.y * 4u));
    uv[2] = ClusterDecodeUv(range, pool.Load(at + 16u + corners.z * 4u));
}

#endif
