// Inline ray queries against the scene for what moves through it (docs/architecture.md §8.28, §8.44): the dynamics'
// bodies and the particles. A ray meets the instances its mask names, every surface opaque, and goes on past those with
// a flag of `past`; what it hits it knows by the triangle's plane.
#ifndef AIR_SCENE_TRACE_HLSLI
#define AIR_SCENE_TRACE_HLSLI

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/TerrainAccess.hlsli"

// A vertex of the hit triangle in object space: a mesh's from its buffers, a clustered mesh's from the hit cluster's
// slot (as the path tracer reads them; `primitive` is ClusterHitPrimitive's: the slot is the CLAS's geometry index),
// the terrain's from its slot's template (TerrainAccess.hlsli).
float3 ClusterPosition(ByteAddressBuffer pool, uint vertex)
{
    return asfloat(pool.Load3(vertex * 16u));
}

void TrianglePositions(InstanceData instance, uint primitive, out float3 p0, out float3 p1, out float3 p2)
{
    if ((instance.flags & kInstanceTerrain) != 0u)
    {
        ByteAddressBuffer pool = ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
        ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
        uint3 index = TerrainTriangleVertices(info, primitive);
        p0 = TerrainLoadVertex(pool, index.x).position;
        p1 = TerrainLoadVertex(pool, index.y).position;
        p2 = TerrainLoadVertex(pool, index.z).position;
        return;
    }
    if ((instance.flags & kInstanceClustered) != 0u)
    {
        StructuredBuffer<ClusterSlotData> slots =
            ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
        ByteAddressBuffer pool = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
        ClusterSlotData s = slots[primitive >> kClusterTriangleBits];
        uint3 corners = ClusterTriangleVertices(pool, s, primitive & 0xFFu);
        p0 = ClusterPosition(pool, s.vertexOffset + corners.x);
        p1 = ClusterPosition(pool, s.vertexOffset + corners.y);
        p2 = ClusterPosition(pool, s.vertexOffset + corners.z);
        return;
    }
    StructuredBuffer<uint> indices = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    StructuredBuffer<Vertex> vertices = ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
    p0 = vertices[indices[primitive * 3u]].position;
    p1 = vertices[indices[primitive * 3u + 1u]].position;
    p2 = vertices[indices[primitive * 3u + 2u]].position;
}

// Hits on instances with a flag of `past` a ray goes on past: so many waves of the sea may lie in a fast body's way.
// (Each is a ray of its own: what may lie in it by the hundred, as the splinters of a pane, needs a mask of its own.)
static const uint kSceneTraceCrossings = 16u;

// `normal`: the hit triangle's as its winding gives it (it may face away from the ray). Without a hit `t` is how far the
// way is free: `tMax`, or less where the ray ran out of crossings and what lies beyond is not known.
bool SceneTrace(uint tlas, uint instanceTable, uint mask, uint past, float3 origin, float3 direction, float tMax,
                out float t, out float3 normal)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[tlas];
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[instanceTable];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = tMax;
    AIR_RAYQUERY(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    t = tMax;
    normal = float3(0.0f, 1.0f, 0.0f);
    for (uint crossing = 0u; crossing <= kSceneTraceCrossings; ++crossing)
    {
        query.TraceRayInline(scene, RAY_FLAG_NONE, mask, ray);
        query.Proceed();
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        {
            return false;
        }
        InstanceData instance = instances[query.CommittedInstanceID()];
        if ((instance.flags & past) != 0u)
        {
            ray.TMin = query.CommittedRayT() * 1.0001f + 1e-4f;
            continue;
        }
        t = query.CommittedRayT();
        float3 p0;
        float3 p1;
        float3 p2;
        TrianglePositions(instance, ClusterHitPrimitive(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex()),
                          p0, p1, p2);
        float3x4 toWorld = query.CommittedObjectToWorld3x4();
        float3 face = cross(mul((float3x3)toWorld, p1 - p0), mul((float3x3)toWorld, p2 - p0));
        float length2 = dot(face, face);
        normal = length2 > 1e-30f ? face * rsqrt(length2) : -direction;
        return true;
    }
    t = min(ray.TMin, tMax);
    return false;
}

#endif
