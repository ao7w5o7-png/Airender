// The GPU's side of DynamicsStep.hlsli (docs/architecture.md §8.28): the frame's data, the scene traced by inline ray
// queries (its static instances only, kRayMaskStatic, every surface opaque; foliage, cut out all over, is left out:
// leaves settle through grass to the ground). The including kernel defines LoadCollider(), then includes
// DynamicsStep.hlsli and DynamicsWrite.hlsli.
#ifndef AIR_DYNAMICS_COMMON_HLSLI
#define AIR_DYNAMICS_COMMON_HLSLI

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/TerrainAccess.hlsli"

[[vk::push_constant]] ConstantBuffer<DynamicsConstants> g : register(b0);

static DynamicsFrame f; // LoadFrame() fills it first

void LoadFrame()
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.frameData];
    f = data.Load<DynamicsFrame>(g.frameOffset);
}

// A vertex of the hit triangle in object space: a mesh's from its buffers, a clustered mesh's from the hit cluster's
// slot (as the path tracer reads them; `primitive` is ClusterHitPrimitive's: the slot is the CLAS's geometry index),
// the terrain's from its slot's template (TerrainAccess.hlsli).
float3 ClusterPosition(ByteAddressBuffer pool, uint vertex)
{
    return asfloat(pool.Load3(vertex * 16u));
}

void TrianglePositions(uint instanceIndex, uint primitive, out float3 p0, out float3 p1, out float3 p2)
{
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[f.instances];
    InstanceData instance = instances[instanceIndex];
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

bool DynamicsTrace(float3 origin, float3 direction, float tMax, out float t, out float3 normal)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[f.tlas];
    RayDesc ray;
    ray.Origin = origin + f.traceShift; // (the TLAS's coordinates in a frame after the render origin moved)
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = tMax;
    AIR_RAYQUERY(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, kRayMaskStatic, ray);
    query.Proceed();
    t = tMax;
    normal = float3(0.0f, 1.0f, 0.0f);
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        return false;
    }
    t = query.CommittedRayT();
    float3 p0;
    float3 p1;
    float3 p2;
    TrianglePositions(query.CommittedInstanceID(),
                      ClusterHitPrimitive(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex()), p0, p1, p2);
    float3x4 toWorld = query.CommittedObjectToWorld3x4();
    float3 face = cross(mul((float3x3)toWorld, p1 - p0), mul((float3x3)toWorld, p2 - p0));
    float length2 = dot(face, face);
    normal = length2 > 1e-30f ? face * rsqrt(length2) : -direction;
    return true;
}

#endif
