// The GPU's side of DynamicsStep.hlsli (docs/architecture.md §8.28): the frame's data, the scene traced by inline ray
// queries (its static instances only, kRayMaskStatic, every surface opaque; foliage, cut out all over, is left out:
// leaves settle through grass to the ground), and the sea the bodies float on (§8.36), which those rays go on past
// (DynamicsTrace). The including kernel defines LoadCollider(), then includes DynamicsStep.hlsli and
// DynamicsWrite.hlsli.
#ifndef AIR_DYNAMICS_COMMON_HLSLI
#define AIR_DYNAMICS_COMMON_HLSLI

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/GlassShared.h"
#include "air/renderer/shader/OceanSample.hlsli"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/TerrainAccess.hlsli"

[[vk::push_constant]] ConstantBuffer<DynamicsConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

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

// Hits on the sea a dynamics ray goes on past (DynamicsTrace).
static const uint kDynamicsSeaCrossings = 4u;

bool DynamicsTrace(float3 origin, float3 direction, float tMax, out float t, out float3 normal)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[f.tlas];
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[f.instances];
    RayDesc ray;
    ray.Origin = origin + f.traceShift; // (the TLAS's coordinates in a frame after the render origin moved)
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = tMax;
    AIR_RAYQUERY(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    t = tMax;
    normal = float3(0.0f, 1.0f, 0.0f);
    // The sea is a water surface (kInstanceMaskWater) as the ponds the bodies land on, but they float on its own
    // surface (DynamicsWater): a ray goes on past its instance. Panes have a dedicated optical
    // mask. Fixed panes still stop bodies. Moving panes are skipped like their vehicle.
    for (uint crossing = 0u; crossing <= kDynamicsSeaCrossings; ++crossing)
    {
        query.TraceRayInline(scene, RAY_FLAG_NONE, kRayMaskStatic | kInstanceMaskPane, ray);
        query.Proceed();
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        {
            return false;
        }
        uint instance = query.CommittedInstanceID();
        if ((instances[instance].flags & (kInstanceOcean | kInstanceMoving)) != 0u)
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
    return false;
}

// The sea at p, `back` seconds before the frame's end (DynamicsStep.hlsli). Its fields and its info buffer are the
// last frame's (the sea's passes run after the steps): the surface moves on as it moved in that frame. After a move
// of the render origin they lie in the coordinates before it, as the TLAS does (traceShift). The waves are sampled at
// a footprint of 5 cm: what a leaf or a ball rides on.
bool DynamicsWater(float3 p, float back, out float surface, out float3 flow, out float3 normal)
{
    surface = 0.0f;
    flow = float3(0.0f, 0.0f, 0.0f);
    normal = float3(0.0f, 1.0f, 0.0f);
    if (f.sea == kNoSea)
    {
        return false;
    }
    ByteAddressBuffer info = ResourceDescriptorHeap[f.sea];
    OceanHeader h = OceanLoadHeader(info);
    // The sea's own coordinates (relative to its anchor, as its fields and depth map are): the last frame's GPU
    // coordinates less its instance's translation then.
    float3 at = p + f.traceShift - f.seaTranslation;
    float3 moved;
    OceanShallow shallow;
    float2 depthSlope;
    float height = OceanSurfaceAt(h, gLinearWrap, at.xz, 0.05f, moved, normal, shallow, depthSlope);
    float ahead = f.seaStep > 0.0f ? max(f.timeStep * float(f.substeps) - back, 0.0f) / f.seaStep : 0.0f;
    float advance = moved.y * ahead;
    surface = height + f.seaTranslation.y - f.traceShift.y + advance;
    flow = f.seaStep > 0.0f ? moved / f.seaStep : flow;
    return OceanBodyFlow(at.y, h.surface.seaLevel, height, advance, shallow.depth, depthSlope, shallow.known, flow);
}

#endif
