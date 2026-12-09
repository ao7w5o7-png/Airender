// Streamed clustered instances (docs/architecture.md §8.29), shared by C++ and HLSL: a world's cells come and go, and
// their instances take and give back slots of the clustered instance tables (ClusterScene's ClusterStreaming). A frame
// writes the slots that changed hands, from records in its upload memory (ClusterInstanceUpdate.hlsl).
#ifndef AIR_RENDERER_WORLD_SHARED_H
#define AIR_RENDERER_WORLD_SHARED_H

#include "air/renderer/shader/ClusterShared.h"
#include "air/renderer/shader/SceneShared.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kClusterInstanceRecordBytes = 272u; // sizeof(ClusterInstanceRecord)

// A slot's record: the instance's ClusterInstanceData (kClusterInstanceInactive in its flags: the slot was given back)
// and its scene InstanceData; with a partitioned TLAS its bounds over every level of detail (the explicit bounds,
// ClusterInstanceBounds) and its partition (its cell's; the global partition where the slot was given back). The
// render origin's moves write every instance's record (docs/architecture.md §8.29).
struct ClusterInstanceRecord
{
    ClusterInstanceData cluster;
    InstanceData scene;
    float4 boundsMin; // w: the TLAS partition (asuint)
    float4 boundsMax;
    uint slot;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ClusterInstanceUpdateConstants
{
    uint records; // ByteAddressBuffer of ClusterInstanceRecord
    uint offset;  // bytes
    uint count;
    uint instances;      // RWStructuredBuffer<ClusterInstanceData>
    uint sceneInstances; // RWStructuredBuffer<InstanceData>
    uint firstScene;     // the scene instance of clustered instance 0
    // A partitioned TLAS (0: none): per clustered instance 2 bounds (RWStructuredBuffer<float4>), per TLAS instance its
    // partition (RWStructuredBuffer<uint>), and the TLAS instances it holds (RWByteAddressBuffer, 64 bytes each, whose
    // word 12 marks one ClusterTlasOps writes again).
    uint bounds;
    uint partitions;
    uint held;
    uint firstTlas; // the TLAS instance of clustered instance 0
    uint pad0;
    uint pad1;
};

#ifdef __cplusplus
static_assert(sizeof(ClusterInstanceRecord) == kClusterInstanceRecordBytes);
static_assert(sizeof(ClusterInstanceUpdateConstants) <= 128);
} // namespace air::gpu
#endif

#endif
