// Clustered geometry on the GPU (docs/architecture.md §8.22), shared by C++ and HLSL: meshes made of
// clusters of at most kClusterMaxTriangles triangles at many levels of detail, streamed in by groups and
// traced through DXR clustered geometry (a cluster level acceleration structure, CLAS, per resident
// cluster; a cluster BLAS per instance and frame over the clusters its level of detail picks).
//
// Every struct here is the element of a StructuredBuffer.
#ifndef AIR_RENDERER_CLUSTER_SHARED_H
#define AIR_RENDERER_CLUSTER_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kClusterMaxTriangles = 128u;
AIR_CONST uint kClusterMaxVertices = 256u;
// A resident cluster's slot is its CLAS's geometry index (24 bits): a hit's PrimitiveIndex() is the
// triangle within the cluster (< 256), so HitInfo::primitive = slot << kClusterTriangleBits | triangle.
AIR_CONST uint kClusterTriangleBits = 8u;
AIR_CONST uint kClusterMaxSlots = 1u << 24u;
// InstanceData::flags.
AIR_CONST uint kInstanceClustered = 1u;
// ClusterGroupData::firstSlot of a group that is not resident.
AIR_CONST uint kClusterNotResident = 0xFFFFFFFFu;

// A cluster's vertex: object space position and normal (octahedral, two snorm16 in one uint: x in the
// low half).
struct ClusterVertex
{
    float3 position;
    uint normal;
};

AIR_INLINE float3 ClusterDecodeNormal(uint encoded)
{
    float x = max(float(int(encoded << 16u) >> 16) / 32767.0f, -1.0f);
    float y = max(float(int(encoded) >> 16) / 32767.0f, -1.0f);
    float3 n = float3(x, y, 1.0f - abs(x) - abs(y));
    float t = max(-n.z, 0.0f);
    n.x += n.x >= 0.0f ? -t : t;
    n.y += n.y >= 0.0f ? -t : t;
    return normalize(n);
}

#ifndef __cplusplus
// A ray query that may meet clustered BLAS. Shaders before Shader Model 6.9 are opted in by their pipeline
// (the D3D12 backend sets the flag on every pipeline where the device has clustered geometry); later ones
// say so in the RayQuery's flags, RAYQUERY_FLAG_ALLOW_CLUSTERED_GEOMETRY (2: the compiler has no name for
// it yet), where the build's runtime knows it (AIR_CLUSTERED_GEOMETRY: the preview Agility SDK).
#if defined(AIR_CLUSTERED_GEOMETRY) &&                                                                                 \
    (__SHADER_TARGET_MAJOR > 6 || (__SHADER_TARGET_MAJOR == 6 && __SHADER_TARGET_MINOR >= 9))
#define AIR_RAYQUERY(flags) RayQuery<flags, 2>
#else
#define AIR_RAYQUERY(flags) RayQuery<flags>
#endif
#endif

// HitInfo::primitive of a hit: a mesh's triangle, PrimitiveIndex(); a cluster's, its slot (the CLAS's
// GeometryIndex(), 0 in every other BLAS) << kClusterTriangleBits | its triangle in the cluster.
AIR_INLINE uint ClusterHitPrimitive(uint primitiveIndex, uint geometryIndex)
{
    return primitiveIndex | (geometryIndex << kClusterTriangleBits);
}

// A group's geometry in the pool (renderer::ClusterGroup::geometryBytes): cluster after cluster, its
// vertices (ClusterVertex), then its triangles as three uint8 vertex indices each, then a byte per triangle
// whose bit k says corner k takes the triangle's face normal rather than its vertex's (it lies across a crease
// from the side its vertex's normal is of), padded to 16 bytes.
//
// A resident cluster, by slot: where the geometry pool holds it and its CLAS.
struct ClusterSlotData
{
    uint vertexOffset; // in the pool, in ClusterVertex (16 bytes)
    uint indexOffset;  // in the pool, bytes
    uint counts;       // triangles | vertices << 16 | level << 26 (ClusterTriangleCount and on)
    uint material;     // the scene's material index
    uint refinedGroup; // ClusterHeader::refined as a scene group index (kInvalidIndex: original triangles)
    uint group;        // the scene group holding it (its sphere bounds the cluster)
    uint clasLow;      // the CLAS's GPU address
    uint clasHigh;
};

// ClusterSlotData::counts: the cluster's triangles, vertices, and level of detail (its group's depth in the
// DAG: 0 the original triangles, up to 63).
AIR_INLINE uint ClusterPackCounts(uint triangles, uint vertices, uint level)
{
    return triangles | (vertices << 16u) | (min(level, 63u) << 26u);
}
AIR_INLINE uint ClusterTriangleCount(uint counts)
{
    return counts & 0xFFFFu;
}
AIR_INLINE uint ClusterVertexCount(uint counts)
{
    return (counts >> 16u) & 0x3FFu;
}
AIR_INLINE uint ClusterLevel(uint counts)
{
    return counts >> 26u;
}

// A group: the streaming unit. Its clusters are drawn while its simplified version is too coarse
// (error > the threshold; error 3.4e38: the coarsest groups, which are always resident) and the cluster
// is fine enough (its refined group is not too coarse, or not resident).
struct ClusterGroupData
{
    float3 center; // bounds of the simplified version, object space
    float radius;
    float error;    // simplification error of that version, object space
    uint firstSlot; // its clusters' slots firstSlot .. firstSlot + clusterCount - 1; kClusterNotResident
    uint clusterCount;
    uint pad0;
};

// A node of a mesh's hierarchy over its groups (one tree per part and level of detail): traversal
// descends while the node is too coarse (its error, the worst of the groups below, over the threshold).
struct ClusterNodeData
{
    float3 center;
    float radius;
    float error;
    uint group;       // a leaf's scene group index; kInvalidIndex: an internal node
    uint childOffset; // an internal node's children (scene node indices)
    uint childCount;
};

// A clustered mesh: its trees, and what decides that an instance takes the coarsest version (the
// coarse BLAS shared by its instances): the bounds of every group finer than the coarsest.
struct ClusterMeshData
{
    uint firstRoot; // ClusterRoots: the roots of its trees
    uint rootCount;
    uint coarseClusters; // clusters of its coarsest groups
    uint pad0;
    float3 fineCenter;
    float fineRadius;
    float fineError; // the largest error of its finer groups (0: none)
    uint pad1;
    uint pad2;
    uint pad3;
};

// An instance of a clustered mesh, for the traversal (its TLAS instance is InstanceData + tlasIndex).
struct ClusterInstanceData
{
    float4 objectToWorld0;
    float4 objectToWorld1;
    float4 objectToWorld2;
    uint mesh;
    uint tlasIndex; // its TLAS instance and InstanceData index
    float scale;    // the largest scale of its transform: object space error and radius to world space
    uint pad0;
};

// The traversal's constants for one frame.
struct ClusterTraversalConstants
{
    float3 cameraPosition;
    float errorScale; // world error * errorScale <= max(distance - radius, zNear): fine enough
    float3 viewForward;
    // errorScale's divisor for a sphere wholly outside the view's cone (axis viewForward, half angle with cosine
    // viewCos and sine viewSin: the frustum's corners and a margin): 1 for every direction alike.
    float offscreenScale;
    float viewCos;
    float viewSin;
    float zNear;
    uint instanceCount;
    uint maxSelected; // capacity of the selected cluster list
    uint frame;
    uint pad0;
    uint pad1;
};

// What the traversal reports back to the CPU each frame.
struct ClusterFeedback
{
    uint selected;  // clusters picked (over maxSelected: that many dropped)
    uint traversed; // instances traversed (the others took their coarse BLAS)
    uint nodesVisited;
    uint overflow; // 1: the selection or a work queue ran out of room
};

// The frame's traversal state (one buffer, written from the CPU each frame): the feedback, then per
// iteration of the traversal its queue's length and its dispatch's group counts (x, 1, 1).
struct ClusterQueueState
{
    uint count;
    uint groupsX;
    uint groupsY;
    uint groupsZ;
};
AIR_CONST uint kClusterTraverseGroupSize = 64u;

// Push constants of the clustered geometry passes (renderer::ClusterScene).
struct ClusterClearConstants // writes `value` into `words` elements of a RWStructuredBuffer<uint>
{
    uint buffer;
    uint words;
    uint value;
    uint pad0;
};

struct ClusterUpdateConstants // 32-byte records into the group and slot tables
{
    uint records; // ByteAddressBuffer: per record its table (0 groups, 1 slots), its index, 8 words
    uint offset;  // bytes
    uint count;
    uint groups;
    uint slots;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ClusterSeedConstants
{
    ClusterTraversalConstants view;
    uint instances;
    uint meshes;
    uint roots;
    uint queueOut;
    uint state;          // RWStructuredBuffer<ClusterQueueState>: [0] the feedback (as uints), [1 + k] iteration k
    uint traversedFlags; // RWStructuredBuffer<uint> per instance: 1 traversed, 0 coarse
    uint maxQueue;
    uint pad0;
};

struct ClusterTraverseConstants
{
    ClusterTraversalConstants view;
    uint instances;
    uint nodes;
    uint groups;
    uint slots;
    uint queueIn;
    uint queueOut;
    uint state;
    uint iteration;
    uint selected; // RWStructuredBuffer<uint2>: instance, slot
    uint counts;   // RWStructuredBuffer<uint> per instance: its clusters
    uint needed;   // RWStructuredBuffer<uint>: a bit per scene group
    uint maxQueue;
    uint iterations; // state[iterations + 2]: the selection's dispatch (ClusterFill)
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ClusterScanConstants
{
    uint instanceCount;
    uint counts;
    uint cursors;      // RWStructuredBuffer<uint> per instance: its first CLAS address, then the next free
    uint blasArgs;     // RWByteAddressBuffer: D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS per instance
    uint clasArrayLow; // GPU address of the CLAS address array
    uint clasArrayHigh;
    uint state; // RWStructuredBuffer<ClusterQueueState>: [allocator].count hands out the ranges
    uint maxSelected;
    uint allocator;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ClusterFillConstants
{
    uint selected;
    uint slots;
    uint cursors;
    uint clasAddresses; // RWStructuredBuffer<uint2>
    uint state;
    uint maxSelected;
    uint pad0;
    uint pad1;
};

struct ClusterInstanceConstants
{
    uint instances;
    uint counts;
    uint traversedFlags;
    uint blasAddresses;   // StructuredBuffer<uint2>, per cluster instance
    uint coarseAddresses; // StructuredBuffer<uint2>, per mesh
    uint descs;           // RWByteAddressBuffer: the TLAS instances
    uint regularDescs;    // ByteAddressBuffer: the regular instances' (written by the CPU)
    uint regularCount;
    uint clusterCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

// ClusterDrawList.hlsl: the frame's clusters for raster views (slots::kClusterDrawList), as (scene instance,
// slot) pairs: the traversal's picks (mode 0), then the coarsest clusters of the instances it did not
// traverse (mode 1), which their meshes' coarse BLAS holds. The same clusters as the TLAS's.
struct ClusterDrawListConstants
{
    uint mode;
    uint list;     // RWStructuredBuffer<uint2>
    uint count;    // RWStructuredBuffer<uint>: [0] the pairs written (clamp it to the capacity)
    uint capacity; // of the list
    uint state;    // StructuredBuffer<ClusterQueueState>: [0].count the picks
    uint selected; // StructuredBuffer<uint2>: (clustered instance, slot)
    uint maxSelected;
    uint firstInstance; // the scene instance of the first clustered one
    uint instanceCount; // clustered instances
    uint instances;     // StructuredBuffer<ClusterInstanceData>
    uint traversedFlags;
    uint meshCoarse;   // StructuredBuffer<uint2>: per mesh, its range in coarseGroups
    uint coarseGroups; // StructuredBuffer<uint>: scene group indices
    uint groups;       // StructuredBuffer<ClusterGroupData>
    uint pad0;
    uint pad1;
};

#ifdef __cplusplus
static_assert(sizeof(ClusterDrawListConstants) == 64);
static_assert(sizeof(ClusterVertex) == 16);
static_assert(sizeof(ClusterSlotData) == 32);
static_assert(sizeof(ClusterGroupData) == 32);
static_assert(sizeof(ClusterNodeData) == 32);
static_assert(sizeof(ClusterMeshData) == 48);
static_assert(sizeof(ClusterInstanceData) == 64);
static_assert(sizeof(ClusterTraversalConstants) == 64);
static_assert(sizeof(ClusterFeedback) == 16);
static_assert(sizeof(ClusterQueueState) == 16);
static_assert(sizeof(ClusterSeedConstants) <= 128 && sizeof(ClusterTraverseConstants) <= 128);
static_assert(sizeof(ClusterScanConstants) <= 128 && sizeof(ClusterFillConstants) <= 128);
static_assert(sizeof(ClusterInstanceConstants) <= 128 && sizeof(ClusterUpdateConstants) <= 128);
} // namespace air::gpu
#endif

#endif
