// Clustered geometry on the GPU (docs/architecture.md §8.22), shared by C++ and HLSL: meshes made of
// clusters of at most kClusterMaxTriangles triangles at many levels of detail, streamed in by groups and
// traced through DXR clustered geometry (a cluster level acceleration structure, CLAS, per resident
// cluster; a cluster BLAS per instance over the clusters its level of detail picks, built again in the
// frames that pick others).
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
// ClusterInstanceData::flags: every part of its mesh is cut out (kInstanceMaskFoliage).
AIR_CONST uint kClusterInstanceFoliage = 1u;
// ClusterInstanceData::flags: an empty slot of streamed instances (WorldShared.h): no cut, nothing in the TLAS.
AIR_CONST uint kClusterInstanceInactive = 2u;
// ClusterInstanceData::flags: a streamed instance smaller than a pixel or two on the screen (WorldStreamer): it keeps
// its slot, but takes no cut and lies in no TLAS until it is larger again.
AIR_CONST uint kClusterInstanceDropped = 4u;
AIR_CONST uint kClusterInstanceHidden = kClusterInstanceInactive | kClusterInstanceDropped;
// ClusterInstanceData::flags: a part of its mesh has a cutout material (renderer::Material::IsCutout): its TLAS
// instance is not forced opaque, so the CLAS of those clusters (built non-opaque) yield candidates for the alpha test.
AIR_CONST uint kClusterInstanceCutout = 8u;
// ClusterInstanceData::flags: a plant that sways (kInstanceSways), kInstanceMaskSways in the TLAS.
AIR_CONST uint kClusterInstanceSways = 16u;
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
// it yet), where the build's runtime knows it (AIR_CLUSTERED_GEOMETRY: the preview Agility SDK). Likewise opacity
// micromaps (RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS, DXR 1.2; rhi::OpacityMicromapArrayDesc).
#if __SHADER_TARGET_MAJOR > 6 || (__SHADER_TARGET_MAJOR == 6 && __SHADER_TARGET_MINOR >= 9)
#if defined(AIR_CLUSTERED_GEOMETRY)
#define AIR_RAYQUERY(flags) RayQuery<flags, RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS | 2>
#else
#define AIR_RAYQUERY(flags) RayQuery<flags, RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS>
#endif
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
// vertices (ClusterVertex), then the texture coordinates of a cluster of a part that has them (kClusterUvs: a
// ClusterUvRange, then a uint per vertex, ClusterDecodeUv), then its triangles as three uint8 vertex indices each,
// then a byte per triangle whose bit k says corner k takes the triangle's face normal rather than its vertex's (it
// lies across a crease from the side its vertex's normal is of), padded to 16 bytes.
//
// A resident cluster, by slot: where the geometry pool holds it and its CLAS.
struct ClusterSlotData
{
    uint vertexOffset; // in the pool, in ClusterVertex (16 bytes)
    uint indexOffset;  // in the pool, bytes
    uint counts;       // triangles | flags | vertices << 16 | level << 26 (ClusterTriangleCount and on)
    uint material;     // the scene's material index
    uint refinedGroup; // ClusterHeader::refined as a scene group index (kInvalidIndex: original triangles)
    uint group;        // the scene group holding it (its sphere bounds the cluster)
    uint clasLow;      // the CLAS's GPU address
    uint clasHigh;
};

// ClusterSlotData::counts: the cluster's triangles, vertices, and level of detail (its group's depth in the
// DAG: 0 the original triangles, up to 63), and in bits 8 - 15 its flags.
AIR_INLINE uint ClusterPackCounts(uint triangles, uint vertices, uint level)
{
    return triangles | (vertices << 16u) | (min(level, 63u) << 26u);
}
AIR_INLINE uint ClusterTriangleCount(uint counts)
{
    return counts & 0xFFu;
}
// ClusterSlotData::counts' flags: texture coordinates follow the cluster's vertices; its material is a cutout
// (renderer::Material::IsCutout: its CLAS is built non-opaque, and the raster draws it with the alpha test); it splits
// in halves (kClusterHalves, below).
AIR_CONST uint kClusterUvs = 1u << 8u;
AIR_CONST uint kClusterCutout = 1u << 9u;
AIR_INLINE bool ClusterHasUvs(uint counts)
{
    return (counts & kClusterUvs) != 0u;
}
AIR_INLINE bool ClusterIsCutout(uint counts)
{
    return (counts & kClusterCutout) != 0u;
}
// A flag the GPU adds (ClusterUpdate.hlsl): the cluster splits in halves, each of at most kClusterHalfTriangles
// triangles and kClusterHalfVertices vertices, which two mesh shader thread groups of half the outputs draw
// (RasterClusterHalves.hlsl, docs/architecture.md §8.23): the first half its first triangles and first vertices, the
// second its other triangles and last vertices (both all of them where it has no more), every triangle's corners within
// its half's vertices (ClusterTriangleInHalf). Clusters of at most 128 vertices split so, and leaf cards (§8.31) in the
// order of their vertices' first use: a card's triangles use its own 4 vertices.
AIR_CONST uint kClusterHalves = 1u << 10u;
AIR_CONST uint kClusterHalfTriangles = 64u;
AIR_CONST uint kClusterHalfVertices = 128u;
AIR_INLINE bool ClusterSplitsInHalves(uint counts)
{
    return (counts & kClusterHalves) != 0u;
}
// The first of the vertices that half `half` (0 or 1) of a cluster of `vertexCount` vertices draws.
AIR_INLINE uint ClusterHalfFirstVertex(uint vertexCount, uint half)
{
    return half != 0u && vertexCount > kClusterHalfVertices ? vertexCount - kClusterHalfVertices : 0u;
}
// Whether triangle `index` of a cluster of `vertexCount` vertices, of corners a, b and c, lies within the vertices its
// half draws.
AIR_INLINE bool ClusterTriangleInHalf(uint index, uint a, uint b, uint c, uint vertexCount)
{
    uint first = ClusterHalfFirstVertex(vertexCount, index < kClusterHalfTriangles ? 0u : 1u);
    uint end = first + min(vertexCount, kClusterHalfVertices);
    return min(a, min(b, c)) >= first && max(a, max(b, c)) < end;
}
AIR_INLINE uint ClusterVertexCount(uint counts)
{
    return (counts >> 16u) & 0x3FFu;
}
AIR_INLINE uint ClusterLevel(uint counts)
{
    return counts >> 26u;
}

// A cluster's texture coordinates (kClusterUvs), right after its vertices: this range (16 bytes), then per vertex
// u and v as unorm16 over it (u in the low half), uv = offset + scale * q. Within a cluster's own range the
// coordinates keep their precision wherever they lie (tiled coordinates run far from 0), within 1 / 131070 of the
// range: a texture moves by that share of the cluster's extent at most, far below its error.
struct ClusterUvRange
{
    float2 offset; // the lowest u and v of the cluster's vertices
    float2 scale;  // (highest - lowest) / 65535
};
AIR_INLINE float2 ClusterDecodeUv(ClusterUvRange range, uint packed)
{
    return range.offset + range.scale * float2(float(packed & 0xFFFFu), float(packed >> 16u));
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
    uint firstShared;    // its shared levels (ClusterSharedData), coarse to fine: sharedCount from firstShared
    float3 fineCenter;
    float fineRadius;
    float fineError; // the largest error of its finer groups (0: none)
    uint sharedCount;
    uint pad2;
    uint pad3;
};

// A level of detail of a whole mesh that its instances share (renderer::ClusterSettings::sharedLevels), finer than its
// coarsest groups: an instance for which `error` is fine enough within the mesh's fine bounds takes the level's BLAS.
// Its clusters: clusterCount (scene group, cluster within it) pairs from firstCluster in the shared cluster list.
struct ClusterSharedData
{
    float error;
    uint firstCluster;
    uint clusterCount;
    uint pad0;
};
// ClusterSeed's choice per instance (traversedFlags): its mesh's coarse BLAS, a traversal, or shared level k as
// kClusterTraversedShared + k.
AIR_CONST uint kClusterTraversedCoarse = 0u;
AIR_CONST uint kClusterTraversedTree = 1u;
AIR_CONST uint kClusterTraversedShared = 2u;

// An instance of a clustered mesh, for the traversal (its TLAS instance is InstanceData + tlasIndex).
struct ClusterInstanceData
{
    float4 objectToWorld0;
    float4 objectToWorld1;
    float4 objectToWorld2;
    uint mesh;
    uint tlasIndex; // its TLAS instance and InstanceData index
    float scale;    // the largest scale of its transform: object space error and radius to world space
    uint flags;     // kClusterInstanceFoliage, kClusterInstanceCutout
};

// The detail grid (ClusterTraversalConstants::detailGrid): a pyramid of bits over a box of the world, set in the cells
// whose clustered geometry bodies may rest on (renderer::BuildDetailGrid). Its words: 0 - 2 the box's lowest corner,
// 3 level 0's cell size (metres), 4 - 6 level 0's cells per axis, 7 the levels, 8 + l the first word of level l's bits,
// then the bits. Level l's cells are 2^l of level 0's a side (its cells per axis halved l times, rounded up), cell
// (x, y, z)'s bit is x + n.x (y + n.y z) of n per axis, set where a level 0 cell's within it is; the last level is a
// single cell.
AIR_CONST uint kDetailGridHeaderWords = 24u;
AIR_CONST uint kDetailGridMaxLevels = 16u;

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
    // Bodies rest on the clustered geometry in the detail grid's set cells (renderer::DynamicScene's leaves): there no
    // more than detailError metres of world error, whatever the camera sees. 0: no grid.
    uint detailGrid; // bindless ByteAddressBuffer: the detail grid
    float detailError;
};

// A clustered instance's cluster BLAS between frames (renderer::ClusterBlasPool), as the CPU placed it: its block in
// the BLAS pool (address 0: none yet), the CLAS the block holds, and a number that changes whenever the block does.
struct ClusterBlasRecord
{
    uint addressLow;
    uint addressHigh;
    uint capacity;
    uint generation;
};

// What the BLAS in an instance's block was last built from: its clusters' count (0: nothing, or the instance was
// built in a frame's arena or not traversed since), the 64-bit sum of their ClusterPickHash (the picks come in any
// order), and the block's generation then. A frame whose picks and block match builds nothing for the instance.
struct ClusterBlasBuilt
{
    uint count;
    uint hashLow;
    uint hashHigh;
    uint generation;
};

// ClusterScan's verdict per instance, for ClusterInstances (one uint each, kept for frames that build nothing):
// kClusterBlasCoarse its mesh's coarse BLAS; kClusterBlasShared | k shared level k's BLAS (ClusterSharedData);
// kClusterBlasArena | k the frame's arena's k-th BLAS (implicit destinations); kClusterBlasRebuilt | k its block, built
// again by the k-th argument of the explicit build; kClusterBlasKept its block as an earlier frame built it. Both high
// bits: a BLAS of a whole mesh's level, built once (the coarse one too); one of them: a BLAS the frame builds.
AIR_CONST uint kClusterBlasCoarse = 0xFFFFFFFFu;
AIR_CONST uint kClusterBlasShared = 0xC0000000u;
AIR_CONST uint kClusterBlasArena = 0x80000000u;
AIR_CONST uint kClusterBlasRebuilt = 0x40000000u;
AIR_CONST uint kClusterBlasKept = 0x3FFFFFFFu;
AIR_CONST uint kClusterBlasIndexMask = 0x3FFFFFFFu;
// ClusterScan's cursor of an instance whose BLAS is not built in the frame: the fill skips its picks.
AIR_CONST uint kClusterNoRange = 0xFFFFFFFFu;

// The frame's cluster BLAS builds, counted by ClusterScan (a buffer of these uints, cleared every frame): the
// explicit build's and the arena's argument counts, which the builds read on the GPU, then for the CPU the
// clusters both take and the instances whose block was kept.
struct ClusterBlasCounts
{
    uint rebuilt;
    uint arena;
    uint clusters;
    uint kept;
    uint sharedInstances; // instances that took a shared level's BLAS
    uint pad0;
    uint pad1;
    uint pad2;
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

// ClusterUpdate.hlsl: a thread group per record, in rows of this many groups.
AIR_CONST uint kClusterUpdateRowGroups = 32768u;

struct ClusterUpdateConstants // records into the group, slot and BLAS record tables
{
    uint records; // ByteAddressBuffer: per record its table (0 groups, 1 slots, 2 BLAS records), its index, 8 words
    uint offset;  // bytes
    uint count;
    uint groups;
    uint slots;
    uint blasRecords; // RWStructuredBuffer<ClusterBlasRecord> (its first 4 words)
    uint pool;        // ByteAddressBuffer: the geometry pool, whose vertices a slot's sphere bounds
    uint spheres;     // RWStructuredBuffer<float4>: per slot its cluster's sphere (slots::kClusterSlotSpheres)
};

struct ClusterSeedConstants
{
    ClusterTraversalConstants view;
    uint instances;
    uint meshes;
    uint roots;
    uint queueOut;
    uint state;          // RWStructuredBuffer<ClusterQueueState>: [0] the feedback (as uints), [1 + k] iteration k
    uint traversedFlags; // RWStructuredBuffer<uint> per instance: kClusterTraversed*
    uint maxQueue;
    uint sharedLevels; // StructuredBuffer<ClusterSharedData> (0: their BLAS are not built yet)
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
    // The camera's motion for the streaming's requests (ClusterSettings::motionLod, ClusterMotionHides): its
    // translation (metres) and rotation (radians) in a frame, times motionLod, as half floats: x | y << 16 and
    // z | rotation << 16 (ClusterUnpackMotion). 0: a still camera, or none.
    uint motionXY;
    uint motionZR;
    uint pad2;
};

struct ClusterScanConstants
{
    uint instanceCount;
    uint counts;
    uint hashes;       // RWByteAddressBuffer: per instance its picks' 64-bit hash sum (ClusterHashConstants), then 0
    uint records;      // StructuredBuffer<ClusterBlasRecord>
    uint built;        // RWStructuredBuffer<ClusterBlasBuilt>
    uint verdicts;     // RWStructuredBuffer<uint> per instance: kClusterBlas*
    uint cursors;      // RWStructuredBuffer<uint> per instance built: its first CLAS address, then the next free
    uint blasArgs;     // RWByteAddressBuffer: D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS, explicit ones from 0
    uint arenaArgs;    // the arena's from this byte offset
    uint destinations; // RWStructuredBuffer<uint2>: the explicit build's blocks
    uint blasCounts;   // RWStructuredBuffer<uint>: ClusterBlasCounts
    uint clasArrayLow; // GPU address of the CLAS address array
    uint clasArrayHigh;
    uint state; // RWStructuredBuffer<ClusterQueueState>: [allocator].count hands out the ranges
    uint allocator;
    uint traversedFlags; // StructuredBuffer<uint> per instance: ClusterSeed's kClusterTraversed*
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

struct ClusterHashConstants
{
    uint selected;
    uint state;
    uint hashes; // RWByteAddressBuffer: per instance the 64-bit sum of its picks' ClusterPickHash (0 before)
    uint maxSelected;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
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
    uint verdicts;        // StructuredBuffer<uint> per cluster instance: ClusterScan's (kClusterBlas*)
    uint records;         // StructuredBuffer<ClusterBlasRecord>
    uint arenaAddresses;  // StructuredBuffer<uint2>: the arena's BLAS
    uint coarseAddresses; // StructuredBuffer<uint2>, per mesh
    uint descs;           // RWByteAddressBuffer: the TLAS instances
    uint regularDescs;    // ByteAddressBuffer: the regular instances' (written by the CPU)
    uint regularCount;
    uint clusterCount;
    uint sharedAddresses; // StructuredBuffer<uint2>, per shared level
    uint pad1;
    uint pad2;
};

// ClusterTlasOps.hlsl: the operations that bring a partitioned TLAS (rhi::PartitionedTlasDesc) to the frame's
// instances, one thread per TLAS instance (the regular ones first). `ops` holds the two PtlasOp entries (WriteInstance,
// then UpdateInstance; their counts zeroed before) and, at byte 48, their count.
struct ClusterTlasOpsConstants
{
    uint instances;
    uint verdicts;
    uint records;
    uint arenaAddresses;
    uint coarseAddresses;
    uint regularDescs; // ByteAddressBuffer: the regular instances' TLAS instances (rhi::kTlasInstanceBytes)
    uint held;         // RWByteAddressBuffer: what the TLAS holds of each instance, in the same layout
    uint partitions;   // StructuredBuffer<uint> per TLAS instance (rhi::kPtlasGlobalPartition: the global one)
    uint bounds;       // StructuredBuffer<float4> per clustered instance: world bounds over every level (min, max)
    uint writes;       // RWByteAddressBuffer: WriteInstance arguments
    uint updates;      // RWByteAddressBuffer: UpdateInstance arguments
    uint ops;
    uint regularCount;
    uint clusterCount;
    uint writeAll;        // the TLAS's first build: every instance written
    uint sharedAddresses; // StructuredBuffer<uint2>, per shared level
    uint writesLow;       // the arguments' GPU addresses, for the entries
    uint writesHigh;
    uint updatesLow;
    uint updatesHigh;
};

// ClusterDrawList.hlsl: the frame's clusters for raster views (slots::kClusterDrawList), as (scene instance,
// slot) pairs: the traversal's picks (mode 0), then the clusters of the instances it did not traverse (mode 1):
// their meshes' coarsest or a shared level's, as their BLAS hold them. The same clusters as the TLAS's.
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
    uint meshCoarse;     // StructuredBuffer<uint2>: per mesh, its range in coarseGroups
    uint coarseGroups;   // StructuredBuffer<uint>: scene group indices
    uint groups;         // StructuredBuffer<ClusterGroupData>
    uint sharedLevels;   // StructuredBuffer<ClusterSharedData>
    uint sharedClusters; // StructuredBuffer<uint2>: (scene group, cluster within it)
};

#ifdef __cplusplus
static_assert(sizeof(ClusterDrawListConstants) == 64);
static_assert(sizeof(ClusterVertex) == 16);
static_assert(sizeof(ClusterUvRange) == 16);
static_assert(sizeof(ClusterSlotData) == 32);
static_assert(sizeof(ClusterGroupData) == 32);
static_assert(sizeof(ClusterNodeData) == 32);
static_assert(sizeof(ClusterMeshData) == 48);
static_assert(sizeof(ClusterInstanceData) == 64);
static_assert(sizeof(ClusterTraversalConstants) == 64);
static_assert(sizeof(ClusterFeedback) == 16);
static_assert(sizeof(ClusterQueueState) == 16);
static_assert(sizeof(ClusterBlasRecord) == 16 && sizeof(ClusterBlasBuilt) == 16 && sizeof(ClusterBlasCounts) == 32);
static_assert(sizeof(ClusterSharedData) == 16);
static_assert(sizeof(ClusterSeedConstants) <= 128 && sizeof(ClusterTraverseConstants) <= 128);
static_assert(sizeof(ClusterScanConstants) <= 128 && sizeof(ClusterFillConstants) <= 128);
static_assert(sizeof(ClusterHashConstants) <= 128);
static_assert(sizeof(ClusterInstanceConstants) <= 128 && sizeof(ClusterUpdateConstants) <= 128);
static_assert(sizeof(ClusterTlasOpsConstants) <= 128);
} // namespace air::gpu
#endif

#endif
