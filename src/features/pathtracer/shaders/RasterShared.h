// The rasterized first surface and the sun's shadow maps (PrimaryRaster, docs/architecture.md §8.23), shared by
// C++ and HLSL: the views a frame rasterizes, the culling of the scene's cluster draw list into them and
// the draws' root constants.
#ifndef AIR_PT_RASTER_SHARED_H
#define AIR_PT_RASTER_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// The camera and one view per sun cascade.
AIR_CONST uint kRasterMaxViews = 5u;
// Mesh shader thread groups per row of an indirect dispatch: a view's clusters are rows of this many.
AIR_CONST uint kRasterGroupsX = 32768u;
// The threads of a cluster's or a meshlet's mesh shader group (RasterClusters.hlsl, RasterClusterHalves.hlsl,
// RasterMeshlets.hlsl), each taking a few of its vertices and triangles: groups of 128 took terrain_forest's visibility
// passes 6% longer on an RTX 5070 (groups of 32 as long as 64).
AIR_CONST uint kRasterMeshThreads = 64u;

struct RasterView
{
    float4 clip[4];   // world -> clip: rows x, y, z, w
    float4 planes[6]; // a sphere (c, r) is outside when dot(plane.xyz, c) + plane.w < -r for one plane
    uint planeCount;  // the camera's 5 (no far plane), a cascade's 5 (none towards the sun: its depth is clamped)
    uint pad0;
    uint pad1;
    uint pad2;
};

// The lists of RasterCull.hlsl in RasterCullConstants::counts (and the mesh dispatches' arguments): one per
// view, then the late pass's clusters, then how many the early pass deferred.
AIR_CONST uint kRasterLateList = kRasterMaxViews;
AIR_CONST uint kRasterDeferredCount = kRasterMaxViews + 1u;
// The views' table (RasterCullConstants::views): kRasterMaxViews views, then the camera's of the last frame,
// from which its depth pyramid was rendered.
AIR_CONST uint kRasterPreviousView = kRasterMaxViews;

// A mesh instance's triangles drawn by a mesh shader (RasterMeshlets.h, RasterMeshlets.hlsl): a run of at most
// kClusterMaxTriangles of its mesh's triangles in their order (HitInfo::primitive: firstTriangle + the triangle's
// place in the run), using at most kClusterMaxVertices vertices. A list entry (scene instance, meshlet) carries
// kRasterMeshletCutout in its meshlet where the instance's material is a cutout.
struct RasterMeshlet
{
    float3 center; // object space: a sphere around its vertices
    float radius;
    uint firstTriangle;  // the mesh's
    uint counts;         // vertices | triangles << 16
    uint vertexOffset;   // into RasterDrawConstants::meshletVertices: its vertices' indices in the mesh's vertices
    uint triangleOffset; // into meshletTriangles: per triangle its corners' 8-bit indices into those vertices
};
AIR_CONST uint kRasterMeshletCutout = 0x80000000u;
// The camera's meshlets, early and late, in lists of their own (RasterMeshlets.hlsl draws them).
AIR_CONST uint kRasterMeshletList = kRasterMaxViews + 2u;
AIR_CONST uint kRasterMeshletLateList = kRasterMaxViews + 3u;
// A list's entries of cutout materials (a cascade's kClusterCutout clusters, kRasterMeshletCutout meshlets) fill its
// room from its end, counted at kRasterCounts + the list, whose mesh dispatch's arguments lie there too: the opaque
// draw and the alpha-tested one each launch their own thread groups. The camera's cluster lists (0, kRasterLateList)
// are parted by shape instead: from the start the clusters that split in halves (kClusterHalves), two thread groups
// each of half the outputs (RasterClusterHalves.hlsl), from the end the others (RasterClusters.hlsl), of every material
// both, for a pixel shader whose alpha test takes the triangles of cutout materials (RasterClusterIdsCutout.hlsl). (A
// group's outputs limit how many groups run at once: at the same work, half of them took terrain_forest's visibility
// pass 42% less time on an RTX 5070.) RasterCullConstants::counts holds 2 * kRasterCounts.
AIR_CONST uint kRasterCounts = kRasterMaxViews + 4u;
// The camera's clusters that split in halves a list takes at most: their thread groups within the 2^22 of a mesh
// dispatch. The cull puts more at the list's end.
AIR_CONST uint kRasterMaxHalves = 1u << 21u;
// RasterCull.hlsl's dispatches: rows of kRasterGroupsX thread groups of kRasterCullThreads threads, a thread per entry
// of the list culled, as many as it holds. (A cut's lists hold far fewer entries than their room: dispatches of the
// room launched 131k groups each in terrain_forest, nearly all of them empty, and more than the 65535 a dimension of a
// dispatch may hold.) RasterArgs.hlsl writes their arguments after the mesh dispatches' (2 * kRasterCounts): the early
// pass's lists' (kRasterCullArgs + kRasterCull* below), then the late pass's (the deferred entries).
AIR_CONST uint kRasterCullThreads = 64u;
AIR_CONST uint kRasterCullArgs = 2u * kRasterCounts;
AIR_CONST uint kRasterCullClusters = 0u; // the clustered meshes' camera cut (slots::kClusterDrawList)
AIR_CONST uint kRasterCullCasters = 1u;  // their shadow cut (slots::kClusterShadowDrawList), for the cascades
AIR_CONST uint kRasterCullTerrain = 2u;  // the terrain's cut, for the camera and the cascades
AIR_CONST uint kRasterCullMeshlets = 3u; // the mesh instances' meshlets
AIR_CONST uint kRasterCullSea = 4u;      // the sea's cut, for the camera alone
AIR_CONST uint kRasterCullLateArgs = kRasterCullArgs + 5u;
AIR_CONST uint kRasterArgsCount = kRasterCullLateArgs + 1u; // the dispatches in RasterCullConstants::args

// RasterArgs.hlsl's modes (RasterCullConstants::mode): kRasterArgsDraws the mesh dispatches of lists firstView .. +
// viewCount - 1 (from the early pass's lists, the late cull's too); kRasterArgsCull a cull's dispatch over the entries
// of list `listCount` counts (at most `capacity`), into kRasterCullArgs + firstView.
AIR_CONST uint kRasterArgsDraws = 0u;
AIR_CONST uint kRasterArgsCull = 1u;

// RasterCull.hlsl's modes.
AIR_CONST uint kRasterCullFrustum = 0u; // into every view whose frustum a cluster touches
// The camera's: in its frustum and not behind last frame's depth pyramid seen from last frame's camera; those
// behind it are deferred to the late pass.
AIR_CONST uint kRasterCullEarly = 1u;
AIR_CONST uint kRasterCullLate = 2u; // the deferred ones not behind this frame's pyramid, into kRasterLateList

// RasterCull.hlsl: a cut's clusters (slots::kClusterDrawList, kClusterShadowDrawList) culled into views' lists.
struct RasterCullConstants
{
    uint list;      // StructuredBuffer<uint2>: (scene instance, slot); kRasterCullLate: the deferred ones
    uint listCount; // StructuredBuffer<uint>: [0] (kRasterCullLate: counts[kRasterDeferredCount])
    uint capacity;  // of `list` (the deferred list's: viewCapacity)
    uint instances; // StructuredBuffer<InstanceData>
    uint slots;     // StructuredBuffer<ClusterSlotData> (every clustered instance's)
    uint groups;    // StructuredBuffer<ClusterGroupData>
    uint views;     // ByteAddressBuffer: RasterViews from viewsOffset (kRasterMaxViews + 1)
    uint viewsOffset;
    uint viewCount;
    uint culled;       // RWStructuredBuffer<uint2>: list l's from l * viewCapacity (the late list's after the views')
    uint viewCapacity; // every list's (the clustered meshes' and the terrain's capacities together)
    uint counts;       // RWStructuredBuffer<uint>: per list (kRasterLateList, kRasterDeferredCount)
    uint args;         // RWByteAddressBuffer: per list the mesh dispatch's group counts (RasterArgs.hlsl)
    uint firstView;    // the views culled into (and the lists RasterArgs fills): firstView .. + viewCount - 1
    uint mode;         // kRasterCull* (RasterArgs.hlsl: kRasterArgs*)
    uint hzb;          // Texture2D<float>: the depth pyramid (RasterHzb.hlsl); kInvalidIndex: no occlusion test
    uint hzbWidth;     // the depth's size it was built from (its mip 0 is half of it, rounded up)
    uint hzbHeight;
    uint hzbMips;
    uint deferred;  // RWStructuredBuffer<uint2>: the early pass's deferred clusters (capacity of them)
    uint lateFirst; // where the late list starts in `culled`, in elements
    // The mesh instances' meshlets (RasterMeshlet): their table, and their lists in `culled` (kRasterMeshletList from
    // meshletFirst, kRasterMeshletLateList after it), meshletCapacity entries each. The deferred list holds both
    // kinds: viewCapacity + meshletCapacity entries.
    uint meshlets;
    uint meshletFirst;
    uint meshletCapacity;
    uint spheres; // StructuredBuffer<float4>: per slot its cluster's sphere (slots::kClusterSlotSpheres); else groups'
    uint sway;    // ByteAddressBuffer: what the clustered plants sway by (GrassData::sway); kInvalidIndex: they rest
    uint swayOffset;
};

// RasterHzb.hlsl: one mip of the depth pyramid.
struct RasterHzbConstants
{
    uint source;    // Texture2D<float> (the depth) or RWTexture2D<float> (the mip before)
    uint fromDepth; // 1: `source` is the depth
    uint sourceWidth;
    uint sourceHeight;
    uint destination; // RWTexture2D<float>
    uint width;
    uint height;
    uint pad0;
};

// Root constants of the raster draws: the view's transform, then what its shaders read.
struct RasterDrawConstants
{
    float4 clip[4]; // world -> clip
    uint instances; // StructuredBuffer<InstanceData>
    uint instance;  // RasterInstance.hlsl: the scene instance drawn (SV_VertexID walks its triangles)
    uint culled;    // RasterClusters.hlsl: StructuredBuffer<uint2>, the view's clusters from `first`
    uint first;     // its list's first entry (a draw from the end: its last, from which its entries run backwards)
    uint counts;    // StructuredBuffer<uint>: [view] the view's clusters ([kRasterCounts + view] a draw from the end)
    uint view;
    uint materials;        // StructuredBuffer<MaterialData>: cutouts
    uint textureSets;      // StructuredBuffer<TextureSetData>
    uint entries;          // the entries of its list a draw takes (kRasterEntries*)
    uint meshlets;         // StructuredBuffer<RasterMeshlet>: the mesh instances' (RasterMeshlets.hlsl)
    uint meshletVertices;  // StructuredBuffer<uint>
    uint meshletTriangles; // StructuredBuffer<uint>
    // RasterClusters.hlsl: StructuredBuffer<ClusterSlotData>, the cut's slots (slots::kClusterSlots); kInvalidIndex
    // without clustered meshes.
    uint slots;
    uint sway; // the camera's clusters: as RasterCullConstants' (kInvalidIndex: plants rest)
    uint swayOffset;
};

// RasterDrawConstants::entries (kRasterCounts): from the list's start, its opaque materials' (a cascade's clusters,
// meshlets) or the camera's clusters that split in halves; from its end its cutouts (for a pixel shader with the
// alpha test), or the camera's clusters that do not split, of every material.
AIR_CONST uint kRasterEntriesStart = 0u;
AIR_CONST uint kRasterEntriesCutouts = 1u;
AIR_CONST uint kRasterEntriesWhole = 2u;
#ifdef __cplusplus
static_assert(sizeof(RasterView) == 176);
static_assert(sizeof(RasterCullConstants) == 108);
static_assert(sizeof(RasterHzbConstants) == 32);
static_assert(sizeof(RasterDrawConstants) == 124);
static_assert(sizeof(RasterMeshlet) == 32);
} // namespace air::pt::gpu
#endif

#endif
