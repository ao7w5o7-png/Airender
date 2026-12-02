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
    uint capacity;  // of `list`
    uint instances; // StructuredBuffer<InstanceData>
    uint slots;     // StructuredBuffer<ClusterSlotData> (every clustered instance's)
    uint groups;    // StructuredBuffer<ClusterGroupData>
    uint views;     // ByteAddressBuffer: RasterViews from viewsOffset (kRasterMaxViews + 1)
    uint viewsOffset;
    uint viewCount;
    uint culled;       // RWStructuredBuffer<uint2>: list l's from l * viewCapacity (the late list's after the views')
    uint viewCapacity; // = capacity
    uint counts;       // RWStructuredBuffer<uint>: per list (kRasterLateList, kRasterDeferredCount)
    uint args;         // RWByteAddressBuffer: per list the mesh dispatch's group counts (RasterArgs.hlsl)
    uint firstView;    // the views culled into (and the lists RasterArgs fills): firstView .. + viewCount - 1
    uint mode;         // kRasterCull*
    uint hzb;          // Texture2D<float>: the depth pyramid (RasterHzb.hlsl); kInvalidIndex: no occlusion test
    uint hzbWidth;     // the depth's size it was built from (its mip 0 is half of it, rounded up)
    uint hzbHeight;
    uint hzbMips;
    uint deferred;  // RWStructuredBuffer<uint2>: the early pass's deferred clusters (capacity of them)
    uint lateFirst; // where the late list starts in `culled`, in elements
    uint pad0;
    uint pad1;
    uint pad2;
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
    uint first;
    uint counts; // StructuredBuffer<uint>: [view] the view's clusters
    uint view;
    uint materials;   // StructuredBuffer<MaterialData>: cutouts
    uint textureSets; // StructuredBuffer<TextureSetData>
};

#ifdef __cplusplus
static_assert(sizeof(RasterView) == 176);
static_assert(sizeof(RasterCullConstants) == 96);
static_assert(sizeof(RasterHzbConstants) == 32);
static_assert(sizeof(RasterDrawConstants) == 96);
} // namespace air::pt::gpu
#endif

#endif
