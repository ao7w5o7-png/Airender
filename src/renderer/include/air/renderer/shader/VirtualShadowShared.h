// Virtual shadow maps of the sun for a rasterized first surface (raytracing.virtualShadows, VirtualShadowMaps,
// docs/architecture.md §8.32), shared by C++ and HLSL.
//
// Light space looks down the sun's direction: x and y across it (VirtualShadowData::right, up), depth along it.
// Level k of the clipmap has texels of finest * 2^k metres and a window of kVsmLevelPages x kVsmLevelPages pages
// of kVsmPageTexels x kVsmPageTexels texels around the camera, placed on its grid of pages (it scrolls a page at a
// time). A page of a level's grid has absolute coordinates; its page table entry is those modulo kVsmLevelPages
// (the window is as wide as the table, so every entry holds at most one of the window's pages). A page the
// receivers need gets a physical page of the pool, a tile of the atlas (a D32 depth texture, kVsmTileTexels on a
// side: the page and a ring of a texel of its neighbours, so that a bilinear tap near the page's edge stays in
// the tile), and is rendered when it is new or what it shows changed; otherwise it keeps its render (cached).
//
// All of the cache's state lives in one buffer (VirtualShadowLayout): the counters (kVsmCounter*, then a
// rectangle per level of the pages rendered this frame and the bits of its blocks of 8 x 8 pages that hold any),
// a histogram of the unused pages' ages (LRU eviction),
// the page table (two words per entry: kVsm* flags | physical page, the page's absolute coordinates), the
// physical pages (VirtualShadowPhysical), the free list, the bits of the pages needed this frame, the requests
// for physical pages, the render list (table entries), and two bit arrays over the shadow cut's clusters (this
// frame's and last frame's: a cluster whose bits were not set last frame is new, and invalidates the pages under
// it where its change shows). What the passes do with it is VirtualShadowCache.hlsli, shared with the CPU model.
#ifndef AIR_PT_VIRTUAL_SHADOW_SHARED_H
#define AIR_PT_VIRTUAL_SHADOW_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kVsmPageTexels = 128u;
AIR_CONST uint kVsmTileTexels = 130u; // a page and a texel of its neighbours around it
AIR_CONST uint kVsmLevelPages = 128u; // pages along a level's window (16384 texels)
AIR_CONST uint kVsmLevelEntries = kVsmLevelPages * kVsmLevelPages;
AIR_CONST uint kVsmLevelShift = 14u; // a table entry: level << kVsmLevelShift | y * kVsmLevelPages + x
AIR_CONST uint kVsmMaxLevels = 16u;
AIR_CONST uint kVsmTilesPerRow = 64u; // the atlas's tiles per row
// A blocker search's or filter's radius at most, in texels of the level it reads: the level is picked for it.
AIR_CONST float kVsmKernelTexels = 16.0f;
// The texels around a receiver a lookup reads in a level (VirtualShadowSample.hlsli), which it marks needed: the
// kernel's, the bilinear taps' texel, the normal offset's texel and a half, and half a texel of rounding.
AIR_CONST float kVsmMarkTexels = kVsmKernelTexels + 3.0f;
// Mesh and compute dispatches of more groups than a dimension holds: rows of kVsmGroupsX.
AIR_CONST uint kVsmGroupsX = 32768u;
// The finest level's texel, metres.
AIR_CONST float kVsmFinestTexel = 1.0f / 512.0f;

// A page table entry's first word.
AIR_CONST uint kVsmPhysicalMask = 0xFFFFu; // the physical page, with kVsmAllocated
AIR_CONST uint kVsmAllocated = 0x10000u;   // a physical page holds it
AIR_CONST uint kVsmRendered = 0x20000u;    // its tile holds a render of it (stale with kVsmDirty)
AIR_CONST uint kVsmDirty = 0x40000u;       // what it shows changed since: render it again when needed
AIR_CONST uint kVsmRenderNow = 0x80000u;   // in this frame's render list
AIR_CONST uint kVsmNoOwner = 0xFFFFFFFFu;  // VirtualShadowPhysical::owner of a free page
AIR_CONST uint kVsmNoPage = 0xFFFFFFFFu;   // an entry's second word while it holds no page
AIR_CONST uint kVsmNoEntry = 0xFFFFFFFFu;  // no page table entry

// The counters, words at the start of the state. Those up to kVsmCounterStats are the frame's statistics, read back.
AIR_CONST uint kVsmCounterFree = 0u;          // free physical pages: the free list's length
AIR_CONST uint kVsmCounterRequests = 1u;      // needed pages without a physical page
AIR_CONST uint kVsmCounterRenders = 2u;       // pages in the render list (clamped to the budget by kVsmModeArgs)
AIR_CONST uint kVsmCounterPairs = 3u;         // (caster, page) pairs drawn without a pixel shader
AIR_CONST uint kVsmCounterCutoutPairs = 4u;   // with the cutout test
AIR_CONST uint kVsmCounterNeeded = 5u;        // pages the receivers need this frame
AIR_CONST uint kVsmCounterCached = 6u;        // of them, rendered before and unchanged
AIR_CONST uint kVsmCounterDeferred = 7u;      // to render, beyond the budget: left for the next frames
AIR_CONST uint kVsmCounterOverflow = 8u;      // needed pages that found no physical page (the pool is full)
AIR_CONST uint kVsmCounterEvicted = 9u;       // pages given up for others (the least recently used)
AIR_CONST uint kVsmCounterInvalidated = 10u;  // pages a changed caster made dirty
AIR_CONST uint kVsmCounterReleased = 11u;     // pages that scrolled out of their level's window
AIR_CONST uint kVsmCounterBudget = 12u;       // pages the frame may render (halved after the pairs overflowed)
AIR_CONST uint kVsmCounterPairOverflow = 13u; // 1: the pairs overflowed, the frame's renders are dropped
AIR_CONST uint kVsmCounterAllocated = 14u;    // pages that got a physical page this frame
AIR_CONST uint kVsmCounterChanged = 15u;      // clusters new in the shadow cut
AIR_CONST uint kVsmCounterEvictTaken = 16u;   // eviction's count at its threshold age
AIR_CONST uint kVsmCounterRenderedLow = 17u;  // pages rendered since the cache began (64 bits)
AIR_CONST uint kVsmCounterRenderedHigh = 18u;
AIR_CONST uint kVsmCounterWide = 19u;  // casters and new clusters too wide to walk a level's pages: walked a list
AIR_CONST uint kVsmCounterDirty = 20u; // needed dirty pages, listed at the requests' end: rendered after the new
AIR_CONST uint kVsmCounterStats = 32u;
// Then per level the rectangle of the window's pages rendered this frame: x0, y0, x1, y1.
AIR_CONST uint kVsmCounterRects = 32u;
// Then per level a bit per block of kVsmBlockPages x kVsmBlockPages pages of the window that holds any of them
// (the culling visits only those blocks of a caster's pages).
AIR_CONST uint kVsmBlockPages = 8u;
AIR_CONST uint kVsmLevelBlocks = kVsmLevelPages / kVsmBlockPages; // along a side
AIR_CONST uint kVsmBlockWordsPerLevel = kVsmLevelBlocks * kVsmLevelBlocks / 32u;
AIR_CONST uint kVsmCounterBlocks = kVsmCounterRects + 4u * kVsmMaxLevels;
AIR_CONST uint kVsmCounterWords = kVsmCounterBlocks + kVsmBlockWordsPerLevel * kVsmMaxLevels;
AIR_CONST uint kVsmHistogramWords = 256u; // unused pages by age in frames (the last bucket: older)
AIR_CONST uint kVsmHeaderBytes = (kVsmCounterWords + kVsmHistogramWords) * 4u;

// VirtualShadowConstants::mode of VirtualShadowPages.hlsl, a pass each, in this order every frame (Reset first in
// the frames that start the cache again).
AIR_CONST uint kVsmModeReset = 0u;    // every page free, every bit clear (the first frame, another sun or scene)
AIR_CONST uint kVsmModeUpdate = 1u;   // per entry: scrolled out, needed, to render; requests; unused pages' ages
AIR_CONST uint kVsmModeEvict = 2u;    // per physical page: the least recently used free up for the requests
AIR_CONST uint kVsmModeAllocate = 3u; // per request: a physical page from the free list
AIR_CONST uint kVsmModeArgs = 4u;     // the culling's and the tile clear's dispatches
AIR_CONST uint kVsmModeDrawArgs = 5u; // the draws' dispatches from the pairs culled
AIR_CONST uint kVsmModeFinish = 6u;   // pages rendered, needed bits and last frame's cluster bits cleared
// In frames the render origin moved (docs/architecture.md §8.29), first: the pages' rendered anchors follow it.
AIR_CONST uint kVsmModeShift = 7u;

// VirtualShadowConstants::flags.
AIR_CONST uint kVsmFlagChanges = 1u; // the shadow cut was compared this frame (VirtualShadowChanges.hlsl)
// VirtualShadowConstants::mode of VirtualShadowChanges.hlsl.
AIR_CONST uint kVsmChangesCompare = 0u; // new clusters make the pages under them dirty
AIR_CONST uint kVsmChangesFill = 1u;    // the cache began again: only this frame's bits are set
AIR_CONST uint kVsmChangesMoving = 2u;  // moving instances' chunks: the pages under where each was and is dirty
AIR_CONST uint kVsmChangesPlace = 4u;   // the cache began again: where those chunks are is kept, no page is dirty
AIR_CONST uint kVsmChangesCasting = 3u; // streamed instances that began or stopped casting: the pages under them dirty

// The indirect arguments' byte offsets.
AIR_CONST uint kVsmArgsCull = 0u;
AIR_CONST uint kVsmArgsClear = 12u;
AIR_CONST uint kVsmArgsDraw = 24u;
AIR_CONST uint kVsmArgsDrawCutout = 36u;
AIR_CONST uint kVsmArgsBytes = 48u;

// A pair's caster: an index into the shadow cut, into the terrain's cut with kVsmItemTerrain, or into the chunks with
// kVsmItemChunk.
AIR_CONST uint kVsmItemChunk = 0x80000000u;
AIR_CONST uint kVsmItemTerrain = 0x40000000u;
// VirtualShadowChunk::instance: a cutout material's triangles; an instance that moves (VirtualShadowMaps::AddPasses,
// `movers`), whose chunk's box is in the mesh's space (VsmPlacedBox), and a skinned one, whose triangles move under a
// transform that stands; the scene instance.
AIR_CONST uint kVsmChunkCutout = 0x80000000u;
AIR_CONST uint kVsmChunkMoving = 0x40000000u;
AIR_CONST uint kVsmChunkSkinned = 0x20000000u;
AIR_CONST uint kVsmChunkInstance = 0x1FFFFFFFu;
AIR_CONST uint kVsmChunkTriangles = 64u;

// A level's window this frame.
struct VirtualShadowLevel
{
    int originX; // its first page, in the level's grid of pages
    int originY;
    float anchorX; // the anchor's light space position from the window's corner, metres
    float anchorY;
};

// The frame's virtual shadow maps, in upload memory (a ByteAddressBuffer read by every pass and the trace), followed
// by a VirtualShadowLevel per level (at kVsmDataBytes on: read one at a time, never indexed in registers).
struct VirtualShadowData
{
    float4 right;  // xyz: light space's x axis; w: the finest level's texel, metres
    float4 up;     // xyz: its y axis; w: depth per metre along the sun
    float4 toSun;  // xyz: towards the sun, depth grows along it; w: the anchor's depth
    float4 anchor; // xyz: where light space is measured from (the camera); w: a pixel's footprint per metre of depth
    float4 cameraForward; // xyz; w: the near plane of the camera's reversed infinite depth
    float4 cameraRight;   // xyz: right * tan(half fov) * aspect; w: log2 of texels per pixel's footprint (bias)
    float4 cameraUp;      // xyz: up * tan(half fov)
    uint levels;
    uint state; // ByteAddressBuffer (the trace's view of the state)
    uint atlas; // Texture2D<float>
    uint poolPages;
    float atlasTexelX; // 1 / the atlas's width
    float atlasTexelY;
    float sunTanRadius;
    float searchRadius; // metres: the blocker search's, sunTanRadius * RasterSettings::shadowFilterRadius
    float casterError;  // metres per metre from the camera: how far this frame's casters and receivers may lie apart
    uint searchLevel;   // the finest level whose texels make the search at most kVsmKernelTexels wide
    uint traceEdges;    // RasterSettings::traceShadowEdges
    uint budget;        // the render list's room
    uint tableOffset;   // byte offsets in the state
    uint physicalOffset;
    uint freeOffset;
    uint neededOffset;
    uint requestsOffset;
    uint renderOffset;
    uint bloomOffset;     // this frame's cluster bits
    uint bloomPrevOffset; // last frame's
    uint bloomMask;       // bits - 1 (a power of two)
    float cutTolerance;   // RasterSettings::virtualShadowCutTolerance
    uint frame;           // the cache's frames that ran the passes: the pages' last use (VsmUpdate)
    uint pad1;
};
AIR_CONST uint kVsmDataBytes = 208u; // sizeof(VirtualShadowData)

// A physical page.
struct VirtualShadowPhysical
{
    uint owner;    // the page table entry it holds; kVsmNoOwner: free
    uint lastUsed; // the frame it was last needed in
    uint pad0;
    uint pad1;
    float4 rendered; // when it was rendered: xyz the anchor (the camera), w VirtualShadowData::casterError (its
                     // casters' level of detail; the lookup reads both in one load)
};

// Up to kVsmChunkTriangles triangles of a mesh instance, the unit its casters are culled by.
struct VirtualShadowChunk
{
    float3
        centre; // world box (the mesh's, of an instance that moves; a skinned one's: x is VirtualShadowPlace's index)
    uint instance;  // scene instance | kVsmChunkCutout | kVsmChunkMoving | kVsmChunkSkinned
    float3 extent;  // half its size
    uint triangles; // first triangle << 7 | count
};

// Where something that moves is: the sphere around it (radius 0: it is not there), and a number that differs with every
// turn and pose. Of the skinned instances the sphere (their own coordinates) and the pose's number, after the frame's
// levels (at kVsmPosesOffset on, GpuScene::posedInstances); of every chunk that moves, in a buffer kept from frame to
// frame, the world's, as the pages show it.
struct VirtualShadowPlace
{
    float3 centre;
    float radius;
    uint turn;
    uint pad0;
    uint pad1;
    uint pad2;
};
AIR_CONST uint kVsmPosesOffset = kVsmDataBytes + kVsmMaxLevels * 16u; // from the frame's data

AIR_INLINE uint VsmHash(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// VirtualShadowPlace::turn of an instance's transform (its rows, without the translation) and pose.
AIR_INLINE uint VsmTurn(float4 row0, float4 row1, float4 row2, uint pose)
{
    uint h = VsmHash(pose + 1u);
    h = VsmHash(h ^ asuint(row0.x)) + asuint(row0.y);
    h = VsmHash(h ^ asuint(row0.z)) + asuint(row1.x);
    h = VsmHash(h ^ asuint(row1.y)) + asuint(row1.z);
    h = VsmHash(h ^ asuint(row2.x)) + asuint(row2.y);
    return VsmHash(h ^ asuint(row2.z));
}

// A caster that lies this near to where its pages show it stands there: positions are floats, relative to a render
// origin that moves. Metres.
AIR_CONST float kVsmStands = 5e-4f;

AIR_INLINE bool VsmStands(VirtualShadowPlace shown, VirtualShadowPlace now)
{
    return shown.turn == now.turn && abs(shown.centre.x - now.centre.x) <= kVsmStands &&
           abs(shown.centre.y - now.centre.y) <= kVsmStands && abs(shown.centre.z - now.centre.z) <= kVsmStands &&
           (shown.radius > 0.0f) == (now.radius > 0.0f);
}

// The world box around a mesh's box (centre, half its size) under an instance's transform (its rows).
AIR_INLINE void VsmPlacedBox(float4 row0, float4 row1, float4 row2, AIR_INOUT(float3) centre, AIR_INOUT(float3) extent)
{
    float4 c = float4(centre, 1.0f);
    float3 e = extent;
    centre = float3(dot(row0, c), dot(row1, c), dot(row2, c));
    extent = float3(abs(row0.x) * e.x + abs(row0.y) * e.y + abs(row0.z) * e.z,
                    abs(row1.x) * e.x + abs(row1.y) * e.y + abs(row1.z) * e.z,
                    abs(row2.x) * e.x + abs(row2.y) * e.y + abs(row2.z) * e.z);
}

// Push constants of every virtual shadow pass.
struct VirtualShadowConstants
{
    uint data; // ByteAddressBuffer: VirtualShadowData at dataOffset
    uint dataOffset;
    uint state; // RWByteAddressBuffer (ByteAddressBuffer in the raster pass)
    uint pairs; // RWStructuredBuffer<uint2>: (caster, table entry); the cutout ones from the end down
    uint args;  // RWByteAddressBuffer: kVsmArgs*
    uint mode;  // VirtualShadowPages.hlsl: kVsmMode*
    uint flags; // kVsmFlag*
    uint depth; // Texture2D<float>: the visibility depth (VirtualShadowMark.hlsl)
    uint width;
    uint height;
    uint list;      // StructuredBuffer<uint2>: the shadow cut, (scene instance, slot); kInvalidIndex: no clusters
    uint listCount; // StructuredBuffer<uint>: [0]
    uint listCapacity;
    uint instances; // StructuredBuffer<InstanceData>
    uint slots;     // StructuredBuffer<ClusterSlotData>
    uint groups;    // StructuredBuffer<ClusterGroupData>
    uint chunks;    // StructuredBuffer<VirtualShadowChunk>
    uint chunkCount;
    uint materials;    // StructuredBuffer<MaterialData>: the cutout test
    uint textureSets;  // StructuredBuffer<TextureSetData>
    uint pairCapacity; // the opaque pairs from the start, the cutout ones from the end down: full where they meet
    // StructuredBuffer<float4>: kVsmChangesCasting's boxes (min, max; slots::kClusterCasterChanges); kVsmChangesMoving
    // and kVsmChangesPlace: RWStructuredBuffer<VirtualShadowPlace>, a chunk's each
    uint casting;
    uint bounds;       // StructuredBuffer<float4>: per slot its cluster's sphere (slots::kClusterSlotSpheres)
    uint slotCapacity; // its elements
    float3 shift;      // kVsmModeShift, kVsmChangesMoving: the old render origin less the new (what the GPU's positions
                       // moved by)
    uint castingCount; // casting's boxes
    // The terrain's cut (slots::kTerrainDrawList, the camera's: (scene instance, slot); its slots' spheres, words and
    // vertices through the instance, TerrainAccess.hlsli); kInvalidIndex: no terrain.
    uint terrain;         // StructuredBuffer<uint2>
    uint terrainCount;    // StructuredBuffer<uint>: [0]
    uint terrainCapacity; // its elements
    // VirtualShadowMark.hlsl: Texture2D<uint4>, only the pixels where it is not 0 mark pages (the raster grass's
    // records); kInvalidIndex: all that show a surface.
    uint receivers;
};

#ifdef __cplusplus
static_assert(sizeof(VirtualShadowLevel) == 16);
static_assert(sizeof(VirtualShadowData) == kVsmDataBytes);
static_assert(sizeof(VirtualShadowPhysical) == 32);
static_assert(sizeof(VirtualShadowChunk) == 32);
static_assert(sizeof(VirtualShadowPlace) == 32);
static_assert(sizeof(VirtualShadowConstants) == 128);
} // namespace air::pt::gpu
#endif

#endif
