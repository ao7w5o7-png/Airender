// The raster grass's own structures (docs/architecture.md §8.31): the frame's data that all of its passes read, its
// maps and their push constants. What the passes after the grass need is in GrassShared.h. Shared by C++ and HLSL.
#ifndef AIR_PT_GRASS_FRAME_SHARED_H
#define AIR_PT_GRASS_FRAME_SHARED_H

#include "air/renderer/shader/GrassShared.h"
#include "air/renderer/shader/PlantSwayShared.h"
#include "air/renderer/shader/WindShared.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using air::gpu::WindData;
#endif

// The blades stand in patches of kGrassPatchSize * 2^level metres. Every level is drawn around the camera over the ones
// coarser than it, out to twice its share of the full distance (kGrassFacingReach times that): a blade belongs to one
// level for good, so nothing is exchanged as the camera moves, blades only grow in and fade.
AIR_CONST float kGrassPatchSize = 0.5f;
AIR_CONST uint kGrassMaxLevels = 8u;
// Seen from above, a level's blades stand up to so many times as far out.
AIR_CONST float kGrassFacingReach = 3.0f;
AIR_CONST uint kGrassMaxBlades = 511u;    // in a patch
AIR_CONST uint kGrassMaxSegments = 5u;    // of a blade
AIR_CONST uint kGrassMaxVertices = 252u;  // a mesh shader group's (blades of 2 segments + 1 vertices, 4 a plant's quad)
AIR_CONST uint kGrassMaxTriangles = 196u; // (blades of 2 segments - 1 triangles)
AIR_CONST uint kGrassMaxGroups = 131072u; // mesh shader groups a frame, at most, of blades and of plants each
AIR_CONST uint kGrassGroupsX = 32768u;    // a row of them (DispatchMesh's x)

// The maps around the camera, addressed by world texel modulo their size (they scroll without copies).
AIR_CONST uint kGrassMapSize = 512u;    // the ground's: texels along a side of each level
AIR_CONST uint kGrassMapLevels = 5u;    // level l's texels are 2^l times level 0's
AIR_CONST float kGrassMapTexel = 0.2f;  // metres, level 0's
AIR_CONST float kGrassMostHeads = 0.5f; // square metres of what stands above the sward per one of ground, at most

// GrassMapConstants::mode.
AIR_CONST uint kGrassMapGround = 0u;
AIR_CONST uint kGrassMapTrample = 1u;
AIR_CONST uint kGrassMapWind = 2u;
AIR_CONST uint kGrassMapAll = 1u; // GrassMapConstants::flags: every texel is new

// GrassCullConstants::mode.
AIR_CONST uint kGrassCullBlades = 0u;
AIR_CONST uint kGrassCullPlants = 1u;
AIR_CONST uint kGrassCullArgs = 2u; // the mesh dispatches' arguments from the counts
// The arguments' buffer: the groups' counts (blades', plants'), then a dispatch's x, y, z each.
AIR_CONST uint kGrassArgsBlades = 16u;
AIR_CONST uint kGrassArgsPlants = 32u;
AIR_CONST uint kGrassArgsBytes = 48u;

// The frame's grass, for its own passes (upload memory, read in place).
struct GrassFrame
{
    float4 clip[4];   // world -> clip (the visibility buffer's, with its jitter)
    float3 eye;       // where the levels of detail are measured from
    float pixelAngle; // radians a pixel of the frame covers at its middle
    float3 forward;   // the camera's
    float nearPlane;  // metres: a pixel's depth is nearPlane / its view depth
    float3 sun;       // towards it; no sun: straight up
    uint flags;

    // The sward.
    float density;      // blades per square metre where the ground's density is 1
    float height;       // metres: the mean blade's
    float width;        // metres: the mean blade's at its base
    float radius;       // metres from the camera: no blades beyond
    float fullDistance; // metres: all blades within; beyond, fewer and wider ones
    float sink;         // metres the roots stand below the ground maps' surface (they interpolate the ground)
    float translucency; // the sun's light through a blade (Surface::translucency)
    float stiffness;    // metres of tip per metre of blade per m/s of wind
    float3 fresh;       // the leaves' albedo
    float groundTint;   // how far that takes the hue of the ground below (1: all of it)
    float3 dry;         // the dry ones'
    float dryness;      // their share, over the sward's patches
    float tussock;      // how far the blades gather in tussocks (0: evenly)
    float variety;      // how far height, colour and dryness wander over the patches (1: as steppe does)
    uint levels;        // of blades' patches
    float leafArea;     // square metres of leaf per square metre of ground where its density is 1 (one side of them)

    // The render origin's whole metres (renderer::GpuScene::origin, floored): what the patches' and the noises'
    // lattices add to be the world's, so that the plants stay as they are where the origin moves (§8.29).
    int originX;
    int originZ;
    // The maps (kInvalidIndex: none) and the first world texel of each level's window this frame.
    uint groundHeight; // Texture2DArray<float2>: height (metres), how tall the sward grows (1: as the mean)
    uint groundCover;  // Texture2DArray<float4>: normal x, z * 0.5 + 0.5, density, the sun's share past the shrubs
    uint groundColor;  // Texture2DArray<float4>: the fresh leaves' albedo (square roots), the share of dry ones
    // Texture2DArray<float4>: what stands above the sward, the plants' heads and flowers: its albedo and its area per
    // square metre of ground over kGrassMostHeads (square roots).
    uint groundHeads;
    uint trampleMap; // Texture2D<float4>: xy where the plants are pressed to (length 0 - 1), zw the frame before
    uint windMap;    // Texture2DArray<float4>: xy the wind the plants feel (m/s along x, z), zw the frame before
    float contact;   // GrassData::contact
    int trampleWindow[2];
    int groundWindow[2 * 5]; // kGrassMapLevels
    int windWindow[2 * 5];   // kGrassWindLevels
    int previousGroundWindow[2 * 5];
    int groundPhase[2 * 5]; // a level's storage texel: its world texel plus this, modulo kGrassMapSize (GrassMapAt)
    int previousTrampleWindow[2];

    // The depth pyramid of what was drawn before the grass (PrimaryRaster), kInvalidIndex: none.
    uint hzb; // Texture2D<float>
    uint hzbWidth;
    uint hzbHeight;
    uint hzbMips;

    // The plants (GrassPlantShared.h): ByteAddressBuffers.
    uint plantLayers; // how many
    uint plantCells;  // of all layers' windows
    uint plants;      // the layers (GrassPlantLayer), then their templates (GrassPlantTemplate)
    uint plantsOffset;
    uint plantQuads; // GrassPlantQuad
    uint templatesOffset;
    float headsFull;     // metres from the camera: every plant that reaches above the sward stands within,
    float headsThinning; // beyond, their share falls by this power of the distance,
    float headsRadius;   // to none here, where the camera looks down at the ground (GrassPlantsReach)

    // Per material its grass density (renderer::Material::grass) as float.
    uint grassTable;
    uint grassTableOffset;
    uint materialCount;
    float time;         // seconds, wrapping at kGrassTimeWrap
    float previousTime; // the frame before's (may lie before 0)
    float timeStep;

    // The gust fronts' lattices (GrassMaps.hlsl): what the coordinates over an octave's size add, whole cells and the
    // rest, this frame and the frame before.
    int gustCells[2 * 2];
    float gustOffset[2 * 2];
    int previousGustCells[2 * 2];
    float previousGustOffset[2 * 2];
    float4 previousPhases[4]; // the wind's phases the frame before (motion vectors): its eddies' 12, then gusts' 4
    float headsHeight;        // metres: how tall the plants that reach above the sward stand, their mean
    float arch;               // how far the blades bend over by themselves (GroundCover::arch)
    float gloss;              // of the leaves' skins (GroundCover::gloss)
    float gaps;               // how far the sward opens between its clumps (GroundCover::gaps)
    WindData wind;
};

// Metres of the gust fronts' octaves (powers of two: they divide the render origin's steps).
AIR_CONST float kGrassGustSize0 = 16.0f;
AIR_CONST float kGrassGustSize1 = 4.0f;

// GrassFrame::flags.
AIR_CONST uint kGrassHasSun = 1u;
AIR_CONST uint kGrassTrodden = 2u; // something pressed plants down lately: the trample map is not empty

// GrassMaps.hlsl.
struct GrassMapConstants
{
    uint grass; // ByteAddressBuffer: GrassFrame at grassOffset
    uint grassOffset;
    uint mode; // kGrassMap*
    uint flags;
    uint tlas;
    uint instances;   // StructuredBuffer<InstanceData>
    uint materials;   // StructuredBuffer<MaterialData>
    uint textureSets; // StructuredBuffer<TextureSetData>
    uint output0;     // kGrassMapGround: RWTexture2DArray<float2>; the others their map
    uint output1;     // kGrassMapGround: RWTexture2DArray<float4>, the cover
    uint output2;     // the colour
    uint output3;     // and the heads
    uint colliders;   // kGrassMapTrample: StructuredBuffer<Collider> (DynamicsShared.h), kInvalidIndex: none
    uint colliderCount;
    uint pressers; // ByteAddressBuffer: Collider, at pressersOffset
    uint pressersOffset;
    uint presserCount;
    uint settled; // kGrassMapTrample: RWTexture2D<float>, how far the plants stay down
    uint level;   // kGrassMapGround: the level traced
    uint refresh; // of its rows of 8 x 8 texels one in so many is traced again this frame (the ground's levels of
    uint row;     // detail change under it, what grows on it, the sun): row `row` of them
    float top;    // the rays' start height
    float sea;    // the sea's mean level where the TLAS leaves it out (slots::kSeaLevel), else far below everything
};

// GrassCull.hlsl: patches and cells around the camera into mesh shader groups (a record each), then their dispatches.
struct GrassCullConstants
{
    uint grass;
    uint grassOffset;
    uint mode;    // kGrassCull*
    uint records; // RWStructuredBuffer<uint2> of the blades' groups, or RWStructuredBuffer<uint4> of the plants'
    uint args;    // RWByteAddressBuffer: kGrassArgs*
    uint patches; // kGrassCullBlades: along a side of each level's window
    uint pad0;
    uint pad1;
};

// GrassBlades.hlsl and GrassPlants.hlsl: a group into the visibility buffer.
struct GrassDrawConstants
{
    uint grass;
    uint grassOffset;
    uint records; // GrassCullConstants::records
    uint args;    // ByteAddressBuffer
};

// GrassSurfaces.hlsl: what the pixels show of the grass, and of the ground under it, into their records.
struct GrassSurfaceConstants
{
    uint grass;
    uint grassOffset;
    uint frameData; // StructuredBuffer<FrameData>
    uint frameSlot;
    uint visibility; // Texture2D<uint2>
    uint depth;      // Texture2D<float>
    uint records;    // RWTexture2D<uint4>
    uint instances;  // StructuredBuffer<InstanceData>
};

// Grass.Light (GrassLight.hlsl).
struct GrassLightConstants
{
    uint grass;
    uint grassOffset;
    uint frameData; // StructuredBuffer<FrameData>
    uint frameSlot;
    uint depth;   // Texture2D<float>: the visibility buffer's
    uint records; // Texture2D<uint4>
    uint light;   // RWTexture2D<float>: the sun's share
    // The virtual shadow maps' data (VirtualShadowMaps::Output); kInvalidIndex: no sun.
    uint sunShadows;
    uint sunShadowOffset;
};

#ifdef __cplusplus
static_assert(sizeof(GrassFrame) == 624 + sizeof(WindData));
static_assert(sizeof(GrassMapConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(GrassCullConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(GrassDrawConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(GrassSurfaceConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::pt::gpu
#endif

#endif
