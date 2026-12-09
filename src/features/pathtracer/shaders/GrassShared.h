// The raster grass (docs/architecture.md §8.31, pathtracer.grass): blades made every frame around the camera by mesh
// shaders into the rasterized first surface's visibility buffer, never stored and never in the TLAS (rays see the
// ground under them). The trace kernel and the ReSTIR passes make a hit blade's triangle again from its ids
// (GrassBlade.hlsli). Shared by C++ and HLSL.
#ifndef AIR_PT_GRASS_SHARED_H
#define AIR_PT_GRASS_SHARED_H

#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/WindShared.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
using air::gpu::WindData;
#endif

// A blade's ids in the visibility buffer (RG32_UINT): x = kGrassHitBit | its patch's x (16 bits, wrapping) | its
// level of detail << 16; y = its patch's z (16 bits) | the blade in the patch << 16 | the triangle in the blade << 24.
// A scene instance's x (instance + 1) never reaches the bit. HitInfo::instance and primitive keep x and y as they are.
AIR_CONST uint kGrassHitBit = 0x80000000u;
AIR_CONST float kGrassPatchSize = 0.5f;   // metres: the cells blades are scattered over
AIR_CONST uint kGrassMaxBlades = 255u;    // in a patch
AIR_CONST uint kGrassLevels = 4u;         // of detail: blades of 4, 3, 2 and 1 segments
AIR_CONST uint kGrassMaxVertices = 252u;  // a mesh shader group's (28 blades of 9 vertices)
AIR_CONST uint kGrassMaxTriangles = 196u; // (28 blades of 7 triangles)
AIR_CONST uint kGrassMaxGroups = 262144u; // mesh shader groups a frame, at most
AIR_CONST uint kGrassGroupsX = 32768u;    // a row of them (DispatchMesh's x)
// The maps around the camera, addressed by world texel modulo their size (they scroll without copies).
AIR_CONST uint kGrassMapSize = 512u;   // the ground's: texels along a side
AIR_CONST float kGrassMapTexel = 0.2f; // metres
AIR_CONST uint kTrampleMapSize = 256u; // what pressed the blades down
AIR_CONST float kTrampleMapTexel = 0.125f;
AIR_CONST uint kGrassMapAll = 1u;   // GrassMapConstants::flags: trace every texel of the ground map again
AIR_CONST uint kGrassCullArgs = 1u; // GrassCullConstants::mode: the mesh dispatch's arguments from the count

// The frame's grass (FrameData::grass), read by the passes that make blades and by those that load a blade's hit.
struct GrassData
{
    uint enabled;      // 0: no blades this frame
    uint groundMap;    // Texture2D<float4>: height, normal x, normal z, density (0: no grass; no ground either)
    uint groundColor;  // Texture2D<float4>: the albedo of the ground under the grass, linear
    uint trampleMap;   // Texture2D<float4>: xy where the blades are pressed to, horizontal (length 0 - 1)
    int groundOriginX; // the ground map's first world texel this frame (floor(x / kGrassMapTexel), z likewise)
    int groundOriginZ;
    int trampleOriginX; // the trample map's
    int trampleOriginZ;
    float density;      // blades per square metre where the ground's density is 1
    float height;       // metres: the mean blade's
    float width;        // metres: the mean blade's at its base
    float radius;       // metres from the camera: none beyond
    float fullDistance; // metres: all blades within; beyond, fewer and wider ones (as many square metres of blade)
    float sink;         // metres the roots stand below the ground map's surface (it interpolates the ground)
    float translucency; // the sun's light through a blade (Surface::translucency)
    float stiffness;    // metres of tip per metre of blade per m/s of wind
    // The render origin's whole metres (renderer::GpuScene::origin, floored): what the patches' and the noises'
    // lattices add to be the world's, so that the blades stay as they are where the origin moves (§8.29).
    int originX;
    int originZ;
    uint pad0;
    uint pad1;
    float4 camera;            // xyz: where the levels of detail are measured from
    float4 previousPhases[4]; // the wind's phases the frame before (motion vectors): its eddies' 12, then gusts' 4
    WindData wind;
};

// GrassMaps.hlsl: the ground map traced around the camera (straight down) and the trample map stepped.
struct GrassMapConstants
{
    uint frameData; // StructuredBuffer<FrameData>
    uint frameSlot;
    uint tlas;
    uint instances;   // StructuredBuffer<InstanceData>
    uint materials;   // StructuredBuffer<MaterialData>
    uint textureSets; // StructuredBuffer<TextureSetData>
    uint grassTable;  // ByteAddressBuffer: per material its grass density (renderer::Material::grass) as float
    uint grassTableOffset;
    uint materialCount;
    uint groundMap;   // RWTexture2D<float4>
    uint groundColor; // RWTexture2D<float4>
    uint trampleMap;  // RWTexture2D<float4>
    uint colliders;   // StructuredBuffer<Collider> (DynamicsShared.h), kInvalidIndex: none
    uint colliderCount;
    uint flags; // kGrassMapAll
    float timeStep;
    int previousGroundOriginX; // the maps' origins the frame before (texels that changed their world texel are new)
    int previousGroundOriginZ;
    int previousTrampleOriginX;
    int previousTrampleOriginZ;
    float top; // the rays' start height
    uint mode; // 0: the ground map, 1: the trample map
    uint pad0;
    uint pad1;
};

// GrassCull.hlsl: the patches around the camera into mesh shader groups (a record each), then their dispatch.
struct GrassCullConstants
{
    uint frameData;
    uint frameSlot;
    // RWStructuredBuffer<uint2>: per group its patch (x, z: 16 bits each) and blades (first, count, level).
    uint records;
    uint args;      // RWByteAddressBuffer: [0] the group count, [16..28) the dispatch's x, y, z
    float4 clip[4]; // world -> clip (the visibility buffer's, with its jitter)
    uint mode;      // 0: cull, kGrassCullArgs: the dispatch
    uint patches;   // along a side of the window of patches around the camera
    int firstPatchX;
    int firstPatchZ;
};

// GrassBlades.hlsl: a group's blades into the visibility buffer.
struct GrassDrawConstants
{
    float4 clip[4];
    uint frameData;
    uint frameSlot;
    uint records; // StructuredBuffer<uint2>
    uint args;    // ByteAddressBuffer: [0] the group count
};

#ifdef __cplusplus
static_assert(sizeof(GrassData) == 160 + sizeof(WindData));
static_assert(sizeof(GrassMapConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(GrassCullConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(GrassDrawConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::pt::gpu
#endif

#endif
