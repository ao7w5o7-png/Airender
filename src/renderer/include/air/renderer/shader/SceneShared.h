// GPU scene layout shared by C++ and HLSL (see HlslCompat.h). Every struct here is the element of
// a StructuredBuffer, so float3 + scalar packs tightly into 16 bytes on both sides.
//
// Units: lengths in metres, emitted radiance in nits (cd/m^2, the luminance of `emission`).
#ifndef AIR_RENDERER_SCENE_SHARED_H
#define AIR_RENDERER_SCENE_SHARED_H

#include "air/renderer/shader/ClusterShared.h"
#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kInvalidIndex = 0xFFFFFFFFu;

struct Vertex
{
    float3 position; // object space
    float u;
    float3 normal; // object space, normalized
    float v;
};

struct MaterialData
{
    float3 baseColor; // linear albedo (dielectric) or F0 (metal)
    float roughness;  // perceptual
    float3 emission;  // emitted radiance, nits
    float metallic;
    // Its textures (TextureSetData; kInvalidIndex: none), which scale baseColor, roughness and metallic
    // and bend the shading normal, at the mesh's texture coordinates times uvScale.
    uint textureSet;
    float uvScale;
    // A clear coat (1) of this interface roughness over a layer that lets coatColor through.
    uint coat;
    float coatRoughness;
    float3 coatColor;
    // > 0: a cutout, a hole where the colour texture's alpha is below it (Cutout.hlsli).
    float alphaCutoff;
    // Metallic flakes under the coat (car paint): their share, the roughness their normals spread by,
    // their colour (a metal's F0).
    float flakes;
    float flakeRoughness;
    float3 flakeColor;
    // Subsurface scattering (Subsurface.hlsli): how far light spreads under the surface, per channel,
    // metres (0: none; baseColor is then the colour the material reflects in all), and the anisotropy
    // of its scattering inside. Dielectric only.
    float3 subsurfaceRadius;
    float subsurfaceAnisotropy;
    // 1: a mirror (renderer::Material::mirror) whose reflection a feature after the denoiser draws when one
    // consumes slots::kMirrorSurfaces.
    uint mirror;
    // A back face's texture coordinates move this far along u (renderer::Material::undersideOffset).
    float undersideOffset;
    // The share of the light a thin leaf lets through from behind (renderer::Material::translucency).
    float translucency;
    // A water surface (renderer::Material::water, docs/architecture.md §8.37) where waterIor > 0 (its index relative
    // to the air above; 0: not water): a rough dielectric interface of roughness over the water behind its front face,
    // which absorbs and scatters by these coefficients (1/m) with Henyey-Greenstein's g, under foam of this coverage
    // and colour (the colour texture's alpha and rgb scale them). baseColor is the colour kernels without water draw
    // it with.
    float waterIor;
    float3 waterAbsorption;
    float waterAnisotropy;
    float3 waterScattering;
    float foam;
    float3 foamColor;
    // The ripples' root mean square slope (renderer::Material::ripples, Ripples.hlsli); 0: none.
    float ripples;
    // Plant cards (renderer::Material::plantCards, ForestShared.h): the ByteAddressBuffer of the records of its card
    // triangles (kInvalidIndex: none).
    uint plantCards;
    // The share of the dielectric's specular reflection left out (1 - renderer::Material::specular; 0: kept whole).
    float specularCut;
    // The currents of running water (renderer::Material::flow, FlowShared.h): the ByteAddressBuffer of its flow map
    // (kInvalidIndex: still water).
    uint flow;
};

// A material's textures (renderer::MaterialTextures): bindless Texture2D<float4> indices on the GPU,
// indices into the CPU renderers' tables there.
struct TextureSetData
{
    uint color;   // RGBA8 sRGB: the base colour, with its mip levels
    uint surface; // RGBA8: the tangent-space normal's x and y (0.5 = 0, z follows), roughness, metallic; mips
    // Keep the stride and spread offset of existing shader packs. Both slots hold kInvalidIndex.
    uint reserved0;
    uint reserved1;
    // Texture2D<float> (R8): how far the normals within a texel of each mip level spread (MaterialTextureMips),
    // for filtering over a pixel's footprint.
    uint spread;
};

// InstanceData::flags besides kInstanceClustered (ClusterShared.h).
// Its transform changes from frame to frame (a leaf the wind blows, a ball, Leaves.h): previousToWorld is the
// last frame's, for motion vectors.
AIR_CONST uint kInstanceMoving = 2u;
// Not there this frame (a body not launched yet): its TLAS instance has mask 0, raster views skip it.
AIR_CONST uint kInstanceHidden = 4u;
// A clustered plant that gives way to the wind as the camera's raster draws it (renderer::PlantSway): previousToWorld0
// holds its foot from the instance's origin and its height, previousToWorld1.x its give. Rays keep it at rest.
AIR_CONST uint kInstanceSways = 64u;

// TLAS instance masks. The renderers' rays trace 0xFF; the dynamics' (kRayMaskStatic, Dynamics.h) only what holds
// their bodies up, and a rasterized first surface's shadow rays against what moves (kInstanceMaskMovers) only that.
AIR_CONST uint kInstanceMaskStatic = 0x01u;
// What a simulation or the program moves: the dynamics' balls, movers, the particles' leaves and other bodies.
AIR_CONST uint kInstanceMaskLoose = 0x02u;
// Panes of glass (renderer::IsLayerPane), each a single interface for both its faces: masks of their own let the hybrid
// frame draw the scene behind them and look for them along the view and the sun's rays. Those that stand still and
// those that move wear different ones: what flies about meets a window, but none of the splinters of a broken one.
AIR_CONST uint kInstanceMaskStillPane = 0x04u;
AIR_CONST uint kInstanceMaskLoosePane = 0x20u;
AIR_CONST uint kInstanceMaskPane = kInstanceMaskStillPane | kInstanceMaskLoosePane; // for rays: either
// Static and cut out all over (Material::IsCutout: grass, ferns, foliage): leaves settle through it to the ground, and
// the clustered geometry's detail grid leaves it out (its blades hardly simplify).
AIR_CONST uint kInstanceMaskFoliage = 0x08u;
// A water surface (Material::water, docs/architecture.md §8.37), the sea's among them (§8.36): found alone by the rays
// that look for water (the water the camera is in, WaterScene.hlsli); rays that must pass through water leave it out
// (0xFF & ~kInstanceMaskWater), so a water surface carries no other bit. Still water holds the dynamics' bodies up
// (leaves float on a pond), the sea does not: they float on its own surface (DynamicsFrame::sea), their rays going on
// past its instance (kInstanceOcean, DynamicsTrace). The grass maps see water. The hybrid's own frames leave the sea
// out of the TLAS (slots::kSeaRays).
AIR_CONST uint kInstanceMaskWater = 0x10u;
// A clustered plant that sways (kInstanceSways: trees, shrubs, reeds): it holds up what falls on it as other static
// things do, but it is no ground, and the grass maps' rays straight down pass it by without a look at its leaves.
AIR_CONST uint kInstanceMaskSways = 0x40u;
// What a rasterized first surface traces the sun against where its shadow maps light it: what the maps leave out, the
// dynamics' bodies and the sea, whose waves move every frame (never drawn into cached shadow pages). Still water is
// static and in the maps as well: the ray meets nothing new there.
AIR_CONST uint kInstanceMaskMovers = kInstanceMaskLoose | kInstanceMaskWater;
AIR_CONST uint kRayMaskStatic = kInstanceMaskStatic | kInstanceMaskStillPane | kInstanceMaskWater | kInstanceMaskSways;

// One TLAS instance. InstanceID() indexes this array.
struct InstanceData
{
    // A mesh: bindless StructuredBuffer<Vertex> and StructuredBuffer<uint>. A clustered mesh (flags &
    // kInstanceClustered, ClusterShared.h): its triangles come from the hit's cluster slot (HitInfo::primitive
    // >> kClusterTriangleBits), vertexBuffer is then the StructuredBuffer<ClusterSlotData> of the slots and
    // indexBuffer the ByteAddressBuffer of the geometry pool.
    uint vertexBuffer;
    uint indexBuffer;
    uint materialIndex; // a clustered mesh's come from its clusters
    uint flags; // kInstanceClustered, kInstanceMoving, kInstanceHidden (the light-list offset changes with materials:
                // GpuScene::instanceLights)
    // Row-major 3x4 object-to-world transform and the 3x3 inverse transpose for normals.
    float4 objectToWorld0;
    float4 objectToWorld1;
    float4 objectToWorld2;
    float4 normalToWorld0;
    float4 normalToWorld1;
    float4 normalToWorld2;
    // The object-to-world transform of the frame before (rows): where a moving instance's points were. The same
    // as objectToWorld for the others.
    float4 previousToWorld0;
    float4 previousToWorld1;
    float4 previousToWorld2;
};

// Where a point of a moving instance (kInstanceMoving) at `world` was in the frame before: back to object space
// through the inverse of objectToWorld (whose columns are normalToWorld's rows), out through previousToWorld.
AIR_INLINE float3 InstancePreviousPosition(InstanceData d, float3 world)
{
    float3 v = world - float3(d.objectToWorld0.w, d.objectToWorld1.w, d.objectToWorld2.w);
    float3 local = float3(d.normalToWorld0.x, d.normalToWorld0.y, d.normalToWorld0.z) * v.x +
                   float3(d.normalToWorld1.x, d.normalToWorld1.y, d.normalToWorld1.z) * v.y +
                   float3(d.normalToWorld2.x, d.normalToWorld2.y, d.normalToWorld2.z) * v.z;
    float4 p = float4(local, 1.0f);
    return float3(dot(d.previousToWorld0, p), dot(d.previousToWorld1, p), dot(d.previousToWorld2, p));
}

// An emissive triangle in world space. Next event estimation chooses one of two ways:
//   * by power alone: the list doubles as a Walker/Vose alias table, so choosing is O(1): draw
//     entry i uniformly, keep it if a second uniform is below aliasThreshold, else take `alias`;
//   * by the light tree (LightTreeNode), which also weighs distance and orientation from the
//     shading point. treeTrail is the path from the root to the light's leaf (bit d set: the second
//     child at depth d), to recompute the probability the tree gives the light (for MIS).
struct LightTriangle
{
    float3 p0;
    float area;
    float3 e1;         // p1 - p0; the emitting side is cross(e1, e2)
    float probability; // of being chosen by power
    float3 e2;         // p2 - p0
    float aliasThreshold;
    float3 radiance;
    uint alias;
    uint treeTrailLow;  // trail bits 0-31
    uint treeTrailHigh; // trail bits 32-63
    uint treeDepth;     // depth of its leaf; kInvalidIndex: not in the tree (no power)
    uint group;         // its LightGroup (the emissive instance it belongs to)
};

// The triangles of one emissive instance seen as one light, consecutive entries of the light list:
// what lights volumes in real time (docs/architecture.md §8.13), which takes a few of these at each
// step of a march rather than a sample among all the triangles.
struct LightGroup
{
    float3 centre; // area-weighted centroid of its triangles
    float area;    // their total area
    float3 radiance;
    uint firstLight;   // its triangles in the light list
    float3 normalArea; // sum of area x emitting normal: its length is the area for a flat emitter, 0 for a closed one
    uint lightCount;
    float radius; // of the sphere around its triangles centred on `centre`
    float power;  // luminance x area x pi (one-sided Lambertian emitters)
    uint instance;
    uint pad0;
};

// A node of the light tree (renderer::BuildLightTree) over the emissive triangles: it bounds the
// emitters below it in space (a box), in emission direction (normals within cosThetaO of `axis`,
// each emitting within cosThetaE of its normal) and in power. Sampling walks down from the root and
// picks each child with probability proportional to its importance at the shading point (power x
// orientation bound / distance^2; Conty Estevez and Kulla 2018). Internal node: the first child
// follows it, the second is at `child`. Leaf: `child` is the light.
struct LightTreeNode
{
    float3 boundsMin;
    float power; // of the emitters below, relative
    float3 boundsMax;
    float cosThetaO;
    float3 axis;
    float cosThetaE;
    uint child;
    uint isLeaf;
    uint pad0;
    uint pad1;
};

#ifdef __cplusplus
static_assert(sizeof(Vertex) == 32);
static_assert(sizeof(MaterialData) == 176);
static_assert(sizeof(TextureSetData) == 20);
static_assert(sizeof(InstanceData) == 160);
static_assert(sizeof(LightTriangle) == 80);
static_assert(sizeof(LightGroup) == 64);
static_assert(sizeof(LightTreeNode) == 64);
} // namespace air::gpu
#endif

#endif
