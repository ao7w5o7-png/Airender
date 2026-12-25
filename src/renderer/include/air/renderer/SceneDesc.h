#pragma once

// The CPU description of a scene: plain data. Meshes, physically based materials, instances, a camera, either a
// uniform environment or a physically based sky with a sun (Sky.h), and optionally clouds (Clouds.h), volumes, fog, a
// terrain, a sea, a forest and what moves. Scene (Scene.h) uploads it.
//
// Units: metres, radiance in nits (cd/m^2), camera exposure as EV100.

#include "air/renderer/Animation.h"
#include "air/renderer/Camera.h"
#include "air/renderer/Clouds.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/Fog.h"
#include "air/renderer/GroundCover.h"
#include "air/renderer/OceanSettings.h"
#include "air/renderer/Particles.h"
#include "air/renderer/Sky.h"
#include "air/renderer/Volume.h"
#include "air/renderer/shader/CoastParameters.h"
#include "air/renderer/shader/SceneShared.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace air::renderer
{

inline constexpr u32 kNoTextures = ~0u;
inline constexpr u32 kNoPlantCards = ~0u;
inline constexpr u32 kNoFlow = ~0u;

class ClusterGeometry; // ClusterGeometry.h
class Terrain;         // Terrain.h
struct FlowMap;        // FlowMap.h
struct PlantCards;     // PlantCards.h
struct Forest;         // Forest.h

struct Material
{
    std::string name;
    float3 baseColor = {0.8f, 0.8f, 0.8f};
    float roughness = 0.5f;
    float metallic = 0.0f;
    float3 emissionColor = {1.0f, 1.0f, 1.0f}; // chromaticity; rescaled so its luminance is 1
    float emissionNits = 0.0f;                 // emitted luminance
    // SceneDesc::textureSets entry (kNoTextures: none): its textures multiply baseColor, roughness and
    // metallic (set those to 1 to take the textures as they are) and bend the normal; they repeat
    // uvScale times over the mesh's texture coordinates.
    u32 textures = kNoTextures;
    float uvScale = 1.0f;
    // A clear coat over the material (docs/architecture.md §8.17): a rough dielectric interface of
    // coatRoughness over a layer that lets coatColor through at normal incidence, one way.
    bool coat = false;
    float coatRoughness = 0.05f;
    float3 coatColor = {1.0f, 1.0f, 1.0f};
    // Under a coat, metallic flakes (car paint, docs/architecture.md §8.17): this share of what the light
    // meets under the coat is a metal of flakeColor whose flakes' normals spread like a GGX surface of
    // flakeRoughness; the rest is the material itself (its pigment).
    float flakes = 0.0f;
    float flakeRoughness = 0.3f;
    float3 flakeColor = {0.9f, 0.9f, 0.9f};
    // Subsurface scattering (docs/architecture.md §8.20): light that enters the surface spreads about
    // this far beneath it before it leaves again, per channel, metres (skin: millimetres, its red
    // furthest; marble and jade: centimetres); baseColor is the colour the material reflects in all, as
    // without. 0: none, the light leaves where it entered. The anisotropy of the scattering inside is
    // Henyey-Greenstein's g (0..0.9). Dielectric materials (metallic 0) on closed meshes whose triangles
    // wind outwards.
    float3 subsurfaceRadius = {0.0f, 0.0f, 0.0f};
    float subsurfaceAnisotropy = 0.0f;
    // A cutout (leaves, chains, decals): where the colour texture's alpha is below this the surface is
    // a hole that rays pass through; 0: opaque. Its instances are non-opaque in the acceleration
    // structure, so it is fixed once the scene is uploaded (SetMaterial keeps it).
    float alphaCutoff = 0.0f;
    // Thin and cut out as made (grass, fronds; a glTF alpha mask), whether or not textures cut it out here, or loose
    // (the cards of a pile of leaves): the dynamics' bodies settle through it (IsFoliage, kInstanceMaskFoliage). Fixed
    // once uploaded, as alphaCutoff.
    bool foliage = false;
    // A mirror (docs/architecture.md §8.26): where a feature after the denoiser draws reflections (mirror,
    // consuming slots::kMirrorSurfaces), the path tracer leaves the first surface's specular lobes to it and
    // keeps the diffuse base, so the reflection is not denoised: still water, glass, polished metal. Taken as a
    // perfect mirror there whatever its roughness; ignored with a coat or subsurface scattering.
    bool mirror = false;
    // Thin leaves (docs/architecture.md §8.31): a back face reads the textures this much further along u, where the
    // other side lies (a leaf's underside beside its upper side in an atlas, cut out alike); 0: both sides the same.
    float undersideOffset = 0.0f;
    // Thin leaves and blades: the share of the light that passes through from behind, diffusely, in the base colour.
    float translucency = 0.0f;
    // The share of a dielectric's specular reflection (Fresnel's, of F0 0.04) it keeps: 1, all of it; 0, none, a matte
    // surface whose diffuse base takes the light the reflection would have taken (leaves whose waxy sheen a look leaves
    // out). Metals keep theirs whole.
    float specular = 1.0f;
    // Raster grass (raytracing.grass, docs/architecture.md §8.31) grows on it at this share of its density; 0: none.
    float grass = 0.0f;
    // Ripples (docs/architecture.md §8.37, shader/Ripples.hlsli): the small waves the scene's wind raises on still
    // water, the root mean square of their slopes (0: none; a pond's in a breeze some 0.03 - 0.06). They bend the
    // shading normal of the surface's level parts, move with the wind's heading, grow with its speed and gather in its
    // gusts; the path tracer's clock moves them in real time (accumulating, they hold still).
    float ripples = 0.0f;
    // Water (docs/architecture.md §8.37; renderer/Water.h makes them): a rough dielectric interface of roughness and
    // relative index waterIor over the water behind the surface's front face, which absorbs and scatters per channel
    // by these coefficients (1/m) with Henyey-Greenstein's anisotropy, under foam of this coverage and colour (a
    // texture set's normal map ripples the surface, its colour's alpha scales the foam's coverage and its rgb the
    // foam's colour). A water body is its surface, the triangles winding towards the air: a closed mesh, or a sheet
    // over its bed spanning the water (a ray inside meets it before anything above). baseColor is the colour the
    // kernels without water draw it with; metallic, coats, subsurface scattering, cutouts and mirrors do not apply.
    bool water = false;
    float waterIor = 1.33f;
    float3 waterAbsorption = {0.0f, 0.0f, 0.0f};
    float3 waterScattering = {0.0f, 0.0f, 0.0f};
    float waterAnisotropy = 0.0f;
    float foam = 0.0f;
    float3 foamColor = {0.9f, 0.9f, 0.9f};
    // Plant cards (PlantCards.h, docs/architecture.md §8.42): the SceneDesc::plantCards entry whose records shade this
    // material's card triangles, those of its meshes whose vertices carry gpu::kPlantCardMarker in v and their card
    // triangle in u (kNoPlantCards: none). Their opacity micromaps cut them out (where the device has them), so it is
    // fixed once uploaded, as alphaCutoff.
    u32 plantCards = kNoPlantCards;
    // Running water (docs/architecture.md §8.43): the SceneDesc::flows entry whose currents carry a water surface's
    // waves and foam, at its mesh's x and z (kNoFlow: still water). The wind's ripples lie over it as over still water.
    u32 flow = kNoFlow;

    gpu::MaterialData ToGpu() const;
    bool operator==(const Material&) const = default;
    bool IsCutout() const { return alphaCutoff > 0.0f && textures != kNoTextures; }
    bool IsFoliage() const { return foliage || IsCutout(); }
};

// A material's textures, all of one size, repeating (texel centres at (i + 0.5) / size).
struct MaterialTextures
{
    std::string name;
    u32 width = 0;
    u32 height = 0;
    // RGBA8 texels, x fastest, the red channel in the low byte: the base colour in sRGB, and the
    // surface: the tangent-space normal's x and y mapped to [0, 1] (z follows), roughness, metallic.
    std::vector<u32> color;
    std::vector<u32> surface;
    bool operator==(const MaterialTextures&) const = default;
};

struct Mesh
{
    std::string name;
    std::vector<gpu::Vertex> vertices;
    std::vector<u32> indices; // triangle list
    // Its triangles are leaf cards (a glTF mesh's `airender.leafCards`, cut out): clustered, its levels of detail
    // aggregate them (ClusterMeshPart::leafCards, docs/architecture.md §8.31).
    bool leafCards = false;
    u32 skin = kNoSkin;                      // SceneDesc::skins, or a rigid mesh
    std::vector<gpu::SkinVertex> influences; // one per rest vertex when skinned
};

struct Instance
{
    std::string name;
    u32 mesh = 0;
    u32 material = 0;
    float transform[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}; // row-major object-to-world
    bool hidden = false; // a mover (SceneDesc::firstMover) out of sight until the scene is told where it is
};

// How a plant made of clustered meshes gives way to the wind of the scene's dynamics and, a low one, to what walks
// through it (docs/architecture.md §8.31): it bends about its foot, a tree's branches and leaves move on it. All meshes
// of one plant share these values, and so stay together. The camera sees it move where the first surface is rasterized
// (raytracing.raster); rays and shadows keep it at rest.
struct PlantSway
{
    float foot[3] = {0, 0, 0}; // where it stands, from its instance's origin along the world's axes (metres)
    float height = 0.0f;       // metres from its foot to its top; 0: it does not move
    float give = 0.0f;         // metres its top yields per metre of its height and m/s of wind

    bool Moves() const { return height > 0.0f && give > 0.0f; }
};

// The `give` of a plant `height` metres tall: a meadow's 6 cm for a metre and a m/s, trees far stiffer.
float PlantGive(float height);

// An instance of a clustered mesh (ClusterGeometry.h, docs/architecture.md §8.22): drawn at the level of
// detail its distance to the camera asks for, streamed in by groups.
struct ClusterInstance
{
    std::string name;
    u32 mesh = 0;         // SceneDesc::clusterGeometry->meshes
    u32 materialBase = 0; // part p's material: materialBase + ClusteredMesh::partMaterials[p]
    float transform[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}; // row-major object-to-world
    PlantSway sway;
};

// A clustered mesh whose cut out clusters take opacity micromaps (SceneDesc::clusterMicromaps), with the material base
// its instances draw it with (the micromaps are baked for those materials' textures).
struct ClusterMicromapMesh
{
    u32 mesh = 0;
    u32 materialBase = 0;
};

struct WorldDesc;  // World.h
struct WorldStats; // World.h

struct SceneDesc
{
    std::string name;
    std::vector<Mesh> meshes;
    std::vector<Material> materials;
    std::vector<MaterialTextures> textureSets; // Material::textures indexes these
    std::vector<Instance> instances;
    // Clustered meshes and their instances, after `instances` in the TLAS (InstanceData index
    // instances.size() + i). The geometry is shared: copies of the description share one.
    std::shared_ptr<const ClusterGeometry> clusterGeometry;
    std::vector<ClusterInstance> clusterInstances;
    // Clustered meshes whose cut out clusters take opacity micromaps (OpacityMicromaps.h, docs/architecture.md §8.31;
    // where the device has them): baked on the CPU from every level's clusters when the scene is uploaded, so meshes of
    // moderate size (the vegetation's forms).
    std::vector<ClusterMicromapMesh> clusterMicromaps;
    // Times the screen error its clustered meshes are drawn with (ClusterSettings::lodPixels): over 1 where theirs are
    // leaves, whose crowns look the same a level coarser and cost rays far less.
    float clusterLodScale = 1.0f;
    // Plant cards (PlantCards.h, docs/architecture.md §8.42): their records and micromaps, Material::plantCards
    // indexes these. Shared like the clustered geometry.
    std::vector<std::shared_ptr<const PlantCards>> plantCards;
    // The currents of running water (FlowMap.h, River.h, docs/architecture.md §8.43), Material::flow indexes these.
    // Shared like the clustered geometry.
    std::vector<std::shared_ptr<const FlowMap>> flows;
    // A forest (docs/architecture.md §8.42): its plants' parts as TLAS instances after `instances` (not with clustered
    // meshes, dynamics or a sea). Shared like the clustered geometry.
    std::shared_ptr<const Forest> forest;
    Camera camera;
    float3 environment = {0.0f, 0.0f, 0.0f}; // uniform environment radiance, nits (sky.physical: unused)
    Sky sky;                                 // physical sky and sun; replaces `environment`
    Clouds clouds;                           // above every instance
    std::vector<Volume> volumes;             // smoke or clouds among the instances, up to gpu::kMaxVolumes
    Fog fog;                                 // height fog and fog banks in the air (Fog.h, docs/architecture.md §8.38)
    // The wind, balls to throw, a walker's feet (Dynamics.h).
    Dynamics dynamics;
    // Everything small and many: sparks, rain, dust, smoke, debris, fallen leaves (Particles.h, docs/architecture.md
    // §8.44). Those with meshes wear instances: the ones their emitter names, or hidden ones Scene appends when it is
    // made, instances [firstBody, firstBody + bodyCount) of its description.
    Particles particles;
    u32 firstBody = 0;
    u32 bodyCount = 0;
    // A world of cells (World.h, docs/architecture.md §8.29): clustered instances besides clusterInstances, loaded
    // around the camera and dropped behind it, in slots of the TLAS after clusterInstances'.
    std::shared_ptr<const WorldDesc> world;
    // Where the description's coordinates lie in the world (docs/architecture.md §8.29): every position in it, a
    // world's cells included, is relative to this point. The GPU sees positions relative to the render origin
    // (GpuScene::origin), which starts here.
    WorldPosition origin;
    // Terrain from a heightfield (Terrain.h, docs/architecture.md §8.30), after every other instance (InstanceData
    // index and TLAS instance ID instances.size() + clusterInstances.size() + a world's slots; its TLAS instance the
    // last regular one), shaded with `terrainMaterial` where its virtual texture does not apply. Shared like the
    // clustered geometry.
    std::shared_ptr<const Terrain> terrain;
    u32 terrainMaterial = 0;
    // The grass on the materials that grow it (Material::grass) and the plants in it (docs/architecture.md §8.31).
    GroundCover groundCover;
    // Enable the mover-driven wake and foam patch; the reference hull has its bow along -Z.
    bool firstMoverWake = false;
    // A sea to the horizon (OceanSettings.h, docs/architecture.md §8.36), after the terrain (InstanceData index and
    // TLAS instance ID the terrain's plus one, or its place without a terrain; its TLAS instance the last regular one),
    // its waves blown by `dynamics.wind`; over a terrain, shallow where the terrain's heights come near its level.
    OceanDesc sea;
    // Optional analytic shelter, shore and local weather geometry, in absolute world metres.
    coast::CoastParameters coast{};
    // A contiguous batch of regular instances driven by Scene::SetMoverTransform, PlaceMover and HideMover. They cannot
    // be lights, water surfaces or GPU-simulated bodies. The mesh, material assignment and instance indices stay fixed.
    u32 firstMover = 0;
    u32 moverCount = 0;
    // Animated parts occupy consecutive movers. The CPU reference bakes a copy with PoseFigures.
    std::vector<Skeleton> skeletons;
    std::vector<Skin> skins;
    std::vector<Clip> clips;
    std::vector<Figure> figures;

    bool IsMover(size_t i) const { return i >= firstMover && i - firstMover < moverCount; }
    bool IsDynamic(size_t i) const
    {
        return IsMover(i) || (i >= dynamics.firstBall && i - dynamics.firstBall < dynamics.ballCount) || IsBody(i);
    }
    bool IsBody(size_t i) const; // what a particle wears
    bool HasBodies() const;      // some emitter's particles have meshes
};

// Mesh builders. Quads are emitted so that cross(p1 - p0, p2 - p0) points along `normal`.
Mesh MakeQuad(std::string name, float3 p0, float3 p1, float3 p2, float3 p3, float3 normal);
Mesh MakeBox(std::string name, float3 halfExtent); // centred at the origin, outward normals
Mesh MakeSphere(std::string name, float radius, u32 segments);
void SetTransform(Instance& instance, float3 translation, float yawRadians = 0.0f, float scale = 1.0f);

// Procedural material textures, size x size texels, repeating (MaterialTextures.cpp): red bricks in
// mortar, glazed tiles in grout, brushed metal plates with seams and rivets (metallic).
MaterialTextures MakeBrickTextures(u32 size);
MaterialTextures MakeTileTextures(u32 size);
MaterialTextures MakeMetalPlateTextures(u32 size);
// For water (docs/architecture.md §8.37): rippled sand, weathered rock with algae, two metres of a stream's gravel and
// of its banks' damp earth, stone worn smooth in one, a pool's mosaic tiles, sandstone paving, the ripples of a calm
// water surface (its foam's colour white, its coverage 1) and the foam along a shore (coverage in the alpha, a band at
// v = 0.5 thinning towards v = 0).
MaterialTextures MakeSandTextures(u32 size);
MaterialTextures MakeRockTextures(u32 size);
MaterialTextures MakeGravelTextures(u32 size);
MaterialTextures MakeSoilTextures(u32 size);
MaterialTextures MakeStoneTextures(u32 size);
MaterialTextures MakePoolTileTextures(u32 size);
MaterialTextures MakePavingTextures(u32 size);
MaterialTextures MakeWaterRippleTextures(u32 size);
MaterialTextures MakeShoreFoamTextures(u32 size);
// A texture set's levels of detail, for filtering over a pixel's footprint (docs/architecture.md §8.15): each
// level halves the one before by a box filter, down to 1 x 1 (the colour in linear values, the normals as
// their mean direction, roughness and metallic as stored), and `spread` says per level how far the normal
// map's normals spread within a texel: sqrt(1 - |mean of the unit normals|^2), scaled to 0..255 (0 at level 0).
struct MaterialTextureMips
{
    std::vector<std::pair<u32, u32>> sizes;       // every level's, level 0 first
    std::vector<std::vector<u32>> color, surface; // levels 1 and up, as MaterialTextures' (level 0 is the set's)
    std::vector<std::vector<u8>> spread;          // every level's
};
MaterialTextureMips BuildMaterialTextureMips(const MaterialTextures& set);
// Checks indices, references and values. Returns the first problem or an empty string.
std::string Validate(const SceneDesc& desc);
// The part of it that depends on the particles, were `particles` the description's: for one that is valid with its own,
// whatever values of theirs change. It reads materials, the bodies' instances and the meshes of plates, not the scene.
std::string ValidateSceneParticles(const SceneDesc& desc, const Particles& particles);
// The highest y of the vertices of any instance in sight (clustered instances' and the terrain's by their boxes).
float HighestPoint(const SceneDesc& desc);
// The highest y of the geometry within `radius` (horizontally) of `centre`, and of `centre` itself: what a
// scene's clouds should open above (the editor's default clouds). Meshes by their vertices, clustered
// instances by their boxes (only those no wider than the circle: a backdrop of mountains around the scene
// may reach into the layer), the terrain by its heights.
float HighestPointNear(const SceneDesc& desc, float3 centre, float radius);
// The box around the geometry of every instance in sight (lo > hi without any).
void SceneBounds(const SceneDesc& desc, float3& lo, float3& hi);

// The tables a GpuScene is made of, also used by the CPU reference renderer.
// The light list holds the triangles of emissive instances only (an instance is emissive when its
// material emits), all of an instance's triangles in order, so triangle t of instance i is entry
// FirstLightIndices()[i] + t; non-emissive instances map to gpu::kInvalidIndex. Both change with
// the materials, which is why they live in per-frame buffers rather than in the instance data.
std::vector<u32> FirstLightIndices(const SceneDesc& desc);
std::vector<gpu::LightTriangle> BuildLightTriangles(const SceneDesc& desc, double* totalPower = nullptr);
// One group per emissive instance (gpu::LightGroup) over BuildLightTriangles' list, in its order.
std::vector<gpu::LightGroup> BuildLightGroups(const std::vector<gpu::LightTriangle>& lights, const SceneDesc& desc);
// The light tree over `lights` (gpu::LightTreeNode), which also gets each light's tree trail and
// depth. Lights without power are left out; with none, the tree is one leaf without power.
std::vector<gpu::LightTreeNode> BuildLightTree(std::vector<gpu::LightTriangle>& lights);
gpu::InstanceData MakeInstanceData(const Instance& instance, u32 vertexBuffer, u32 indexBuffer);
// Whether it places a thing somewhere without squeezing it flat, however small it makes it.
bool ValidInstanceTransform(const float transform[3][4]);
float3 TransformPoint(const float transform[3][4], float3 p);

} // namespace air::renderer
