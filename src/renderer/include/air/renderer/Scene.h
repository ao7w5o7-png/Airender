#pragma once

// Scenes: a CPU description (SceneDesc) and its GPU form (Scene / GpuScene).
//
// SceneDesc is plain data: meshes, physically based materials, instances, a camera, either a
// uniform environment or a physically based sky with a sun (Sky.h), and optionally a layer of
// clouds above it all (Clouds.h). Scene uploads it once (device-local geometry, one BLAS per mesh,
// one TLAS) and keeps the small editable parts (materials, emissive triangle list) in per-frame
// upload rings so an editor can change them between frames without stalling the GPU. Features only
// read GpuScene.
//
// Units: metres, radiance in nits (cd/m^2), camera exposure as EV100.

#include "air/core/TaskSystem.h"
#include "air/renderer/Animation.h"
#include "air/renderer/Clouds.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/Fog.h"
#include "air/renderer/OceanSettings.h"
#include "air/renderer/Sky.h"
#include "air/renderer/TerrainSettings.h"
#include "air/renderer/UploadQueue.h"
#include "air/renderer/Volume.h"
#include "air/renderer/shader/CoastParameters.h"
#include "air/renderer/shader/FogShared.h"
#include "air/renderer/shader/ForestShared.h"
#include "air/renderer/shader/SceneShared.h"
#include "air/rhi/RHIDevice.h"

#include <array>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace air::renderer
{

using float3 = hlsl::float3;

// Pinhole camera with a physical exposure. yaw = 0, pitch = 0 looks down -z; +y is up.
struct Camera
{
    float3 position = {0.0f, 1.0f, 4.0f};
    float yaw = 0.0f;   // radians, around +y
    float pitch = 0.0f; // radians, positive looks up
    float verticalFov = 0.6911f;
    // Exposure value at ISO 100 (EV100 = log2(N^2 / t) for f-number N and shutter time t seconds).
    // Bright daylight is ~15, an office ~7.
    float ev100 = 8.0f;

    float3 Forward() const;
    float3 Right() const;
    float3 Up() const;
    bool operator==(const Camera&) const = default;
};

// Face `face` (0 .. 5: +x, -x, +y, -y, +z, -z) of a cube of views around `position` (slots::kAuxView): 90 degrees,
// for a square image.
Camera AuxViewCamera(float3 position, u32 face);

// Scale from radiance (nits) to the exposed linear value where 1.0 is the sensor's saturation:
// 1 / (1.2 * 2^EV100) (saturation-based sensitivity, Lagarde & de Rousiers 2014).
float ExposureScale(float ev100);

inline constexpr u32 kNoTextures = ~0u;
inline constexpr u32 kNoPlantCards = ~0u;

class ClusterGeometry; // ClusterGeometry.h
class Terrain;         // Terrain.h
struct PlantCards;     // PlantCards.h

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
    // Thin leaves and blades: the share of the sun's light that passes through from behind, diffusely, in the base
    // colour (the sun's alone: the sky's through it is left out).
    float translucency = 0.0f;
    // The share of a dielectric's specular reflection (Fresnel's, of F0 0.04) it keeps: 1, all of it; 0, none, a matte
    // surface whose diffuse base takes the light the reflection would have taken (leaves whose waxy sheen a look leaves
    // out). Metals keep theirs whole.
    float specular = 1.0f;
    // Raster grass (pathtracer.grass, docs/architecture.md §8.31) grows on it at this share of its density; 0: none.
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
};

// An instance of a clustered mesh (ClusterGeometry.h, docs/architecture.md §8.22): drawn at the level of
// detail its distance to the camera asks for, streamed in by groups.
struct ClusterInstance
{
    std::string name;
    u32 mesh = 0;         // SceneDesc::clusterGeometry->meshes
    u32 materialBase = 0; // part p's material: materialBase + ClusteredMesh::partMaterials[p]
    float transform[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}; // row-major object-to-world
};

// A clustered mesh whose cut out clusters take opacity micromaps (SceneDesc::clusterMicromaps), with the material base
// its instances draw it with (the micromaps are baked for those materials' textures).
struct ClusterMicromapMesh
{
    u32 mesh = 0;
    u32 materialBase = 0;
};

// A position in metres, in double precision (docs/architecture.md §8.29): 50 km from the origin a float keeps 4 mm, a
// double far below a micrometre.
struct WorldPosition
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    WorldPosition operator+(const WorldPosition& o) const { return {x + o.x, y + o.y, z + o.z}; }
    WorldPosition operator-(const WorldPosition& o) const { return {x - o.x, y - o.y, z - o.z}; }
    WorldPosition operator+(float3 v) const { return {x + double(v.x), y + double(v.y), z + double(v.z)}; }
    // Rounded to floats: a difference of nearby positions (an offset from the render origin) keeps its precision.
    float3 ToFloat() const { return {float(x), float(y), float(z)}; }
    bool operator==(const WorldPosition&) const = default;
};

// A forest (docs/architecture.md §8.42): many plants of a few models, a model's levels of detail each drawn over a
// range of distances, a level's parts meshes of the scene resting in the plant. Every frame the GPU chooses each
// plant's level for the camera and keeps its parts' TLAS instances in a partitioned TLAS (ForestScene: InstanceID
// kInstancePlant | the instance's slot, ForestShared.h), their InstanceData made from the forest's tables; a device
// without one draws the levels chosen for the scene's camera (ChooseForestLevel). A plant turns about +y and scales by
// a hash of where it stands (gpu::PlantSeed). Plants stand where they grow, and the render origin with them; the wind
// (SceneDesc::dynamics.wind) moves the parts of the levels that move: a part moves with a bone of its model and every
// bone above it that moves at its level (ForestPartPose; on the GPU only, where it keeps the TLAS).
struct ForestPart
{
    u32 mesh = 0;
    u32 material = 0;
    float rest[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}; // where it rests in its plant, row-major
    u32 bone = ~0u; // the bone of its model it moves with (ForestModel::firstBone + it), ~0u: it rests
};

struct ForestLevel
{
    u32 firstPart = 0; // Forest::parts
    u32 partCount = 0;
    float distance = 0.0f; // drawn from this far (metres, for a plant of scale 1) to the next level's distance
    bool bounds = false;   // the plant's bounds cards (PlantLodLevel::bounds), the farthest
    // The bones that move at it (its parts' and those above them): per bone of its model,
    // Forest::boneParents[firstParent
    // + bone] is the nearest bone above it that moves (its motion group's root above it), ~0u none; firstParent ~0u:
    // every bone moves (the model itself).
    u32 firstParent = ~0u;
};

// A bone of a forest's model (PlantBone, PlantBoneMotion), at rest in its plant.
struct ForestBone
{
    u32 parent = ~0u;          // the bone of its model above it, ~0u: a root
    float3 joint{};            // where it turns
    float3 direction{0, 1, 0}; // towards its end, unit
    float maxAngle = 0.0f;     // radians: how far the strongest wind turns it relative to its parent
    float frequency = 0.0f;    // its sway's, Hz
    u32 limb = ~0u;            // the bone of its model whose phases its sway takes (its limb's first), ~0u: its own
};

struct ForestModel
{
    std::string name;
    u32 firstLevel = 0; // Forest::levels, the finest first: the model itself
    u32 levelCount = 0;
    // Its plants are drawn within this distance of the camera, over its last fifth fewer and fewer (gpu::PlantRadius).
    float radius = std::numeric_limits<float>::infinity();
    float height = 0.0f; // its bounds' (metres, scale 1): a plant's distance is its centre's, half of it above its foot
    float reach = 0.0f;  // its bounds' farthest from its trunk's axis (metres, scale 1; 0: within its height)
    u32 firstBone = 0;   // Forest::bones
    u32 boneCount = 0;
};

struct ForestPlant
{
    float x = 0.0f; // the ground under its trunk, scene metres
    float y = 0.0f;
    float z = 0.0f;
    u32 model = 0; // Forest::models
};

struct ForestInstance
{
    u32 plant = 0; // Forest::plants
    u32 part = 0;  // Forest::parts
};

// Plants of small models, drawn near the camera alone, of which a forest has too many to keep them all (a square
// kilometre of undergrowth is millions): made a cell of the ground at a time as the camera comes near, and forgotten as
// it leaves (ForestScene; ForestNear.h). The cells are squares from the corner (x, z) on, `side` along each side.
struct ForestLayer
{
    std::vector<u32> models; // what its plants are of (Forest::models, of finite radii: its cells reach as far)
    float x = 0.0f;          // scene metres
    float z = 0.0f;
    float cellSize = 0.0f;
    u32 side = 0;
    std::vector<float> cellPlants; // per cell, row by row: about how many plants it holds (what there is room for)
    // Appends the plants of cell (cellX, cellZ), always the same ones. Any thread, several at once.
    std::function<void(u32 cellX, u32 cellZ, std::vector<ForestPlant>& plants)> place;
};

struct Forest
{
    std::vector<ForestModel> models;
    std::vector<ForestLevel> levels;
    std::vector<ForestPart> parts;
    std::vector<ForestPlant> plants;
    // The plants made as the camera moves; of `plants` the last `layerPlants` are theirs, those the scene's camera
    // draws (what draws the forest for that camera alone needs no layers).
    std::vector<ForestLayer> layers;
    u32 layerPlants = 0;
    std::vector<ForestBone> bones;
    std::vector<u32> boneParents; // ForestLevel::firstParent (bones of the level's model)
    // The model itself (its first level, every twig an instance) only within this distance (metres): beyond, the next
    // level, whatever its own distance says.
    float fullDetail = 15.0f;
};

// The level a plant draws for a camera at `eye` (the scene's coordinates): its model's last level whose distance
// (times the plant's scale) its centre lies beyond, the next one past Forest::fullDetail, none (kForestNoLevel)
// beyond its radius (gpu::PlantRadius of its model's). As an index of Forest::levels. The GPU chooses the same
// (ForestSelect.hlsl).
inline constexpr u32 kForestNoLevel = ~0u;
// A level's parts at most: the instances of a plant at full detail share a TLAS partition, which holds as many.
inline constexpr u32 kForestMaxLevelParts = 8192;
u32 ChooseForestLevel(const Forest& forest, const ForestPlant& plant, float3 eye);
// Every plant's parts at its level for a camera at `eye`, plant by plant.
std::vector<ForestInstance> ChooseForestInstances(const Forest& forest, float3 eye);

// A forest's instances on the GPU (ForestScene) in a frame, as read back a few frames later.
struct ForestStats
{
    u32 plants = 0;
    u32 capacity = 0;   // the TLAS instances (slots) its parts may take
    u32 live = 0;       // slots holding a part
    u32 fullDetail = 0; // plants at their first level (a partition each)
    u32 requests = 0;   // plants whose level changed
    u32 failed = 0;     // of those, the ones that found no room and keep their level (slots, operations, partitions)
    u32 overflow = 0;   // plants that would have changed, beyond the requests a frame takes (they wait a frame)
    u32 writes = 0;     // TLAS instances written
    u32 posed = 0;      // instances the wind moves or moved the frame before (beyond the frame's room they rest)
    u32 cells = 0;      // cells whose plants were chosen again (ForestScene.h)
    u32 nearPlants = 0; // plants of the forest's layers about the camera (Forest::layers), drawn or about to be
    // Of their chunks (ForestNear.h) those that came or went in the frame the CPU records, and the cells within their
    // reach of the camera that found none.
    u32 nearChunks = 0;
    u32 nearWaiting = 0;
    u64 frame = 0; // the frame they describe
};

// A plant's transform (row-major object-to-world, the scene's coordinates): its turn about +y and its scale, hashed
// from where it stands (gpu::PlantSeed, PlantYaw, PlantScale), at its place.
void ForestPlantTransform(const ForestPlant& plant, float out[3][4]);

// How the wind has moved a part of a plant, in its plant (the pose its rest transform takes first; identity for a part
// that rests, or whose plant is out of the view, gpu::PlantWindReaches): its bone's turn under every moving bone's
// above it (gpu::PlantBonePose), for the wind of `wind` at its time or (previous) the time before. The GPU evaluates
// the same (PlantInstances.hlsli, ForestScene).
gpu::PlantPose ForestPartPose(const Forest& forest, const ForestPlant& plant, u32 part, const gpu::PlantWindFrame& wind,
                              bool previous);
// A part's gpu::PlantPartData::sphere: its model's bounds at scale 1 as a sphere about a point above the foot (in
// centimetres, rounded out), its sway's reach included.
u32 ForestPlantSphere(const ForestModel& model);
// The planes of the view in which the wind moves a forest's plants (gpu::PlantWindFrame::view): the camera's (its
// aspect: width over height) widened by `margin` radians on every side, so that plants begin to move before they come
// into view, in the scene's coordinates (the camera's position plus `offset`, the render origin's).
std::array<hlsl::float4, 4> MakePlantWindView(const Camera& camera, float aspect, float3 offset, float margin);
// The wind of a frame as the plants feel it (gpu::PlantWindFrame): `wind` once `clock` has carried it `time` seconds,
// in `view` (none: everywhere), the frame before as `previous` held it (its own fields become this one's previous ones;
// none: as this frame).
gpu::PlantWindFrame MakePlantWindFrame(const Wind& wind, const WindClock& clock, double time,
                                       const gpu::PlantWindFrame* previous,
                                       const std::array<hlsl::float4, 4>* view = nullptr);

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
    // Plant cards (PlantCards.h, docs/architecture.md §8.42): their records and micromaps, Material::plantCards
    // indexes these. Shared like the clustered geometry.
    std::vector<std::shared_ptr<const PlantCards>> plantCards;
    // A forest (docs/architecture.md §8.42): its plants' parts as TLAS instances after `instances` (not with clustered
    // meshes, dynamics or a sea). Shared like the clustered geometry.
    std::shared_ptr<const Forest> forest;
    Camera camera;
    float3 environment = {0.0f, 0.0f, 0.0f}; // uniform environment radiance, nits (sky.physical: unused)
    Sky sky;                                 // physical sky and sun; replaces `environment`
    Clouds clouds;                           // above every instance
    std::vector<Volume> volumes;             // smoke or clouds among the instances, up to gpu::kMaxVolumes
    Fog fog; // height fog, fog banks and fluids in the air (Fog.h, docs/architecture.md §8.38)
    // What moves: leaves the wind blows about, balls to throw, a walker's feet (Dynamics.h).
    Dynamics dynamics;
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
    // Enable the mover-driven wake and foam patch; the reference hull has its bow along -Z.
    bool firstMoverWake = false;
    // A sea to the horizon (OceanSettings.h, docs/architecture.md §8.36), after the terrain (InstanceData index and
    // TLAS instance ID the terrain's plus one, or its place without a terrain; its TLAS instance the last regular one),
    // its waves blown by `dynamics.wind`; over a terrain, shallow where the terrain's heights come near its level.
    OceanDesc sea;
    // Optional analytic shelter, shore and local weather geometry, in absolute world metres.
    coast::CoastParameters coast{};
    // A contiguous batch of regular instances driven by Scene::SetMoverTransform. They cannot be lights, water
    // surfaces or GPU-simulated bodies. The mesh, material assignment and instance indices stay fixed.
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
        return IsMover(i) || (i >= dynamics.firstLeaf && i - dynamics.firstLeaf < dynamics.leafCount) ||
               (i >= dynamics.firstBall && i - dynamics.firstBall < dynamics.ballCount);
    }
};

// Mesh builders. Quads are emitted so that cross(p1 - p0, p2 - p0) points along `normal`.
Mesh MakeQuad(std::string name, float3 p0, float3 p1, float3 p2, float3 p3, float3 normal);
Mesh MakeBox(std::string name, float3 halfExtent); // centred at the origin, outward normals
Mesh MakeSphere(std::string name, float radius, u32 segments);
void SetTransform(Instance& instance, float3 translation, float yawRadians = 0.0f, float scale = 1.0f);

// Built-in scenes (all procedural and deterministic, so their images match across platforms):
//   cornell_box    the default: a 2 m box with a ceiling light, a tall box and a gold sphere
// and the test scenes, the fixtures of tests and checks: made by name (MakeBuiltinScene, --scene NAME) but
// left out of the scene lists (SceneNames: the editor's, aircli scenes), but for the showcases of the large worlds
// and the sea, which the lists hold with cornell_box: prop_world, terrain_vista, forest, terrain_forest,
// terrain_forest_edge, terrain_forest_vista, ocean, ocean_vista, coast, coast_cliff and coast_vista:
//   furnace        spheres of increasing roughness in a uniform environment: with
//                  energy-conserving white materials they become invisible
//   veach_mis      4 glossy plates reflecting 4 spherical lights of equal power and very different
//                  sizes (Veach's MIS test): NEE and BSDF sampling each fail somewhere
//   many_lights    a hall lit by ~370 lights spanning two orders of magnitude: light selection
//   sunset         a plain under a low sun: the physical sky's colours, long shadows
//   cumulus        a meadow under fair-weather cumulus: the clouds' light, shadows and silver
//                  linings
//   smoke          smoke rising from a brazier against a wall at sunset (a volume, Volume.h): light
//                  scattered in a medium from embers, the sun and the sky
//   braziers       three plumes that overlap, lit by the dusk sun, their embers and a lantern among
//                  them: several volumes and light groups near and inside them
//   textured       a courtyard corner of textured materials (tiles, bricks, metal plates) in the
//                  afternoon sun: normal maps, glazed and metallic texels (MaterialTextures)
//   coated         the courtyard with clear coats: car paint, lacquered tiles, coated metal plates
//                  (Material::coat)
//   subsurface     marble, jade, skin and wax balls and a thin jade slab against a low sun
//                  (Material::subsurfaceRadius)
//   pool           a sunlit pool whose floor steps 0.25, 0.5, 1, 1.5, 2.5 and 4 m below clear water
//                  (Material::water): the water's colour by depth, refraction, the ripples' reflections
//   still_sea      a calm sea over a sandy beach, boulders, foam along the waterline: depth, Snell's window
//                  from below (move the camera under the water), foam
//   prop_world     a world of cells (World.h): 4 x 4 km of meadow with villages, ruins, stone circles,
//                  towers, windmills and crags, streamed around the camera
//   forest         a meadow among oaks and hazels placed by cell on rolling ground (Vegetation.h, the
//                  vegetation assets; without them the meadow alone), the plants clustered meshes;
//                  forest_mesh the same as meshes
//   forest_fog     the forest in morning mist, the low sun behind an oak: light shafts through the canopy (Fog.h)
//   fog_lamps      the braziers' yard after sunset in a thin fog with a denser bank: lanterns' light in the fog
//   fog_fluid      terrain_snow at dawn, a layer of ground fog a simulation moves (Fluid): the walker stirs it
//   terrain_forest a forest over the terrain's valleys and lower slopes, made cell by cell around the
//                  camera (World.h); terrain_forest_edge and terrain_forest_vista: other views of it
//   ocean          the open sea to the horizon under a low sun (Ocean.h, docs/architecture.md §8.36);
//                  ocean_vista: from 120 m up
//   coast          a beach of the procedural world as an island (TerrainCoast.h), the sea and the forest;
//                  coast_cliff and coast_vista: from a cliff, from above the sea
//   woods          a valley under 12 million plants of a published forest pack (ForestPack.h, docs/architecture.md
//                  §8.42; on the procedural world where it is not fetched); woods_vista, woods_full, woods_bare,
//                  woods_gallery, woods_lods and woods_lods_full, what they are for: docs/playbooks/forest.md
SceneDesc MakeCornellBox();
SceneDesc MakeFurnaceScene();
// Procedural material textures, size x size texels, repeating (MaterialTextures.cpp): red bricks in
// mortar, glazed tiles in grout, brushed metal plates with seams and rivets (metallic).
MaterialTextures MakeBrickTextures(u32 size);
MaterialTextures MakeTileTextures(u32 size);
MaterialTextures MakeMetalPlateTextures(u32 size);
// For water (docs/architecture.md §8.37): rippled sand, weathered rock with algae, a pool's mosaic tiles, sandstone
// paving, the ripples of a calm water surface (its foam's colour white, its coverage 1) and the foam along a shore
// (coverage in the alpha, a band at v = 0.5 thinning towards v = 0).
MaterialTextures MakeSandTextures(u32 size);
MaterialTextures MakeRockTextures(u32 size);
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
// Every built-in scene, the test scenes included.
std::vector<std::string> BuiltinSceneNames();
// Whether `name` is one of the test scenes (above) that the scene lists leave out (not cornell_box, not a showcase).
bool IsTestScene(std::string_view name);
std::optional<SceneDesc> MakeBuiltinScene(std::string_view name);
// Checks indices, references and values. Returns the first problem or an empty string.
std::string Validate(const SceneDesc& desc);
// The highest y of any instance's vertices (clustered instances' and the terrain's by their boxes).
float HighestPoint(const SceneDesc& desc);
// The highest y of the geometry within `radius` (horizontally) of `centre`, and of `centre` itself: what a
// scene's clouds should open above (the editor's default clouds). Meshes by their vertices, clustered
// instances by their boxes (only those no wider than the circle: a backdrop of mountains around the scene
// may reach into the layer), the terrain by its heights.
float HighestPointNear(const SceneDesc& desc, float3 centre, float radius);
// The box around every instance's geometry (lo > hi without any).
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
bool ValidInstanceTransform(const float transform[3][4]);
float3 TransformPoint(const float transform[3][4], float3 p);

// How clustered meshes are drawn and streamed (docs/architecture.md §8.22).
struct ClusterSettings
{
    // The error a level of detail may show, in pixels of the render height (FrameContext::renderHeight, below
    // the output's under an upscaler) at the distance from the camera, in the view; outside it (what rays leaving
    // the view see: reflections, shadows, indirect light) offscreenLodScale times that. Both grow alike when the
    // pools cannot hold the cut (ClusterStats::lodScale).
    float lodPixels = 1.0f;
    float offscreenLodScale = 4.0f;
    // The same for shadow casters drawn into shadow maps (slots::kClusterShadowDrawList), in pixels of the output
    // height and never finer than the camera's cut: a coarser cut, whose error the maps' lookups add to their bias.
    float shadowLodPixels = 4.0f;
    // While the camera moves, a group too coarse for the view is streamed in only where its error exceeds motionLod
    // times how far the camera's motion of a frame carries its surface across the view (its translation across the
    // directions to it, its rotation times its distance; the fastest of the last few frames): detail moving faster is
    // not seen, and the streaming keeps up. What is resident is still drawn at the set error. 0: off.
    float motionLod = 0.125f;
    // The world error (metres) of the geometry the dynamics' bodies rest on, wherever they are (the cells around them,
    // BuildDetailGrid), whatever the camera sees; grows with the others when the pools cannot hold the cut. 0: off.
    float detailError = 0.05f;
    // Video memory of the resident groups' vertices and triangles, and of their cluster acceleration structures
    // (about as much). 0: from the video memory budget the OS gives the process (ClusterPoolBytes).
    u64 geometryBytes = 0;
    u64 clasBytes = 0;
    // Video memory of the instances' cluster BLAS kept from frame to frame (ClusterBlasPool): an instance without room
    // there is built every frame in an arena. 0: as much as that arena takes (a BLAS of each instance over maxSelected
    // clusters in all).
    u64 blasBytes = 0;
    // A partitioned TLAS (rhi::PartitionedTlasDesc): every frame changes the instances whose TLAS instance or BLAS
    // changed, in place, rather than building the TLAS anew. Applies when the scene is made. Off: it builds faster but
    // traces slower, which cost Zorah more than it saved (docs/architecture.md §8.22).
    bool partitionedTlas = false;
    // A TLAS the GPU builds anew in the frames something in it changed (clustered meshes, the dynamics' bodies, a
    // terrain; not partitioned): a frame whose instances are the last build's (none came, went or was hidden: only
    // their transforms and BLAS changed) refits that build's tree instead, at most tlasRefits frames in a row (a refit
    // keeps the tree, whose boxes grow as things move apart; 32 refits cost no measurable tracing time in the moving
    // test scenes, docs/architecture.md §8.22). 0: built anew every time. Applies when the scene is made.
    u32 tlasRefits = 32;
    // Levels of detail of a whole mesh that its instances share (ChooseSharedLevels): an instance for which one is fine
    // enough takes its BLAS, without a traversal or a BLAS of its own. Per mesh of several instances, at most
    // sharedLevels finer than its coarsest groups (0: none), each of at most sharedTriangles and of
    // sharedTrianglesPerInstance per instance of the mesh: their groups stay resident, and what a mesh of few instances
    // keeps should not outweigh the BLAS it saves. Applies when the scene is made.
    u32 sharedLevels = 4;
    u32 sharedTriangles = 8192;
    u32 sharedTrianglesPerInstance = 1024;
    u32 maxSlots = 1u << 21;               // resident clusters
    u32 maxSelected = 1u << 21;            // clusters a frame's level of detail may pick
    u32 maxQueue = 1u << 21;               // traversal work per step
    u64 streamBytesPerFrame = 64ull << 20; // groups' geometry uploaded per frame (not read by the FileReader)
    u32 readsPerFrame = 4096;              // groups whose reading starts per frame
    // How groups come out of a cache file (docs/architecture.md §8.33): Auto reads them with the device's
    // rhi::FileReader (D3D12: DirectStorage, which decompresses them on the GPU) straight into the geometry pool where
    // there is one, else tasks copy them out of the mapped file (decompressing them) into the frame's upload memory;
    // Off always the latter; On takes the Null backend's reader too (tests). Applies when the scene is made.
    enum class FileReads : u8
    {
        Auto,
        Off,
        On,
    };
    FileReads fileReads = FileReads::Auto;
    // Reads every frame's cluster BLAS arguments back and checks each instance's clusters against its mesh's
    // resident ones (errors in the log; slow).
    bool validate = false;
    bool operator==(const ClusterSettings&) const = default;
};

struct ClusterStats
{
    u32 groups = 0; // of the scene
    u32 residentGroups = 0;
    u32 residentClusters = 0;
    u64 residentTriangles = 0;
    u64 geometryBytesUsed = 0;
    u64 clasBytesUsed = 0;
    u32 loading = 0;   // groups being read, uploaded or sized
    u32 reading = 0;   // ...of which being read from the source
    u32 uploading = 0; // ...read, waiting for their upload
    u32 sizing = 0;    // ...uploaded, waiting for their CLAS sizes
    u32 building = 0;  // ...sized, waiting for their CLAS builds
    u32 requested = 0; // needed and not resident (the last feedback)
    u32 loadedThisFrame = 0;
    u32 evictedThisFrame = 0;
    u64 uploadedBytesThisFrame = 0; // groups' geometry put into the pool: uploads, or reads straight into it
    // How groups are read (ClusterSettings::fileReads); this frame's bytes read from the source (compressed where it
    // holds them so) and the CPU time streaming took (the reads' tasks copying and decompressing, the frame thread's
    // copies into upload memory or its requests to the reader).
    enum class Reads : u8
    {
        Memory,     // the geometry is in memory
        MappedFile, // tasks copy groups out of the mapped cache file, a Copy pass puts them into the pool
        FileReader, // the device's rhi::FileReader reads them straight into the pool
    };
    Reads reads = Reads::Memory;
    u64 readBytesThisFrame = 0;
    float streamCpuMilliseconds = 0.0f;
    // The groups made resident this frame: the mean time and frames from the start of their loads (the frame that
    // started reading them) to their CLAS builds. Over the scene's life: such loads, the sums of their latencies, the
    // longest, and the bytes read and put into the pool.
    float latencyMilliseconds = 0.0f;
    float latencyFrames = 0.0f;
    u64 loads = 0;
    double latencyMillisecondsSum = 0.0;
    double latencyFramesSum = 0.0;
    float latencyMillisecondsMax = 0.0f;
    u64 readBytes = 0;
    u64 streamedBytes = 0;
    double streamCpuMillisecondsSum = 0.0;
    // Whether this frame built the cluster BLAS and the TLAS, or kept the last ones: a cut that cannot have
    // changed (the same view, no group loaded or evicted) is not built again. Whether its TLAS build refit the last
    // build's tree (ClusterSettings::tlasRefits).
    bool builtThisFrame = false;
    bool tlasRefit = false;
    // The last feedback's cluster BLAS: traversed instances whose picks changed and were built again (in their blocks
    // or in the frame's arena), of them those in the arena (no block that holds them yet), those whose BLAS an
    // earlier frame built was kept, and the clusters built again. The blocks' pool: its size and what it holds.
    u32 blasRebuilt = 0;
    u32 blasArena = 0;
    u32 blasKept = 0;
    u32 blasRebuiltClusters = 0;
    u64 blasPoolBytes = 0;
    u64 blasPoolUsed = 0;
    // The partitioned TLAS (ClusterSettings::partitionedTlas; 0 partitions: a TLAS built anew): its partitions and the
    // instances of its global partition, and a frame's operations (read back a few frames late): instances written
    // (all of them in the first build) and BLAS addresses updated.
    u32 tlasPartitions = 0;
    u32 tlasGlobalInstances = 0;
    u32 tlasWrites = 0;
    u32 tlasUpdates = 0;
    // The last feedback (a few frames old): clusters picked, instances traversed (the others drew their
    // coarse BLAS), tree nodes visited, and whether a list ran out of room.
    u32 selectedClusters = 0;
    u32 traversedInstances = 0;
    u32 nodesVisited = 0;
    bool overflow = false;
    bool coarseReady = false; // every coarsest group resident, the coarse BLAS built
    // Shared levels of detail (ClusterSettings::sharedLevels): how many, the geometry of the groups they keep resident
    // beyond the coarsest, whether their BLAS are built, and the last build's instances that took one.
    u32 sharedLevels = 0;
    u64 sharedGeometryBytes = 0;
    bool sharedReady = false;
    u32 sharedInstances = 0;
    u64 validationErrors = 0; // ClusterSettings::validate: clusters in the wrong BLAS, so far
    // The memory-driven level of detail: how many times lodPixels (and shadowLodPixels) the cut's error is
    // so that its groups fit the pools and its clusters the selection (1: as set), and the share of the fullest pool
    // the groups the last feedback needed would take at the scale that frame used (or of maxSelected its picks).
    float lodScale = 1.0f;
    float neededFill = 0.0f;
    // While the camera moves (ClusterSettings::motionLod): the errors below which the streaming's requests leave
    // groups out, from its translation (metres, across its direction) and from its rotation (pixels of the render
    // height); 0 for a still camera.
    float motionError = 0.0f;
    float motionPixels = 0.0f;
};

// The pools' sizes for a video memory budget (rhi::MemoryBudget::budgetBytes; 0: unknown): 45% of it split evenly
// between the geometry and the CLAS pools, 2 - 6 GiB in all; without a budget 1.75 and 2 GiB. A set size stays.
struct ClusterPoolSizes
{
    u64 geometryBytes = 0;
    u64 clasBytes = 0;
};
ClusterPoolSizes ClusterPoolBytes(const ClusterSettings& settings, u64 budgetBytes);

// The cuts' errors as the angles they may subtend at the camera (a world error over its distance, radians): the
// camera's lodPixels of the render height, the shadow maps' shadowLodPixels of the output height but never less
// than the camera's, both times the memory-driven scale (ClusterStats::lodScale).
struct ClusterLodAngles
{
    float view = 0.0f;
    float shadow = 0.0f;
};
ClusterLodAngles ClusterErrorAngles(const ClusterSettings& settings, float lodScale, float verticalFov,
                                    u32 renderHeight, u32 outputHeight);

// The memory-driven level of detail's next scale (ClusterStats::lodScale) from the current one, given a
// feedback: the scale its frame used and the share of the fullest pool its needed groups would take. Above
// 0.9 it grows (at most 1.25 times a frame) to the scale that would fill 0.8, the bytes going as 1 / scale^2,
// and holds off shrinking for 60 frames (`holdUntil`, updated); below 0.65 it shrinks to that scale by at
// most 2% a frame, never below 1.
float NextClusterLodScale(float scale, float usedScale, double fill, u64 frame, u64& holdUntil);

struct FrameContext; // RenderFeature.h

// Work a scene does on the GPU every frame before the features: clustered meshes stream, pick their
// level of detail and build this frame's TLAS (ClusterScene). FrameRunner calls it.
class SceneFramePasses
{
public:
    virtual ~SceneFramePasses() = default;
    virtual void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) = 0;
};

struct GpuScene
{
    // Set by a scene whose TLAS is built on the GPU: anew every frame with clustered meshes (`clustered`), in the
    // frames things move with dynamics (SceneDesc::dynamics).
    SceneFramePasses* framePasses = nullptr;
    bool clustered = false;
    rhi::AccelStructHandle tlas;
    rhi::BufferHandle instances; // StructuredBuffer<gpu::InstanceData>, indexed by InstanceID()
    rhi::BufferHandle materials; // StructuredBuffer<gpu::MaterialData>
    // StructuredBuffer<gpu::TextureSetData> of bindless colour, surface and normal spread indices.
    // One per SceneDesc::textureSets entry, at least one element.
    rhi::BufferHandle textureSetTable;
    bool coatedMaterials = false;     // some material wears a clear coat (Material::coat)
    bool mirrorMaterials = false;     // some material is a mirror (Material::mirror)
    bool subsurfaceMaterials = false; // some material scatters beneath its surface (Material::subsurfaceRadius)
    bool waterMaterials = false;      // some material is water (Material::water)
    bool emissiveMaterials = false;   // some material emits (Material::emissionNits), in the light list or not
    // The description the scene was made from, kept current by its edits: for features that need the
    // materials on the CPU (the path tracer trains the neural coat for the coated ones).
    const SceneDesc* desc = nullptr;
    // Seconds the frame advances the scene's motion (Scene::SetTimeStep): its dynamics, the raster grass's wind.
    float timeStep = 0.0f;
    rhi::BufferHandle lights;    // StructuredBuffer<gpu::LightTriangle>, at least one element
    rhi::BufferHandle lightTree; // StructuredBuffer<gpu::LightTreeNode> over `lights`, at least one node
    // StructuredBuffer<uint> per instance: its first entry in `lights`, gpu::kInvalidIndex if it does
    // not emit. Written together with `materials` and `lights`, so the three always agree.
    rhi::BufferHandle instanceLights;
    u32 lightCount = 0;
    float lightPower = 0.0f; // total emitted power of lightCount triangles (watts-like, luminance * area * pi)
    // StructuredBuffer<gpu::LightGroup>, one per emissive instance (at least one element), written with
    // `lights`; `lightGroups` is the same on the CPU (empty without emitters), and `lightTriangles`
    // the triangles of `lights`.
    rhi::BufferHandle lightGroupTable;
    std::vector<gpu::LightGroup> lightGroups;
    std::vector<gpu::LightTriangle> lightTriangles;
    float3 boundsMin{}; // the box around the geometry (SceneBounds)
    float3 boundsMax{};
    gpu::SkyData sky{};         // the sun and how to read skyTable (uniform radiance when width == 0)
    rhi::BufferHandle skyTable; // StructuredBuffer<float>: 3 per texel, at least 3
    // The aerial perspective tables (RGBA16F Texture3D, SkyShared.h; none without a physical sky).
    // Their bindless indices in `sky` are left to the features.
    rhi::TextureHandle aerialInscatter;
    rhi::TextureHandle aerialTransmittance;
    rhi::TextureHandle aerialMultiple;
    // The cloud layer (enabled == 0: none, and no resources). Its bindless indices are left to the
    // features: they read the base and detail textures (R8_UNORM Texture3D) and the majorants
    // (StructuredBuffer<float>) laid out as CloudShared.h describes.
    gpu::CloudData clouds{};
    rhi::TextureHandle cloudBase;
    rhi::TextureHandle cloudDetail;
    rhi::BufferHandle cloudMajorants;
    // The volumes that are enabled and loaded, in the order of SceneDesc::volumes, with the bindless
    // indices of their density (R16_FLOAT Texture3D) and majorants (StructuredBuffer<float>) filled
    // in, as VolumeShared.h lays them out; `volumeTable` holds the same on the GPU
    // (StructuredBuffer<gpu::VolumeData>; none without volumes).
    std::vector<gpu::VolumeData> volumes;
    rhi::BufferHandle volumeTable;
    // Their real-time view (VolumeBricksShared.h), in the same order and with the bindless indices of
    // the bricks and the occlusion texture filled in: a gpu::VolumeMarchData per volume in
    // `volumeMarchTable` and its kVolumeLevels gpu::VolumeBrickLevel in `volumeLevelTable`
    // (StructuredBuffers; none without volumes).
    std::vector<gpu::VolumeMarchData> volumeMarch;
    std::vector<gpu::VolumeBrickLevel> volumeLevels;
    rhi::BufferHandle volumeMarchTable;
    rhi::BufferHandle volumeLevelTable;
    // The fog's media (SceneDesc::fog; shader/FogShared.h, docs/architecture.md §8.38), relative to the render origin:
    // the layer, the fog volumes, the fluids (whose densities FluidScene moves on the GPU every frame: kFogGrid, their
    // textures' bindless indices filled in), and the same on the GPU (StructuredBuffer<gpu::FogMedium>; none without
    // fog). Their noise drifts at `fogWind` (m/s: the dynamics' wind times Fog::drift).
    std::vector<gpu::FogMedium> fog;
    rhi::BufferHandle fogTable;
    float3 fogWind{};
    u64 version = 0; // bumped whenever anything that changes the image changes
    // Bumped when clustered meshes' groups stream in or out (their level of detail changed): what is
    // rendered from the geometry itself starts again (accumulated images, shadow maps), but not the reuse
    // of earlier frames (ReSTIR, denoisers, radiance caches), whose per-pixel checks take a level of detail
    // changing under them like any other motion. (As part of `version` it reset all of them in every frame a
    // moving camera streamed: no temporal reuse at all, the image shimmering and a frame 14 ms slower.)
    u64 geometryVersion = 0;
    // Bumped in frames the scene's dynamics (Dynamics.h) may have moved instances (InstanceData::flags &
    // kInstanceMoving, whose previousToWorld give their motion): an accumulated image starts again, while the reuse of
    // earlier frames follows them through their motion vectors.
    u64 motionVersion = 0;
    // Bumped in frames the fluids stepped (FluidScene): an accumulated image starts again (nothing else depends on it).
    u64 fluidVersion = 0;
    // Instances that move are in view: movers, leaves, sea or thrown balls (a rasterized first surface's shadow maps
    // leave them out and trace them instead; kFlagRasterMovers).
    bool movers = false;
    // The render origin (docs/architecture.md §8.29): the world position of the GPU's (0, 0, 0). Every position the
    // GPU sees, the camera's included, is relative to it; a scene with a world moves it after the camera in steps
    // (Scene::FollowCamera). Features that keep positions from frame to frame (a previous camera) move them by the old
    // origin minus the new one (FollowOrigin).
    WorldPosition origin;
    // What a position of the description (`desc`: its instances' transforms, its bounds) adds to be the GPU's.
    float3 DescriptionToGpu() const { return desc ? (desc->origin - origin).ToFloat() : float3(0.0f, 0.0f, 0.0f); }
};

// Moves a camera kept from an earlier frame to this frame's render origin (GpuScene::origin) and remembers the origin
// in `kept`: its position stays where it was in the world.
inline void FollowOrigin(Camera& camera, WorldPosition& kept, const WorldPosition& origin)
{
    if (!(kept == origin))
    {
        const WorldPosition p = kept + camera.position - origin;
        camera.position = p.ToFloat();
        kept = origin;
    }
}

class Scene
{
public:
    // Streams geometry and textures to the GPU on the copy queue and builds the acceleration structures on
    // the graphics queue, which waits for the copies on the GPU: the CPU does not wait, and graphics work
    // submitted afterwards sees the whole scene. Update() streams what it rebuilds the same way.
    // `clusters`: how its clustered meshes (if any) stream; their pools are made with these sizes. `terrain` the same
    // for its terrain.
    Scene(rhi::Device& device, SceneDesc desc, const ClusterSettings& clusters = {},
          const TerrainSettings& terrain = {});
    ~Scene();
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    const GpuScene& Get() const { return mGpu; }
    const SceneDesc& Desc() const { return mDesc; }

    // Editing, on the frame thread between frames. Changes reach the GPU at the next Update().
    void SetMaterial(u32 index, const Material& material);
    void SetEnvironment(float3 radiance);
    void SetSky(const Sky& sky);          // rebuilds the sky table at the next Update() (about 0.1 s)
    void SetClouds(const Clouds& clouds); // rebakes them at the next Update() (about 0.2 s)
    // Rebuilds the volumes that changed at the next Update(): one whose source (file, grid, resolution,
    // seed) changed reads it again, one whose optics or placement changed reuses its voxels.
    void SetVolumes(std::vector<Volume> volumes);
    void SetVolume(u32 index, const Volume& volume);
    // The fog (Fog.h): its media from the next Update(); a fluid whose box or resolution changed starts again empty.
    void SetFog(const Fog& fog);
    // The fluids' simulation (FluidScene): what the last frame stepped.
    FluidStats GetFluidStats() const;
    // Why SceneDesc::volumes[index]'s file gave no volume at the last Update() (empty when it loaded,
    // or is disabled).
    std::string_view VolumeError(size_t index) const;
    void Update();

    // The sky table, the clouds and the volumes take 0.1 s to seconds of CPU work to rebuild. By default
    // Update() rebuilds them before it returns (aircli and the tests see every edit in the next frame).
    // With async rebuilds (the editor), Update() rebuilds them as Background tasks, off the frame thread,
    // and the scene keeps the previous ones until a rebuild finished: each Update() swaps in what
    // finished since the last one (uploading it on the copy queue as an edit does) and starts what still
    // differs from the description. The first build of each is always made before Update() returns.
    void SetAsyncRebuilds(bool async) { mAsyncRebuilds = async; }
    // Something is being rebuilt off the frame thread.
    bool IsRebuilding() const;

    u64 GetGeometryBytes() const { return mGeometryBytes; }
    u32 GetTriangleCount() const { return mTriangleCount; }

    // Clustered meshes (SceneDesc::clusterGeometry): their level of detail and streaming. Settings take
    // effect at the next frame (pool sizes only before the first).
    void SetClusterSettings(const ClusterSettings& settings);
    const ClusterSettings& GetClusterSettings() const { return mClusterSettings; }
    ClusterStats GetClusterStats() const;
    // Groups still being read, uploaded or built, or needed and waiting for them: the clustered meshes'
    // detail is still coming in (an offline render waits for this to end before it accumulates). With a world, also
    // its cells near the camera that are not all in yet.
    bool IsStreamingClusters() const;
    // A world's cells (SceneDesc::world): what is loaded, and this frame's changes (zero without a world).
    WorldStats GetWorldStats() const;
    // The render origin follows the camera (docs/architecture.md §8.29), called before a frame with the camera it
    // renders: once the camera is farther than the reach (metres, horizontally) from the origin, the origin moves to
    // the camera's position rounded to kOriginStep and the camera moves back by as much (it stays where it was in the
    // world), and the next frame sees everything relative to the new origin: instances, lights, volumes, and the
    // dynamics' bodies (moved on the GPU, with no reset). True when it moved. Call it before Update (which writes the
    // moved lights). Only a scene with a world of clustered meshes or a terrain moves it. Reach 0: the origin at the
    // world's zero, to measure what precision a float keeps there.
    bool FollowCamera(Camera& camera);
    void SetOriginReach(double metres) { mOriginReach = metres; }
    // The render origin in the description's coordinates: a camera of the GPU's is there plus its position.
    WorldPosition RenderOrigin() const { return mOrigin; }
    static constexpr double kOriginStep = 1024.0;

    // The terrain (SceneDesc::terrain): its streaming, as for the clustered meshes; settings take effect at the next
    // frame (pool sizes only when the scene is made).
    void SetTerrainSettings(const TerrainSettings& settings);
    TerrainStats GetTerrainStats() const;
    bool IsStreamingTerrain() const;

    // The sea (SceneDesc::sea): how it is made from frame to frame, from the next frame (maxNodes only before the
    // first), and what the last frame made. It moves on by SetTimeStep's seconds a frame.
    void SetCoast(const struct CoastalState& state);
    void SetOceanSettings(const OceanSettings& settings);
    const OceanSettings& GetOceanSettings() const { return mOceanSettings; }
    OceanStats GetOceanStats() const;

    // A mover's object-to-world transform in the description's coordinates, before FollowCamera / Update. Only
    // the last pose set between rendered frames contributes to motion. False for a bad index or invalid transform.
    bool SetMoverTransform(u32 instance, const float (&transform)[3][4]);

    // Absolute clip time, or an explicit set of model-space joint matrices. Like movers, only
    // the last pose submitted before rendering contributes to motion. SetFigureTime resumes clip playback.
    void SetFigureTime(u32 figure, float seconds);
    bool SetFigurePose(u32 figure, std::span<const gpu::JointMatrix> model);
    // Rebuild after a joint has travelled this fraction of the figure extent. A zero
    // triangle budget always refits. A zero distance asks for a rebuild on every pose.
    void SetFigureRebuildPolicy(float distance, u32 triangles);
    const FigureStats& GetFigureStats() const;

    // The dynamics (SceneDesc::dynamics, docs/architecture.md §8.28), from the next frame on: the wind, the walker
    // under the camera (or under `eyes`, where its eyes are: a scripted walk), how many seconds the next frames advance
    // the simulation (0: it holds still; aircli steps a fixed time per frame, the editor the time between its frames,
    // at most 50 ms), a ball thrown (the next of Dynamics::ballCount, round robin; false without balls or with too many
    // throws this frame). Positions are relative to the render origin, like the camera's.
    void SetWind(const Wind& wind);
    void SetWalker(bool on, std::optional<float3> eyes = std::nullopt);
    void SetTimeStep(float seconds);
    bool Throw(float3 position, float3 velocity, float radius);
    DynamicsStats GetDynamicsStats() const;
    // The forest's instances as the GPU last reported them (none without a forest managed on the GPU).
    std::optional<ForestStats> GetForestStats() const;
    // Every leaf's state as the GPU holds it now (waits for the device; none without dynamics).
    std::vector<gpu::LeafState> ReadLeaves();

private:
    friend class FigureScene;
    void Upload();
    // Instance i of the description as the GPU holds it, relative to the render origin.
    void MakeRegularInstance(size_t i, gpu::InstanceData& data, rhi::TlasInstance& tlas) const;
    // A forest's part of a plant (SceneDesc::forest) as the TLAS holds it in `slot`, relative to the render origin.
    void MakeForestInstance(const ForestInstance& in, u32 slot, rhi::TlasInstance& tlas) const;
    // The forest's tables (ForestShared.h): its parts, and unless `onGpu` (a ForestScene keeps them) its plants and the
    // slots of mForestInstances.
    void MakeForestTables(bool onGpu);
    // The header of the forest's tables, the scene's last InstanceData.
    gpu::InstanceData ForestHeader() const;
    bool CanMoveOrigin() const;
    void MoveOrigin(const WorldPosition& origin);
    void UploadTextures();
    void WriteDynamicData();
    // Device-local resources filled through mUploads, in SRVCompute for the graphics queue's work submitted
    // after the next mUploads->MakeAvailable(). Invalid (and logged) when out of memory.
    rhi::BufferHandle UploadBuffer(rhi::BufferDesc desc, const void* data, u64 size);
    // One mip; mip 0 of a 2D texture or every slice of a 3D one, tightly packed.
    rhi::TextureHandle UploadTexture(rhi::TextureDesc desc, const void* texels);
    // Every layer's mips, layer by layer (subresources[layer * desc.mipLevels + mip]), tightly packed.
    rhi::TextureHandle UploadTexture(rhi::TextureDesc desc, std::span<const std::span<const u8>> subresources);

    struct GpuMesh
    {
        rhi::BufferHandle vertices;
        rhi::BufferHandle indices;
        rhi::AccelStructHandle blas;
    };

    rhi::Device& mDevice;
    std::unique_ptr<UploadQueue> mUploads;
    SceneDesc mDesc;
    GpuScene mGpu;
    std::vector<GpuMesh> mMeshes;
    std::vector<rhi::TextureHandle> mTextures;  // colour, surface and normal spread per set
    std::vector<rhi::BufferHandle> mPlantCards; // per SceneDesc::plantCards entry: its table (PlantCardTableWords)
    rhi::BufferHandle mForestPlants;            // the forest's tables (ForestShared.h)
    rhi::BufferHandle mForestParts;
    rhi::BufferHandle mForestBones;
    rhi::BufferHandle mForestBoneParents;
    rhi::BufferHandle mForestWind;  // gpu::PlantWindFrame: calm without a ForestScene, which writes it every frame
    rhi::BufferHandle mForestSlots; // without a ForestScene: the slots of the instances chosen for the camera
    std::vector<ForestInstance> mForestInstances; // ...those instances
    rhi::BufferHandle mInstances;
    // Host-visible rings, one slot per frame in flight + 1, so writing a slot never races the GPU.
    std::vector<rhi::BufferHandle> mMaterialRing;
    std::vector<rhi::BufferHandle> mLightRing;
    std::vector<u32> mLightRingCapacity;
    std::vector<rhi::BufferHandle> mLightTreeRing;
    std::vector<u32> mLightTreeRingCapacity;
    std::vector<rhi::BufferHandle> mInstanceLightRing;
    std::vector<rhi::BufferHandle> mLightGroupRing;
    std::vector<u32> mLightGroupRingCapacity;
    std::vector<rhi::BufferHandle> mSkyRing;
    std::vector<u32> mSkyRingCapacity;
    std::vector<rhi::BufferHandle> mFogRing;
    void WriteFog();
    SkyTable mSkyTable; // of mSkyTableFor
    Sky mSkyTableFor;
    bool mSkyTableBuilt = false;
    // The cloud and aerial perspective resources never change once written: new clouds or a new sky
    // get new ones.
    void DestroyClouds(bool keepDetail = false);
    void DestroyAerial();
    void UpdateVolumes();
    Clouds mCloudsFor;
    bool mCloudsBuilt = false;
    // One per SceneDesc::volumes entry, built from `desc`; they too never change once uploaded.
    struct LoadedVolume
    {
        Volume desc;
        gpu::VolumeData data{}; // enabled == 0: none (disabled, or its file could not be read)
        rhi::TextureHandle density;
        rhi::BufferHandle majorants;
        // The bricks: per level its indirection, distances, bricks and ranges, and the occlusion
        // texture; `march` and `levels` with their bindless indices (march.levels is set with the table).
        std::vector<rhi::BufferHandle> brickBuffers;
        rhi::TextureHandle ao;
        gpu::VolumeMarchData march{};
        gpu::VolumeBrickLevel levels[gpu::kVolumeLevels]{};
        std::string error;
        // The voxels its file or plume gave, kept (up to 512 MiB over all volumes) for edits of the
        // optics or the placement, which then need no new read of the file; shared by the volumes
        // with the same source.
        std::shared_ptr<const VolumeGrid> grid;
    };
    void DestroyVolume(LoadedVolume& volume);
    std::vector<LoadedVolume> mVolumes;
    bool mVolumesBuilt = false;

    // Rebuilding is split into pure CPU work, which may run on any thread (the Build* functions), and
    // the uploads and the swap, which stay on the frame thread (Apply*). A rebuild's task writes only its
    // result; the frame thread reads it once the task completed (the hand-over, no lock).
    struct SkyBuild
    {
        Sky sky;
        float3 environment{};
        SkyTable table;
    };
    struct CloudBuild
    {
        Clouds clouds;
        CloudVolume volume;
    };
    struct VolumeJob // one volume to build from its source
    {
        size_t index = 0; // in the description's volumes
        Volume desc;
        std::shared_ptr<const VolumeGrid> grid; // the voxels of a kept volume with the same source, if any
        size_t gridFrom = ~size_t(0);           // else the job whose grid to share (same source), if any
        std::optional<VolumeResources> built;   // none: disabled, or its source could not be read
        std::string error;
    };
    struct VolumeBuild
    {
        std::vector<Volume> descs;
        std::vector<VolumeJob> jobs;
    };
    template <typename T> struct Rebuild
    {
        TaskHandle task;
        std::unique_ptr<T> result;
        bool IsDone() const { return task.IsValid() && task.IsCompleted(); }
    };
    void ApplySky(SkyTable table, const Sky& sky);
    void ApplyClouds(const CloudVolume& volume, const Clouds& clouds);
    std::vector<VolumeJob> PlanVolumes(const std::vector<Volume>& descs) const;
    static void BuildVolumeJobs(std::vector<VolumeJob>& jobs); // any thread: reads files, builds bricks
    void ApplyVolumes(const std::vector<Volume>& descs, std::vector<VolumeJob>& jobs);
    // The volume tables the GPU reads, from the loaded volumes placed relative to the render origin.
    void UploadVolumeTables();
    void WaitForRebuilds();
    bool mAsyncRebuilds = false;
    Rebuild<SkyBuild> mSkyRebuild;
    Rebuild<CloudBuild> mCloudRebuild;
    Rebuild<VolumeBuild> mVolumeRebuild;
    u32 mRingSlot = 0;
    bool mDirty = true;
    // The render origin moved: the next Update writes the lights again and hands the volume tables written again to the
    // graphics queue (no version bump).
    bool mOriginMoved = false;
    u64 mGeometryBytes = 0;
    u32 mTriangleCount = 0;
    ClusterSettings mClusterSettings;
    std::unique_ptr<class ClusterOpacityMicromapSet> mClusterMicromaps; // outlives mClusters, whose CLAS link it
    std::unique_ptr<class ClusterScene> mClusters;                      // with clustered meshes
    std::unique_ptr<class FigureScene> mFigures;                        // with live skeletal animation
    std::unique_ptr<class DynamicScene> mDynamics;                      // with GPU dynamics or CPU movers
    std::unique_ptr<class OpacityMicromapSet> mMicromaps; // with cut out meshes, where the device has them
    std::unique_ptr<class WorldStreamer> mWorld;          // with a world of cells
    WorldPosition mOrigin; // the render origin in the description's coordinates (GpuScene::origin - desc.origin)
    double mOriginReach = 1024.0;
    bool mOriginPlaced = false; // FollowCamera put it on the world's grid
    float3 mBoundsMin;          // the description's bounds (GpuScene's are relative to the render origin)
    float3 mBoundsMax;
    // The InstanceData entries: the regular instances, the clustered ones, a world's slots, the terrain.
    size_t InstanceCount() const;
    TerrainSettings mTerrainSettings;
    std::unique_ptr<class TerrainScene> mTerrain; // with a terrain
    OceanSettings mOceanSettings;
    std::unique_ptr<class OceanScene> mOcean;   // with a sea
    std::unique_ptr<class FluidScene> mFluids;  // with fluids (Fog::fluids)
    std::unique_ptr<class ForestScene> mForest; // with a forest, where the device has a partitioned TLAS
};

} // namespace air::renderer
