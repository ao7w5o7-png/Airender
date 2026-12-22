// Camera math, mesh builders and the built-in scenes.

#include "air/renderer/Scene.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Glass.h"
#include "air/renderer/PlantCards.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/World.h"
#include "air/renderer/shader/ForestShared.h"

#include "GlassScenes.h"
#include "SceneBuilders.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <numbers>

namespace air::renderer
{

using hlsl::cross;
using hlsl::dot;
using hlsl::normalize;

float3 Camera::Forward() const
{
    return {-std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)};
}

float3 Camera::Right() const
{
    return {std::cos(yaw), 0.0f, -std::sin(yaw)};
}

float3 Camera::Up() const
{
    return cross(Right(), Forward());
}

Camera AuxViewCamera(float3 position, u32 face)
{
    constexpr float kHalfPi = 1.57079632679f;
    // Yaw and pitch that look along each axis (Forward() above).
    constexpr float kYaw[6] = {-kHalfPi, kHalfPi, 0.0f, 0.0f, 2.0f * kHalfPi, 0.0f};
    constexpr float kPitch[6] = {0.0f, 0.0f, kHalfPi, -kHalfPi, 0.0f, 0.0f};
    Camera camera;
    camera.position = position;
    camera.yaw = kYaw[face % 6];
    camera.pitch = kPitch[face % 6];
    camera.verticalFov = kHalfPi;
    return camera;
}

float ExposureScale(float ev100)
{
    return 1.0f / (1.2f * std::exp2(ev100));
}

gpu::MaterialData Material::ToGpu() const
{
    gpu::MaterialData out{};
    out.baseColor = baseColor;
    out.roughness = roughness;
    out.metallic = metallic;
    const float luminance = dot(emissionColor, float3(0.2126f, 0.7152f, 0.0722f));
    out.emission = luminance > 0.0f && emissionNits > 0.0f ? emissionColor * (emissionNits / luminance) : float3(0.0f);
    out.textureSet = textures == kNoTextures ? gpu::kInvalidIndex : textures;
    out.uvScale = uvScale;
    out.coat = coat ? 1u : 0u;
    out.coatRoughness = coatRoughness;
    out.coatColor = coatColor;
    out.flakes = coat ? flakes : 0.0f;
    out.flakeRoughness = flakeRoughness;
    out.flakeColor = flakeColor;
    out.subsurfaceRadius = coat || metallic > 0.0f ? float3(0.0f) : subsurfaceRadius;
    out.subsurfaceAnisotropy = subsurfaceAnisotropy;
    out.mirror = mirror && !coat && out.subsurfaceRadius == float3(0.0f) ? 1u : 0u;
    out.alphaCutoff = textures == kNoTextures ? 0.0f : alphaCutoff;
    out.undersideOffset = textures == kNoTextures ? 0.0f : undersideOffset;
    out.translucency = std::clamp(translucency, 0.0f, 1.0f);
    out.specularCut = 1.0f - std::clamp(specular, 0.0f, 1.0f);
    out.ripples = std::max(ripples, 0.0f);
    out.plantCards = gpu::kInvalidIndex; // the scene's buffer (Scene::WriteDynamicData)
    if (water)
    {
        out.metallic = 0.0f;
        out.coat = 0u;
        out.flakes = 0.0f;
        out.subsurfaceRadius = float3(0.0f);
        out.mirror = 0u;
        out.alphaCutoff = 0.0f;
        out.specularCut = 0.0f;
        out.waterIor = waterIor;
        out.waterAbsorption = waterAbsorption;
        out.waterScattering = waterScattering;
        out.waterAnisotropy = waterAnisotropy;
        out.foam = foam;
        out.foamColor = foamColor;
    }
    else if (IsThinGlass(*this))
    {
        out.waterIor = waterIor;
        out.waterAbsorption.x = waterAbsorption.x;
    }
    return out;
}

Mesh MakeQuad(std::string name, float3 p0, float3 p1, float3 p2, float3 p3, float3 normal)
{
    Mesh mesh;
    mesh.name = std::move(name);
    const float3 n = normalize(normal);
    for (const float3& p : {p0, p1, p2, p3})
    {
        mesh.vertices.push_back({p, 0.0f, n, 0.0f});
    }
    mesh.vertices[1].u = mesh.vertices[2].u = 1.0f;
    mesh.vertices[2].v = mesh.vertices[3].v = 1.0f;
    if (dot(cross(p1 - p0, p2 - p0), n) >= 0.0f)
    {
        mesh.indices = {0, 1, 2, 0, 2, 3};
    }
    else
    {
        mesh.indices = {0, 2, 1, 0, 3, 2};
    }
    return mesh;
}

Mesh MakeBox(std::string name, float3 h)
{
    Mesh mesh;
    mesh.name = std::move(name);
    // For each face: normal and two tangent axes; corners = n*h +- t*h +- b*h.
    const float3 axes[6][3] = {
        {{1, 0, 0}, {0, 0, -1}, {0, 1, 0}}, {{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}}, {{0, 1, 0}, {1, 0, 0}, {0, 0, -1}},
        {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}, {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}},  {{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}},
    };
    for (const auto& face : axes)
    {
        const float3 n = face[0] * h;
        const float3 t = face[1] * h;
        const float3 b = face[2] * h;
        Mesh quad = MakeQuad("", n - t - b, n + t - b, n + t + b, n - t + b, face[0]);
        const u32 base = u32(mesh.vertices.size());
        mesh.vertices.insert(mesh.vertices.end(), quad.vertices.begin(), quad.vertices.end());
        for (u32 index : quad.indices)
        {
            mesh.indices.push_back(base + index);
        }
    }
    return mesh;
}

Mesh MakeSphere(std::string name, float radius, u32 segments)
{
    Mesh mesh;
    mesh.name = std::move(name);
    const u32 rings = std::max(segments / 2, 2u);
    const u32 columns = std::max(segments, 3u);
    for (u32 r = 0; r <= rings; ++r)
    {
        const float theta = std::numbers::pi_v<float> * float(r) / float(rings);
        for (u32 c = 0; c <= columns; ++c)
        {
            const float phi = 2.0f * std::numbers::pi_v<float> * float(c) / float(columns);
            const float3 n(std::sin(theta) * std::cos(phi), std::cos(theta), -std::sin(theta) * std::sin(phi));
            mesh.vertices.push_back({n * radius, float(c) / float(columns), n, float(r) / float(rings)});
        }
    }
    const u32 stride = columns + 1;
    for (u32 r = 0; r < rings; ++r)
    {
        for (u32 c = 0; c < columns; ++c)
        {
            const u32 a = r * stride + c;
            const u32 b = a + stride;
            // Counter-clockwise seen from outside: cross(e1, e2) points outward.
            if (r != 0)
            {
                mesh.indices.insert(mesh.indices.end(), {a, b, a + 1});
            }
            if (r != rings - 1)
            {
                mesh.indices.insert(mesh.indices.end(), {a + 1, b, b + 1});
            }
        }
    }
    return mesh;
}

void SetTransform(Instance& instance, float3 translation, float yawRadians, float scale)
{
    const float c = std::cos(yawRadians) * scale;
    const float s = std::sin(yawRadians) * scale;
    const float rows[3][4] = {
        {c, 0.0f, s, translation.x},
        {0.0f, scale, 0.0f, translation.y},
        {-s, 0.0f, c, translation.z},
    };
    std::copy(&rows[0][0], &rows[0][0] + 12, &instance.transform[0][0]);
}

namespace detail
{

u32 AddMaterial(SceneDesc& scene, Material material)
{
    scene.materials.push_back(std::move(material));
    return u32(scene.materials.size() - 1);
}

u32 AddMesh(SceneDesc& scene, Mesh mesh)
{
    scene.meshes.push_back(std::move(mesh));
    return u32(scene.meshes.size() - 1);
}

Instance& AddInstance(SceneDesc& scene, std::string name, u32 mesh, u32 material)
{
    Instance instance;
    instance.name = std::move(name);
    instance.mesh = mesh;
    instance.material = material;
    scene.instances.push_back(instance);
    return scene.instances.back();
}

void LookAt(Camera& camera, float3 eye, float3 target)
{
    const float3 d = normalize(target - eye);
    camera.position = eye;
    camera.yaw = std::atan2(-d.x, -d.z);
    camera.pitch = std::asin(std::clamp(d.y, -1.0f, 1.0f));
}

Mesh MakeDisc(std::string name, float3 center, float3 normal, float radius, u32 segments)
{
    Mesh mesh;
    mesh.name = std::move(name);
    const float3 n = normalize(normal);
    // Any tangent frame; the fan is wound so that cross(e1, e2) points along `normal`.
    const float3 helper = std::abs(n.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    const float3 t = normalize(cross(helper, n));
    const float3 b = cross(n, t);
    mesh.vertices.push_back({center, 0.5f, n, 0.5f});
    for (u32 i = 0; i < segments; ++i)
    {
        const float a = 2.0f * std::numbers::pi_v<float> * float(i) / float(segments);
        const float3 p = center + (t * std::cos(a) + b * std::sin(a)) * radius;
        mesh.vertices.push_back({p, 0.5f + 0.5f * std::cos(a), n, 0.5f + 0.5f * std::sin(a)});
    }
    for (u32 i = 0; i < segments; ++i)
    {
        const u32 a = 1 + i;
        const u32 c = 1 + (i + 1) % segments;
        if (dot(cross(mesh.vertices[a].position - center, mesh.vertices[c].position - center), n) >= 0.0f)
        {
            mesh.indices.insert(mesh.indices.end(), {0u, a, c});
        }
        else
        {
            mesh.indices.insert(mesh.indices.end(), {0u, c, a});
        }
    }
    return mesh;
}

float3 Hue(float h)
{
    const float r = std::clamp(std::abs(h * 6.0f - 3.0f) - 1.0f, 0.0f, 1.0f);
    const float g = std::clamp(2.0f - std::abs(h * 6.0f - 2.0f), 0.0f, 1.0f);
    const float b = std::clamp(2.0f - std::abs(h * 6.0f - 4.0f), 0.0f, 1.0f);
    return {r, g, b};
}

} // namespace detail

using namespace detail;

// A 2 m Cornell box (x, z in [-1, 1], y in [0, 2], open towards +z) lit by a 3000 nit ceiling
// panel, with a diffuse tall box and a rough gold sphere. Reflectances are those of the
// original Cornell measurements converted to linear sRGB.
SceneDesc MakeCornellBox()
{
    SceneDesc scene;
    scene.name = "cornell_box";
    const u32 white = AddMaterial(scene, {.name = "White", .baseColor = {0.725f, 0.71f, 0.68f}, .roughness = 0.9f});
    const u32 red = AddMaterial(scene, {.name = "Red", .baseColor = {0.63f, 0.065f, 0.05f}, .roughness = 0.9f});
    const u32 green = AddMaterial(scene, {.name = "Green", .baseColor = {0.14f, 0.45f, 0.091f}, .roughness = 0.9f});
    const u32 light = AddMaterial(scene, {.name = "Light",
                                          .baseColor = {0.78f, 0.78f, 0.78f},
                                          .roughness = 0.9f,
                                          .emissionColor = {1.0f, 0.85f, 0.65f},
                                          .emissionNits = 3000.0f});
    const u32 gold =
        AddMaterial(scene, {.name = "Gold", .baseColor = {1.0f, 0.71f, 0.29f}, .roughness = 0.3f, .metallic = 1.0f});

    const float3 up(0, 1, 0), down(0, -1, 0);
    AddInstance(scene, "Floor", AddMesh(scene, MakeQuad("Floor", {-1, 0, 1}, {1, 0, 1}, {1, 0, -1}, {-1, 0, -1}, up)),
                white);
    AddInstance(scene, "Ceiling",
                AddMesh(scene, MakeQuad("Ceiling", {-1, 2, 1}, {1, 2, 1}, {1, 2, -1}, {-1, 2, -1}, down)), white);
    AddInstance(scene, "BackWall",
                AddMesh(scene, MakeQuad("BackWall", {-1, 0, -1}, {1, 0, -1}, {1, 2, -1}, {-1, 2, -1}, {0, 0, 1})),
                white);
    AddInstance(scene, "LeftWall",
                AddMesh(scene, MakeQuad("LeftWall", {-1, 0, 1}, {-1, 0, -1}, {-1, 2, -1}, {-1, 2, 1}, {1, 0, 0})), red);
    AddInstance(scene, "RightWall",
                AddMesh(scene, MakeQuad("RightWall", {1, 0, 1}, {1, 0, -1}, {1, 2, -1}, {1, 2, 1}, {-1, 0, 0})), green);
    AddInstance(scene, "Light",
                AddMesh(scene, MakeQuad("Light", {-0.25f, 1.995f, 0.2f}, {0.25f, 1.995f, 0.2f}, {0.25f, 1.995f, -0.2f},
                                        {-0.25f, 1.995f, -0.2f}, down)),
                light);
    Instance& tall = AddInstance(scene, "TallBox", AddMesh(scene, MakeBox("TallBox", {0.3f, 0.6f, 0.3f})), white);
    SetTransform(tall, {-0.35f, 0.6f, -0.3f}, 0.3f);
    Instance& sphere = AddInstance(scene, "Sphere", AddMesh(scene, MakeSphere("Sphere", 0.35f, 64)), gold);
    SetTransform(sphere, {0.4f, 0.35f, 0.3f});

    scene.camera.position = {0.0f, 1.0f, 3.8f};
    scene.camera.verticalFov = 0.6911f; // 39.6 degrees
    scene.camera.ev100 = 8.0f;
    return scene;
}

// Two rows of spheres, roughness 0 .. 1: dielectric (front) and metal (back), in a uniform
// 1000 nit environment. Set pathtracer.furnace=true to make every material white: an
// energy-conserving BSDF then renders every sphere exactly as bright as the background.
SceneDesc MakeFurnaceScene()
{
    SceneDesc scene;
    scene.name = "furnace";
    const u32 sphere = AddMesh(scene, MakeSphere("Sphere", 0.2f, 64));
    for (u32 i = 0; i < 6; ++i)
    {
        const float roughness = float(i) / 5.0f;
        for (u32 metal = 0; metal < 2; ++metal)
        {
            const u32 material = AddMaterial(scene, {.name = std::format("{}{}", metal ? "Metal" : "Dielectric", i),
                                                     .baseColor = metal ? float3(0.95f, 0.64f, 0.54f) : float3(0.8f),
                                                     .roughness = roughness,
                                                     .metallic = metal ? 1.0f : 0.0f});
            Instance& instance = AddInstance(scene, scene.materials[material].name, sphere, material);
            SetTransform(instance, {-1.25f + 0.5f * float(i), 0.25f + 0.5f * float(metal), -0.5f * float(metal)});
        }
    }
    scene.environment = {1000.0f, 1000.0f, 1000.0f};
    scene.camera.position = {0.0f, 0.5f, 3.2f};
    scene.camera.pitch = -0.05f;
    scene.camera.verticalFov = 0.7f;
    scene.camera.ev100 = 9.0f;
    return scene;
}

namespace
{

struct BuiltinScene
{
    const char* name;
    SceneDesc (*make)();
    bool test; // a test scene: made by name, left out of the scene lists (the others are listed: Scene.h)
};

constexpr BuiltinScene kBuiltinScenes[] = {
    {"cornell_box", MakeCornellBox, false},
    // The others (Scene.h): the test scenes (true) and the showcases of the large worlds and the sea (false: listed).
    {"furnace", MakeFurnaceScene, true},
    {"glass", [] { return detail::glass::Showroom(false); }, true},
    {"glass_opaque", [] { return detail::glass::Showroom(true); }, true},
    {"glass_street", [] { return detail::glass::Street(false); }, true},
    {"glass_street_opaque", [] { return detail::glass::Street(true); }, true},
    {"glass_solid", detail::glass::Solids, true},
    {"veach_mis", detail::MakeVeachMis, true},
    {"many_lights", detail::MakeManyLights, true},
    {"sunset", detail::MakeSunset, true},
    {"cumulus", detail::MakeCumulus, true},
    {"cumulus_golden", detail::MakeGoldenCumulus, false},
    {"smoke", detail::MakeSmoke, true},
    {"braziers", detail::MakeBraziers, true},
    {"textured", detail::MakeTextured, true},
    {"coated", detail::MakeCoated, true},
    {"subsurface", detail::MakeSubsurface, true},
    {"pool", detail::MakePool, true},
    {"still_sea", detail::MakeStillSea, true},
    {"prop_world", [] { return MakePropWorld(); }, false},
    {"terrain", detail::MakeTerrain, true},
    {"terrain_ridge", detail::MakeTerrainRidge, true},
    {"terrain_vista", detail::MakeTerrainVista, false},
    {"terrain_boulders", detail::MakeTerrainBoulders, true},
    {"terrain_patch", detail::MakeTerrainPatch, true},
    {"terrain_patch_mesh", detail::MakeTerrainPatchMesh, true},
    {"terrain_snow", detail::MakeTerrainSnow, true},
    {"terrain_mud", detail::MakeTerrainMud, true},
    {"forest", detail::MakeForest, false},
    {"forest_mesh", detail::MakeForestMesh, true},
    {"forest_fog", detail::MakeForestFog, true},
    {"fog_lamps", detail::MakeFogLamps, true},
    {"fog_fluid", detail::MakeFogFluid, true},
    {"terrain_forest", detail::MakeTerrainForest, false},
    {"terrain_forest_edge", detail::MakeTerrainForestEdge, false},
    {"terrain_forest_vista", detail::MakeTerrainForestVista, false},
    {"woods", detail::MakeWoods, true},
    {"woods_full", detail::MakeWoodsFull, true},
    {"woods_bare", detail::MakeWoodsBare, true},
    {"woods_vista", detail::MakeWoodsVista, true},
    {"woods_gallery", detail::MakeWoodsGallery, true},
    {"woods_lods", detail::MakeWoodsLods, true},
    {"woods_lods_full", detail::MakeWoodsLodsFull, true},
    {"ocean", detail::MakeOcean, false},
    {"ocean_vista", detail::MakeOceanVista, false},
    {"coast", detail::MakeCoast, false},
    {"coast_cliff", detail::MakeCoastCliff, false},
    {"coast_vista", detail::MakeCoastVista, false},
};

} // namespace

std::vector<std::string> BuiltinSceneNames()
{
    std::vector<std::string> names;
    for (const BuiltinScene& scene : kBuiltinScenes)
    {
        names.emplace_back(scene.name);
    }
    return names;
}

bool IsTestScene(std::string_view name)
{
    for (const BuiltinScene& scene : kBuiltinScenes)
    {
        if (name == scene.name)
        {
            return scene.test;
        }
    }
    return false;
}

std::optional<SceneDesc> MakeBuiltinScene(std::string_view name)
{
    for (const BuiltinScene& scene : kBuiltinScenes)
    {
        if (name == scene.name)
        {
            return scene.make();
        }
    }
    return std::nullopt;
}

namespace
{

// The box around the terrain's samples.
void TerrainBounds(const SceneDesc& desc, float3& lo, float3& hi)
{
    if (!desc.terrain)
    {
        return;
    }
    const Terrain& t = *desc.terrain;
    const Terrain::Desc& d = t.GetDesc();
    lo = hlsl::min(lo, float3(d.originX, t.MinHeight(), d.originZ));
    hi = hlsl::max(hi, float3(d.originX + t.Size(), t.MaxHeight(), d.originZ + t.Size()));
}

// The box around clustered instances (their meshes' boxes, transformed).
void ClusterBounds(const SceneDesc& desc, float3& lo, float3& hi)
{
    if (!desc.clusterGeometry)
    {
        return;
    }
    for (const ClusterInstance& instance : desc.clusterInstances)
    {
        if (instance.mesh >= desc.clusterGeometry->meshes.size())
        {
            continue;
        }
        const ClusteredMesh& mesh = desc.clusterGeometry->meshes[instance.mesh];
        if (mesh.groups.empty())
        {
            continue;
        }
        for (int corner = 0; corner < 8; ++corner)
        {
            const float3 p((corner & 1) ? mesh.boundsMax.x : mesh.boundsMin.x,
                           (corner & 2) ? mesh.boundsMax.y : mesh.boundsMin.y,
                           (corner & 4) ? mesh.boundsMax.z : mesh.boundsMin.z);
            const float3 w = TransformPoint(instance.transform, p);
            lo = hlsl::min(lo, w);
            hi = hlsl::max(hi, w);
        }
    }
}

} // namespace

namespace
{

// The balls to throw (Dynamics.h) are out of sight until thrown: where the description puts them does not count.
bool HiddenUntilThrown(const SceneDesc& desc, size_t instance)
{
    return instance >= desc.dynamics.firstBall && instance - desc.dynamics.firstBall < desc.dynamics.ballCount;
}

} // namespace

float HighestPoint(const SceneDesc& desc)
{
    float highest = -1e30f;
    for (size_t i = 0; i < desc.instances.size(); ++i)
    {
        const Instance& instance = desc.instances[i];
        if (instance.mesh >= desc.meshes.size() || HiddenUntilThrown(desc, i))
        {
            continue;
        }
        for (const gpu::Vertex& v : desc.meshes[instance.mesh].vertices)
        {
            highest = std::max(highest, TransformPoint(instance.transform, v.position).y);
        }
    }
    float3 lo(1e30f);
    float3 hi(-1e30f);
    ClusterBounds(desc, lo, hi);
    TerrainBounds(desc, lo, hi);
    return std::max(highest, hi.y);
}

float HighestPointNear(const SceneDesc& desc, float3 centre, float radius)
{
    float highest = centre.y;
    const float radius2 = radius * radius;
    auto near = [&](float x, float z)
    {
        const float dx = x - centre.x;
        const float dz = z - centre.z;
        return dx * dx + dz * dz <= radius2;
    };
    for (size_t i = 0; i < desc.instances.size(); ++i)
    {
        const Instance& instance = desc.instances[i];
        if (instance.mesh >= desc.meshes.size() || HiddenUntilThrown(desc, i))
        {
            continue;
        }
        for (const gpu::Vertex& v : desc.meshes[instance.mesh].vertices)
        {
            const float3 p = TransformPoint(instance.transform, v.position);
            if (p.y > highest && near(p.x, p.z))
            {
                highest = p.y;
            }
        }
    }
    // Clustered instances by their boxes: those no wider than the circle that reach into it (a backdrop of
    // mountains kilometres wide around the scene is left out).
    if (desc.clusterGeometry)
    {
        for (const ClusterInstance& instance : desc.clusterInstances)
        {
            if (instance.mesh >= desc.clusterGeometry->meshes.size())
            {
                continue;
            }
            const ClusteredMesh& mesh = desc.clusterGeometry->meshes[instance.mesh];
            if (mesh.groups.empty())
            {
                continue;
            }
            float3 lo(1e30f);
            float3 hi(-1e30f);
            for (int corner = 0; corner < 8; ++corner)
            {
                const float3 p((corner & 1) ? mesh.boundsMax.x : mesh.boundsMin.x,
                               (corner & 2) ? mesh.boundsMax.y : mesh.boundsMin.y,
                               (corner & 4) ? mesh.boundsMax.z : mesh.boundsMin.z);
                const float3 w = TransformPoint(instance.transform, p);
                lo = hlsl::min(lo, w);
                hi = hlsl::max(hi, w);
            }
            if (hi.x - lo.x <= 2.0f * radius && hi.z - lo.z <= 2.0f * radius &&
                near(std::clamp(centre.x, lo.x, hi.x), std::clamp(centre.z, lo.z, hi.z)))
            {
                highest = std::max(highest, hi.y);
            }
        }
    }
    // The terrain at points 1/32 of the circle's width apart.
    if (desc.terrain)
    {
        const Terrain& t = *desc.terrain;
        const Terrain::Desc& d = t.GetDesc();
        for (int iz = 0; iz <= 32; ++iz)
        {
            for (int ix = 0; ix <= 32; ++ix)
            {
                const float x = centre.x + radius * (float(ix) / 16.0f - 1.0f);
                const float z = centre.z + radius * (float(iz) / 16.0f - 1.0f);
                if (near(x, z) && x >= d.originX && z >= d.originZ && x <= d.originX + t.Size() &&
                    z <= d.originZ + t.Size())
                {
                    highest = std::max(highest, t.HeightAt(x, z));
                }
            }
        }
    }
    return highest;
}

void SceneBounds(const SceneDesc& desc, float3& lo, float3& hi)
{
    lo = float3(1e30f);
    hi = float3(-1e30f);
    for (size_t i = 0; i < desc.instances.size(); ++i)
    {
        const Instance& instance = desc.instances[i];
        if (instance.mesh >= desc.meshes.size() || HiddenUntilThrown(desc, i))
        {
            continue;
        }
        for (const gpu::Vertex& v : desc.meshes[instance.mesh].vertices)
        {
            const float3 p = TransformPoint(instance.transform, v.position);
            lo = hlsl::min(lo, p);
            hi = hlsl::max(hi, p);
        }
    }
    ClusterBounds(desc, lo, hi);
    TerrainBounds(desc, lo, hi);
}

namespace
{

// A transform without shear whose axes have one length: what the dynamics write back for a leaf or a ball.
bool Uniform(const float m[3][4])
{
    const float3 x(m[0][0], m[1][0], m[2][0]);
    const float3 y(m[0][1], m[1][1], m[2][1]);
    const float3 z(m[0][2], m[1][2], m[2][2]);
    const float lx = hlsl::dot(x, x);
    const float ly = hlsl::dot(y, y);
    const float lz = hlsl::dot(z, z);
    const float largest = std::max({lx, ly, lz});
    const float tolerance = 0.04f * largest;
    return largest > 0.0f && std::abs(lx - ly) <= tolerance && std::abs(lx - lz) <= tolerance &&
           std::abs(hlsl::dot(x, y)) <= tolerance && std::abs(hlsl::dot(x, z)) <= tolerance &&
           std::abs(hlsl::dot(y, z)) <= tolerance && hlsl::dot(hlsl::cross(x, y), z) > 0.0f;
}

std::string ValidateDynamics(const SceneDesc& desc)
{
    const Dynamics& d = desc.dynamics;
    const auto inside = [&](u32 first, u32 count) { return u64(first) + count <= desc.instances.size(); };
    if (!inside(d.firstLeaf, d.leafCount) || !inside(d.firstBall, d.ballCount))
    {
        return "dynamics: the leaves and balls must be instances of the scene";
    }
    if (!inside(desc.firstMover, desc.moverCount))
    {
        return "movers must be regular instances of the scene";
    }
    for (u32 j = 0; j < desc.moverCount; ++j)
    {
        const u32 i = desc.firstMover + j;
        const Instance& instance = desc.instances[i];
        const Material& material = desc.materials[instance.material];
        if ((i >= d.firstLeaf && i - d.firstLeaf < d.leafCount) || (i >= d.firstBall && i - d.firstBall < d.ballCount))
        {
            return "movers cannot overlap simulated bodies";
        }
        if (material.water || material.emissionNits > 0.0f || !ValidInstanceTransform(instance.transform))
        {
            return std::format("mover '{}' needs a valid transform and a non-emitting, non-water material",
                               instance.name);
        }
    }
    if (d.leafCount > 0 && d.ballCount > 0 && d.firstLeaf < d.firstBall + d.ballCount &&
        d.firstBall < d.firstLeaf + d.leafCount)
    {
        return "dynamics: the leaves' and the balls' instances overlap";
    }
    if (d.ballCount > gpu::kMaxBalls)
    {
        return std::format("dynamics: {} balls, at most {}", d.ballCount, gpu::kMaxBalls);
    }
    for (size_t i = 0; i < d.dropped.size(); ++i)
    {
        if (d.dropped[i] >= d.leafCount || (i > 0 && d.dropped[i] <= d.dropped[i - 1]))
        {
            return "dynamics: the dropped leaves must be leaf indices, sorted, each once";
        }
    }
    if (d.reach.size() > d.dropped.size() || !std::ranges::all_of(d.reach, [](float r) { return r > 0.0f; }))
    {
        return "dynamics: a dropped leaf's reach must be > 0 (one per dropped leaf at most)";
    }
    if (!(d.leafDensity > 0.0f) || !(d.ballMass > 0.0f))
    {
        return "dynamics: the leaves' density and the balls' mass must be > 0";
    }
    const Wind& w = d.wind;
    if (!(w.speed >= 0.0f && w.speed <= 60.0f) || !std::isfinite(w.heading) ||
        !(w.gustiness >= 0.0f && w.gustiness <= 2.0f) || !(w.turbulence >= 0.0f && w.turbulence <= 2.0f) ||
        !(w.gustSize > 0.0f) || !(w.eddySize > 0.0f))
    {
        return "wind: needs a speed of 0 to 60 m/s, gustiness and turbulence in [0, 2], gust and eddy sizes > 0";
    }
    std::vector<u8> checked(desc.meshes.size(), 0);
    for (u32 i = 0; i < d.leafCount + d.ballCount; ++i)
    {
        const bool leaf = i < d.leafCount;
        const Instance& instance = desc.instances[leaf ? d.firstLeaf + i : d.firstBall + (i - d.leafCount)];
        if (!Uniform(instance.transform))
        {
            return std::format("dynamics: '{}' must be placed by a rotation, a uniform scale and a translation",
                               instance.name);
        }
        if (leaf && !checked[instance.mesh])
        {
            checked[instance.mesh] = 1;
            const gpu::LeafShape shape = LeafShapeOf(desc.meshes[instance.mesh]);
            if (!(shape.halfLength > 0.0f && shape.halfWidth > 0.0f && shape.area > 0.0f))
            {
                return std::format("dynamics: leaf mesh '{}' must lie in the x-z plane around its middle",
                                   desc.meshes[instance.mesh].name);
            }
        }
    }
    return {};
}

} // namespace

std::string Validate(const SceneDesc& desc)
{
    if (desc.coast.enabled != 0.f)
    {
        const auto& c = desc.coast;
        for (float value : std::bit_cast<std::array<float, 45>>(c))
        {
            if (!std::isfinite(value))
                return "coast: parameters must be finite";
        }
        if (!(c.offshoreWidth > 0.f && c.shelterAlongWidth > 0.f && c.shelterSideWidth > 0.f && c.exposureWidth > 0.f &&
              c.crossingWidth > 0.f) ||
            c.shoreRadius < 0.f || c.shelterHalfWidth < 0.f || c.rippleWindReference < 0.f || c.meterRadius < 0.f ||
            (c.meterRadius > 0.f && c.meterWidth <= 0.f) || c.spoutRadius < 0.f || c.strikeSpanX < 0.f ||
            c.strikeSpanZ < 0.f)
            return "coast: ramp widths must be positive and optional radii, spans and wind reference nonnegative";
    }
    for (const Mesh& mesh : desc.meshes)
    {
        if (mesh.vertices.empty() || mesh.indices.empty() || mesh.indices.size() % 3 != 0)
        {
            return std::format("mesh '{}' needs vertices and a multiple of 3 indices", mesh.name);
        }
        for (u32 index : mesh.indices)
        {
            if (index >= mesh.vertices.size())
            {
                return std::format("mesh '{}' index {} out of range", mesh.name, index);
            }
        }
    }
    for (const Material& m : desc.materials)
    {
        if (!(m.roughness >= 0.0f && m.roughness <= 1.0f) || !(m.metallic >= 0.0f && m.metallic <= 1.0f) ||
            !(m.emissionNits >= 0.0f))
        {
            return std::format("material '{}': roughness and metallic must be in [0, 1], emission >= 0", m.name);
        }
        if (m.coat && (!(m.coatRoughness >= 0.0f && m.coatRoughness <= 1.0f) ||
                       !(std::min({m.coatColor.x, m.coatColor.y, m.coatColor.z}) >= 0.0f &&
                         std::max({m.coatColor.x, m.coatColor.y, m.coatColor.z}) <= 1.0f)))
        {
            return std::format("material '{}': coat roughness and colour must be in [0, 1]", m.name);
        }
        if (!(m.flakes >= 0.0f && m.flakes <= 1.0f) || !(m.flakeRoughness >= 0.0f && m.flakeRoughness <= 1.0f) ||
            !(std::min({m.flakeColor.x, m.flakeColor.y, m.flakeColor.z}) >= 0.0f &&
              std::max({m.flakeColor.x, m.flakeColor.y, m.flakeColor.z}) <= 1.0f))
        {
            return std::format("material '{}': flakes, their roughness and colour must be in [0, 1]", m.name);
        }
        if (!(std::min({m.subsurfaceRadius.x, m.subsurfaceRadius.y, m.subsurfaceRadius.z}) >= 0.0f) ||
            !(m.subsurfaceAnisotropy >= 0.0f && m.subsurfaceAnisotropy <= 0.9f) ||
            (std::max({m.subsurfaceRadius.x, m.subsurfaceRadius.y, m.subsurfaceRadius.z}) > 0.0f &&
             (m.metallic > 0.0f || m.coat)))
        {
            return std::format("material '{}': subsurface radius must be >= 0 and its anisotropy in [0, 0.9], on "
                               "a dielectric without a coat",
                               m.name);
        }
        if (m.textures != kNoTextures && m.textures >= desc.textureSets.size())
        {
            return std::format("material '{}' references missing textures {}", m.name, m.textures);
        }
        if (m.plantCards != kNoPlantCards && (m.plantCards >= desc.plantCards.size() || !desc.plantCards[m.plantCards]))
        {
            return std::format("material '{}' references missing plant cards {}", m.name, m.plantCards);
        }
        if (!(m.alphaCutoff >= 0.0f && m.alphaCutoff <= 1.0f) || (m.alphaCutoff > 0.0f && m.textures == kNoTextures))
        {
            return std::format("material '{}': an alpha cutoff (in [0, 1]) needs textures", m.name);
        }
        if (IsThinGlass(m) && (!(std::isfinite(m.waterIor) && -m.waterIor >= 1.0f) ||
                               !(m.waterAbsorption.x > 0.0f && m.waterAbsorption.x <= 1.0f) || m.emissionNits > 0.0f))
        {
            return std::format("material '{}': thin glass needs an index >= 1, transmission in (0, 1] and no emission",
                               m.name);
        }
        if (m.water &&
            (!(m.waterIor >= 1.0f && m.waterIor <= 2.0f) ||
             !(std::min({m.waterAbsorption.x, m.waterAbsorption.y, m.waterAbsorption.z}) >= 0.0f) ||
             !(std::min({m.waterScattering.x, m.waterScattering.y, m.waterScattering.z}) >= 0.0f) ||
             !(m.waterAnisotropy > -1.0f && m.waterAnisotropy < 1.0f) || !(m.foam >= 0.0f && m.foam <= 1.0f) ||
             !(std::min({m.foamColor.x, m.foamColor.y, m.foamColor.z}) >= 0.0f &&
               std::max({m.foamColor.x, m.foamColor.y, m.foamColor.z}) <= 1.0f) ||
             m.emissionNits > 0.0f || m.alphaCutoff > 0.0f))
        {
            return std::format("material '{}': water needs an index in [1, 2], absorption and scattering >= 0, "
                               "anisotropy in (-1, 1), foam and its colour in [0, 1], and no emission or cutout",
                               m.name);
        }
    }
    for (const MaterialTextures& t : desc.textureSets)
    {
        const size_t texels = size_t(t.width) * t.height;
        if (texels == 0 || t.color.size() != texels || t.surface.size() != texels)
        {
            return std::format("textures '{}' need {}x{} colour and surface texels", t.name, t.width, t.height);
        }
    }
    for (const Instance& instance : desc.instances)
    {
        if (instance.mesh >= desc.meshes.size() || instance.material >= desc.materials.size())
        {
            return std::format("instance '{}' references a missing mesh or material", instance.name);
        }
    }
    if (desc.forest)
    {
        const Forest& forest = *desc.forest;
        if (desc.clusterGeometry || desc.dynamics.Any() || desc.moverCount > 0 || desc.sea.enabled || desc.world)
        {
            return "a forest takes no clustered meshes, dynamics, movers, sea or world besides it";
        }
        for (const ForestPart& part : forest.parts)
        {
            if (part.mesh >= desc.meshes.size() || part.material >= desc.materials.size())
            {
                return "a forest's part references a missing mesh or material";
            }
        }
        for (const ForestModel& model : forest.models)
        {
            if (model.levelCount == 0 || u64(model.firstLevel) + model.levelCount > forest.levels.size())
            {
                return std::format("forest model '{}' has no levels or references missing ones", model.name);
            }
            if (u64(model.firstBone) + model.boneCount > forest.bones.size())
            {
                return std::format("forest model '{}' references missing bones", model.name);
            }
            // The wind's bones: within the model, and no chain from a bone to its root longer than the GPU walks.
            const auto valid = [&](u32 bone) { return bone == ~0u || bone < model.boneCount; };
            for (u32 b = 0; b < model.boneCount; ++b)
            {
                u32 depth = 0;
                for (u32 at = b; at != ~0u && depth <= gpu::kPlantMaxChain; ++depth)
                {
                    at = forest.bones[model.firstBone + at].parent;
                    if (!valid(at))
                    {
                        return std::format("a bone of forest model '{}' has a missing parent", model.name);
                    }
                }
                if (depth > gpu::kPlantMaxChain)
                {
                    return std::format("forest model '{}' has bones more than {} deep (or a cycle)", model.name,
                                       gpu::kPlantMaxChain);
                }
                if (!valid(forest.bones[model.firstBone + b].limb))
                {
                    return std::format("a bone of forest model '{}' sways with a missing limb", model.name);
                }
            }
            for (u32 k = 0; k < model.levelCount; ++k)
            {
                const ForestLevel& level = forest.levels[model.firstLevel + k];
                if (level.firstParent != ~0u && u64(level.firstParent) + model.boneCount > forest.boneParents.size())
                {
                    return std::format("a level of forest model '{}' references missing moving parents", model.name);
                }
                for (u32 b = 0; level.firstParent != ~0u && b < model.boneCount; ++b)
                {
                    if (!valid(forest.boneParents[level.firstParent + b]))
                    {
                        return std::format("a level of forest model '{}' has a missing moving parent", model.name);
                    }
                }
                for (u32 i = 0; u64(level.firstPart) + level.partCount <= forest.parts.size() && i < level.partCount;
                     ++i)
                {
                    if (!valid(forest.parts[level.firstPart + i].bone))
                    {
                        return std::format("a part of forest model '{}' references a missing bone", model.name);
                    }
                }
            }
        }
        for (const ForestLevel& level : forest.levels)
        {
            if (u64(level.firstPart) + level.partCount > forest.parts.size())
            {
                return "a forest's level references missing parts";
            }
            if (level.partCount > kForestMaxLevelParts)
            {
                return std::format("a forest's level of {} parts (at most {})", level.partCount, kForestMaxLevelParts);
            }
        }
        for (const ForestPlant& plant : forest.plants)
        {
            if (plant.model >= forest.models.size())
            {
                return "a forest's plant references a missing model";
            }
        }
        if (forest.layerPlants > forest.plants.size())
        {
            return std::format("a forest of {} plants, {} of them its layers'", forest.plants.size(),
                               forest.layerPlants);
        }
        for (const ForestLayer& layer : forest.layers)
        {
            if (!layer.place || !(layer.cellSize > 0.0f) || layer.side == 0 || layer.models.empty())
            {
                return "a forest's layer without cells, models or a way to make its plants";
            }
            for (const u32 m : layer.models)
            {
                if (m >= forest.models.size() || !std::isfinite(forest.models[m].radius))
                {
                    return "a forest's layer of a missing model, or of one drawn from any distance";
                }
            }
        }
    }
    for (const ClusterInstance& instance : desc.clusterInstances)
    {
        if (!desc.clusterGeometry || instance.mesh >= desc.clusterGeometry->meshes.size())
        {
            return std::format("clustered instance '{}' references a missing mesh", instance.name);
        }
        for (u32 material : desc.clusterGeometry->meshes[instance.mesh].partMaterials)
        {
            if (instance.materialBase + material >= desc.materials.size())
            {
                return std::format("clustered instance '{}' references a missing material", instance.name);
            }
        }
    }
    if (desc.instances.empty() && desc.clusterInstances.empty() && !desc.terrain && !desc.sea.enabled &&
        (!desc.forest || desc.forest->plants.empty()))
    {
        return "scene has no instances";
    }
    if (desc.terrain && desc.terrainMaterial >= desc.materials.size())
    {
        return "the terrain references a missing material";
    }
    if (desc.sea.enabled)
    {
        const std::string problem = ValidateOcean(desc.sea);
        if (!problem.empty())
        {
            return "sea: " + problem;
        }
        if (desc.sea.material >= desc.materials.size())
        {
            return "the sea references a missing material";
        }
    }
    if (desc.volumes.size() > gpu::kMaxVolumes)
    {
        return std::format("{} volumes: at most {}", desc.volumes.size(), gpu::kMaxVolumes);
    }
    for (size_t i = 0; i < desc.volumes.size(); ++i)
    {
        const Volume& volume = desc.volumes[i];
        if (volume.enabled && (!(volume.extinction >= 0.0f) || !(volume.albedo >= 0.0f && volume.albedo <= 1.0f) ||
                               !(volume.anisotropy > -1.0f && volume.anisotropy < 1.0f) || !(volume.size >= 0.0f) ||
                               volume.maxResolution < 8 || volume.maxResolution > 2048))
        {
            return std::format("volume {}: needs extinction >= 0, albedo in [0, 1], anisotropy in (-1, 1), size >= 0 "
                               "and a maxResolution of 8 to 2048 voxels (the 3D texture limit)",
                               i);
        }
    }
    if (const std::string problem = ValidateDynamics(desc); !problem.empty())
    {
        return problem;
    }
    if (const std::string problem = ValidateAnimation(desc); !problem.empty())
    {
        return problem;
    }
    const Clouds& clouds = desc.clouds;
    if (clouds.enabled)
    {
        if (!(clouds.top >= clouds.bottom + 100.0f * clouds.scale) || !(clouds.scale > 0.0f) ||
            !(clouds.coverage >= 0.0f && clouds.coverage <= 1.0f) || !(clouds.extinction > 0.0f) ||
            !(clouds.albedo >= 0.0f && clouds.albedo <= 1.0f) || !(clouds.dropletDiameter > 0.0f) ||
            !(clouds.towering >= 0.0f && clouds.towering <= 1.0f))
        {
            return "clouds: need top >= bottom + 100 m * scale, coverage, towering and albedo in [0, 1], extinction, "
                   "droplet size and scale > 0";
        }
        if (!(clouds.cirrus >= 0.0f && clouds.cirrus <= 1.0f) || !(clouds.cirrusDepth >= 0.0f) ||
            (clouds.cirrus > 0.0f && !(clouds.cirrusAltitude > clouds.top)))
        {
            return "clouds: need cirrus coverage in [0, 1], its optical depth >= 0 and its altitude above the tops";
        }
        // Geometry may reach into the layer (mountains): the paths meet the clouds before such surfaces
        // (Integrator.hlsli), and the real-time clouds' layer lies in front of them by its depth (§8.19).
    }
    return {};
}

} // namespace air::renderer
