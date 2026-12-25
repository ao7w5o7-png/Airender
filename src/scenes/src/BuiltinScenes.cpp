// The Cornell box, the furnace, and the list of every built-in scene (Scenes.h).

#include "air/renderer/detail/SceneBuilders.h"
#include "air/scenes/PropWorld.h"
#include "air/scenes/Scenes.h"

#include "BuiltinScenes.h"
#include "GlassScenes.h"

#include <format>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;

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
// 1000 nit environment. Set raytracing.furnace=true to make every material white: an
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
    {"glass", [] { return glass::Showroom(false); }, true},
    {"glass_opaque", [] { return glass::Showroom(true); }, true},
    {"glass_solid", glass::Solids, true},
    {"veach_mis", MakeVeachMis, true},
    {"many_lights", MakeManyLights, true},
    {"sunset", MakeSunset, true},
    {"cumulus", MakeCumulus, true},
    {"cumulus_golden", MakeGoldenCumulus, false},
    {"smoke", MakeSmoke, true},
    {"braziers", MakeBraziers, true},
    {"textured", MakeTextured, true},
    {"coated", MakeCoated, true},
    {"subsurface", MakeSubsurface, true},
    {"still_sea", MakeStillSea, true},
    {"prop_world", [] { return MakePropWorld(); }, false},
    {"terrain", MakeTerrain, true},
    {"terrain_vista", MakeTerrainVista, false},
    {"terrain_boulders", MakeTerrainBoulders, true},
    {"terrain_patch", MakeTerrainPatch, true},
    {"terrain_patch_mesh", MakeTerrainPatchMesh, true},
    {"terrain_snow", MakeTerrainSnow, true},
    {"forest", MakeForest, false},
    {"forest_mesh", MakeForestMesh, true},
    {"forest_fog", MakeForestFog, true},
    {"fog_fluid", MakeFogFluid, true},
    {"particles", MakeParticleYard, false},
    {"particles_snow", MakeParticleSnow, true},
    {"particles_blast", MakeParticleBlast, false},
    {"terrain_forest", MakeTerrainForest, false},
    {"grassland", MakeGrassland, false},
    {"woods", MakeWoods, true},
    {"woods_full", MakeWoodsFull, true},
    {"woods_bare", MakeWoodsBare, true},
    {"woods_vista", MakeWoodsVista, true},
    {"woods_gallery", MakeWoodsGallery, true},
    {"woods_lods", MakeWoodsLods, true},
    {"woods_lods_full", MakeWoodsLodsFull, true},
    {"ocean", MakeOcean, false},
    {"coast", MakeCoast, false},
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

} // namespace air::scenes
