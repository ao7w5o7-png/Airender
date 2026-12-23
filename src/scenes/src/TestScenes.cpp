// Built-in test scenes beyond the Cornell box and the furnace. Each one stresses something specific
// (see Scene.h). They are generated procedurally with a fixed seed, so they need no assets and
// render the same everywhere. Units: metres, radiance in nits, camera exposure as EV100.

#include "air/renderer/SceneDesc.h"
#include "air/renderer/detail/SceneBuilders.h"

#include "BuiltinScenes.h"

#include <cmath>
#include <format>
#include <numbers>
#include <vector>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;

namespace
{

using hlsl::cross;
using hlsl::dot;
using hlsl::normalize;

constexpr float kPi = std::numbers::pi_v<float>;

// Daylight: the physically based sky (Sky.h), the sun at the given position.
void AddSky(SceneDesc& scene, float elevationDegrees, float azimuthDegrees, float altitude = 0.0f)
{
    scene.sky = {
        .physical = true, .sunElevation = elevationDegrees, .sunAzimuth = azimuthDegrees, .altitude = altitude};
}

// Axis-aligned box centred at `center`.
Instance& AddBox(SceneDesc& scene, const std::string& name, float3 center, float3 halfExtent, u32 material,
                 float yaw = 0.0f)
{
    Instance& instance = AddInstance(scene, name, AddMesh(scene, MakeBox(name, halfExtent)), material);
    SetTransform(instance, center, yaw);
    return instance;
}

} // namespace

// Veach's multiple importance sampling test: four glossy plates, smooth at the top to rough at the
// bottom, each tilted to mirror a row of four spherical lights into the camera. The lights have
// equal power and radii from 3 cm to 90 cm, so light sampling wins on rough plates and large
// lights while BSDF sampling wins on smooth plates and small lights; MIS must win everywhere.
SceneDesc MakeVeachMis()
{
    SceneDesc scene;
    scene.name = "veach_mis";
    const float3 eye(0.0f, 2.0f, 15.0f);
    const float radii[4] = {0.0333f, 0.1f, 0.3f, 0.9f};
    const float xs[4] = {-3.75f, -1.25f, 1.25f, 3.75f};
    for (u32 i = 0; i < 4; ++i)
    {
        const u32 light = AddMaterial(scene, {.name = std::format("Light{}", i),
                                              .baseColor = {0.0f, 0.0f, 0.0f},
                                              .roughness = 1.0f,
                                              .emissionNits = 800.0f * (0.1f / radii[i]) * (0.1f / radii[i])});
        Instance& sphere = AddInstance(scene, std::format("Light{}", i),
                                       AddMesh(scene, MakeSphere(std::format("Light{}", i), radii[i], 32)), light);
        SetTransform(sphere, {xs[i], 0.0f, 0.0f});
    }
    // Plate layout of the widely used version of this scene: 8 x 1 m plates in a stair below the
    // light row, the farthest the smoothest (GGX alpha 0.005, 0.02, 0.05, 0.1).
    const float3 plates[4][4] = {
        {{4.0f, -2.70651f, 0.25609f},
         {4.0f, -2.08375f, -0.526323f},
         {-4.0f, -2.08375f, -0.526323f},
         {-4.0f, -2.70651f, 0.25609f}},
        {{4.0f, -3.28825f, 1.36972f},
         {4.0f, -2.83856f, 0.476536f},
         {-4.0f, -2.83856f, 0.476536f},
         {-4.0f, -3.28825f, 1.36972f}},
        {{4.0f, -3.73096f, 2.70046f},
         {4.0f, -3.43378f, 1.74564f},
         {-4.0f, -3.43378f, 1.74564f},
         {-4.0f, -3.73096f, 2.70046f}},
        {{4.0f, -3.99615f, 4.0667f},
         {4.0f, -3.82069f, 3.08221f},
         {-4.0f, -3.82069f, 3.08221f},
         {-4.0f, -3.99615f, 4.0667f}},
    };
    const float alphas[4] = {0.005f, 0.02f, 0.05f, 0.1f};
    for (u32 k = 0; k < 4; ++k)
    {
        const float3* p = plates[k];
        const float3 center = (p[0] + p[1] + p[2] + p[3]) * 0.25f;
        float3 n = normalize(cross(p[1] - p[0], p[2] - p[0]));
        n = dot(n, eye - center) < 0.0f ? -n : n; // the reflecting side faces the camera
        const u32 plate = AddMaterial(scene, {.name = std::format("Plate{}", k),
                                              .baseColor = {0.9f, 0.9f, 0.9f},
                                              .roughness = std::sqrt(alphas[k]),
                                              .metallic = 1.0f});
        const std::string name = std::format("Plate{}", k);
        AddInstance(scene, name, AddMesh(scene, MakeQuad(name, p[0], p[1], p[2], p[3], n)), plate);
    }
    // The dim fill light of the original, up and to the right.
    const u32 fill = AddMaterial(
        scene, {.name = "Fill", .baseColor = {0.0f, 0.0f, 0.0f}, .roughness = 1.0f, .emissionNits = 6400.0f});
    SetTransform(AddInstance(scene, "Fill", AddMesh(scene, MakeSphere("Fill", 0.5f, 32)), fill), {10.0f, 10.0f, 4.0f});
    // A dark backdrop behind the lights, so their falloff has something to land on.
    const u32 backdrop =
        AddMaterial(scene, {.name = "Backdrop", .baseColor = {0.08f, 0.08f, 0.08f}, .roughness = 0.9f});
    AddInstance(scene, "Backdrop",
                AddMesh(scene, MakeQuad("Backdrop", {-14.0f, -8.0f, -3.0f}, {14.0f, -8.0f, -3.0f}, {14.0f, 9.0f, -3.0f},
                                        {-14.0f, 9.0f, -3.0f}, {0.0f, 0.0f, 1.0f})),
                backdrop);
    LookAt(scene.camera, eye, {0.0f, -2.0f, 2.5f});
    scene.camera.verticalFov = 28.0f * kPi / 180.0f;
    scene.camera.ev100 = 7.0f;
    return scene;
}

// A 44 m hall lit by 66 coloured ceiling panels and 300 tiny floor LEDs whose radiance spans two
// orders of magnitude: choosing which light to sample matters far more than how.
SceneDesc MakeManyLights()
{
    SceneDesc scene;
    scene.name = "many_lights";
    Random rng(11);
    const u32 floorMaterial =
        AddMaterial(scene, {.name = "Floor", .baseColor = {0.35f, 0.35f, 0.35f}, .roughness = 0.35f});
    const u32 wall = AddMaterial(scene, {.name = "Wall", .baseColor = {0.6f, 0.6f, 0.6f}, .roughness = 0.9f});
    const float x0 = -6.0f, x1 = 6.0f, y1 = 5.0f, z0 = -40.0f, z1 = 4.0f;
    AddInstance(scene, "Floor",
                AddMesh(scene, MakeQuad("Floor", {x0, 0.0f, z1}, {x1, 0.0f, z1}, {x1, 0.0f, z0}, {x0, 0.0f, z0},
                                        {0.0f, 1.0f, 0.0f})),
                floorMaterial);
    AddInstance(scene, "Ceiling",
                AddMesh(scene, MakeQuad("Ceiling", {x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0},
                                        {0.0f, -1.0f, 0.0f})),
                wall);
    AddInstance(scene, "LeftWall",
                AddMesh(scene, MakeQuad("LeftWall", {x0, 0.0f, z1}, {x0, 0.0f, z0}, {x0, y1, z0}, {x0, y1, z1},
                                        {1.0f, 0.0f, 0.0f})),
                wall);
    AddInstance(scene, "RightWall",
                AddMesh(scene, MakeQuad("RightWall", {x1, 0.0f, z1}, {x1, 0.0f, z0}, {x1, y1, z0}, {x1, y1, z1},
                                        {-1.0f, 0.0f, 0.0f})),
                wall);
    AddInstance(scene, "BackWall",
                AddMesh(scene, MakeQuad("BackWall", {x0, 0.0f, z0}, {x1, 0.0f, z0}, {x1, y1, z0}, {x0, y1, z0},
                                        {0.0f, 0.0f, 1.0f})),
                wall);
    AddInstance(scene, "FrontWall",
                AddMesh(scene, MakeQuad("FrontWall", {x0, 0.0f, z1}, {x1, 0.0f, z1}, {x1, y1, z1}, {x0, y1, z1},
                                        {0.0f, 0.0f, -1.0f})),
                wall);
    const u32 column = AddMesh(scene, MakeBox("Column", {0.3f, 2.5f, 0.3f}));
    const u32 columnMaterial =
        AddMaterial(scene, {.name = "Column", .baseColor = {0.7f, 0.7f, 0.7f}, .roughness = 0.5f});
    for (u32 k = 0; k < 10; ++k)
    {
        for (float x : {-3.5f, 3.5f})
        {
            SetTransform(AddInstance(scene, std::format("Column{}", k), column, columnMaterial),
                         {x, 2.5f, -36.0f + 4.0f * float(k)});
        }
    }
    const u32 metal =
        AddMaterial(scene, {.name = "Chrome", .baseColor = {0.9f, 0.9f, 0.9f}, .roughness = 0.15f, .metallic = 1.0f});
    const u32 ball = AddMesh(scene, MakeSphere("Ball", 0.5f, 48));
    for (u32 k = 0; k < 8; ++k)
    {
        SetTransform(AddInstance(scene, std::format("Ball{}", k), ball, metal), {0.0f, 0.5f, -2.5f - 4.5f * float(k)});
    }
    // Ceiling panels: one 0.5 m quad mesh, instanced, each with its own colour and brightness.
    const u32 panel = AddMesh(scene, MakeQuad("Panel", {-0.25f, 0.0f, 0.25f}, {0.25f, 0.0f, 0.25f},
                                              {0.25f, 0.0f, -0.25f}, {-0.25f, 0.0f, -0.25f}, {0.0f, -1.0f, 0.0f}));
    u32 lightCount = 0;
    for (float x : {-4.0f, 0.0f, 4.0f})
    {
        for (u32 k = 0; k < 22; ++k)
        {
            const u32 material = AddMaterial(scene, {.name = std::format("Panel{}", lightCount),
                                                     .baseColor = {0.0f, 0.0f, 0.0f},
                                                     .roughness = 1.0f,
                                                     .emissionColor = Hue(rng.Next()) * 0.7f + float3(0.3f),
                                                     .emissionNits = 3e3f * std::pow(100.0f, rng.Next())});
            SetTransform(AddInstance(scene, std::format("Panel{}", lightCount++), panel, material),
                         {x, y1 - 0.01f, 2.0f - 1.9f * float(k)});
        }
    }
    const u32 led = AddMesh(scene, MakeSphere("Led", 0.04f, 12));
    std::vector<u32> ledMaterials;
    for (u32 i = 0; i < 12; ++i)
    {
        ledMaterials.push_back(AddMaterial(scene, {.name = std::format("Led{}", i),
                                                   .baseColor = {0.0f, 0.0f, 0.0f},
                                                   .roughness = 1.0f,
                                                   .emissionColor = Hue(float(i) / 12.0f),
                                                   .emissionNits = 2e5f * std::pow(10.0f, rng.Next())}));
    }
    for (u32 i = 0; i < 300; ++i)
    {
        // One draw per statement: arguments are unsequenced, and compilers evaluate them in different orders.
        const float x = rng.Range(x0 + 0.5f, x1 - 0.5f);
        const float z = rng.Range(z0 + 1.0f, z1 - 1.0f);
        const u32 material = ledMaterials[rng.NextU32() % 12];
        SetTransform(AddInstance(scene, std::format("Led{}", i), led, material), {x, 0.04f, z});
    }
    LookAt(scene.camera, {0.0f, 1.7f, 2.5f}, {0.0f, 1.4f, -20.0f});
    scene.camera.verticalFov = 0.9f;
    scene.camera.ev100 = 12.0f;
    return scene;
}

// Late afternoon on an open plain: the sun 4 degrees above the horizon, long shadows across a
// 400 m ground, a few objects against the low sun. Shows the sky's colours, which come from the
// spectral atmosphere, and the planet's ground beyond the plane.
SceneDesc MakeSunset()
{
    SceneDesc scene;
    scene.name = "sunset";
    const u32 ground = AddMaterial(scene, {.name = "Grass", .baseColor = {0.16f, 0.2f, 0.09f}, .roughness = 0.9f});
    const u32 white = AddMaterial(scene, {.name = "White", .baseColor = {0.8f, 0.8f, 0.8f}, .roughness = 0.5f});
    const u32 metal =
        AddMaterial(scene, {.name = "Steel", .baseColor = {0.9f, 0.9f, 0.88f}, .roughness = 0.15f, .metallic = 1.0f});
    const u32 stone = AddMaterial(scene, {.name = "Stone", .baseColor = {0.45f, 0.4f, 0.35f}, .roughness = 0.8f});
    constexpr float kHalf = 200.0f;
    AddInstance(scene, "Ground",
                AddMesh(scene, MakeQuad("Ground", {-kHalf, 0.0f, kHalf}, {kHalf, 0.0f, kHalf}, {kHalf, 0.0f, -kHalf},
                                        {-kHalf, 0.0f, -kHalf}, {0.0f, 1.0f, 0.0f})),
                ground);
    const u32 sphere = AddMesh(scene, MakeSphere("Sphere", 1.0f, 48));
    SetTransform(AddInstance(scene, "WhiteSphere", sphere, white), {-1.6f, 1.0f, 0.0f});
    SetTransform(AddInstance(scene, "SteelSphere", sphere, metal), {1.4f, 0.8f, 1.2f}, 0.0f, 0.8f);
    const u32 pillar = AddMesh(scene, MakeBox("Pillar", {0.4f, 2.5f, 0.4f}));
    for (int i = 0; i < 5; ++i)
    {
        SetTransform(AddInstance(scene, std::format("Pillar{}", i), pillar, stone),
                     {-6.0f + 3.0f * float(i), 2.5f, -7.0f - 1.5f * float(i)}, 0.3f * float(i));
    }
    AddSky(scene, 4.0f, -35.0f);
    LookAt(scene.camera, {0.5f, 1.8f, 9.0f}, {-1.5f, 1.6f, -10.0f});
    scene.camera.verticalFov = 0.9f;
    scene.camera.ev100 = 11.5f;
    return scene;
}

// A meadow under fair-weather cumulus (Clouds.h) in the afternoon: the clouds' bright tops and grey
// bases, the sky between them, their shadows drifting over 4 km of grass, a farmstead for scale.
SceneDesc MakeCumulus()
{
    SceneDesc scene;
    scene.name = "cumulus";
    const u32 grass = AddMaterial(scene, {.name = "Grass", .baseColor = {0.14f, 0.19f, 0.07f}, .roughness = 0.9f});
    const u32 wall = AddMaterial(scene, {.name = "Whitewash", .baseColor = {0.75f, 0.73f, 0.68f}, .roughness = 0.7f});
    const u32 roof = AddMaterial(scene, {.name = "Roof", .baseColor = {0.35f, 0.12f, 0.08f}, .roughness = 0.6f});
    const u32 bark = AddMaterial(scene, {.name = "Bark", .baseColor = {0.2f, 0.15f, 0.1f}, .roughness = 0.9f});
    const u32 leaves = AddMaterial(scene, {.name = "Leaves", .baseColor = {0.08f, 0.15f, 0.05f}, .roughness = 0.8f});
    constexpr float kHalf = 2000.0f;
    AddInstance(scene, "Meadow",
                AddMesh(scene, MakeQuad("Meadow", {-kHalf, 0.0f, kHalf}, {kHalf, 0.0f, kHalf}, {kHalf, 0.0f, -kHalf},
                                        {-kHalf, 0.0f, -kHalf}, {0.0f, 1.0f, 0.0f})),
                grass);
    AddBox(scene, "House", {-14.0f, 3.0f, -40.0f}, {6.0f, 3.0f, 4.0f}, wall, 0.3f);
    AddBox(scene, "Roof", {-14.0f, 6.6f, -40.0f}, {6.4f, 0.6f, 4.4f}, roof, 0.3f);
    AddBox(scene, "Barn", {6.0f, 4.0f, -70.0f}, {8.0f, 4.0f, 5.0f}, roof, -0.2f);
    const u32 trunk = AddMesh(scene, MakeBox("Trunk", {0.25f, 2.0f, 0.25f}));
    const u32 crown = AddMesh(scene, MakeSphere("Crown", 2.6f, 32));
    const float3 trees[] = {{-30.0f, 0.0f, -25.0f},
                            {-24.0f, 0.0f, -55.0f},
                            {18.0f, 0.0f, -38.0f},
                            {30.0f, 0.0f, -95.0f},
                            {-60.0f, 0.0f, -120.0f}};
    for (size_t i = 0; i < std::size(trees); ++i)
    {
        SetTransform(AddInstance(scene, std::format("Trunk{}", i), trunk, bark), trees[i] + float3(0.0f, 2.0f, 0.0f));
        SetTransform(AddInstance(scene, std::format("Crown{}", i), crown, leaves), trees[i] + float3(0.0f, 5.6f, 0.0f));
    }
    AddSky(scene, 38.0f, 150.0f);
    scene.clouds = {.enabled = true, .bottom = 1200.0f, .top = 3200.0f, .coverage = 0.4f, .towering = 0.0f, .seed = 5};
    LookAt(scene.camera, {0.0f, 1.7f, 0.0f}, {-10.0f, 12.0f, -60.0f});
    scene.camera.verticalFov = 1.0f;
    scene.camera.ev100 = 14.5f;
    return scene;
}

// A low sun across the congestus, with room to fly into the layer.
SceneDesc MakeGoldenCumulus()
{
    SceneDesc scene = MakeCumulus();
    scene.name = "cumulus_golden";
    AddSky(scene, 10.0f, 144.0f);
    scene.clouds.coverage = 0.23f;
    scene.clouds.top = 5500.0f;
    scene.clouds.windHeading = 15.0f;
    scene.clouds.towering = 0.25f;
    scene.clouds.cirrus = 0.0f;
    LookAt(scene.camera, {0.0f, 240.0f, 0.0f}, {-230.0f, 436.0f, -1000.0f});
    scene.camera.verticalFov = 21.0f * kPi / 180.0f;
    scene.camera.ev100 = 13.2f;
    return scene;
}

// Smoke rising from a brazier in a walled yard in the evening (Volume.h): the low sun behind the
// plume lights it above the wall's shadow (forward scattering), the embers light it from below and
// the sky from everywhere. Next event estimation of triangles and the sun from inside the medium,
// its transmittance on the surfaces' NEE and multiple scattering all show.
SceneDesc MakeSmoke()
{
    SceneDesc scene;
    scene.name = "smoke";
    const u32 paving = AddMaterial(scene, {.name = "Paving", .baseColor = {0.32f, 0.3f, 0.27f}, .roughness = 0.85f});
    const u32 plaster = AddMaterial(scene, {.name = "Plaster", .baseColor = {0.7f, 0.66f, 0.6f}, .roughness = 0.8f});
    const u32 iron =
        AddMaterial(scene, {.name = "Iron", .baseColor = {0.35f, 0.33f, 0.3f}, .roughness = 0.55f, .metallic = 1.0f});
    const u32 embers = AddMaterial(scene, {.name = "Embers",
                                           .baseColor = {0.05f, 0.05f, 0.05f},
                                           .roughness = 0.9f,
                                           .emissionColor = {1.0f, 0.32f, 0.06f},
                                           .emissionNits = 6000.0f});
    constexpr float kHalf = 20.0f;
    AddInstance(scene, "Yard",
                AddMesh(scene, MakeQuad("Yard", {-kHalf, 0.0f, kHalf}, {kHalf, 0.0f, kHalf}, {kHalf, 0.0f, -kHalf},
                                        {-kHalf, 0.0f, -kHalf}, {0.0f, 1.0f, 0.0f})),
                paving);
    AddBox(scene, "BackWall", {0.0f, 1.3f, -2.6f}, {6.0f, 1.3f, 0.15f}, plaster);
    AddBox(scene, "SideWall", {-4.5f, 1.75f, 0.4f}, {0.15f, 1.75f, 2.9f}, plaster);
    AddBox(scene, "Brazier", {0.0f, 0.28f, 0.0f}, {0.38f, 0.28f, 0.38f}, iron);
    const float e = 0.32f;
    AddInstance(scene, "Embers",
                AddMesh(scene, MakeQuad("Embers", {-e, 0.565f, e}, {e, 0.565f, e}, {e, 0.565f, -e}, {-e, 0.565f, -e},
                                        {0.0f, 1.0f, 0.0f})),
                embers);
    scene.volumes = {{.enabled = true,
                      .position = {0.0f, 0.58f, 0.0f},
                      .extinction = 24.0f,
                      .albedo = 0.85f,
                      .anisotropy = 0.35f,
                      .seed = 3}};
    AddSky(scene, 20.0f, 140.0f);
    LookAt(scene.camera, {0.5f, 1.6f, 6.0f}, {0.0f, 1.7f, 0.0f});
    scene.camera.verticalFov = 0.84f;
    scene.camera.ev100 = 14.0f;
    return scene;
}

// Three braziers smoking side by side at dusk (Volume.h): their plumes overlap and drift into each
// other, lit by the sun just above the horizon, by their embers from below and by a lantern hanging
// among them. Several volumes at once (each tracked on its own, or marched by segments), light groups
// near and inside the smoke, the shadows they cast on one another and on the yard.
SceneDesc MakeBraziers()
{
    SceneDesc scene;
    scene.name = "braziers";
    const u32 paving = AddMaterial(scene, {.name = "Paving", .baseColor = {0.3f, 0.29f, 0.27f}, .roughness = 0.85f});
    const u32 plaster = AddMaterial(scene, {.name = "Plaster", .baseColor = {0.68f, 0.64f, 0.58f}, .roughness = 0.8f});
    const u32 iron =
        AddMaterial(scene, {.name = "Iron", .baseColor = {0.35f, 0.33f, 0.3f}, .roughness = 0.55f, .metallic = 1.0f});
    const u32 embers = AddMaterial(scene, {.name = "Embers",
                                           .baseColor = {0.05f, 0.05f, 0.05f},
                                           .roughness = 0.9f,
                                           .emissionColor = {1.0f, 0.32f, 0.06f},
                                           .emissionNits = 5000.0f});
    const u32 lantern = AddMaterial(scene, {.name = "Lantern",
                                            .baseColor = {0.8f, 0.8f, 0.8f},
                                            .roughness = 0.5f,
                                            .emissionColor = {1.0f, 0.75f, 0.45f},
                                            .emissionNits = 20000.0f});
    constexpr float kHalf = 20.0f;
    AddInstance(scene, "Yard",
                AddMesh(scene, MakeQuad("Yard", {-kHalf, 0.0f, kHalf}, {kHalf, 0.0f, kHalf}, {kHalf, 0.0f, -kHalf},
                                        {-kHalf, 0.0f, -kHalf}, {0.0f, 1.0f, 0.0f})),
                paving);
    AddBox(scene, "BackWall", {0.0f, 1.6f, -3.0f}, {7.0f, 1.6f, 0.15f}, plaster);
    AddBox(scene, "SideWall", {-5.0f, 1.9f, 0.5f}, {0.15f, 1.9f, 3.5f}, plaster);
    const float3 braziers[] = {{-1.1f, 0.0f, 0.1f}, {0.05f, 0.0f, -0.7f}, {1.15f, 0.0f, 0.25f}};
    const u32 seeds[] = {3, 8, 13};
    const float e = 0.3f;
    for (size_t i = 0; i < std::size(braziers); ++i)
    {
        const float3 b = braziers[i];
        AddBox(scene, std::format("Brazier{}", i), b + float3(0.0f, 0.28f, 0.0f), {0.36f, 0.28f, 0.36f}, iron);
        AddInstance(
            scene, std::format("Embers{}", i),
            AddMesh(scene, MakeQuad(std::format("Embers{}", i), b + float3(-e, 0.565f, e), b + float3(e, 0.565f, e),
                                    b + float3(e, 0.565f, -e), b + float3(-e, 0.565f, -e), {0.0f, 1.0f, 0.0f})),
            embers);
        scene.volumes.push_back({.enabled = true,
                                 .position = b + float3(0.0f, 0.58f, 0.0f),
                                 .extinction = 18.0f + 4.0f * float(i),
                                 .albedo = 0.88f - 0.04f * float(i),
                                 .anisotropy = 0.3f,
                                 .seed = seeds[i]});
    }
    SetTransform(AddInstance(scene, "Lantern", AddMesh(scene, MakeSphere("Lantern", 0.1f, 24)), lantern),
                 {0.55f, 2.3f, 0.9f});
    AddSky(scene, 4.0f, 120.0f);
    LookAt(scene.camera, {0.3f, 1.7f, 6.5f}, {0.1f, 1.8f, 0.0f});
    scene.camera.verticalFov = 0.9f;
    scene.camera.ev100 = 11.0f;
    return scene;
}

// A courtyard corner of textured materials (MaterialTextures.cpp) in the afternoon sun: tiled floor,
// brick walls and a bench, a sphere of riveted metal plates and one of tiles. Normal maps, glossy
// glaze and metal, textures repeating at a few per metre.
SceneDesc MakeTextured()
{
    SceneDesc scene;
    scene.name = "textured";
    scene.textureSets.push_back(MakeTileTextures(512));
    scene.textureSets.push_back(MakeBrickTextures(512));
    scene.textureSets.push_back(MakeMetalPlateTextures(512));
    auto textured = [&](const char* name, u32 set, float uvScale)
    {
        return AddMaterial(scene, {.name = name,
                                   .baseColor = {1.0f, 1.0f, 1.0f},
                                   .roughness = 1.0f,
                                   .metallic = 1.0f,
                                   .textures = set,
                                   .uvScale = uvScale});
    };
    const u32 tiles = textured("Tiles", 0, 1.0f);
    const u32 bricks = textured("Bricks", 1, 1.0f);
    const u32 plates = textured("MetalPlates", 2, 2.0f);
    const u32 tileBall = textured("TileBall", 0, 3.0f);
    // A quad whose texture coordinates run in metres (one texture repeat per `metresPerRepeat`).
    auto surface = [&](const char* name, float3 p0, float3 p1, float3 p2, float3 p3, float3 normal, u32 material,
                       float metresPerRepeat)
    {
        Mesh mesh = MakeQuad(name, p0, p1, p2, p3, normal);
        const float width = hlsl::length(p1 - p0) / metresPerRepeat;
        const float height = hlsl::length(p3 - p0) / metresPerRepeat;
        for (gpu::Vertex& v : mesh.vertices)
        {
            v.u *= width;
            v.v *= height;
        }
        AddInstance(scene, name, AddMesh(scene, std::move(mesh)), material);
    };
    surface("Floor", {-4.0f, 0.0f, 4.0f}, {4.0f, 0.0f, 4.0f}, {4.0f, 0.0f, -4.0f}, {-4.0f, 0.0f, -4.0f},
            {0.0f, 1.0f, 0.0f}, tiles, 1.2f);
    surface("BackWall", {-4.0f, 0.0f, -2.0f}, {4.0f, 0.0f, -2.0f}, {4.0f, 3.0f, -2.0f}, {-4.0f, 3.0f, -2.0f},
            {0.0f, 0.0f, 1.0f}, bricks, 1.6f);
    surface("SideWall", {-2.5f, 0.0f, 4.0f}, {-2.5f, 0.0f, -2.0f}, {-2.5f, 3.0f, -2.0f}, {-2.5f, 3.0f, 4.0f},
            {1.0f, 0.0f, 0.0f}, bricks, 1.6f);
    AddBox(scene, "Bench", {0.9f, 0.25f, -1.3f}, {1.2f, 0.25f, 0.35f}, bricks);
    SetTransform(AddInstance(scene, "PlateBall", AddMesh(scene, MakeSphere("PlateBall", 0.55f, 64)), plates),
                 {-0.9f, 0.55f, -0.3f});
    SetTransform(AddInstance(scene, "TileBall", AddMesh(scene, MakeSphere("TileBall", 0.4f, 64)), tileBall),
                 {0.6f, 0.9f, -1.1f});
    AddSky(scene, 32.0f, 125.0f);
    LookAt(scene.camera, {1.6f, 1.5f, 3.4f}, {-0.4f, 0.6f, -1.0f});
    scene.camera.verticalFov = 0.85f;
    scene.camera.ev100 = 14.0f;
    return scene;
}

// The courtyard with clear coats (Material::coat): the metal plates under a clear coat, the tiled
// ball lacquered amber, and two new balls in front: red car paint (a rough metallic base under a
// smooth coat) and a dark blue diffuse base under a slightly rough one.
SceneDesc MakeCoated()
{
    SceneDesc scene = MakeTextured();
    scene.name = "coated";
    for (Material& m : scene.materials)
    {
        if (m.name == "MetalPlates")
        {
            m.coat = true;
            m.coatRoughness = 0.04f;
        }
        else if (m.name == "TileBall")
        {
            m.coat = true;
            m.coatRoughness = 0.1f;
            m.coatColor = {0.92f, 0.78f, 0.5f};
        }
    }
    const u32 carPaint = AddMaterial(scene, {.name = "CarPaint",
                                             .baseColor = {0.75f, 0.06f, 0.05f},
                                             .roughness = 0.4f,
                                             .metallic = 1.0f,
                                             .coat = true,
                                             .coatRoughness = 0.03f});
    const u32 lacquer = AddMaterial(scene, {.name = "Lacquer",
                                            .baseColor = {0.04f, 0.12f, 0.45f},
                                            .roughness = 0.9f,
                                            .metallic = 0.0f,
                                            .coat = true,
                                            .coatRoughness = 0.12f,
                                            .coatColor = {0.97f, 0.97f, 0.97f}});
    SetTransform(AddInstance(scene, "CarPaintBall", AddMesh(scene, MakeSphere("CarPaintBall", 0.35f, 64)), carPaint),
                 {0.3f, 0.35f, 0.6f});
    SetTransform(AddInstance(scene, "LacquerBall", AddMesh(scene, MakeSphere("LacquerBall", 0.3f, 64)), lacquer),
                 {-0.6f, 0.3f, 1.2f});
    return scene;
}

// Subsurface scattering (Material::subsurfaceRadius, docs/architecture.md §8.20): marble, jade, skin, wax
// and a thin slab of jade against a low sun behind them, which shines through the slab and lights the
// spheres' rims from within.
SceneDesc MakeSubsurface()
{
    SceneDesc scene;
    scene.name = "subsurface";
    struct Translucent
    {
        const char* name;
        float3 color;
        float3 radius; // metres
        float roughness;
        float anisotropy;
    };
    const Translucent kinds[] = {
        {"Marble", {0.83f, 0.79f, 0.75f}, {0.03f, 0.025f, 0.02f}, 0.25f, 0.0f},
        {"Jade", {0.35f, 0.75f, 0.45f}, {0.02f, 0.08f, 0.03f}, 0.15f, 0.0f},
        {"Skin", {0.82f, 0.55f, 0.43f}, {0.035f, 0.014f, 0.008f}, 0.45f, 0.0f},
        {"Wax", {0.9f, 0.82f, 0.6f}, {0.06f, 0.05f, 0.03f}, 0.35f, 0.3f},
    };
    std::vector<u32> materials;
    for (const Translucent& k : kinds)
    {
        materials.push_back(AddMaterial(scene, {.name = k.name,
                                                .baseColor = k.color,
                                                .roughness = k.roughness,
                                                .subsurfaceRadius = k.radius,
                                                .subsurfaceAnisotropy = k.anisotropy}));
    }
    const u32 sphere = AddMesh(scene, MakeSphere("Ball", 0.22f, 96));
    for (u32 i = 0; i < 4; ++i)
    {
        SetTransform(AddInstance(scene, kinds[i].name, sphere, materials[i]), {(float(i) - 1.5f) * 0.55f, 0.22f, 0.0f});
    }
    // A slab of jade 2 cm thick, standing behind the spheres, edge on to the sun.
    SetTransform(AddInstance(scene, "Slab", AddMesh(scene, MakeBox("Slab", {0.35f, 0.3f, 0.01f})), materials[1]),
                 {0.0f, 0.3f, -0.6f});
    const u32 floor = AddMaterial(scene, {.name = "Floor", .baseColor = {0.3f, 0.3f, 0.3f}, .roughness = 0.7f});
    AddInstance(scene, "Floor",
                AddMesh(scene, MakeQuad("Floor", {-20.0f, 0.0f, 20.0f}, {20.0f, 0.0f, 20.0f}, {20.0f, 0.0f, -20.0f},
                                        {-20.0f, 0.0f, -20.0f}, {0.0f, 1.0f, 0.0f})),
                floor);
    // A low sun behind the scene, a little to the side.
    AddSky(scene, 12.0f, 200.0f);
    LookAt(scene.camera, {0.2f, 0.6f, 2.4f}, {0.0f, 0.22f, -0.1f});
    scene.camera.verticalFov = 0.6f;
    scene.camera.ev100 = 13.0f;
    return scene;
}

} // namespace air::scenes
