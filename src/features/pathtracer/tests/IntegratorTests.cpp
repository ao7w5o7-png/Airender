// The path tracer's estimator (Integrator.hlsli) run on the CPU against analytic answers.

#include "TestFramework.h"
#include "TestHelpers.h"

#include "air/features/pathtracer/ReferenceRenderer.h"
#include "air/renderer/Glass.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

using namespace air;
using renderer::float3;

namespace
{

double MeanLuminance(const Image& image)
{
    double sum = 0.0;
    for (u32 y = 0; y < image.height; ++y)
    {
        for (u32 x = 0; x < image.width; ++x)
        {
            const float* p = image.At(x, y);
            sum += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        }
    }
    return sum / (double(image.width) * image.height);
}

bool Near(double value, double expected, double relative, const char* what)
{
    if (std::abs(value - expected) <= relative * std::abs(expected))
    {
        return true;
    }
    std::fprintf(stderr, "  %s = %.4f, expected %.4f +- %.1f%%\n", what, value, expected, relative * 100.0);
    return false;
}

// A closed 2 m cube seen from its centre, every wall facing inwards with `wall` and, optionally,
// `ceiling` on the top face.
renderer::SceneDesc Room(const renderer::Material& wall, const renderer::Material* ceiling)
{
    renderer::SceneDesc scene;
    scene.name = "room";
    scene.materials.push_back(wall);
    scene.materials.push_back(ceiling ? *ceiling : wall);
    const float3 c[8] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
                         {-1, -1, 1},  {1, -1, 1},  {1, 1, 1},  {-1, 1, 1}};
    struct Face
    {
        int a, b, d, e;
        float3 inward;
    };
    const Face faces[6] = {{0, 1, 2, 3, {0, 0, 1}},  {4, 5, 6, 7, {0, 0, -1}}, {0, 3, 7, 4, {1, 0, 0}},
                           {1, 2, 6, 5, {-1, 0, 0}}, {0, 1, 5, 4, {0, 1, 0}},  {3, 2, 6, 7, {0, -1, 0}}};
    for (int i = 0; i < 6; ++i)
    {
        const Face& f = faces[i];
        scene.meshes.push_back(renderer::MakeQuad("Wall", c[f.a], c[f.b], c[f.d], c[f.e], f.inward));
        renderer::Instance instance;
        instance.name = "Wall";
        instance.mesh = u32(i);
        instance.material = i == 5 ? 1u : 0u; // face 5 is the ceiling (y = +1)
        scene.instances.push_back(instance);
    }
    scene.camera.position = {0.0f, 0.0f, 0.0f};
    scene.camera.verticalFov = 1.5f;
    return scene;
}

pt::ReferenceSettings Settings(TaskSystem& tasks, u32 spp, u32 bounces)
{
    pt::ReferenceSettings settings;
    settings.width = 24;
    settings.height = 24;
    settings.samplesPerPixel = spp;
    settings.maxBounces = bounces;
    settings.applyExposure = false;
    settings.tasks = &tasks;
    return settings;
}

} // namespace

// Every wall emits 1 nit and reflects all light (white, energy conserving), so a path that
// scatters B times collects exactly B + 1 nits: the image must be flat B + 1 with or without
// NEE. Catches any MIS weight, light pdf or BSDF energy error.
TEST(Integrator_EmissiveWhiteRoomCollectsOneNitPerBounce)
{
    TaskSystem tasks(4);
    const u32 bounces = 4;
    for (float metallic : {0.0f, 1.0f})
    {
        for (float roughness : {0.2f, 0.8f})
        {
            const renderer::Material white{.name = "White",
                                           .baseColor = {1.0f, 1.0f, 1.0f},
                                           .roughness = roughness,
                                           .metallic = metallic,
                                           .emissionNits = 1.0f};
            const renderer::SceneDesc scene = Room(white, nullptr);
            for (bool nee : {true, false})
            {
                pt::ReferenceSettings settings = Settings(tasks, 32, bounces);
                settings.nextEventEstimation = nee;
                const double mean = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
                EXPECT(Near(mean, bounces + 1.0, 0.025, nee ? "room radiance (NEE+MIS)" : "room radiance (BSDF only)"));
            }
        }
    }
}

// NEE + MIS and pure BSDF sampling must converge to the same image.
TEST(Integrator_NeeAndBsdfSamplingAgree)
{
    TaskSystem tasks(4);
    const renderer::Material grey{.name = "Grey", .baseColor = {0.5f, 0.5f, 0.5f}, .roughness = 0.6f};
    const renderer::Material light{
        .name = "Light", .baseColor = {0.5f, 0.5f, 0.5f}, .roughness = 0.6f, .emissionNits = 10.0f};
    const renderer::SceneDesc scene = Room(grey, &light);
    pt::ReferenceSettings settings = Settings(tasks, 128, 6);
    const double withNee = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    settings.nextEventEstimation = false;
    const double bsdfOnly = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    EXPECT(withNee > 1.0);
    EXPECT(Near(withNee, bsdfOnly, 0.03, "NEE vs BSDF-only mean"));
}

// The furnace scene with white materials: every sphere must vanish into the 1000 nit background.
TEST(Integrator_WhiteFurnaceSpheresMatchEnvironment)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene = scenes::MakeFurnaceScene();
    for (renderer::Mesh& mesh : scene.meshes)
    {
        mesh = renderer::MakeSphere(mesh.name, 0.2f, 24); // fewer triangles keep the test fast
    }
    pt::ReferenceSettings settings = Settings(tasks, 32, 16);
    settings.width = 48;
    settings.furnace = true;
    settings.applyExposure = true; // furnace exposure maps the environment to 0.18
    const Image image = pt::RenderReference(scene, scene.camera, settings);
    EXPECT(Near(MeanLuminance(image), 0.18, 0.01, "furnace mean"));
}

// Textures scale the material: walls of a flat grey texture (sRGB 128, linear 0.2159), with neither
// slope nor roughness or metallic taken away, render as walls of that colour without textures.
TEST(Integrator_TexturesScaleTheMaterial)
{
    TaskSystem tasks(4);
    const renderer::Material light{
        .name = "Light", .baseColor = {0.5f, 0.5f, 0.5f}, .roughness = 0.6f, .emissionNits = 10.0f};
    renderer::Material grey{.name = "Grey", .baseColor = {0.2158605f, 0.2158605f, 0.2158605f}, .roughness = 0.6f};
    const renderer::SceneDesc plain = Room(grey, &light);
    renderer::SceneDesc textured = plain;
    renderer::MaterialTextures flat;
    flat.name = "Flat";
    flat.width = 4;
    flat.height = 4;
    flat.color.assign(16, 128u | 128u << 8 | 128u << 16 | 255u << 24);
    flat.surface.assign(16, 128u | 128u << 8 | 255u << 16 | 0u << 24); // no slope, roughness 1, metallic 0
    textured.textureSets.push_back(flat);
    textured.materials[0].baseColor = {1.0f, 1.0f, 1.0f};
    textured.materials[0].textures = 0;
    textured.materials[0].uvScale = 3.0f;
    pt::ReferenceSettings settings = Settings(tasks, 64, 6);
    const double withTextures = MeanLuminance(pt::RenderReference(textured, textured.camera, settings));
    const double withoutTextures = MeanLuminance(pt::RenderReference(plain, plain.camera, settings));
    // 128 / 255 * 2 - 1 is not exactly 0: the normal tilts by 0.4 degrees.
    EXPECT(Near(withTextures, withoutTextures, 0.01, "textured vs constant walls"));
}

// Normal maps in a white furnace (the textured scene, its colours white): what a bent shading normal's
// diffuse lobe sends below the surface is mirrored back above it (EvaluateSurfaceBsdf), so little light
// is lost (0.6% at 128 bounces, 3.2% before; the specular lobes' share below the surface and the 16
// bounces here leave a little in the mortar's grooves), and none is gained.
TEST(Integrator_NormalMapsKeepTheLightInAWhiteFurnace)
{
    TaskSystem tasks(4);
    const renderer::SceneDesc scene = airtest::BuiltinScene("textured");
    pt::ReferenceSettings settings = Settings(tasks, 32, 16);
    settings.width = 48;
    settings.height = 27;
    settings.furnace = true;
    settings.applyExposure = true; // the furnace's exposure maps the environment to 0.18
    const Image image = pt::RenderReference(scene, scene.camera, settings);
    const double mean = MeanLuminance(image);
    EXPECT(mean < 0.18 * 1.005);
    EXPECT(Near(mean, 0.18, 0.012, "textured furnace mean"));
}

// A thin leaf in even light from all round sends on what it reflects and what it lets through from behind
// (Material::translucency): the sky's light, not the sun's alone.
TEST(Integrator_LeavesLetTheSkysLightThrough)
{
    TaskSystem tasks(4);
    const auto seen = [&](float translucency)
    {
        renderer::SceneDesc scene;
        scene.name = "leaf";
        scene.environment = {1.0f, 1.0f, 1.0f};
        scene.materials.push_back({.name = "Leaf",
                                   .baseColor = {0.3f, 0.3f, 0.3f},
                                   .roughness = 1.0f,
                                   .translucency = translucency,
                                   .specular = 0.0f});
        const float3 n = {0.0f, 0.0f, 1.0f};
        scene.meshes.push_back(renderer::MakeQuad("Leaf", {-4, -4, -1}, {4, -4, -1}, {4, 4, -1}, {-4, 4, -1}, n));
        scene.instances.push_back({.name = "Leaf", .mesh = 0, .material = 0});
        scene.camera.position = {0.0f, 0.0f, 0.0f};
        pt::ReferenceSettings settings = Settings(tasks, 16, 4);
        settings.applyExposure = false;
        return MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    };
    EXPECT(Near(seen(0.0f), 0.3, 0.003, "an opaque leaf"));
    EXPECT(Near(seen(0.8f), 0.54, 0.0054, "a leaf that lets through four fifths of what it reflects"));
}

// A lamp and the sun behind a leaf: light sampling looks for the sun through it and for lamps on its lit side alone, so
// what the paths through the leaf find of either has to count as if it did not. Without light sampling the paths find
// all of it: the images agree.
TEST(Integrator_LightBehindALeafIsCountedOnce)
{
    TaskSystem tasks(4);
    const auto agree = [&](bool sun)
    {
        renderer::SceneDesc scene;
        scene.name = "leaf";
        scene.materials.push_back({.name = "Leaf",
                                   .baseColor = {0.4f, 0.4f, 0.4f},
                                   .roughness = 1.0f,
                                   .translucency = 0.8f,
                                   .specular = 0.0f});
        scene.materials.push_back({.name = "Lamp", .baseColor = {0.0f, 0.0f, 0.0f}, .emissionNits = 20.0f});
        const float3 n = {0.0f, 0.0f, 1.0f};
        scene.meshes.push_back(renderer::MakeQuad("Leaf", {-4, -4, -1}, {4, -4, -1}, {4, 4, -1}, {-4, 4, -1}, n));
        scene.instances.push_back({.name = "Leaf", .mesh = 0, .material = 0});
        if (sun) // a wide one, for the paths to find
        {
            scene.sky = {.physical = true, .sunElevation = 35.0f, .sunAzimuth = 180.0f, .sunAngularRadius = 8.0f};
        }
        else
        {
            scene.meshes.push_back(renderer::MakeSphere("Lamp", 1.0f, 24));
            renderer::Instance lamp{.name = "Lamp", .mesh = 1, .material = 1};
            lamp.transform[2][3] = -3.0f;
            scene.instances.push_back(lamp);
        }
        pt::ReferenceSettings settings = Settings(tasks, 256, 3);
        settings.airShadows = false;
        const double withNee = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
        settings.nextEventEstimation = false;
        const double pathsAlone = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
        EXPECT(pathsAlone > 0.1);
        EXPECT(Near(withNee, pathsAlone, 0.03, sun ? "the sun behind a leaf" : "a lamp behind a leaf"));
    };
    agree(false);
    agree(true);
}

// A cutout (Material::alphaCutoff) in front of a wall that emits 1 nit: its left half is a hole the
// camera rays and the shadow rays pass (Cutout.hlsli), its black right half stops them.
TEST(Integrator_CutoutsLetLightThrough)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene;
    scene.name = "cutout";
    scene.materials.push_back({.name = "Light", .baseColor = {0.0f, 0.0f, 0.0f}, .emissionNits = 1.0f});
    scene.materials.push_back({.name = "Cutout", .baseColor = {0.0f, 0.0f, 0.0f}, .textures = 0, .alphaCutoff = 0.5f});
    renderer::MaterialTextures holes;
    holes.name = "Holes";
    holes.width = 8;
    holes.height = 8;
    for (u32 y = 0; y < 8; ++y)
    {
        for (u32 x = 0; x < 8; ++x)
        {
            holes.color.push_back(0xFFFFFFu | (x < 4 ? 0u : 255u) << 24); // left half transparent
            holes.surface.push_back(128u | 128u << 8 | 255u << 16);
        }
    }
    scene.textureSets.push_back(holes);
    const float3 n = {0.0f, 0.0f, 1.0f};
    scene.meshes.push_back(renderer::MakeQuad("Wall", {-4, -4, -3}, {4, -4, -3}, {4, 4, -3}, {-4, 4, -3}, n));
    scene.meshes.push_back(renderer::MakeQuad("Panel", {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}, n));
    scene.instances.push_back({.name = "Wall", .mesh = 0, .material = 0});
    scene.instances.push_back({.name = "Panel", .mesh = 1, .material = 1});
    EXPECT(renderer::Validate(scene).empty());
    scene.camera.position = {0.0f, 0.0f, 0.0f};
    scene.camera.verticalFov = 0.9f; // the panel fills the view
    pt::ReferenceSettings settings = Settings(tasks, 16, 2);
    const Image image = pt::RenderReference(scene, scene.camera, settings);
    auto half = [&](u32 x0, u32 x1)
    {
        double sum = 0.0;
        for (u32 y = 6; y < 18; ++y)
        {
            for (u32 x = x0; x < x1; ++x)
            {
                sum += image.At(x, y)[1];
            }
        }
        return sum / (12.0 * (x1 - x0));
    };
    EXPECT(Near(half(2, 9), 1.0, 0.02, "through the holes"));
    EXPECT(half(15, 22) < 0.01);
}

// Veach's MIS scene: lights from 3 cm to 90 cm reflected by smooth to rough plates. NEE with MIS
// and pure BSDF sampling are both unbiased, so they must agree on the plates, where each alone
// fails somewhere; this checks the MIS weights on glossy metal and spherical lights. Only the
// plate rows are averaged: the lights themselves are directly visible and identical in both.
// BSDF-only is heavy-tailed here (rarely hits the 3 cm light), so at 128 spp the two differ by about
// 2%; the tolerance catches weight errors, which bias by far more. At 32768 spp on the GPU they
// agree to 0.1%.
TEST(Integrator_VeachMisNeeAndBsdfSamplingAgree)
{
    TaskSystem tasks(4);
    const renderer::SceneDesc scene = airtest::BuiltinScene("veach_mis");
    pt::ReferenceSettings settings = Settings(tasks, 128, 4);
    settings.width = 48;
    settings.height = 27;
    auto plates = [](const Image& image)
    {
        double sum = 0.0;
        u32 count = 0;
        for (u32 y = image.height * 2 / 5; y < image.height * 9 / 10; ++y)
        {
            for (u32 x = 0; x < image.width; ++x)
            {
                const float* p = image.At(x, y);
                sum += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                ++count;
            }
        }
        return sum / count;
    };
    const double withNee = plates(pt::RenderReference(scene, scene.camera, settings));
    settings.nextEventEstimation = false;
    const double bsdfOnly = plates(pt::RenderReference(scene, scene.camera, settings));
    EXPECT(withNee > 0.0);
    EXPECT(Near(withNee, bsdfOnly, 0.08, "veach_mis plates, NEE vs BSDF-only"));
}

// The sun's disc is a light of its own: next event estimation of it, weighted by MIS against BSDF
// samples that reach it, must give the same image as BSDF sampling alone. The sun is made 12
// degrees wide here so that BSDF sampling finds it often enough to converge.
TEST(Integrator_SunNeeAndBsdfSamplingAgree)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene = airtest::BuiltinScene("sunset");
    scene.sky.sunElevation = 40.0f;
    scene.sky.sunAngularRadius = 12.0f;
    pt::ReferenceSettings settings = Settings(tasks, 256, 3);
    settings.width = 32;
    settings.height = 18;
    const double withNee = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    settings.nextEventEstimation = false;
    const double bsdfOnly = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    EXPECT(withNee > 0.0);
    EXPECT(Near(withNee, bsdfOnly, 0.05, "sunset, NEE vs BSDF-only"));
}

// The air's light counts only where the air is lit (pathtracer.airShadows, LitAerialPerspective): inside a sealed room
// under a physical sky neither the sun nor the sky reaches the air, whose light is then none at all (with black walls
// the image is black), while the tables' light whole would glow there.
TEST(Integrator_AirInASealedRoomIsDark)
{
    TaskSystem tasks(4);
    renderer::Material black;
    black.name = "Black";
    black.baseColor = {0.0f, 0.0f, 0.0f};
    renderer::SceneDesc scene = Room(black, nullptr);
    scene.sky = {.physical = true, .sunElevation = 40.0f, .sunAzimuth = 30.0f};
    pt::ReferenceSettings settings = Settings(tasks, 4, 2);
    settings.airShadows = false;
    const double glow = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    settings.airShadows = true;
    const double lit = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    EXPECT(glow > 0.0);
    EXPECT(lit == 0.0);
}

// Open air sees the sun and the sky from every point: the air's light where it is lit is the tables' light, bit for bit
// (a black ground under a physical sky, one sample a pixel: the same rays either way).
TEST(Integrator_OpenAirKeepsTheTablesLight)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene;
    scene.name = "ground";
    scene.materials.push_back({.name = "Black", .baseColor = {0.0f, 0.0f, 0.0f}});
    scene.meshes.push_back(renderer::MakeQuad("Ground", {-2000.0f, 0.0f, -2000.0f}, {2000.0f, 0.0f, -2000.0f},
                                              {2000.0f, 0.0f, 2000.0f}, {-2000.0f, 0.0f, 2000.0f}, {0.0f, 1.0f, 0.0f}));
    scene.instances.push_back({.name = "Ground", .mesh = 0, .material = 0});
    scene.sky = {.physical = true, .sunElevation = 25.0f, .sunAzimuth = 60.0f};
    scene.camera.position = {0.0f, 3.0f, 0.0f};
    scene.camera.pitch = -0.08f;
    pt::ReferenceSettings settings = Settings(tasks, 1, 1);
    settings.airShadows = false;
    const Image tables = pt::RenderReference(scene, scene.camera, settings);
    settings.airShadows = true;
    const Image lit = pt::RenderReference(scene, scene.camera, settings);
    EXPECT(MeanLuminance(tables) > 0.0);
    bool same = true;
    for (u32 y = 0; y < tables.height; ++y)
    {
        for (u32 x = 0; x < tables.width; ++x)
        {
            for (int c = 0; c < 3; ++c)
            {
                same = same && tables.At(x, y)[c] == lit.At(x, y)[c];
            }
        }
    }
    EXPECT(same);
}

// Clouds scatter without absorbing (albedo 1 in the furnace), so in a uniform environment every
// path through them returns exactly the environment: they vanish, pixel by pixel.
TEST(Integrator_CloudsVanishInAWhiteFurnace)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene = airtest::BuiltinScene("cumulus");
    scene.camera.pitch = 0.75f; // only sky and clouds in view
    pt::ReferenceSettings settings = Settings(tasks, 16, 4);
    settings.furnace = true;
    settings.applyExposure = true; // the environment maps to 0.18
    const Image image = pt::RenderReference(scene, scene.camera, settings);
    double lowest = 1e30;
    double highest = 0.0;
    for (u32 y = 0; y < image.height; ++y)
    {
        for (u32 x = 0; x < image.width; ++x)
        {
            const float* p = image.At(x, y);
            const double l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            lowest = std::min(lowest, l);
            highest = std::max(highest, l);
        }
    }
    EXPECT(Near(lowest, 0.18, 1e-3, "darkest pixel"));
    EXPECT(Near(highest, 0.18, 1e-3, "brightest pixel"));
}

// Inside the clouds the sun is reached two ways, by next event estimation (its transmittance by
// ratio tracking) and by phase sampling (delta tracking decides whether it gets through), weighed
// by MIS: both together must give what phase sampling alone gives. The sun is 12 degrees wide so
// that phase sampling finds it often enough.
TEST(Integrator_CloudSunNeeAndPhaseSamplingAgree)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene = airtest::BuiltinScene("cumulus");
    scene.camera.pitch = 0.6f;
    scene.sky.sunElevation = 50.0f;
    scene.sky.sunAngularRadius = 12.0f;
    for (bool exact : {false, true})
    {
        scene.clouds.exactPhase = exact;
        pt::ReferenceSettings settings = Settings(tasks, 512, 2);
        settings.width = 16;
        settings.height = 16;
        const double withNee = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
        settings.nextEventEstimation = false;
        const double phaseOnly = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
        EXPECT(withNee > 0.0);
        EXPECT(Near(withNee, phaseOnly, 0.05,
                    exact ? "clouds (exact phase), NEE vs phase sampling" : "clouds, NEE vs phase sampling"));
    }
}

// A volume that scatters without absorbing (albedo 1 in the furnace) returns the environment along
// every path through it, pixel by pixel: no energy is lost or made at its scattering events. Its
// only surface is a speck far below, so that no path meets the BSDFs' Russian roulette.
TEST(Integrator_VolumeVanishesInAWhiteFurnace)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene = airtest::BuiltinScene("smoke");
    scene.instances.resize(1);
    scene.meshes[scene.instances[0].mesh] =
        renderer::MakeQuad("Speck", {-0.01f, -1000.0f, 0.01f}, {0.01f, -1000.0f, 0.01f}, {0.01f, -1000.0f, -0.01f},
                           {-0.01f, -1000.0f, -0.01f}, {0.0f, 1.0f, 0.0f}); // instance 0, the yard, is not moved
    scene.volumes[0].extinction = 8.0f;
    scene.camera.position = {0.0f, 1.9f, 3.0f};
    scene.camera.yaw = 0.0f;
    scene.camera.pitch = 0.0f;
    scene.camera.verticalFov = 1.0f;
    pt::ReferenceSettings settings = Settings(tasks, 16, 4);
    settings.furnace = true;
    settings.volumeEvents = 4096;  // walks longer than this would lose their light
    settings.applyExposure = true; // the environment maps to 0.18
    const Image image = pt::RenderReference(scene, scene.camera, settings);
    double lowest = 1e30;
    double highest = 0.0;
    for (u32 y = 0; y < image.height; ++y)
    {
        for (u32 x = 0; x < image.width; ++x)
        {
            const float* p = image.At(x, y);
            const double l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            lowest = std::min(lowest, l);
            highest = std::max(highest, l);
        }
    }
    EXPECT(Near(lowest, 0.18, 1e-3, "darkest pixel"));
    EXPECT(Near(highest, 0.18, 1e-3, "brightest pixel"));
}

// Overlapping volumes (each tracked on its own, the nearest collision scattering with its own phase
// function) neither lose nor make energy either: two plumes that cross, of different densities and
// anisotropies, vanish in the white furnace.
TEST(Integrator_OverlappingVolumesVanishInAWhiteFurnace)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene = airtest::BuiltinScene("smoke");
    scene.instances.resize(1);
    scene.meshes[scene.instances[0].mesh] =
        renderer::MakeQuad("Speck", {-0.01f, -1000.0f, 0.01f}, {0.01f, -1000.0f, 0.01f}, {0.01f, -1000.0f, -0.01f},
                           {-0.01f, -1000.0f, -0.01f}, {0.0f, 1.0f, 0.0f});
    scene.volumes[0].extinction = 6.0f;
    renderer::Volume second = scene.volumes[0];
    second.position.x += 0.4f;
    second.position.y += 0.3f;
    second.extinction = 10.0f;
    second.anisotropy = -0.3f;
    second.seed = 11;
    scene.volumes.push_back(second);
    scene.camera.position = {0.2f, 1.9f, 3.0f};
    scene.camera.yaw = 0.0f;
    scene.camera.pitch = 0.0f;
    scene.camera.verticalFov = 1.0f;
    pt::ReferenceSettings settings = Settings(tasks, 16, 4);
    settings.furnace = true;
    settings.volumeEvents = 4096;
    settings.applyExposure = true;
    const Image image = pt::RenderReference(scene, scene.camera, settings);
    double lowest = 1e30;
    double highest = 0.0;
    for (u32 y = 0; y < image.height; ++y)
    {
        for (u32 x = 0; x < image.width; ++x)
        {
            const float* p = image.At(x, y);
            const double l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            lowest = std::min(lowest, l);
            highest = std::max(highest, l);
        }
    }
    EXPECT(Near(lowest, 0.18, 1e-3, "darkest pixel"));
    EXPECT(Near(highest, 0.18, 1e-3, "brightest pixel"));
}

// Two volumes in the same place add up: two copies of the plume at half the extinction give the
// image of one at the full extinction (the nearest of two collisions in half as dense media is
// distributed as the first collision in the whole, and transmittances multiply). Lit from the side
// by the sun, so that both its own shadow and multiple scattering show.
TEST(Integrator_TwoHalvesOfAVolumeLookLikeTheWhole)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene = airtest::BuiltinScene("smoke");
    for (renderer::Material& material : scene.materials)
    {
        material.emissionNits = 0.0f;
    }
    scene.sky.sunElevation = 25.0f;
    scene.sky.sunAzimuth = -90.0f;
    scene.camera.position = {0.0f, 1.6f, 2.2f};
    scene.camera.yaw = 0.0f;
    scene.camera.pitch = 0.03f;
    scene.camera.verticalFov = 0.9f;
    pt::ReferenceSettings settings = Settings(tasks, 512, 3);
    settings.width = 16;
    settings.height = 16;
    const double whole = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    scene.volumes[0].extinction *= 0.5f;
    scene.volumes.push_back(scene.volumes[0]);
    const double halves = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    EXPECT(whole > 0.0);
    EXPECT(Near(halves, whole, 0.02, "two halves vs the whole"));
}

// In and behind a volume, lights are reached two ways: by next event estimation (their transmittance
// by ratio tracking, from the medium's scattering events and from the surfaces) and by phase or BSDF
// sampling (delta tracking decides whether the ray gets through), weighed by MIS: both together must
// give what sampling alone gives. Three views, lit by the sun alone (made 12 degrees wide so that
// sampling finds it often enough) or by a 3 m lamp (a triangle light): the plume's shadow on the
// wall, the plume lit from the side (half of it in its own shadow), and the plume and its shadow on
// the ground under the lamp. Sampling alone is the noisier of the two, about 1% here; at 16 times
// the samples they agree to 0.3%. Removing the transmittance from any of the four NEE estimates fails
// the test.
TEST(Integrator_VolumeNeeAndPhaseSamplingAgree)
{
    TaskSystem tasks(4);
    constexpr const char* kViews[] = {"its shadow in the sun", "the plume in the sun", "the plume under a lamp"};
    for (int view = 0; view < 3; ++view)
    {
        renderer::SceneDesc scene = airtest::BuiltinScene("smoke");
        for (renderer::Material& material : scene.materials)
        {
            material.emissionNits = 0.0f;
        }
        u32 spp = 1024;
        if (view == 0)
        {
            scene.sky.sunElevation = 25.0f;
            scene.sky.sunAzimuth = 35.0f;
            scene.sky.sunAngularRadius = 12.0f;
            scene.camera.position = {-1.2f, 1.3f, 1.8f};
            scene.camera.yaw = 0.25f;
            scene.camera.pitch = -0.05f;
            spp = 512;
        }
        else if (view == 1)
        {
            scene.sky.sunElevation = 25.0f;
            scene.sky.sunAzimuth = -90.0f; // from the left
            scene.sky.sunAngularRadius = 12.0f;
            scene.camera.position = {0.0f, 1.6f, 2.2f};
            scene.camera.yaw = 0.0f;
            scene.camera.pitch = 0.03f;
        }
        else
        {
            scene.sky.physical = false; // a black environment
            scene.materials.push_back({.name = "Lamp", .baseColor = {0.0f, 0.0f, 0.0f}, .emissionNits = 20000.0f});
            scene.meshes.push_back(renderer::MakeQuad("Lamp", {-0.5f, 4.5f, -1.5f}, {2.5f, 4.5f, -1.5f},
                                                      {2.5f, 4.5f, 1.5f}, {-0.5f, 4.5f, 1.5f}, {0.0f, -1.0f, 0.0f}));
            renderer::Instance lamp;
            lamp.name = "Lamp";
            lamp.mesh = u32(scene.meshes.size() - 1);
            lamp.material = u32(scene.materials.size() - 1);
            scene.instances.push_back(lamp);
            scene.camera.position = {-1.0f, 2.4f, 2.4f};
            scene.camera.yaw = 0.0f;
            scene.camera.pitch = -0.6f;
        }
        scene.camera.verticalFov = 0.9f;
        pt::ReferenceSettings settings = Settings(tasks, spp, 3);
        settings.width = 16;
        settings.height = 16;
        const double withNee = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
        settings.nextEventEstimation = false;
        const double samplingOnly = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
        EXPECT(withNee > 0.0);
        EXPECT(Near(withNee, samplingOnly, 0.04, (std::string(kViews[view]) + ", NEE vs sampling").c_str()));
    }
}

namespace
{

void PaneQuad(renderer::SceneDesc& scene, renderer::Material material, float z, bool front = true)
{
    const float3 a(-50, -50, z), b(50, -50, z), c(50, 50, z), d(-50, 50, z);
    renderer::Instance instance;
    instance.name = material.name;
    instance.mesh = u32(scene.meshes.size());
    instance.material = u32(scene.materials.size());
    scene.meshes.push_back(front ? renderer::MakeQuad(material.name, a, b, c, d, {0, 0, 1})
                                 : renderer::MakeQuad(material.name, d, c, b, a, {0, 0, -1}));
    scene.materials.push_back(material);
    scene.instances.push_back(instance);
}

// The wall behind the camera emits red and the one behind the pane emits blue, both unit radiance.
renderer::SceneDesc PaneScene(bool front)
{
    renderer::SceneDesc scene;
    scene.name = "Pane";
    scene.camera.position = {-5, 0, 1}; // keep the tiny view away from the shared diagonal
    scene.camera.verticalFov = 0.001f;
    renderer::Material glass{.name = "Glass", .baseColor = {1, 1, 1}, .roughness = 0.0f};
    renderer::SetThinGlass(glass);
    PaneQuad(scene, glass, 0, front);
    PaneQuad(scene, {.name = "Red", .emissionColor = {1, 0, 0}, .emissionNits = 0.2126f}, 2, false);
    PaneQuad(scene, {.name = "Blue", .emissionColor = {0, 0, 1}, .emissionNits = 0.0722f}, -2);
    return scene;
}

} // namespace

TEST(Integrator_ThinGlassReflectsBothFacesAndConservesEnergy)
{
    TaskSystem tasks(2);
    const pt::ReferenceSettings settings = Settings(tasks, 96, 0);
    for (bool front : {false, true})
    {
        renderer::SceneDesc scene = PaneScene(front);
        auto sample = [&]()
        {
            const Image image = pt::RenderReference(scene, scene.camera, settings);
            float3 mean(0.0f);
            for (u32 y = 0; y < image.height; ++y)
            {
                for (u32 x = 0; x < image.width; ++x)
                {
                    const float* p = image.At(x, y);
                    mean += float3(p[0], p[1], p[2]);
                }
            }
            return mean / float(image.width * image.height);
        };
        const float3 normal = sample();
        EXPECT(Near(normal.x, 1.0 / 13.0, 0.05, "two-surface reflection"));
        EXPECT(Near(normal.z, 12.0 / 13.0, 0.01, "two-surface transmission"));
        EXPECT(std::abs(normal.x + normal.z - 1.0f) < 1e-5f && normal.y == 0.0f);
        scene.camera.yaw = 1.3f;
        const float3 grazing = sample();
        EXPECT(grazing.x > 0.35f && grazing.z < 0.65f);
        EXPECT(std::abs(grazing.x + grazing.z - 1.0f) < 1e-5f);
        scene.camera.yaw = 0.0f;
        scene.materials[0].baseColor = {1.0f, 1.0f, 0.3f};
        const float3 tint = sample();
        EXPECT(Near(tint.z, 0.96 * 0.96 * 0.3 / (1.0 - 0.04 * 0.04 * 0.09), 0.015, "tinted transmission"));
        renderer::SetThinGlass(scene.materials[0], 1.0f);
        const float3 matched = sample();
        EXPECT(matched.x == 0.0f && std::abs(matched.z - 0.3f) < 1e-5f);
    }
}

TEST(Integrator_ThinGlassFurnaceAndMaterialValidation)
{
    TaskSystem tasks(2);
    renderer::SceneDesc scene = PaneScene(true);
    scene.instances.resize(1);
    scene.meshes.resize(1);
    scene.materials.resize(1);
    pt::ReferenceSettings settings = Settings(tasks, 16, 0);
    settings.furnace = true;
    settings.applyExposure = true;
    EXPECT(Near(MeanLuminance(pt::RenderReference(scene, scene.camera, settings)), 0.18, 0.0001, "glass furnace"));
    const renderer::Material valid = scene.materials[0];
    EXPECT(!renderer::SetThinGlass(scene.materials[0], 0.9f));
    EXPECT(!renderer::SetThinGlass(scene.materials[0], 1.5f, 1.1f));
    EXPECT(!renderer::SetThinGlass(scene.materials[0], -1.0f));
    EXPECT(scene.materials[0] == valid);
    scene.materials[0].waterIor = -0.9f;
    EXPECT(!renderer::Validate(scene).empty());
    scene.materials[0] = valid;
    scene.materials[0].waterAbsorption.x = 1.1f;
    EXPECT(!renderer::Validate(scene).empty());
}

TEST(Integrator_ThinGlassShadowsAgreeWithBsdfAndRespectBlockers)
{
    TaskSystem tasks(2);
    renderer::SceneDesc scene;
    scene.name = "Pane shadow";
    scene.camera.position = {0, 0, 0};
    scene.camera.verticalFov = 0.3f;
    PaneQuad(scene, {.name = "Receiver", .baseColor = {0.7f, 0.7f, 0.7f}, .roughness = 1.0f}, -1);
    PaneQuad(scene, {.name = "Light", .emissionNits = 5.0f}, 2, false);
    scene.meshes.back() = renderer::MakeQuad("Light", {-2, 2, 2}, {2, 2, 2}, {2, -2, 2}, {-2, -2, 2}, {0, 0, -1});
    pt::ReferenceSettings settings = Settings(tasks, 128, 1);
    auto mean = [&]() { return MeanLuminance(pt::RenderReference(scene, scene.camera, settings)); };
    const double reference = mean();
    EXPECT(reference > 0.1);
    renderer::Material glass{.name = "Glass", .baseColor = {0.3f, 0.6f, 0.9f}, .roughness = 0.0f};
    renderer::SetThinGlass(glass, 1.0f);
    PaneQuad(scene, glass, 0.5f);
    PaneQuad(scene, glass, 1.0f);
    const double filtered = mean();
    EXPECT(Near(filtered, reference * (0.2126 * 0.09 + 0.7152 * 0.36 + 0.0722 * 0.81), 0.015, "pane NEE"));
    settings.nextEventEstimation = false;
    EXPECT(Near(mean(), filtered, 0.035, "pane MIS"));
    settings.nextEventEstimation = true;
    PaneQuad(scene, {.name = "Blocker"}, 1.5f);
    EXPECT(mean() == 0.0);
}

// All of the scene is hidden, as a game's things are before it shows them: what is left is the light around it.
TEST(Integrator_ShowsTheLightAroundASceneThatIsHidden)
{
    renderer::SceneDesc scene;
    scene.environment = {2.0f, 2.0f, 2.0f};
    scene.materials.push_back({.name = "Paint"});
    scene.meshes.push_back(renderer::MakeBox("Box", {0.5f, 0.5f, 0.5f}));
    scene.instances.push_back({.name = "Box", .hidden = true});
    scene.moverCount = 1;
    EXPECT(renderer::Validate(scene).empty());
    TaskSystem tasks(2);
    const Image image = pt::RenderReference(scene, scene.camera, Settings(tasks, 8, 4));
    EXPECT(Near(MeanLuminance(image), 2.0, 1e-4, "the light around"));
}
