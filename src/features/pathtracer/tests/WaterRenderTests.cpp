// Water in the path tracer (docs/architecture.md §8.37): the CPU reference renders with the integrator's water code
// (Integrator.hlsli with AIR_PT_WATER) against analytic answers (Beer-Lambert under level water, the radiance of the
// sky through Snell's window, the white furnace above and below the surface, light sampling against BSDF sampling, in
// level water and in a closed body of it), and the water kernels run on the Null backend.

#include "TestFramework.h"
#include "TestHelpers.h"

#include "air/features/pathtracer/ReferenceRenderer.h"
#include "air/renderer/Ocean.h"
#include "air/renderer/Water.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

using namespace air;
using renderer::float3;

namespace
{

constexpr float kEta = 1.33f;
constexpr float kLookDown = -1.5707f; // a camera's pitch: straight down (not quite, the frame stays defined)
constexpr float kLookUp = 1.5707f;

float3 MeanRgb(const Image& image)
{
    double sum[3] = {0.0, 0.0, 0.0};
    for (u32 y = 0; y < image.height; ++y)
    {
        for (u32 x = 0; x < image.width; ++x)
        {
            for (int c = 0; c < 3; ++c)
            {
                sum[c] += image.At(x, y)[c];
            }
        }
    }
    const double n = double(image.width) * image.height;
    return {float(sum[0] / n), float(sum[1] / n), float(sum[2] / n)};
}

double Luminance(float3 c)
{
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

bool Near(double value, double expected, double relative, const std::string& what)
{
    if (std::abs(value - expected) <= relative * std::abs(expected))
    {
        return true;
    }
    std::fprintf(stderr, "  %s = %.5f, expected %.5f +- %.1f%%\n", what.c_str(), value, expected, relative * 100.0);
    return false;
}

bool NearRgb(float3 value, float3 expected, double relative, const std::string& what)
{
    return Near(value.x, expected.x, relative, what + " (red)") &&
           Near(value.y, expected.y, relative, what + " (green)") &&
           Near(value.z, expected.z, relative, what + " (blue)");
}

// The Fresnel transmittance of the surface at normal incidence.
float NormalTransmittance()
{
    const float r = (kEta - 1.0f) / (kEta + 1.0f);
    return 1.0f - r * r;
}

float3 BeerLambert(float3 absorption, float distance)
{
    return {std::exp(-absorption.x * distance), std::exp(-absorption.y * distance), std::exp(-absorption.z * distance)};
}

// Level water from y = 0 down to a floor at -depth, both 200 m wide: the water's surface `water` (a sheet), the floor
// `floor`.
renderer::SceneDesc Pool(const renderer::Material& water, const renderer::Material& floor, float depth)
{
    renderer::SceneDesc scene;
    scene.name = "pool";
    scene.materials = {water, floor};
    const float h = 100.0f;
    scene.meshes.push_back(
        renderer::MakeQuad("Water", {-h, 0.0f, h}, {h, 0.0f, h}, {h, 0.0f, -h}, {-h, 0.0f, -h}, {0.0f, 1.0f, 0.0f}));
    scene.meshes.push_back(renderer::MakeQuad("Floor", {-h, -depth, h}, {h, -depth, h}, {h, -depth, -h},
                                              {-h, -depth, -h}, {0.0f, 1.0f, 0.0f}));
    for (u32 i = 0; i < 2; ++i)
    {
        renderer::Instance instance;
        instance.name = scene.meshes[i].name;
        instance.mesh = i;
        instance.material = i;
        scene.instances.push_back(instance);
    }
    return scene;
}

// Adds a quad of `material` centred at `centre`, `size` wide, facing `normal` (+y or -y).
void AddPanel(renderer::SceneDesc& scene, const renderer::Material& material, float3 centre, float size, float3 normal)
{
    const float h = 0.5f * size;
    scene.materials.push_back(material);
    scene.meshes.push_back(renderer::MakeQuad(material.name, centre + float3(-h, 0.0f, h), centre + float3(h, 0.0f, h),
                                              centre + float3(h, 0.0f, -h), centre + float3(-h, 0.0f, -h), normal));
    renderer::Instance instance;
    instance.name = material.name;
    instance.mesh = u32(scene.meshes.size() - 1);
    instance.material = u32(scene.materials.size() - 1);
    scene.instances.push_back(instance);
}

// Water that absorbs as pure water does and scatters nothing.
renderer::Material AbsorbingWater()
{
    renderer::WaterMedium medium = renderer::MakeWaterMedium(renderer::WaterKind::Clear);
    medium.scattering = {0.0f, 0.0f, 0.0f};
    return renderer::MakeWaterMaterial("Water", medium);
}

const renderer::Material kBlack{.name = "Black", .baseColor = {0.0f, 0.0f, 0.0f}, .roughness = 1.0f};

pt::ReferenceSettings Settings(TaskSystem& tasks, u32 size, u32 spp, u32 bounces)
{
    pt::ReferenceSettings settings;
    settings.width = size;
    settings.height = size;
    settings.samplesPerPixel = spp;
    settings.maxBounces = bounces;
    settings.applyExposure = false;
    settings.tasks = &tasks;
    return settings;
}

// Whether the frame's pass reads ("read ") or writes ("write") a resource whose name starts with `resource`
// (RenderGraph::DumpText's access lines).
bool PassAccesses(const renderer::FrameResult& frame, std::string_view pass, std::string_view access,
                  std::string_view resource)
{
    const size_t at = frame.graphText.find("] " + std::string(pass) + " (");
    if (at == std::string::npos)
    {
        return false;
    }
    const size_t end = frame.graphText.find("\n  [", at);
    const std::string block = frame.graphText.substr(at, end == std::string::npos ? std::string::npos : end - at);
    return block.find(std::string(access) + " " + std::string(resource)) != std::string::npos;
}

} // namespace

// A glowing floor seen straight down through level water that only absorbs: what reaches the camera is the floor's
// radiance through the surface (its Fresnel transmittance, and eta^2 less radiance in the air than in the water)
// dimmed by Beer-Lambert over the depth, red gone first.
TEST(WaterRender_FloorFadesByBeerLambert)
{
    TaskSystem tasks(4);
    const renderer::Material water = AbsorbingWater();
    const renderer::Material glow{
        .name = "Glow", .baseColor = {0.0f, 0.0f, 0.0f}, .roughness = 1.0f, .emissionNits = 10.0f};
    for (float depth : {0.5f, 2.0f, 6.0f})
    {
        const renderer::SceneDesc scene = Pool(water, glow, depth);
        renderer::Camera camera;
        camera.position = {0.0f, 1.0f, 0.0f};
        camera.pitch = kLookDown;
        camera.verticalFov = 0.1f;
        const float3 mean = MeanRgb(pt::RenderReference(scene, camera, Settings(tasks, 16, 16, 8)));
        const float3 expected =
            BeerLambert(water.waterAbsorption, depth) * (10.0f * NormalTransmittance() / (kEta * kEta));
        EXPECT(NearRgb(mean, expected, 0.02, "floor " + std::to_string(depth) + " m down"));
    }
}

// A camera under a leaf floating just beneath the surface is still in the water: it looks for the water's surface
// among the water surfaces alone (kInstanceMaskWater), so it sees the glowing floor 3 m down dimmed by that much water
// (else it would take itself to be in the air and see the floor undimmed).
TEST(WaterRender_CameraUnderAFloatingLeafIsInTheWater)
{
    TaskSystem tasks(4);
    const renderer::Material water = AbsorbingWater();
    const renderer::Material glow{
        .name = "Glow", .baseColor = {0.0f, 0.0f, 0.0f}, .roughness = 1.0f, .emissionNits = 10.0f};
    renderer::SceneDesc scene = Pool(water, glow, 4.0f);
    AddPanel(scene, kBlack, {0.0f, -0.02f, 0.0f}, 1.0f, {0.0f, 1.0f, 0.0f});
    renderer::Camera camera;
    camera.position = {0.0f, -1.0f, 0.0f};
    camera.pitch = kLookDown;
    camera.verticalFov = 0.1f;
    const float3 mean = MeanRgb(pt::RenderReference(scene, camera, Settings(tasks, 16, 4, 4)));
    EXPECT(NearRgb(mean, BeerLambert(water.waterAbsorption, 3.0f) * 10.0f, 0.02, "the floor seen from under a leaf"));
}

// From under level water the sky shows through Snell's window: straight up its radiance through the surface (eta^2
// more radiance in the water) dimmed over the depth; beyond the critical angle the surface reflects the water below
// it totally (here a black floor: dark).
TEST(WaterRender_SnellsWindowFromBelow)
{
    TaskSystem tasks(4);
    const renderer::Material water = AbsorbingWater();
    for (float depth : {1.0f, 4.0f})
    {
        renderer::SceneDesc scene = Pool(water, kBlack, 20.0f);
        scene.environment = {1.0f, 1.0f, 1.0f};
        renderer::Camera camera;
        camera.position = {0.0f, -depth, 0.0f};
        camera.pitch = kLookUp;
        camera.verticalFov = 0.1f;
        const float3 mean = MeanRgb(pt::RenderReference(scene, camera, Settings(tasks, 16, 16, 8)));
        const float3 expected = BeerLambert(water.waterAbsorption, depth) * (NormalTransmittance() * kEta * kEta);
        EXPECT(NearRgb(mean, expected, 0.02, "sky " + std::to_string(depth) + " m down"));
    }
    // The window's edge: 48.8 degrees from the vertical.
    renderer::SceneDesc scene = Pool(water, kBlack, 20.0f);
    scene.environment = {1.0f, 1.0f, 1.0f};
    renderer::Camera camera;
    camera.position = {0.0f, -1.0f, 0.0f};
    camera.pitch = kLookUp;
    camera.verticalFov = 2.6f;
    const u32 size = 48;
    const Image image = pt::RenderReference(scene, camera, Settings(tasks, size, 8, 8));
    const double tanHalf = std::tan(0.5 * camera.verticalFov);
    double inside = 0.0;
    double outside = 0.0;
    u32 insideCount = 0;
    u32 outsideCount = 0;
    for (u32 y = 0; y < size; ++y)
    {
        for (u32 x = 0; x < size; ++x)
        {
            const double u = (2.0 * (x + 0.5) / size - 1.0) * tanHalf;
            const double v = (2.0 * (y + 0.5) / size - 1.0) * tanHalf;
            const double angle = std::atan(std::sqrt(u * u + v * v)) * 180.0 / 3.14159265358979;
            const float* p = image.At(x, y);
            const double value = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            if (angle < 40.0)
            {
                inside += value;
                ++insideCount;
            }
            else if (angle > 56.0)
            {
                outside += value;
                ++outsideCount;
            }
        }
    }
    EXPECT(insideCount > 0 && outsideCount > 0);
    EXPECT(inside / insideCount > 1.0);    // about 1.6: the sky, eta^2 brighter
    EXPECT(outside / outsideCount < 0.02); // the floor's darkness reflected totally
}

// A white furnace: a ball of water (scattering, with foam) vanishes into the environment, and from inside it the
// environment looks eta^2 brighter, as everywhere in water in equilibrium with it.
TEST(WaterRender_WhiteFurnaceAboveAndBelow)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene = scenes::MakeFurnaceScene();
    scene.meshes = {renderer::MakeSphere("Ball", 0.6f, 48)};
    scene.materials = {
        renderer::MakeWaterMaterial("Water", renderer::MakeWaterMedium(renderer::WaterKind::Murky), 0.1f, 0.3f)};
    scene.instances.resize(1);
    scene.instances[0] = {};
    scene.instances[0].name = "Ball";
    renderer::SetTransform(scene.instances[0], {0.0f, 0.5f, 0.0f});
    pt::ReferenceSettings settings = Settings(tasks, 32, 32, 64);
    settings.furnace = true;
    settings.applyExposure = true; // furnace exposure maps the environment to 0.18
    EXPECT(Near(Luminance(MeanRgb(pt::RenderReference(scene, scene.camera, settings))), 0.18, 0.015, "above"));

    scene.materials[0] = renderer::MakeWaterMaterial("Water", renderer::MakeWaterMedium(renderer::WaterKind::Clear));
    renderer::Camera inside = scene.camera;
    inside.position = {0.0f, 0.5f, 0.0f};
    EXPECT(Near(Luminance(MeanRgb(pt::RenderReference(scene, inside, settings))), 0.18 * kEta * kEta, 0.015, "inside"));
}

// Light sampling and BSDF sampling agree under water: a lamp in the water (shadow rays that stay in it are exact), and
// a lamp above it with water surfaces blocking shadow rays (pathtracer.waterShadows=0: the light crosses the surface on
// the BSDFs' paths alone). The straight shadow lines through the surface give a level diffuse floor the light of a
// lamp far above it as the refracted light would.
TEST(WaterRender_LightSamplingAgreesWithBsdfSampling)
{
    TaskSystem tasks(4);
    const renderer::Material water =
        renderer::MakeWaterMaterial("Water", renderer::MakeWaterMedium(renderer::WaterKind::Clear));
    const renderer::Material grey{.name = "Grey", .baseColor = {0.5f, 0.5f, 0.5f}, .roughness = 0.9f};
    renderer::Camera camera;
    camera.position = {0.0f, 1.5f, 2.5f};
    camera.pitch = -0.9f;
    camera.verticalFov = 0.8f;

    // (A lamp large enough for the paths to find it often: at 0.3 m the paths' estimate still varied by 4%.)
    renderer::SceneDesc below = Pool(water, grey, 2.0f);
    AddPanel(below, {.name = "Lamp", .baseColor = {0.0f, 0.0f, 0.0f}, .emissionNits = 28.0f}, {0.3f, -0.8f, -0.5f},
             0.8f, {0.0f, -1.0f, 0.0f});
    pt::ReferenceSettings settings = Settings(tasks, 24, 256, 12);
    const double nee = Luminance(MeanRgb(pt::RenderReference(below, camera, settings)));
    settings.nextEventEstimation = false;
    const double bsdf = Luminance(MeanRgb(pt::RenderReference(below, camera, settings)));
    EXPECT(nee > 0.05);
    EXPECT(Near(nee, bsdf, 0.03, "lamp under water: light sampling"));
    settings.samplesPerPixel = 128;

    renderer::SceneDesc above = Pool(water, grey, 1.0f);
    AddPanel(above, {.name = "Lamp", .baseColor = {0.0f, 0.0f, 0.0f}, .emissionNits = 2.0f}, {0.0f, 30.0f, 0.0f}, 40.0f,
             {0.0f, -1.0f, 0.0f});
    settings.nextEventEstimation = true;
    settings.waterShadows = false;
    const double blocked = Luminance(MeanRgb(pt::RenderReference(above, camera, settings)));
    settings.nextEventEstimation = false;
    const double paths = Luminance(MeanRgb(pt::RenderReference(above, camera, settings)));
    settings.nextEventEstimation = true;
    settings.waterShadows = true;
    const double straight = Luminance(MeanRgb(pt::RenderReference(above, camera, settings)));
    EXPECT(blocked > 0.05);
    EXPECT(Near(blocked, paths, 0.04, "lamp above water, blocked shadow rays"));
    EXPECT(Near(straight, paths, 0.05, "lamp above water, straight shadow lines"));
}

// In real time (pathtracer.waterSunOnce) a walk in water takes the sun in straight lines at one of its scattering
// events, chosen by what each would take unshadowed, its light over the probability of that choice: the image's mean
// is every event's own (unbiased). From 2 m down in the sea's water over a black floor 6 m down, the sun 50 degrees up:
// the sun the water scatters is most of the image (the sky alone, by blocked shadow rays: a quarter; the two means
// agreed within 0.05%).
TEST(WaterRender_SunAtOneEventOfAWalkKeepsTheMean)
{
    TaskSystem tasks(4);
    const renderer::Material black{.name = "Black", .baseColor = {0.0f, 0.0f, 0.0f}, .roughness = 1.0f};
    renderer::SceneDesc scene = Pool(
        renderer::MakeWaterMaterial("Water", renderer::MakeWaterMedium(renderer::WaterKind::Sea), 0.1f), black, 6.0f);
    scene.sky = {.physical = true, .sunElevation = 50.0f, .sunAzimuth = 30.0f};
    renderer::Camera camera;
    camera.position = {0.0f, -2.0f, 0.0f};
    camera.verticalFov = 1.4f;
    pt::ReferenceSettings settings = Settings(tasks, 24, 96, 16);
    const double every = Luminance(MeanRgb(pt::RenderReference(scene, camera, settings)));
    settings.waterSunOnce = true;
    const double once = Luminance(MeanRgb(pt::RenderReference(scene, camera, settings)));
    settings.waterShadows = false; // (the sun only by the paths through the surface: none through level water)
    settings.waterSunOnce = false;
    const double sky = Luminance(MeanRgb(pt::RenderReference(scene, camera, settings)));
    EXPECT(sky > 0.0 && every > 2.0 * sky);
    EXPECT(once != every); // (the flag reached the walk)
    EXPECT(Near(once, every, 0.02, "the sun at one event of a walk"));
}

// The camera's water surfaces as a denoised frame shows them (ReferenceSettings::waterMirror, kWaterMirrorBodies,
// docs/architecture.md §8.37): no random choice is left in them, so one sample a pixel gives a level pool's smooth
// picture, where a path a pixel takes the bed, the water or the sky by chance. Its light is the paths', within the
// error of the closed forms under the surface (0.3 - 0.9% in clear water and the sea's, 16% too bright in a murky one).
TEST(WaterRender_MirroredBodyHasNoNoise)
{
    TaskSystem tasks(4);
    const renderer::Material grey{.name = "Grey", .baseColor = {0.5f, 0.5f, 0.5f}, .roughness = 0.9f};
    struct Case
    {
        renderer::WaterKind kind;
        float pitch;
    };
    for (const Case& c : {Case{renderer::WaterKind::Clear, -1.2f}, Case{renderer::WaterKind::Sea, -0.4f}})
    {
        renderer::SceneDesc scene =
            Pool(renderer::MakeWaterMaterial("Water", renderer::MakeWaterMedium(c.kind)), grey, 2.0f);
        scene.sky = {.physical = true, .sunElevation = 50.0f, .sunAzimuth = 90.0f};
        renderer::Camera camera;
        camera.position = {0.0f, 3.0f, 0.0f};
        camera.pitch = c.pitch;
        camera.verticalFov = 0.02f;
        // The pixels' mean luminance, and their standard deviation over it.
        auto statistics = [](const Image& image)
        {
            double sum = 0.0;
            double squares = 0.0;
            const u32 count = image.width * image.height;
            for (u32 i = 0; i < count; ++i)
            {
                const float* p = image.At(i % image.width, i / image.width);
                const double y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                sum += y;
                squares += y * y;
            }
            const double mean = sum / count;
            return std::pair(mean, std::sqrt(std::max(0.0, squares / count - mean * mean)) / mean);
        };
        const u32 samples = 128;
        pt::ReferenceSettings settings = Settings(tasks, 16, samples, 12);
        const auto [paths, spread] = statistics(pt::RenderReference(scene, camera, settings));
        settings.samplesPerPixel = 1;
        settings.waterMirror = true;
        const auto [mirrored, noise] = statistics(pt::RenderReference(scene, camera, settings));
        EXPECT(spread * std::sqrt(double(samples)) > 0.2); // one path a pixel
        EXPECT(noise < 0.01);
        EXPECT(Near(mirrored, paths, 0.03, "a mirrored pool's light, pitch " + std::to_string(c.pitch)));
    }
}

// A lamp lights a mirrored pool as it does the paths' (WaterLampLight, without the world radiance cache): nothing else
// shines here, and the mirror ray misses it, so that all the light is what the water and its bed send back. A far one:
// the closed form lights the bed with the light at the surface, 15% too much from a lamp 8 m above a bed 2 m down.
TEST(WaterRender_MirroredBodyTakesTheLampsLight)
{
    TaskSystem tasks(4);
    const renderer::Material grey{.name = "Grey", .baseColor = {0.5f, 0.5f, 0.5f}, .roughness = 0.9f};
    renderer::SceneDesc scene =
        Pool(renderer::MakeWaterMaterial("Water", renderer::MakeWaterMedium(renderer::WaterKind::Clear)), grey, 2.0f);
    AddPanel(scene, {.name = "Lamp", .baseColor = {0.0f, 0.0f, 0.0f}, .emissionNits = 28.0f}, {70.0f, 80.0f, -20.0f},
             80.0f, {0.0f, -1.0f, 0.0f});
    renderer::Camera camera;
    camera.position = {0.0f, 3.0f, 0.0f};
    camera.pitch = -1.2f;
    camera.verticalFov = 0.02f;
    pt::ReferenceSettings settings = Settings(tasks, 16, 256, 12);
    const double paths = Luminance(MeanRgb(pt::RenderReference(scene, camera, settings)));
    settings.waterMirror = true;
    const double mirrored = Luminance(MeanRgb(pt::RenderReference(scene, camera, settings)));
    EXPECT(paths > 0.05);
    EXPECT(Near(mirrored, paths, 0.05, "a lamp's light on a mirrored pool"));
}

// What a mirrored surface shows (ReferenceSettings::waterMirror) where nothing solid lies under it or behind it is the
// paths': through a layer of water seen from below the sky beyond its far side, which once stayed dark; and past the
// top of a wall that hides a low sun the sky alone, not the glitter the sun would leave there (a mirror ray's sun is as
// wide as the waves smear it, and reached over the wall).
TEST(WaterRender_MirrorShowsTheSkyThePathsSee)
{
    TaskSystem tasks(4);
    auto light = [&](const renderer::SceneDesc& scene, const renderer::Camera& camera, bool mirror)
    {
        pt::ReferenceSettings settings = Settings(tasks, 16, mirror ? 1 : 256, 12);
        settings.waterMirror = mirror;
        return Luminance(MeanRgb(pt::RenderReference(scene, camera, settings)));
    };
    renderer::Camera camera;
    camera.verticalFov = 0.02f;

    renderer::SceneDesc layer = Pool(AbsorbingWater(), kBlack, 0.5f);
    // (The floor's quad as the water's lower face.)
    layer.meshes[1] = renderer::MakeQuad("Under", {-100.0f, -0.5f, -100.0f}, {100.0f, -0.5f, -100.0f},
                                         {100.0f, -0.5f, 100.0f}, {-100.0f, -0.5f, 100.0f}, {0.0f, -1.0f, 0.0f});
    layer.instances[1].material = 0;
    layer.sky = {.physical = true, .sunElevation = 50.0f, .sunAzimuth = 90.0f};
    camera.position = {0.0f, -3.0f, 0.0f};
    camera.pitch = 0.9f;
    const double through = light(layer, camera, false);
    EXPECT(through > 0.0);
    EXPECT(Near(light(layer, camera, true), through, 0.03, "the sky through a layer of water"));

    renderer::SceneDesc walled = Pool(AbsorbingWater(), kBlack, 40.0f);
    walled.sky = {.physical = true, .sunElevation = 20.0f, .sunAzimuth = 180.0f};
    camera.position = {0.0f, 1.0f, 0.0f};
    camera.pitch = -0.3927f; // 22.5 degrees
    const double open = light(walled, camera, true);
    // 10 m past the water the sight meets, 21.5 degrees high from there: over the sun, under the mirror ray.
    const float z = -1.0f / std::tan(0.3927f) - 10.0f;
    const float top = 10.0f * std::tan(0.3752f);
    walled.meshes.push_back(renderer::MakeQuad("Wall", {-50.0f, 0.0f, z}, {50.0f, 0.0f, z}, {50.0f, top, z},
                                               {-50.0f, top, z}, {0.0f, 0.0f, 1.0f}));
    renderer::Instance wall;
    wall.name = "Wall";
    wall.mesh = 2;
    wall.material = 1;
    walled.instances.push_back(wall);
    const double shaded = light(walled, camera, true);
    EXPECT(open > 2.0 * shaded); // (the glitter where the sun is seen)
    EXPECT(Near(shaded, light(walled, camera, false), 0.03, "a mirrored sky over a wall before the sun"));
}

// A closed body of water (a ball of it under a lamp) has no vertex in its water: nothing to take in straight lines, so
// the straight lines' mode must agree with blocked shadow rays and with the paths alone. (The surface's vertex once
// took the lamp through the ball's far side in straight lines, which the far side's vertex then left out: 5 - 8% off.)
TEST(WaterRender_ClosedWaterTakesNoStraightLines)
{
    TaskSystem tasks(4);
    renderer::SceneDesc scene;
    scene.name = "ball";
    renderer::Material water = AbsorbingWater();
    water.roughness = 0.1f; // (rough enough for the paths alone to find the lamp often)
    scene.materials = {water};
    scene.meshes = {renderer::MakeSphere("Ball", 0.6f, 48)};
    scene.instances.resize(1);
    scene.instances[0].name = "Ball";
    const renderer::Material grey{.name = "Grey", .baseColor = {0.5f, 0.5f, 0.5f}, .roughness = 0.9f};
    AddPanel(scene, grey, {0.0f, -0.8f, 0.0f}, 6.0f, {0.0f, 1.0f, 0.0f});
    AddPanel(scene, {.name = "Lamp", .baseColor = {0.0f, 0.0f, 0.0f}, .emissionNits = 5.0f}, {0.0f, 2.5f, -1.5f}, 3.0f,
             {0.0f, -1.0f, 0.0f});
    renderer::Camera camera;
    camera.position = {0.0f, 0.0f, 2.2f};
    camera.verticalFov = 0.7f;
    pt::ReferenceSettings settings = Settings(tasks, 24, 512, 12);
    const double straight = Luminance(MeanRgb(pt::RenderReference(scene, camera, settings)));
    settings.waterShadows = false;
    const double blocked = Luminance(MeanRgb(pt::RenderReference(scene, camera, settings)));
    settings.nextEventEstimation = false;
    const double paths = Luminance(MeanRgb(pt::RenderReference(scene, camera, settings)));
    EXPECT(blocked > 0.05);
    EXPECT(Near(straight, blocked, 0.01, "a ball of water, straight shadow lines"));
    EXPECT(Near(blocked, paths, 0.03, "a ball of water, blocked shadow rays"));
}

// Under the hybrid frame's direct light (kFlagHybridDirect, docs/architecture.md §8.34) the paths leave the sun's light
// at the first surface to the hybrid's passes, but not where the camera sees water or is in it (§8.37): HybridSurfaces
// gives a water surface no sun, so those paths count it whole, the reflection's included. With the same seeds such an
// image is the same bit for bit (here with the sun's glint in view); a dry panel in the sun loses its sun's light.
TEST(WaterRender_HybridSunLeavesWaterPixelsToThePaths)
{
    TaskSystem tasks(4);
    const renderer::Material grey{.name = "Grey", .baseColor = {0.5f, 0.5f, 0.5f}, .roughness = 0.6f};
    renderer::SceneDesc scene = Pool(
        renderer::MakeWaterMaterial("Water", renderer::MakeWaterMedium(renderer::WaterKind::Sea), 0.1f), grey, 2.0f);
    // Low ahead of the cameras below, and large: the surface's reflection and the light across it reach its disc often.
    scene.sky = {.physical = true, .sunElevation = 20.0f, .sunAzimuth = 180.0f, .sunAngularRadius = 8.0f};
    AddPanel(scene, grey, {20.0f, 0.4f, 0.0f}, 1.5f, {0.0f, 1.0f, 0.0f});
    auto equal = [](const Image& a, const Image& b)
    {
        u32 differ = 0;
        for (u32 y = 0; y < a.height; ++y)
        {
            for (u32 x = 0; x < a.width; ++x)
            {
                const float* left = a.At(x, y);
                const float* right = b.At(x, y);
                differ += std::equal(left, left + 3, right, air::SameBits<float>) ? 0u : 1u;
            }
        }
        if (differ != 0u)
        {
            std::fprintf(stderr, "  %u pixels differ\n", differ);
        }
        return differ == 0u;
    };
    pt::ReferenceSettings paths = Settings(tasks, 32, 8, 8);
    pt::ReferenceSettings hybrid = paths;
    hybrid.hybridDirect = true;
    renderer::Camera above;
    above.position = {0.0f, 1.5f, 0.0f};
    above.pitch = -0.35f; // the water out to its far edge, the sun's reflection in the middle
    EXPECT(equal(pt::RenderReference(scene, above, paths), pt::RenderReference(scene, above, hybrid)));
    renderer::Camera under;
    under.position = {0.0f, -1.0f, 0.0f};
    under.pitch = 0.8f; // Snell's window with the sun in it, and the surface's reflection of the floor
    EXPECT(equal(pt::RenderReference(scene, under, paths), pt::RenderReference(scene, under, hybrid)));
    renderer::Camera panel;
    panel.position = {20.0f, 3.0f, 0.0f};
    panel.pitch = kLookDown;
    panel.verticalFov = 0.2f;
    const double lit = Luminance(MeanRgb(pt::RenderReference(scene, panel, paths)));
    const double unlit = Luminance(MeanRgb(pt::RenderReference(scene, panel, hybrid)));
    EXPECT(unlit > 0.0 && unlit < 0.8 * lit);
}

// A scene with water runs the water kernels (with ReSTIR GI's in real time) after the pass that finds the camera's
// water, their debug views too; volumes take the volumes' kernels instead, and invalid water does not validate.
TEST(WaterRender_ScenesRunTheirKernels)
{
    airtest::Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, airtest::ClearWaterScene());
    h.camera = h.scene->Desc().camera;
    const renderer::FrameResult accumulating = h.Frame();
    EXPECT(accumulating.validationErrors.empty());
    EXPECT(airtest::ContainsLine(accumulating.commands, "SetPipeline pipeline 'PathTracer.TraceWater'"));
    EXPECT(airtest::CountLines(accumulating.commands, "BeginEvent 'PathTracer.WaterCamera'") == 1);
    EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"waterKernels\":true") != std::string::npos);

    // In real time the plain kernel takes the pixels whose camera ray meets no water, the water kernel the rest.
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    for (const char* split : {"0", "1", "2"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.waterSplit", split));
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.TraceGi'"));
        EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.TraceGiWater'"));
    }
    EXPECT(h.runner->SetParameter("pathtracer.water", "2"));
    const renderer::FrameResult everywhere = h.Frame();
    EXPECT(everywhere.validationErrors.empty());
    EXPECT(!airtest::ContainsLine(everywhere.commands, "SetPipeline pipeline 'PathTracer.TraceGi'"));
    EXPECT(airtest::ContainsLine(everywhere.commands, "SetPipeline pipeline 'PathTracer.TraceGiWater'"));
    EXPECT(!h.runner->SetParameter("pathtracer.water", "3"));
    EXPECT(h.runner->SetParameter("pathtracer.water", "1"));
    EXPECT(!h.runner->SetParameter("pathtracer.waterSplit", "3"));
    for (const char* view : {"29", "30", "1"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.debugView", view));
        EXPECT(h.Frame().validationErrors.empty());
    }
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.waterShadows", "0"));
    EXPECT(h.Frame().validationErrors.empty());
    // water=0: the plain kernels draw it as still water, and nothing looks for the camera's water.
    EXPECT(h.runner->SetParameter("pathtracer.water", "0"));
    const renderer::FrameResult still = h.Frame();
    EXPECT(still.validationErrors.empty());
    EXPECT(airtest::ContainsLine(still.commands, "SetPipeline pipeline 'PathTracer.TraceGi'"));
    EXPECT(!airtest::ContainsLine(still.commands, "SetPipeline pipeline 'PathTracer.TraceGiWater'"));
    EXPECT(airtest::CountLines(still.commands, "BeginEvent 'PathTracer.WaterCamera'") == 0);
    EXPECT(h.runner->SetParameter("pathtracer.water", "1"));

    h.scene->SetVolumes({{.enabled = true, .position = {0.0f, 0.5f, -4.0f}, .size = 1.0f}});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    const renderer::FrameResult volume = h.Frame();
    EXPECT(volume.validationErrors.empty());
    EXPECT(!airtest::ContainsLine(volume.commands, "SetPipeline pipeline 'PathTracer.TraceWater'"));
    EXPECT(airtest::CountLines(volume.commands, "BeginEvent 'PathTracer.WaterCamera'") == 0);
    EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"waterKernels\":false") != std::string::npos);

    renderer::SceneDesc bad = airtest::ClearWaterScene();
    for (renderer::Material& m : bad.materials)
    {
        if (m.water)
        {
            m.waterIor = 3.0f;
        }
    }
    EXPECT(!renderer::Validate(bad).empty());
    bad = airtest::BuiltinScene("still_sea");
    for (renderer::Material& m : bad.materials)
    {
        if (m.water)
        {
            m.emissionNits = 10.0f;
        }
    }
    EXPECT(!renderer::Validate(bad).empty());
}

// Only the post pass consumes the current frame's mirror layer. TAA must finish writing its output first.
TEST(WaterRender_MirrorSeaAfterTemporalFiltering)
{
    airtest::Headless h({"pathtracer", "taa"});
    renderer::SceneDesc scene = scenes::MakeCornellBox();
    renderer::OceanDesc sea;
    sea.cascades.resolution = 32;
    renderer::AddSea(scene, sea);
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(scene));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.waterMirror", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.waterSplit", "1"));
    auto check = [&](bool expected)
    {
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        const auto status = h.runner->FindFeature("pathtracer")->GetStatus();
        const auto* active = status.Find("mirrorSea");
        EXPECT(active && active->IsBool() && active->AsBool() == expected);
        EXPECT(airtest::CountLines(frame.commands, "BeginEvent 'PathTracer.MirrorSea'") == (expected ? 1u : 0u));
        EXPECT(PassAccesses(frame, "PathTracer.Resolve", "write", "PathTracer.MirrorSeaLayer") == expected);
        EXPECT(PassAccesses(frame, "PathTracer.MirrorSea", "read ", "PathTracer.MirrorSeaLayer") == expected);
        if (expected)
        {
            EXPECT(!PassAccesses(frame, "TAA", "read ", "PathTracer.MirrorSeaLayer"));
            const auto mirror = frame.graphText.find("] PathTracer.MirrorSea (");
            const auto tonemap = frame.graphText.find("] Tonemap (");
            EXPECT(frame.graphText.find("] TAA.Output (") < mirror && mirror < tonemap && tonemap != std::string::npos);
        }
    };
    check(false); // No consumer of kMirrorSea.

    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    for (const char* name : {"mirrorSea", "tonemap"})
    {
        auto feature = registry.Create(name);
        EXPECT(feature != nullptr);
        if (!feature)
        {
            return;
        }
        EXPECT(h.runner->AddFeature(name, std::move(feature)));
    }
    check(true);
    EXPECT(h.runner->SetParameter("pathtracer.waterMirror", "0"));
    check(false);
    EXPECT(h.runner->SetParameter("pathtracer.waterMirror", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.waterSplit", "0"));
    check(false);
    EXPECT(h.runner->SetParameter("pathtracer.waterSplit", "2")); // Keep splitting even during accumulation.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "29"));
    check(false);
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    check(false);
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    check(true);

    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, scenes::MakeCornellBox());
    h.camera = h.scene->Desc().camera;
    check(false);
}

// At one sample a pixel the water kernel leaves its reflection paths to a pass of their own (waterBranchPass), as many
// threads as it appended, whose light lands in the samples between the trace and the resolve. With more samples or a
// debug view they stay in the kernel; without the split (waterSplit=0) there are none: no pass, no paths' buffer.
TEST(WaterRender_ReflectionPathsInAPassOfTheirOwn)
{
    airtest::Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, airtest::ClearWaterScene());
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.spp", "1"));
    const renderer::FrameResult frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.TraceGiWaterDefer'"));
    EXPECT(airtest::CountLines(frame.commands, "BeginEvent 'PathTracer.WaterBranch'") == 1);
    EXPECT(airtest::ContainsLine(frame.commands, "DispatchIndirect buf 'PathTracer.WaterBranches'"));
    auto at = [&](std::string_view needle)
    {
        return std::ranges::find_if(frame.commands,
                                    [&](const std::string& line) { return line.find(needle) != std::string::npos; }) -
               frame.commands.begin();
    };
    EXPECT(at("BeginEvent 'PathTracer.Trace'") < at("BeginEvent 'PathTracer.WaterBranch'"));
    EXPECT(at("BeginEvent 'PathTracer.WaterBranch'") < at("BeginEvent 'PathTracer.Resolve'"));
    EXPECT(at("BeginEvent 'PathTracer.Resolve'") < std::ssize(frame.commands));
    EXPECT(h.runner->SetParameter("pathtracer.restirGi", "0"));
    const renderer::FrameResult plain = h.Frame();
    EXPECT(plain.validationErrors.empty());
    EXPECT(airtest::ContainsLine(plain.commands, "SetPipeline pipeline 'PathTracer.TraceWaterDefer'"));
    EXPECT(airtest::CountLines(plain.commands, "BeginEvent 'PathTracer.WaterBranch'") == 1);
    EXPECT(h.runner->SetParameter("pathtracer.restirGi", "1"));
    struct Switch
    {
        const char* name;
        const char* value;
        const char* restore;
    };
    // (debug view 29: the water's transmittance)
    for (const Switch& s : {Switch{"pathtracer.spp", "2", "1"}, Switch{"pathtracer.debugView", "29", "0"},
                            Switch{"pathtracer.waterSplit", "0", "1"}, Switch{"pathtracer.waterBranchPass", "0", "1"}})
    {
        EXPECT(h.runner->SetParameter(s.name, s.value));
        const renderer::FrameResult traced = h.Frame();
        EXPECT(traced.validationErrors.empty());
        EXPECT(airtest::ContainsLine(traced.commands, "SetPipeline pipeline 'PathTracer.TraceGiWater'") ||
               airtest::ContainsLine(traced.commands, "SetPipeline pipeline 'PathTracer.TraceWater'"));
        EXPECT(!airtest::ContainsLine(traced.commands, "WaterDefer'"));
        EXPECT(airtest::CountLines(traced.commands, "BeginEvent 'PathTracer.WaterBranch'") == 0);
        EXPECT(!airtest::ContainsLine(traced.commands, "'PathTracer.WaterBranches'"));
        EXPECT(h.runner->SetParameter(s.name, s.restore));
    }
}

// Under the hybrid frame's direct light (pathtracer.hybridDirect over the rasterized first surface,
// docs/architecture.md §8.34) the water kernel keeps the pixels that see water, its reflection paths in their pass,
// beside the hybrid's passes over the paths' frame: above the water and in it. HybridSurfaces leaves the sun to the
// paths only where the water kernel takes the pixel (a water surface, or every pixel while the camera is in the water):
// it reads the camera's water while the water kernels run. With pathtracer.water=0 the plain kernels draw the water and
// leave its surface's sun to the hybrid like any other's (HybridSurfaces kept it off them, and they had none).
TEST(WaterRender_HybridDirectLightBesideTheWaterKernel)
{
    airtest::Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, airtest::ClearWaterScene());
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.spp", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "1"));
    const renderer::Camera under{.position = {0.0f, -2.0f, -9.0f}, .pitch = 0.3f};
    for (const renderer::Camera& camera : {h.camera, under})
    {
        h.camera = camera;
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.HybridSurfaces'"));
        EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.HybridSunRays'"));
        EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.TraceGiWaterDefer'"));
        EXPECT(airtest::CountLines(frame.commands, "BeginEvent 'PathTracer.WaterBranch'") == 1);
        EXPECT(airtest::CountLines(frame.commands, "BeginEvent 'PathTracer.HybridDirectLight'") == 1);
        EXPECT(h.runner->FindFeature("pathtracer")->GetStatus()["hybrid"]["direct"].AsString() == "on");
        EXPECT(PassAccesses(frame, "PathTracer.HybridSurfaces", "read ", "PathTracer.WaterCamera"));
    }
    EXPECT(h.runner->SetParameter("pathtracer.water", "0"));
    for (const renderer::Camera& camera : {h.scene->Desc().camera, under})
    {
        h.camera = camera;
        const renderer::FrameResult dry = h.Frame();
        EXPECT(dry.validationErrors.empty());
        EXPECT(airtest::ContainsLine(dry.commands, "SetPipeline pipeline 'PathTracer.HybridSurfaces'"));
        EXPECT(airtest::CountLines(dry.commands, "BeginEvent 'PathTracer.WaterCamera'") == 0);
        EXPECT(!PassAccesses(dry, "PathTracer.HybridSurfaces", "read ", "PathTracer.WaterCamera"));
    }
}

// With the hybrid's traced indirect light (pathtracer.hybridIndirect) the camera's paths end at their first vertex in
// clear water, which PathTracer.WaterRefract shades with the world radiance cache (waterRefract,
// docs/architecture.md §8.37): as many threads as the water kernel appended after its reflection paths, between the GI
// and the reflections (which read the frame's light it adds to), before the cache's update folds its training; in mode
// B (a frame of the hybrid's own, where the water kernel runs for the water's pixels alone, and the reflections read
// the direct light texture, which it adds to as well) and in mode A. Off, without the traced indirect light, with the
// reflection paths traced in the kernel or with more samples, it does not run, and the paths go on in the kernel; nor
// in a scene without clear water (the still sea's).
TEST(WaterRender_RefractionThroughTheCache)
{
    airtest::Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, airtest::ClearWaterScene());
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.spp", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    const renderer::Camera under{.position = {0.0f, -2.0f, -9.0f}, .pitch = 0.3f};
    for (const renderer::Camera& camera : {h.camera, under})
    {
        h.camera = camera;
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.TraceWaterDefer'"));
        EXPECT(airtest::CountLines(frame.commands, "BeginEvent 'PathTracer.WaterRefract'") == 1);
        EXPECT(airtest::CountLines(frame.commands, "DispatchIndirect buf 'PathTracer.WaterBranches'") == 2);
        auto at = [&](std::string_view needle)
        {
            return std::ranges::find_if(frame.commands, [&](const std::string& line)
                                        { return line.find(needle) != std::string::npos; }) -
                   frame.commands.begin();
        };
        EXPECT(at("BeginEvent 'PathTracer.Trace'") < at("BeginEvent 'PathTracer.WaterBranch'"));
        EXPECT(at("BeginEvent 'PathTracer.Indirect.Gi'") < at("BeginEvent 'PathTracer.WaterRefract'"));
        EXPECT(at("BeginEvent 'PathTracer.WaterRefract'") < at("BeginEvent 'PathTracer.Indirect.Reflect'"));
        EXPECT(at("BeginEvent 'PathTracer.WaterRefract'") < at("BeginEvent 'PathTracer.Indirect.CacheUpdate'"));
        EXPECT(at("BeginEvent 'PathTracer.Indirect.Composite'") < at("BeginEvent 'PathTracer.Resolve'"));
        EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"waterRefract\":true") != std::string::npos);
        EXPECT(h.runner->FindFeature("pathtracer")->GetStatus()["hybrid"]["ownFrame"].AsBool()); // mode B
        EXPECT(PassAccesses(frame, "PathTracer.WaterRefract", "write", "PathTracer.DirectLight"));
        EXPECT(PassAccesses(frame, "PathTracer.Indirect.Reflect", "read ", "PathTracer.DirectLight"));
    }
    // Mode A (the kernel traces the first surface; the hybrid's direct light without its own frame).
    EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "0"));
    for (const renderer::Camera& camera : {h.scene->Desc().camera, under})
    {
        h.camera = camera;
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(airtest::CountLines(frame.commands, "BeginEvent 'PathTracer.WaterRefract'") == 1);
        EXPECT(airtest::CountLines(frame.commands, "BeginEvent 'PathTracer.HybridSurfaces'") == 0);
        EXPECT(!PassAccesses(frame, "PathTracer.WaterRefract", "write", "PathTracer.DirectLight"));
    }
    EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "1"));
    h.camera = h.scene->Desc().camera;
    struct Switch
    {
        const char* name;
        const char* value;
        const char* restore;
    };
    for (const Switch& s : {Switch{"pathtracer.waterRefract", "0", "1"}, Switch{"pathtracer.hybridIndirect", "0", "1"},
                            Switch{"pathtracer.waterBranchPass", "0", "1"}, Switch{"pathtracer.spp", "2", "1"},
                            Switch{"pathtracer.waterShadows", "0", "1"}})
    {
        EXPECT(h.runner->SetParameter(s.name, s.value));
        const renderer::FrameResult traced = h.Frame();
        EXPECT(traced.validationErrors.empty());
        EXPECT(airtest::CountLines(traced.commands, "BeginEvent 'PathTracer.WaterRefract'") == 0);
        EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"waterRefract\":false") != std::string::npos);
        EXPECT(h.runner->SetParameter(s.name, s.restore));
    }
    // In the furnace (no sun: the hybrid's direct light stands aside, its indirect light does not).
    EXPECT(h.runner->SetParameter("pathtracer.furnace", "1"));
    const renderer::FrameResult furnace = h.Frame();
    EXPECT(furnace.validationErrors.empty());
    EXPECT(airtest::CountLines(furnace.commands, "BeginEvent 'PathTracer.WaterRefract'") == 1);
    // The sea's water scatters within kWaterRefractFreePath: the water kernel keeps its paths, and no pass is added.
    EXPECT(h.runner->SetParameter("pathtracer.furnace", "0"));
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, airtest::BuiltinScene("still_sea"));
    h.camera = h.scene->Desc().camera;
    const renderer::FrameResult sea = h.Frame();
    EXPECT(sea.validationErrors.empty());
    EXPECT(airtest::ContainsLine(sea.commands, "SetPipeline pipeline 'PathTracer.TraceWaterDefer'"));
    EXPECT(airtest::CountLines(sea.commands, "BeginEvent 'PathTracer.WaterRefract'") == 0);
    EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"waterRefract\":false") != std::string::npos);
}

// Without water the plain kernels run, and no pass looks for the camera's water.
TEST(WaterRender_PlainScenesKeepThePlainKernels)
{
    airtest::Headless h({"pathtracer", "tonemap"});
    const renderer::FrameResult frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(airtest::CountLines(frame.commands, "BeginEvent 'PathTracer.WaterCamera'") == 0);
    EXPECT(!airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.TraceWater'"));
    EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"waterKernels\":false") != std::string::npos);
    // A Cornell box whose first material turns to water switches to them.
    h.scene->SetMaterial(0u, renderer::MakeWaterMaterial("Water", renderer::MakeWaterMedium(renderer::WaterKind::Sea)));
    const renderer::FrameResult water = h.Frame();
    EXPECT(water.validationErrors.empty());
    EXPECT(airtest::ContainsLine(water.commands, "SetPipeline pipeline 'PathTracer.TraceWater'"));
}
