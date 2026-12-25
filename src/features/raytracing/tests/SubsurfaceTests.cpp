// Subsurface scattering (Subsurface.hlsli, docs/architecture.md §8.20): the medium's half-space reflects the
// material's colour in all, and the integrator neither creates nor loses light with either model.

#include "TestFramework.h"
#include "TestHelpers.h"

#include "air/features/raytracing/Bsdf.h"
#include "air/features/raytracing/ReferenceRenderer.h"
#include "air/renderer/shader/HlslCompat.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <span>

using namespace air;
using renderer::float3;

namespace
{

double MeanLuminance(const Image& image, u32 x0, u32 y0, u32 x1, u32 y1)
{
    double sum = 0.0;
    for (u32 y = y0; y < y1; ++y)
    {
        for (u32 x = x0; x < x1; ++x)
        {
            const float* p = image.At(x, y);
            sum += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        }
    }
    return sum / (double(x1 - x0) * double(y1 - y0));
}

double MeanLuminance(const Image& image)
{
    return MeanLuminance(image, 0, 0, image.width, image.height);
}

bool Near(double value, double expected, double tolerance, const char* what)
{
    if (std::abs(value - expected) <= tolerance)
    {
        return true;
    }
    std::fprintf(stderr, "  %s = %.5f, expected %.5f +- %.5f\n", what, value, expected, tolerance);
    return false;
}

pt::ReferenceSettings Settings(TaskSystem& tasks, u32 spp, u32 model)
{
    pt::ReferenceSettings settings;
    settings.width = 32;
    settings.height = 32;
    settings.samplesPerPixel = spp;
    settings.maxBounces = 16;
    settings.subsurfaceModel = model;
    settings.tasks = &tasks;
    return settings;
}

// The medium's shader code on the CPU.
namespace walk
{

using namespace air::hlsl;

thread_local const float* tLut = nullptr; // the BSDF's tables

float BsdfLutLoad(uint index)
{
    return tLut[index];
}

// NOLINTBEGIN(readability-identifier-naming)
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4127) // the shader compares constants
#endif
#include "air/renderer/shader/Bsdf.hlsli"

#include "air/renderer/shader/SubsurfaceProfile.hlsli"
#ifdef _MSC_VER
#pragma warning(pop)
#endif
// NOLINTEND(readability-identifier-naming)

// What leaves a flat half-space of the medium per unit of light that enters it (cosine-weighted, through an
// index-matched boundary).
double HalfSpaceReflectance(float color, float g, u32 walks, uint seed)
{
    const float sigmaT = SubsurfaceExtinction(color, g);
    const float albedo = SubsurfaceSingleScattering(color, g);
    double sum = 0.0;
    for (u32 w = 0; w < walks; ++w)
    {
        uint rng = Pcg(seed ^ Pcg(w));
        const float u = Rand(rng);
        const float phi = kTwoPi * Rand(rng);
        float3 d(std::sqrt(u) * std::cos(phi), std::sqrt(u) * std::sin(phi), std::sqrt(1.0f - u)); // z: down
        float depth = 0.0f;
        float weight = 1.0f;
        while (weight > 0.0f)
        {
            depth -= std::log(1.0f - Rand(rng)) / sigmaT * d.z;
            if (depth <= 0.0f)
            {
                sum += weight;
                break;
            }
            weight *= albedo;
            // Henyey-Greenstein about the direction.
            const float xi = Rand(rng);
            const float t = (1.0f - g * g) / (1.0f - g + 2.0f * g * xi);
            const float cosTheta =
                g < 1e-3f ? 2.0f * xi - 1.0f : std::clamp((1.0f + g * g - t * t) / (2.0f * g), -1.0f, 1.0f);
            const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
            const float turn = kTwoPi * Rand(rng);
            d = ToWorld(MakeFrame(d), float3(sinTheta * std::cos(turn), sinTheta * std::sin(turn), cosTheta));
            if (weight < 0.05f)
            {
                weight = Rand(rng) < 0.25f ? weight * 4.0f : 0.0f;
            }
        }
    }
    return sum / double(walks);
}

} // namespace walk

} // namespace

// The half-space of the medium the BSDF LUT's inversion chooses reflects the colour in all.
TEST(Subsurface_HalfSpaceReflectsItsColour)
{
    constexpr u32 kWalks = 40000;
    TaskSystem tasks;
    const std::span<const float> lut = pt::GetBsdfLut();
    const float configs[][2] = {{0.2f, 0.0f}, {0.5f, 0.3f}, {0.8f, 0.0f}, {0.8f, 0.6f}, {0.95f, 0.9f}, {0.7f, 0.45f}};
    double totals[std::size(configs)] = {};
    tasks.ParallelFor(u32(std::size(configs)),
                      [&](u32 c)
                      {
                          walk::tLut = lut.data();
                          totals[c] = walk::HalfSpaceReflectance(configs[c][0], configs[c][1], kWalks, 7u + c);
                      });
    for (size_t c = 0; c < std::size(configs); ++c)
    {
        const double a = configs[c][0];
        EXPECT(Near(totals[c], a, 0.01 + 4.0 * std::sqrt(a * (1.0 - a) / kWalks), "half-space reflectance"));
    }
}

// White spheres of a subsurface material vanish into a uniform environment: the light that goes
// beneath leaves again, all of it, with either model.
TEST(Subsurface_WhiteFurnace)
{
    TaskSystem tasks;
    renderer::SceneDesc scene = scenes::MakeFurnaceScene();
    for (renderer::Mesh& mesh : scene.meshes)
    {
        mesh = renderer::MakeSphere(mesh.name, 0.2f, 24);
    }
    for (renderer::Material& m : scene.materials)
    {
        m.metallic = 0.0f;
        m.coat = false;
        m.subsurfaceRadius = {0.05f, 0.02f, 0.01f};
    }
    for (u32 model : {1u, 2u})
    {
        pt::ReferenceSettings settings = Settings(tasks, model == 1u ? 64 : 32, model);
        settings.width = 48;
        settings.furnace = true;
        const double mean = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
        std::printf("  model %u: furnace mean %.4f\n", model, mean);
        // The walk is exact; the profile loses a little on the spheres' curvature.
        EXPECT(Near(mean, 0.18, model == 1u ? 0.002 : 0.005, "subsurface furnace mean"));
    }
}

// A scene with subsurface materials runs the kernels that carry its light beneath (the layered variants)
// with either model; materials out of range do not validate.
TEST(Subsurface_ScenesRunTheirKernels)
{
    airtest::Headless h({"raytracing", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, airtest::BuiltinScene("subsurface"));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    for (const char* model : {"1", "2"})
    {
        EXPECT(h.runner->SetParameter("raytracing.subsurfaceModel", model));
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.TraceGiLayered'"));
    }
    EXPECT(!h.runner->SetParameter("raytracing.subsurfaceModel", "3"));
    EXPECT(!h.runner->SetParameter("raytracing.subsurfaceModel", "0"));

    renderer::SceneDesc bad = airtest::BuiltinScene("subsurface");
    bad.materials[0].metallic = 0.5f;
    EXPECT(!renderer::Validate(bad).empty());
    bad = airtest::BuiltinScene("subsurface");
    bad.materials[0].subsurfaceRadius = {-0.01f, 0.0f, 0.0f};
    EXPECT(!renderer::Validate(bad).empty());
}

// A thick slab lit by a uniform sky: far from its edges subsurface scattering moves the light around
// without changing how much the surface reflects, as the plain dielectric of its colour.
TEST(Subsurface_FlatSlabReflectsAsTheDiffuseLimit)
{
    TaskSystem tasks;
    renderer::SceneDesc scene;
    scene.name = "slab";
    scene.environment = {1.0f, 1.0f, 1.0f};
    scene.meshes.push_back(renderer::MakeBox("Slab", {4.0f, 1.0f, 4.0f}));
    scene.materials.push_back({.name = "Plain", .baseColor = {0.7f, 0.5f, 0.3f}, .roughness = 0.4f});
    renderer::Instance slab;
    slab.name = "Slab";
    scene.instances.push_back(slab);
    // Looking straight down at the slab's middle from 2 m above it.
    scene.camera.position = {0.0f, 3.0f, 0.0f};
    scene.camera.pitch = -1.5707f;
    scene.camera.verticalFov = 0.3f;
    pt::ReferenceSettings settings = Settings(tasks, 64, 1);
    settings.applyExposure = false;
    const double plain = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
    scene.materials[0].subsurfaceRadius = {0.05f, 0.03f, 0.02f};
    for (u32 model : {1u, 2u})
    {
        settings.subsurfaceModel = model;
        const double beneath = MeanLuminance(pt::RenderReference(scene, scene.camera, settings));
        std::printf("  model %u: %.4f, plain %.4f\n", model, beneath, plain);
        EXPECT(Near(beneath, plain, 0.015 * plain, "slab's reflectance"));
    }
}
