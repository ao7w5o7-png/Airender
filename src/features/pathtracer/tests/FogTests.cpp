// The fog (docs/architecture.md §8.38): its media's density against their majorants, delta and ratio tracking through
// them against their transmittance (FogLookup.hlsli, run on the shader source itself), and the passes of the froxels
// and of the fluids on the Null backend.

#include "TestFramework.h"
#include "TestHelpers.h"

#include "air/renderer/Fog.h"
#include "air/renderer/shader/FluidShared.h"
#include "air/renderer/shader/FogShared.h"
#include "air/renderer/shader/HlslCompat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace air;
using namespace airtest;

namespace
{

namespace fog
{
using namespace air::hlsl;
using namespace air::gpu;
// NOLINTBEGIN(readability-identifier-naming)
#include "../shaders/Sampling.hlsli"
// The fluids' grids: a constant density.
float gGridValue = 0.5f;
float FogGridSample(FogMedium /*m*/, float3 /*uvw*/)
{
    return gGridValue;
}
#include "air/renderer/shader/FogLookup.hlsli"
// NOLINTEND(readability-identifier-naming)
} // namespace fog

using hlsl::float3;

renderer::Fog SomeFog()
{
    renderer::Fog f;
    f.layer = {.enabled = true, .density = 0.05f, .height = 2.0f, .falloff = 10.0f, .noise = 0.6f, .noiseScale = 7.0f};
    f.volumes.push_back({.shape = renderer::FogShape::Box,
                         .position = {3.0f, 1.0f, -2.0f},
                         .size = {6.0f, 2.0f, 4.0f},
                         .yaw = 30.0f,
                         .density = 0.4f,
                         .edge = 0.5f,
                         .noise = 0.8f,
                         .noiseScale = 1.5f});
    f.volumes.push_back({.shape = renderer::FogShape::Ellipsoid,
                         .position = {-4.0f, 2.0f, 1.0f},
                         .size = {5.0f, 3.0f, 5.0f},
                         .density = 0.3f,
                         .edge = 1.0f});
    return f;
}

// The layer's density without its noise at height y, as FogMediumShape gives it.
float LayerShape(const gpu::FogMedium& m, float y)
{
    return std::min(1.0f, std::exp(-(y - m.center.y) / m.edge));
}

// Optical depth along a ray through the medium without noise, by the midpoint rule.
double OpticalDepth(const gpu::FogMedium& m, float3 o, float3 d, float length, u32 steps)
{
    double sum = 0.0;
    const double dt = double(length) / steps;
    for (u32 i = 0; i < steps; ++i)
    {
        sum += double(fog::FogMediumDensity(m, o + d * float((i + 0.5) * dt), float3(0.0f))) * dt;
    }
    return sum;
}

bool Valid(const renderer::FrameResult& frame)
{
    for (const std::string& e : frame.validationErrors)
    {
        std::fprintf(stderr, "  %s\n", e.c_str());
    }
    return frame.validationErrors.empty();
}

bool HasPass(const std::string& graph, std::string_view name)
{
    const std::string needle = "] " + std::string(name) + " (";
    size_t at = 0;
    while ((at = graph.find(needle, at)) != std::string::npos)
    {
        const size_t end = graph.find('\n', at);
        if (graph.substr(at, end - at).find("CULLED") == std::string::npos)
        {
            return true;
        }
        at = end;
    }
    return false;
}

} // namespace

// Every medium's density stays under its majorant (the layer's under its majorant times its shape at that height, the
// bound its segments use), and the media come in the table's order: the layer first, the volumes, the fluids.
TEST(Fog_DensityStaysUnderTheMajorants)
{
    renderer::Fog f = SomeFog();
    renderer::Fluid fluid;
    fluid.position = {0.0f, 0.0f, 6.0f};
    fluid.size = {8.0f, 3.0f, 4.0f};
    fluid.resolution = 32;
    f.fluids.push_back(fluid);
    const std::vector<gpu::FogMedium> media = renderer::MakeFogMedia(f, 0.0, 0.0, 0.0, true);
    EXPECT(media.size() == 4);
    EXPECT(media[0].type == gpu::kFogLayer);
    EXPECT(media[1].type == gpu::kFogBox && media[2].type == gpu::kFogEllipsoid && media[3].type == gpu::kFogGrid);
    EXPECT(renderer::FogMediaFluids(f) == std::vector<u32>{0u});
    EXPECT(renderer::MakeFogMedia(f, 0.0, 0.0, 0.0, false).size() == 3);
    // The fluid's box: its cells (32 along 8 m: 0.25 m) over its bottom centred on its position.
    EXPECT(media[3].gridX == 32 && media[3].gridY == 12 && media[3].gridZ == 16);
    EXPECT(std::abs(media[3].center.y - 1.5f) < 1e-5f);
    u32 seed = 7;
    for (int i = 0; i < 20000; ++i)
    {
        const float3 p(fog::Rand(seed) * 30.0f - 15.0f, fog::Rand(seed) * 20.0f - 5.0f,
                       fog::Rand(seed) * 30.0f - 15.0f);
        for (const gpu::FogMedium& m : media)
        {
            const float density = fog::FogMediumDensity(m, p, float3(13.0f, 0.0f, -4.0f));
            const float bound = m.type == gpu::kFogLayer ? m.majorant * LayerShape(m, p.y) : m.majorant;
            EXPECT(density >= 0.0f);
            EXPECT(density <= bound * 1.0001f + 1e-7f);
        }
    }
    // A render origin moves the media by its offset (positions relative to it).
    const std::vector<gpu::FogMedium> moved = renderer::MakeFogMedia(f, 1000.0, 10.0, -500.0, true);
    EXPECT(std::abs(moved[1].center.x - (media[1].center.x - 1000.0f)) < 1e-3f);
    EXPECT(std::abs(moved[0].center.y - (media[0].center.y - 10.0f)) < 1e-5f);
}

// The layer's optical depth in closed form against its integral along rays rising, sinking and level, below and above
// its height.
TEST(Fog_LayerOpticalDepthMatchesItsIntegral)
{
    renderer::Fog f;
    f.layer = {.enabled = true, .density = 0.05f, .height = 2.0f, .falloff = 10.0f, .noise = 0.0f};
    const gpu::FogMedium m = renderer::MakeFogMedia(f, 0.0, 0.0, 0.0, false)[0];
    const struct
    {
        float y;
        float3 d;
        float length;
    } rays[] = {{0.0f, hlsl::normalize(float3(1.0f, 0.3f, 0.0f)), 200.0f},
                {30.0f, hlsl::normalize(float3(1.0f, -0.2f, 0.5f)), 120.0f},
                {5.0f, float3(1.0f, 0.0f, 0.0f), 80.0f},
                {-3.0f, hlsl::normalize(float3(0.2f, 1.0f, 0.0f)), 60.0f}};
    for (const auto& r : rays)
    {
        const double exact = OpticalDepth(m, float3(0.0f, r.y, 0.0f), r.d, r.length, 200000);
        const double closed = fog::FogLayerOpticalDepth(m, r.y, r.d.y, r.length);
        std::printf("  layer from y %.1f, dy %.2f, %.0f m: %.5f (integral %.5f)\n", r.y, r.d.y, r.length, closed,
                    exact);
        EXPECT(std::abs(closed - exact) <= 1e-3 * exact + 1e-6);
    }
    EXPECT(fog::FogLayerOpticalDepth(m, 5.0f, -0.1f, 1e30f) >= 1e29f); // sinking for ever: unbounded
}

// Ratio tracking's transmittance and delta tracking's chance of no collision agree with exp(-optical depth) through
// the noisy layer, a turned box and an ellipsoid with fading edges, and a fluid's grid.
TEST(Fog_TrackingMatchesTheTransmittance)
{
    renderer::Fog f = SomeFog();
    renderer::Fluid fluid;
    fluid.position = {0.0f, 0.0f, 0.0f};
    fluid.size = {4.0f, 4.0f, 4.0f};
    fluid.density = 0.6f;
    f.fluids.push_back(fluid);
    const std::vector<gpu::FogMedium> media = renderer::MakeFogMedia(f, 0.0, 0.0, 0.0, true);
    const float3 drift(13.0f, 0.0f, -4.0f);
    const struct
    {
        float3 o;
        float3 d;
        float length;
    } rays[] = {{{-10.0f, 1.0f, -2.0f}, hlsl::normalize(float3(1.0f, 0.05f, 0.1f)), 25.0f},
                {{3.0f, 8.0f, -2.0f}, hlsl::normalize(float3(0.1f, -1.0f, 0.2f)), 12.0f},
                {{-4.0f, -2.0f, 1.0f}, hlsl::normalize(float3(0.0f, 1.0f, 0.1f)), 60.0f},
                {{-3.0f, 2.0f, 0.0f}, float3(1.0f, 0.0f, 0.0f), 8.0f}};
    for (size_t mi = 0; mi < media.size(); ++mi)
    {
        const gpu::FogMedium& m = media[mi];
        for (const auto& r : rays)
        {
            double depth = 0.0;
            {
                const u32 steps = 20000;
                const double dt = double(r.length) / steps;
                for (u32 i = 0; i < steps; ++i)
                {
                    depth += double(fog::FogMediumDensity(m, r.o + r.d * float((i + 0.5) * dt), drift)) * dt;
                }
            }
            const double expected = std::exp(-depth);
            u32 seed = 1234u + u32(mi) * 77u;
            const int n = 40000;
            double ratio = 0.0;
            int passed = 0;
            for (int i = 0; i < n; ++i)
            {
                ratio += fog::FogMediumTransmittance(m, r.o, r.d, r.length, drift, seed);
                float t;
                passed += fog::FogMediumCollision(m, r.o, r.d, r.length, drift, seed, t) ? 0 : 1;
            }
            ratio /= n;
            const double delta = double(passed) / n;
            // Within 4 standard deviations of the estimates (ratio tracking's variance is at most delta tracking's).
            const double sigma = std::sqrt(std::max(expected * (1.0 - expected), 1e-4) / n);
            if (std::abs(ratio - expected) > 4.0 * sigma + 1e-4 || std::abs(delta - expected) > 4.0 * sigma + 1e-4)
            {
                std::printf("  medium %zu: transmittance %.4f, ratio tracking %.4f, delta tracking %.4f\n", mi,
                            expected, ratio, delta);
            }
            EXPECT(std::abs(ratio - expected) <= 4.0 * sigma + 1e-4);
            EXPECT(std::abs(delta - expected) <= 4.0 * sigma + 1e-4);
        }
    }
}

TEST(Fog_SweptBodiesAndPressure)
{
    // A ball passing four cells in a tick must touch the middle pair too.
    const float3 travel{1, 0, 0};
    EXPECT(length(gpu::FluidSweep({0.5f, 0.1f, 0}, travel, 0)) < 0.101f);
    EXPECT(length(gpu::FluidSweep({1.3f, 0, 0}, travel, 0)) > 0.29f);
    EXPECT(length(gpu::FluidSweep({0.6f, 0.7f, 0}, travel, gpu::kFluidLegLength)) < 1e-6f);
    EXPECT(length(gpu::FluidSweep({0, 0.9f, 0}, {0, 0.2f, 0}, gpu::kFluidLegLength)) < 1e-6f);
    EXPECT(length(gpu::FluidSweep({0, 0.5f, 0}, {}, gpu::kFluidLegLength)) < 1e-6f);
    // A constant pressure is a fixed point against a wall. A solid cell remains zero.
    EXPECT(gpu::FluidRelax(2, 10, 0, 0.2f) == 2);
    EXPECT(gpu::FluidRelax(0, 10, 0, 0) == 0);
}

TEST(Fog_PressureRelaxesADipoleAgainstTheFloor)
{
    // A horizontal shove in the first layer. One layer of zero pressure pads the open
    // boundaries, and the missing floor neighbour comes out of the diagonal.
    constexpr int n = 11;
    constexpr int layer = n * n;
    constexpr int a = 5 * layer + n + 5;
    std::vector<float> pressure(n * layer);
    float residual = 0.0f;
    for (int pass = 0; pass <= 12; ++pass)
        for (int z = 1; z < n - 1; ++z)
            for (int y = 1; y < n - 1; ++y)
                for (int x = 1; x < n - 1; ++x)
                {
                    const int i = z * layer + y * n + x;
                    const float rhs = i == a ? 1.f : i == a + 1 ? -1.f : 0.f;
                    const float sum = pressure[i - 1] + pressure[i + 1] + pressure[i - n] + pressure[i + n] +
                                      pressure[i - layer] + pressure[i + layer];
                    const float diagonal = y == 1 ? 5.f : 6.f;
                    if (pass == 12)
                    {
                        const float error = sum - diagonal * pressure[i] - rhs;
                        residual += error * error;
                    }
                    else if (((x ^ y ^ z ^ pass) & 1) == 0)
                        pressure[i] = gpu::FluidRelax(pressure[i], sum, rhs, 1.f / diagonal);
                }
    EXPECT(residual < 0.002f); // initially 2
}

// The fog in real time (froxels, its fluid stepping) and accumulating (tracked by the volume kernel) records its passes
// without validation errors, the froxels' history going on from frame to frame and through a move of the camera.
TEST(Fog_FroxelsAndFluidsHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    renderer::SceneDesc desc = BuiltinScene("sunset");
    desc.fog = SomeFog();
    renderer::Fluid fluid;
    fluid.position = {0.0f, 0.0f, -6.0f};
    fluid.size = {6.0f, 3.0f, 6.0f};
    fluid.resolution = 16;
    fluid.initialDensity = 0.5f;
    fluid.sources.push_back({.position = {0.0f, 0.5f, -6.0f}, .radius = 0.5f, .rate = 2.0f});
    desc.fog.fluids.push_back(fluid);
    desc.dynamics.wind = {.speed = 2.0f, .heading = 45.0f};
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.scene->SetTimeStep(1.0f / 60.0f);
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame));
    for (const char* pass :
         {"PathTracer.FogTileDepth", "PathTracer.FogInject", "PathTracer.FogIntegrate", "Fluid.Init"})
    {
        EXPECT(HasPass(frame.graphText, pass));
    }
    json::Value status = h.runner->FindFeature("pathtracer")->GetStatus();
    EXPECT(status["fog"]["mode"].AsString() == "froxels");
    frame = h.Frame();
    EXPECT(Valid(frame));
    for (const char* pass : {"Fluid.Advect", "Fluid.Curl", "Fluid.Confine", "Fluid.Divergence", "Fluid.Pressure",
                             "Fluid.Project", "Fluid.Ready", "PathTracer.FogInject"})
    {
        EXPECT(HasPass(frame.graphText, pass));
    }
    EXPECT(h.scene->GetFluidStats().fluids == 1 && h.scene->GetFluidStats().steps == 1);
    EXPECT(!HasPass(frame.graphText, "Fluid.Output"));
    auto quiet = h.scene->Desc().fog;
    quiet.fluids[0].vorticity = 0.0f;
    h.scene->SetFog(quiet);
    h.scene->SetTimeStep(0.08f);
    frame = h.Frame();
    EXPECT(Valid(frame) && h.scene->GetFluidStats().steps == 3);
    EXPECT(!HasPass(frame.graphText, "Fluid.Curl") && !HasPass(frame.graphText, "Fluid.Confine"));
    quiet.fluids[0].vorticity = 2.0f;
    h.scene->SetFog(quiet);
    h.scene->SetTimeStep(1.0f / 60.0f);
    h.camera.position.x += 0.5f;
    EXPECT(Valid(h.Frame()));

    // Accumulating: the paths track it (the volume kernel; on the Null backend, without shaders, the froxels).
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    EXPECT(Valid(h.Frame()));
    // Off: no fog passes.
    EXPECT(h.runner->SetParameter("pathtracer.fog", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame));
    EXPECT(!HasPass(frame.graphText, "PathTracer.FogInject"));

    // Fog taken away, and given back with another fluid box: the fluid starts again.
    h.scene->SetFog({});
    EXPECT(Valid(h.Frame()));
    renderer::Fog again = SomeFog();
    fluid.size = {4.0f, 2.0f, 4.0f};
    again.fluids.push_back(fluid);
    h.scene->SetFog(again);
    EXPECT(h.runner->SetParameter("pathtracer.fog", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame));
    EXPECT(HasPass(frame.graphText, "Fluid.Init"));
}
