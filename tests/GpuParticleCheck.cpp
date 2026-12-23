// Real-device regression: air_particlecheck <shader root>. Only this test reads pixels back.
#include "air/renderer/GpuParticles.h"
#include "air/renderer/Transfer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace
{
using namespace air;
constexpr u32 kWidth = 257, kHeight = 129; // partial work groups on both axes

bool Check(rhi::Device& device, const std::filesystem::path& root)
{
    TaskSystem tasks(2);
    renderer::GpuScene scene{};
    renderer::Camera camera;
    const float focal = .5f * kHeight / std::tan(camera.verticalFov * .5f);
    u32 trial = 0;
    auto feature = renderer::MakeGpuParticles(
        [&](const renderer::FrameContext&, renderer::ParticleBatch& batch)
        {
            // Every lane of a group overlaps at the same depth. A lost link
            // changes the expected transmittance, even if the tile is still drawn.
            const u32 groups = trial == 0 ? gpu::kParticleEmitters : 1u;
            for (u32 i = 0; i < groups; ++i)
            {
                const u32 column = i % 16, row = i / 16;
                const float x = trial == 0 ? float(16 * column + 8) : 192.f;
                const float y = trial == 0 ? float(8 * row + 4) : 64.f;
                gpu::ParticleEmitter e{};
                e.origin = camera.position + camera.Forward() * (trial == 2 ? -2.f : 2.f) +
                           camera.Right() * ((x - 128.f) * 2.f / focal) + camera.Up() * ((64.f - y) * 2.f / focal);
                e.age = .5f;
                e.lifetime = 1.f;
                e.fadeIn = e.fadeOut = 10.f;
                e.radiance = {1.f, .5f, 0.f};
                e.count = gpu::kParticleLanes;
                e.density = .01f;
                e.radiusMin = e.radiusMax = (trial == 0 ? 1.6f : 64.f) * 2.f / focal;
                if (trial == 3)
                {
                    // The camera tracks left, so the rounded heads should face right.
                    batch.cameraVelocity = camera.Right() * -2.f;
                    e.strandSize = 4;
                    e.taper = 1.f;
                }
                if (trial == 4)
                {
                    // Resolve eight members of a row separately, eight pixels
                    // apart. Disable shutter integration so velocity blur
                    // cannot fill the one-pixel gap between neighbours.
                    batch.shutter = 0.f;
                    e.strandSize = e.count = 8;
                    e.density = 1.f;
                    e.radiusMin = e.radiusMax = 4.f * 2.f / focal;
                    e.sheetShear = camera.Right() * (32.f * 2.f / (focal * e.age));
                    e.sheetTaper = .6f;
                }
                batch.Add(e);
            }
        });
    if (!feature->Initialize({device, tasks, root / "particles", kWidth, kHeight, kWidth, kHeight}))
        return false;

    std::vector<float> depth(kWidth * kHeight, 5.f);
    for (u32 y = 0; y < kHeight; ++y)
        std::fill_n(depth.data() + y * kWidth, 128, 1.f);
    // Use float32 here to measure the optical integral separately from the display target quantization.
    const std::vector<float> black(kWidth * kHeight * 4);
    for (; trial < 5; ++trial)
    {
        renderer::Blackboard board;
        rdg::RenderGraph graph(device, &tasks);
        const auto output =
            graph.UploadTexture({.format = rhi::Format::RGBA32_FLOAT,
                                 .width = kWidth,
                                 .height = kHeight,
                                 .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::CopySrc,
                                 .debugName = "Test.ParticleOutput"},
                                black.data());
        const auto z = graph.UploadTexture({.format = rhi::Format::R32_FLOAT,
                                            .width = kWidth,
                                            .height = kHeight,
                                            .usage = rhi::TextureUsage::ShaderResource,
                                            .debugName = "Test.ParticleDepth"},
                                           depth.data());
        board.SetTexture(renderer::slots::kViewDepth, z);
        renderer::FrameContext frame{device, tasks,   graph, scene,  camera, board,  output,
                                     kWidth, kHeight, trial, output, kWidth, kHeight};
        feature->AddPasses(frame);
        rhi::TextureHandle target;
        graph.ExtractTexture(output, rhi::Access::CopySrc, &target);
        graph.Execute();
        const auto image = renderer::ReadbackTexture(device, target, rhi::Access::CopySrc);
        device.DestroyTexture(target);
        if (!image)
            return false;
        if (trial == 3)
        {
            const float head = image->At(224, 88)[0], tail = image->At(160, 88)[0];
            std::printf("Moving filament, head %.5f tail %.5f\n", head, tail);
            if (!(head > 2.f * tail && tail > 0.f))
                return false;
            continue;
        }
        if (trial == 4)
        {
            float previous = 1.f;
            for (u32 lane = 0; lane < 8; ++lane)
            {
                const u32 x = 164 + 8 * lane;
                const float center = image->At(x, 64)[0];
                const float gap = image->At(x + 4, 64)[0];
                if (!(center > 0.f && center < previous && gap == 0.f))
                {
                    std::printf("Sheet lane %u, center %g previous %g gap %g\n", lane, center, previous, gap);
                    return false;
                }
                previous = center;
            }
            std::printf("Sheet row: all eight lanes taper from root to tip\n");
            continue;
        }
        float error = 0.f;
        for (u32 y = 0; y < kHeight; ++y)
            for (u32 x = 0; x < kWidth; ++x)
            {
                const u32 column = x / 16, row = y / 8;
                const float dx = float(x) - (trial == 0 ? float(16 * column + 8) : 192.f);
                const float dy = float(y) - (trial == 0 ? float(8 * row + 4) : 64.f);
                const float r2 = trial == 0 ? 1.6f * 1.6f : 64.f * 64.f;
                const float filtered = std::min(64.f * 64.f, r2 + 1.1f);
                const float w = std::max(0.f, 1.f - (dx * dx + dy * dy) / filtered);
                const float expected = x < 128 || trial == 2 ? 0.f : 1.f - std::exp(-1.28f * w * w * r2 / filtered);
                const auto* pixel = image->At(x, y);
                const float diff = std::abs(pixel[0] - expected) + std::abs(pixel[1] - expected * .5f) +
                                   std::abs(pixel[2]) + std::abs(pixel[3]);
                if (!std::isfinite(diff))
                    return false;
                error = std::max(error, diff);
            }
        std::printf("Particles trial %u, maximum RGBA error %.7f\n", trial, error);
        if (error > .00005f)
            return false;
    }
    return !device.GetDeviceLost().lost;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
        return 2;
    auto device = air::rhi::CreateDevice({.backend = air::rhi::Backend::D3D12, .enableValidation = true});
    return device && Check(*device, argv[1]) ? 0 : 1;
}
