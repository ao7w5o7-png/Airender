#include "TestHelpers.h"

#include "air/core/Profiler.h"
#include "air/renderer/Diagnostics.h"
#include "air/scenes/Scenes.h"

#include <cmath>

using namespace air;
using namespace airtest;

TEST(Profiler_CollectsScopesFromTasksAndMainThread)
{
    Profiler& profiler = Profiler::Get();
    profiler.SetEnabled(true);
    profiler.BeginFrame();
    {
        TaskSystem tasks(2);
        AIR_PROFILE_SCOPE("Test.Outer");
        {
            AIR_PROFILE_SCOPE("Test.Inner");
        }
        tasks.Launch("Test.Task", [] {}).Wait();
    }
    profiler.EndFrame();
    profiler.SetEnabled(false);

    const CpuFrame frame = profiler.GetLastFrame();
    auto find = [&](std::string_view name) {
        return std::find_if(frame.events.begin(), frame.events.end(),
                            [&](const CpuEvent& e) { return e.name == name; });
    };
    EXPECT(find("Test.Outer") != frame.events.end());
    EXPECT(find("Test.Inner") != frame.events.end() && find("Test.Inner")->depth == find("Test.Outer")->depth + 1);
    EXPECT(find("Test.Task") != frame.events.end());
    EXPECT(renderer::ToJson(frame).Dump(0).find("\"Test.Outer\"") != std::string::npos);
}

TEST(FrameRunner_ProfileReportsPassTimingsAndMemory)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    {
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, scenes::MakeCornellBox());
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 16, .profile = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));

        const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
        EXPECT(result.validationErrors.empty());
        EXPECT(result.passCpu.size() == 2 && result.passCpu[0].name == "PathTracer.Trace");
        // The Null GPU "finishes" immediately: the scopes of this frame are already resolved.
        EXPECT(result.gpu.scopes.size() == 2 && result.gpu.scopes[1].name == "Frame.Resolve");
        EXPECT(!result.memory.pools.empty() && result.memory.liveTextures > 0);

        const std::vector<rhi::ResourceInfo> resources = device->GetResourceList();
        EXPECT(std::any_of(resources.begin(), resources.end(),
                           [](const rhi::ResourceInfo& r) { return r.name == "FrameOutput"; }));

        const std::string json = result.ToJson().Dump(0);
        EXPECT(json.find("\"passCpu\"") != std::string::npos && json.find("\"gpu\"") != std::string::npos);
        EXPECT(json.find("\"pools\"") != std::string::npos);
    }
    device->WaitIdle();
}

// A frame's time would reach back to the start of a scene's loading if the loading's command lists counted to it.
TEST(GpuTimings_LeaveOutWhatIsSubmittedBetweenFrames)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    device->SetGpuProfiling(true);
    const auto record = [&](const char* name)
    {
        auto cmd = device->CreateCommandList(rhi::QueueType::Graphics);
        cmd->Begin();
        cmd->BeginEvent(name);
        cmd->EndEvent();
        cmd->End();
        return cmd;
    };
    const auto submit = [&](const std::unique_ptr<rhi::CommandList>& cmd)
    {
        rhi::CommandList* const lists[] = {cmd.get()};
        device->Submit(rhi::QueueType::Graphics, lists);
    };
    for (u64 frame = 0; frame < 2; ++frame)
    {
        submit(record("Load"));
        const auto early = record("Begun before the frame");
        device->BeginFrame();
        submit(early);
        submit(record("Pass"));
        const auto late = record("Submitted after the frame");
        device->EndFrame();
        submit(late);
        const rhi::GpuFrameTimings timings = device->GetGpuTimings();
        EXPECT(timings.frameIndex == frame && timings.scopes.size() == 1 && timings.scopes[0].name == "Pass");
    }
}

TEST(Diagnostics_FormatBytes)
{
    EXPECT(renderer::FormatBytes(512) == "512 B");
    EXPECT(renderer::FormatBytes(1536) == "1.50 KiB");
    EXPECT(renderer::FormatBytes(3ull << 30) == "3.00 GiB");
}

// GPU busy time counts overlapping scopes (async compute, nesting) once and skips the gaps where the
// queues waited, e.g. for a swapchain buffer at vsync.
TEST(Diagnostics_GpuBusyTimeSkipsWaits)
{
    using rhi::QueueType;
    const std::vector<rhi::GpuTimingScope> scopes = {
        {"Trace", QueueType::Graphics, 0, 0.0, 2.0},
        {"Trace.Inner", QueueType::Graphics, 1, 0.5, 1.0}, // nested: already counted
        {"Generate", QueueType::Compute, 0, 1.5, 1.0},     // overlaps Trace by 0.5
        {"UI", QueueType::Graphics, 0, 6.0, 0.5},          // after waiting 3.5 for vsync
    };
    EXPECT(std::abs(rhi::ComputeBusyMs(scopes) - 3.0) < 1e-9);
    EXPECT(rhi::ComputeBusyMs({}) == 0.0);
}

// Destroyed resources wait for the GPU before they are released; the resource list must hide them
// immediately, or its length depends on how far the GPU is behind (the editor list flickers).
TEST(Device_ResourceListHidesResourcesPendingDeletion)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    auto has = [&](std::string_view name)
    {
        const std::vector<rhi::ResourceInfo> list = device->GetResourceList();
        return std::any_of(list.begin(), list.end(), [&](const rhi::ResourceInfo& r) { return r.name == name; });
    };
    const rhi::TextureHandle texture = device->CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                                                              .width = 16,
                                                              .height = 16,
                                                              .usage = rhi::TextureUsage::ShaderResource,
                                                              .debugName = "Test.Texture"});
    const rhi::HeapHandle heap = device->CreateHeap(1 << 16, rhi::MemoryLocation::DeviceLocal, "Test.Heap");
    EXPECT(has("Test.Texture") && has("Test.Heap"));
    device->DestroyTexture(texture);
    device->DestroyHeap(heap);
    EXPECT(!has("Test.Texture") && !has("Test.Heap"));
    device->WaitIdle();
    EXPECT(!has("Test.Texture") && !has("Test.Heap"));
}
