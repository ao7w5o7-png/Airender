// Pipelines that tasks create (src/rhi/src/PipelineTasks.h): whoever needs one creates it or waits for the thread that
// does, nobody waits for a thread that waits, and one that the driver refuses costs its passes, not the frame.

#include "TestFramework.h"
#include "TestHelpers.h"

#include "../src/rhi/src/PipelineTasks.h"

#include "air/core/TaskSystem.h"

#include <atomic>
#include <chrono>
#include <format>
#include <memory>
#include <stdexcept>
#include <thread>

using namespace air;
using rhi::PipelineCreation;
using rhi::PipelineTasks;

namespace
{

// Something that stays closed until the test opens it.
class Gate
{
public:
    void Open()
    {
        mOpen.store(true);
        mOpen.notify_all();
    }
    void Pass() const { mOpen.wait(false); }

private:
    std::atomic<bool> mOpen{false};
};

std::shared_ptr<PipelineCreation<bool>> Creation(std::function<bool()> create)
{
    return std::make_shared<PipelineCreation<bool>>("Test", std::move(create));
}

void Sleep(u32 milliseconds)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
}

// Runs `body` as the only worker's task, so that TaskSystem::Current() is a scheduler which has no other thread.
void OnTheOnlyWorker(const std::function<void(TaskSystem&)>& body)
{
    TaskSystem one(1);
    std::atomic<bool> done{false};
    one.Launch("Body",
               [&]
               {
                   body(one);
                   done.store(true);
                   done.notify_all();
               });
    done.wait(false); // not TaskHandle::Wait, which would run the task on this thread
}

} // namespace

TEST(PipelineTasks_EachIsCreatedOnceAndARefusalStays)
{
    PipelineTasks pipelines;
    std::atomic<u32> made{0};
    Gate gate;
    const auto slow = Creation(
        [&]
        {
            gate.Pass();
            ++made;
            return true;
        });
    pipelines.Launch("Slow", slow);
    EXPECT(pipelines.GetPending() == 1 && !slow->IsDone() && !slow->IsRefused());
    gate.Open();
    EXPECT(slow->Get() && slow->Get() && made == 1);
    const auto refused = Creation([] { return false; });
    const auto thrown = Creation([]() -> bool { throw std::runtime_error("no memory left"); });
    pipelines.Launch("Refused", refused);
    pipelines.Launch("Thrown", thrown);
    pipelines.Wait();
    pipelines.Wait();
    EXPECT(refused->IsRefused() && thrown->IsRefused() && !slow->IsRefused());
    EXPECT(pipelines.GetPending() == 0);
}

// Two threads that wait for all of them: neither goes on before the last one is there.
TEST(PipelineTasks_TwoWaitForAllAtOnce)
{
    PipelineTasks pipelines;
    Gate gate;
    std::atomic<bool> begun{false}, made{false};
    const auto slow = Creation(
        [&]
        {
            begun.store(true);
            begun.notify_all();
            gate.Pass();
            made = true;
            return true;
        });
    std::thread creator([&] { slow->Run(); });
    begun.wait(false);
    pipelines.Launch("Slow", slow);
    std::atomic<u32> early{0};
    const auto wait = [&]
    {
        pipelines.Wait();
        early += made ? 0 : 1;
    };
    std::thread first(wait), second(wait);
    Sleep(20); // both have come to it
    gate.Open();
    first.join();
    second.join();
    creator.join();
    EXPECT(early == 0);
}

// Every worker waits for a pipeline and nobody is left to create it: the one that waits does.
TEST(PipelineTasks_TheOnlyWorkerCreatesWhatItWaitsFor)
{
    OnTheOnlyWorker(
        [&](TaskSystem&)
        {
            PipelineTasks pipelines;
            std::vector<std::shared_ptr<PipelineCreation<bool>>> all;
            for (u32 i = 0; i < 20; ++i)
            {
                pipelines.Launch("Pipeline", all.emplace_back(Creation([] { return true; })));
            }
            EXPECT(pipelines.GetPending() == 20);
            EXPECT(all[7]->Get());
            EXPECT(pipelines.GetPending() == 19);
            pipelines.Wait();
            EXPECT(pipelines.GetPending() == 0);
        });
}

// The same with a frame on it, which records its command lists there too.
TEST(PipelineTasks_AFrameOnTheOnlyWorker)
{
    OnTheOnlyWorker(
        [&](TaskSystem& tasks)
        {
            const auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
            renderer::FeatureRegistry registry;
            renderer::RegisterBuiltinFeatures(registry);
            renderer::Scene scene(*device, scenes::MakeCornellBox());
            renderer::FrameRunner runner(*device, tasks, {.width = 64, .height = 32, .captureCommands = true});
            EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
            EXPECT(runner.SetParameter("raytracing.accumulate", "0"));
            EXPECT(runner.SetParameter("raytracing.hybrid", "1"));
            scene.Update();
            const renderer::FrameResult frame = runner.RenderFrame(scene.Get(), scene.Desc().camera);
            EXPECT(frame.validationErrors.empty());
            EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'Hybrid.Surfaces'"));
        });
}

// While a command list waits for a pipeline another thread creates, its thread runs no other task: that one could wait
// for the command list, which goes on only when it is done.
TEST(PipelineTasks_WhoWaitsRunsNoOtherTask)
{
    Gate gate;
    std::atomic<bool> begun{false};
    const auto slow = Creation(
        [&]
        {
            begun.store(true);
            begun.notify_all();
            gate.Pass();
            return true;
        });
    std::thread creator([&] { slow->Run(); });
    begun.wait(false);
    std::atomic<bool> recorded{false}, otherCame{false};
    OnTheOnlyWorker(
        [&](TaskSystem& tasks)
        {
            const TaskHandle other = tasks.Launch("WaitsForTheList",
                                                  [&]
                                                  {
                                                      otherCame = true;
                                                      EXPECT(recorded);
                                                  });
            std::thread opener(
                [&]
                {
                    Sleep(20);
                    gate.Open();
                });
            EXPECT(slow->Get());
            EXPECT(!otherCame);
            recorded = true;
            opener.join();
            other.Wait();
        });
    creator.join();
    EXPECT(otherCame);
}

// The device goes while pipelines are being made: it waits for the one the driver has, and nobody begins another.
TEST(PipelineTasks_GoingDropsWhatNobodyHasBegun)
{
    Gate gate;
    std::atomic<bool> begun{false};
    std::atomic<u32> made{0};
    std::vector<std::shared_ptr<PipelineCreation<bool>>> rest;
    std::thread creator;
    OnTheOnlyWorker(
        [&](TaskSystem&)
        {
            PipelineTasks pipelines;
            const auto slow = Creation(
                [&]
                {
                    begun.store(true);
                    begun.notify_all();
                    gate.Pass();
                    ++made;
                    return true;
                });
            creator = std::thread([slow] { slow->Run(); });
            begun.wait(false);
            pipelines.Launch("Slow", slow);
            for (u32 i = 0; i < 5; ++i)
            {
                pipelines.Launch("Rest", rest.emplace_back(Creation([&] { return ++made != 0; })));
            }
            std::thread opener(
                [&]
                {
                    Sleep(20);
                    gate.Open();
                });
            pipelines.Drop();
            EXPECT(made == 1 && slow->IsDone());
            opener.join();
        });
    creator.join();
    EXPECT(made == 1); // the tasks came after, and found nothing to do
}

TEST(PipelineTasks_ADeviceGoesBeforeItsTasksRun)
{
    OnTheOnlyWorker(
        [&](TaskSystem&)
        {
            auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
            rhi::PipelineHandle last;
            for (u32 i = 0; i < 50; ++i)
            {
                last = device->CreateComputePipeline({.debugName = std::format("Kernel{}", i), .async = true});
            }
            EXPECT(last.IsValid() && device->GetPendingPipelineCount() == 50);
            device->DestroyPipeline(last);
            device.reset();
        });
}

// A runner's first frame waits for all that it has asked for, before its graph takes memory. A later one leaves to the
// tasks what no pass of it binds.
TEST(PipelineTasks_AFirstFrameWaitsForAllItAskedFor)
{
    OnTheOnlyWorker(
        [](TaskSystem&)
        {
            airtest::Headless h({"tonemap"});
            std::vector<rhi::PipelineHandle> asked;
            const auto ask = [&](renderer::FrameContext&)
            { asked.push_back(h.device->CreateComputePipeline({.debugName = "Unbound", .async = true})); };
            h.runner->RenderFrame(h.scene->Get(), h.camera, ask);
            EXPECT(h.device->GetPendingPipelineCount() == 0);
            h.runner->RenderFrame(h.scene->Get(), h.camera, ask);
            EXPECT(h.device->GetPendingPipelineCount() == 1);
            for (const rhi::PipelineHandle pipeline : asked)
            {
                h.device->DestroyPipeline(pipeline);
            }
        });
}

// A finished creation belongs to its handle alone: what it made goes with it, not with the next pipeline asked for.
TEST(PipelineTasks_ADoneCreationGoesWithItsHandle)
{
    PipelineTasks pipelines;
    std::weak_ptr<int> made;
    {
        const auto work = std::make_shared<PipelineCreation<std::shared_ptr<int>>>(
            "Pipeline", [] { return std::make_shared<int>(1); });
        pipelines.Launch("Pipeline", work);
        made = work->Get();
        EXPECT(!made.expired());
        const auto late = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (work.use_count() > 1 && std::chrono::steady_clock::now() < late) // the task holds it until it has run
        {
            Sleep(1);
        }
    }
    EXPECT(made.expired() && pipelines.GetPending() == 0);
}

// A refused pipeline has a handle all the same: binding it is the command list's error, its draws and dispatches do
// nothing, and what the list does with others goes on.
TEST(PipelineTasks_ARefusedPipelineDoesNothing)
{
    const auto device = rhi::CreateDevice({.backend = rhi::Backend::Null, .refusedPipeline = "Refused"});
    EXPECT(!device->CreateComputePipeline({.debugName = "Refused"}).IsValid());
    EXPECT(!device->CreateRayTracingPipeline({.rayGen = "RayGen", .debugName = "Refused"}).IsValid());
    const auto compute = device->CreateComputePipeline({.debugName = "Refused", .async = true});
    const auto trace = device->CreateRayTracingPipeline({.rayGen = "RayGen", .debugName = "Refused", .async = true});
    const auto draw = device->CreateGraphicsPipeline({.vertex = {.entryPoint = "Main"},
                                                      .colorFormats = {rhi::Format::RGBA8_UNORM},
                                                      .debugName = "Refused",
                                                      .async = true});
    const auto other = device->CreateComputePipeline({.debugName = "Other", .async = true});
    EXPECT(compute.IsValid() && trace.IsValid() && draw.IsValid());
    device->WaitForPipelines();
    EXPECT(device->GetPendingPipelineCount() == 0);
    EXPECT(device->IsPipelineRefused(compute) && device->IsPipelineRefused(trace) && device->IsPipelineRefused(draw));
    EXPECT(!device->IsPipelineRefused(other));

    const auto target = device->CreateTexture({.format = rhi::Format::RGBA8_UNORM,
                                               .width = 4,
                                               .height = 4,
                                               .usage = rhi::TextureUsage::RenderTarget,
                                               .debugName = "Target"});
    device->SetCommandCapture(true);
    const auto list = device->CreateCommandList(rhi::QueueType::Graphics);
    list->Begin();
    const rhi::Barrier toTarget{.texture = target, .before = rhi::Access::None, .after = rhi::Access::RenderTarget};
    list->Barriers({&toTarget, 1});
    list->SetPipeline(compute);
    list->Dispatch(1, 1, 1);
    list->SetPipeline(trace);
    list->DispatchRays(1, 1, 1);
    rhi::RenderingDesc rendering;
    rendering.colors[0] = target;
    rendering.colorCount = 1;
    list->BeginRendering(rendering);
    list->SetPipeline(draw);
    list->Draw(3, 1, 0, 0);
    list->EndRendering();
    list->SetPipeline(other);
    list->Dispatch(2, 2, 2);
    list->End();
    rhi::CommandList* lists[] = {list.get()};
    device->Submit(rhi::QueueType::Graphics, lists);
    const auto commands = device->TakeCapturedCommands();
    EXPECT(airtest::CountLines(commands, "VALIDATION: SetPipeline: the driver refused pipeline 'Refused'") == 3);
    EXPECT(airtest::CountLines(commands, "Dispatch") == 1 && airtest::ContainsLine(commands, "Dispatch 2x2x2"));
    EXPECT(!airtest::ContainsLine(commands, "Draw"));
}
