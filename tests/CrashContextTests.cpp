// GPU crash diagnostics on the Null device: the account of recent submissions a crash dump carries
// (rhi::Device::DescribeCrashContext, docs/architecture.md §9.3).

#include "TestHelpers.h"

#include "air/rhi/RHIDevice.h"

#include <string>

using namespace air;

namespace
{

const json::Value* FindSubmission(const json::Value& context, std::string_view queue, std::string_view pass)
{
    const json::Value* submissions = context.Find("submissions");
    if (!submissions)
    {
        return nullptr;
    }
    for (const json::Value& s : submissions->AsArray())
    {
        if (s.Find("queue")->AsString() != queue)
        {
            continue;
        }
        for (const json::Value& p : s.Find("passes")->AsArray())
        {
            if (p.AsString() == pass)
            {
                return &s;
            }
        }
    }
    return nullptr;
}

} // namespace

TEST(CrashContextListsTheFramesPasses)
{
    airtest::Headless h({"example"});
    h.device->SetCrashContext("scene", "cornell_box");
    h.Frame();
    h.Frame();
    const json::Value context = h.device->DescribeCrashContext();
    EXPECT(context.Find("format") && context.Find("format")->AsString() == "airender-crash-context-1");
    // The application's values and FrameRunner's.
    const json::Value* values = context.Find("context");
    EXPECT(values && values->Find("scene") && values->Find("scene")->AsString() == "cornell_box");
    const json::Value* runner = values ? values->Find("frameRunner") : nullptr;
    EXPECT(runner && runner->Find("output") && runner->Find("output")->AsString() == "64x32");
    EXPECT(runner && runner->Find("features") && runner->Find("features")->AsArray().size() == 1 &&
           runner->Find("features")->AsArray()[0].AsString() == "example");
    // Submissions name the render graph's passes: the pattern is generated on the compute queue (the
    // example's async default) and composited on the graphics queue after waiting for it.
    const json::Value* generate = FindSubmission(context, "Compute", "Example.Generate");
    const json::Value* composite = FindSubmission(context, "Graphics", "Example.Composite");
    EXPECT(generate != nullptr);
    EXPECT(composite != nullptr);
    if (generate && composite)
    {
        EXPECT(generate->Find("fence")->AsNumber() > 0);
        EXPECT(composite->Find("completed")->AsBool()); // the null GPU finishes at once
        bool waitsForCompute = false;
        for (const json::Value& wait : composite->Find("waits")->AsArray())
        {
            waitsForCompute = waitsForCompute || wait.Find("queue")->AsString() == "Compute";
        }
        EXPECT(waitsForCompute);
    }
    const json::Value* graphics = context.Find("queues") ? context.Find("queues")->Find("Graphics") : nullptr;
    EXPECT(graphics && graphics->Find("submitted")->AsNumber() >= 2 &&
           graphics->Find("completed")->AsNumber() == graphics->Find("submitted")->AsNumber());
    EXPECT(!h.device->GetDeviceLost().lost);
}

TEST(CrashContextRecordsOutermostEventsAndWaits)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    auto compute = device->CreateCommandList(rhi::QueueType::Compute);
    compute->Begin();
    compute->BeginEvent("Async.Outer");
    compute->BeginEvent("Async.Inner"); // nested: part of Async.Outer, not a pass of its own
    compute->EndEvent();
    compute->EndEvent();
    compute->End();
    rhi::CommandList* computeLists[] = {compute.get()};
    const u64 computeFence = device->Submit(rhi::QueueType::Compute, computeLists);

    device->QueueWait(rhi::QueueType::Graphics, rhi::QueueType::Compute, computeFence);
    auto graphics = device->CreateCommandList(rhi::QueueType::Graphics);
    graphics->Begin();
    graphics->BeginEvent("Join");
    graphics->EndEvent();
    graphics->End();
    rhi::CommandList* graphicsLists[] = {graphics.get()};
    device->Submit(rhi::QueueType::Graphics, graphicsLists);

    const json::Value context = device->DescribeCrashContext();
    EXPECT(FindSubmission(context, "Compute", "Async.Outer") != nullptr);
    EXPECT(FindSubmission(context, "Compute", "Async.Inner") == nullptr);
    const json::Value* join = FindSubmission(context, "Graphics", "Join");
    EXPECT(join != nullptr);
    if (join)
    {
        const json::Value::Array& waits = join->Find("waits")->AsArray();
        EXPECT(waits.size() == 1);
        EXPECT(!waits.empty() && waits[0].Find("queue")->AsString() == "Compute" &&
               waits[0].Find("fence")->AsNumber() == double(computeFence));
    }
}

TEST(CrashContextStaysWithinTheDumpsLimit)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    // Many submissions with long pass lists: the oldest are dropped, the newest kept.
    for (u32 i = 0; i < 200; ++i)
    {
        auto list = device->CreateCommandList(rhi::QueueType::Graphics);
        list->Begin();
        for (u32 pass = 0; pass < 40; ++pass)
        {
            list->BeginEvent(std::string(200, char('a' + pass % 26)) + std::to_string(i));
            list->EndEvent();
        }
        list->End();
        rhi::CommandList* lists[] = {list.get()};
        device->Submit(rhi::QueueType::Graphics, lists);
    }
    json::Value context = device->DescribeCrashContext();
    EXPECT(context.Dump(0).size() <= (1u << 20));
    const json::Value::Array& submissions = context.Find("submissions")->AsArray();
    EXPECT(!submissions.empty() && submissions.size() <= 64);
    EXPECT(!submissions.empty() && submissions.back().Find("fence")->AsNumber() == 200.0);

    // A value larger than a dump takes is left out rather than the whole context.
    device->SetCrashContext("huge", std::string(3u << 20, 'x'));
    context = device->DescribeCrashContext();
    EXPECT(context.Dump(0).size() <= (1u << 20));
    EXPECT(context.Find("context") && context.Find("context")->IsString());
    EXPECT(context.Find("queues") && context.Find("queues")->Find("Graphics"));
}
