#include "TestFramework.h"

#include "air/rdg/RenderGraph.h"
#include "air/rdg/TransientResourcePool.h"

#include <algorithm>
#include <utility>

using namespace air;
using namespace air::rhi;
using namespace air::rdg;

namespace
{

TextureDesc UavTexture(const char* name, u32 size = 256)
{
    return {.format = Format::RGBA16_FLOAT,
            .width = size,
            .height = size,
            .usage = TextureUsage::UnorderedAccess | TextureUsage::ShaderResource,
            .debugName = name};
}

bool Contains(const std::vector<std::string>& lines, std::string_view needle)
{
    return std::any_of(lines.begin(), lines.end(),
                       [&](const std::string& l) { return l.find(needle) != std::string::npos; });
}

bool HasValidationErrors(const std::vector<std::string>& lines)
{
    return Contains(lines, "VALIDATION");
}

struct Fixture
{
    std::unique_ptr<Device> device;
    PipelineHandle pso = device->CreateComputePipeline({.debugName = "Test"});
    TextureHandle output = device->CreateTexture(UavTexture("Output"));

    // `videoMemoryBudget`: DeviceDesc::videoMemoryBudget (0: the Null device's 8 GiB).
    explicit Fixture(u64 videoMemoryBudget = 0)
        : device(CreateDevice({.backend = Backend::Null, .videoMemoryBudget = videoMemoryBudget}))
    {
        device->SetCommandCapture(true);
    }
    ~Fixture()
    {
        device->DestroyTexture(output);
        device->DestroyPipeline(pso);
        device->WaitIdle();
    }
    // A compute pass body that only dispatches.
    auto Dispatch() const
    {
        PipelineHandle p = pso;
        return [p](PassContext& ctx)
        {
            ctx.cmd.SetPipeline(p);
            ctx.cmd.Dispatch(1, 1, 1);
        };
    }
};

} // namespace

TEST(RenderGraph_CullsPassesWithUnusedOutputs)
{
    Fixture f;
    RenderGraph graph(*f.device);
    TextureRef unused = graph.CreateTexture(UavTexture("Unused"));
    TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
    graph.AddPass(
        "WritesUnused", PassFlags::Compute, [&](PassBuilder& b) { b.Write(unused, Access::UAVCompute); }, f.Dispatch());
    graph.AddPass(
        "WritesOutput", PassFlags::Compute, [&](PassBuilder& b) { b.Write(out, Access::UAVCompute); }, f.Dispatch());
    graph.AddPass("Debug", PassFlags::Compute | PassFlags::NeverCull, [](PassBuilder&) {}, f.Dispatch());
    graph.Execute();

    EXPECT(graph.GetStats().culledPassCount == 1);
    auto commands = f.device->TakeCapturedCommands();
    EXPECT(!Contains(commands, "WritesUnused"));
    EXPECT(Contains(commands, "BeginEvent 'WritesOutput'"));
    EXPECT(Contains(commands, "BeginEvent 'Debug'"));
    EXPECT(!HasValidationErrors(commands));
}

TEST(RenderGraph_GeneratesTransitionsAndUavBarriers)
{
    Fixture f;
    RenderGraph graph(*f.device);
    TextureRef temp = graph.CreateTexture(UavTexture("Temp"));
    TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
    graph.AddPass("A", PassFlags::Compute, [&](PassBuilder& b) { b.Write(temp, Access::UAVCompute); }, f.Dispatch());
    graph.AddPass("B", PassFlags::Compute, [&](PassBuilder& b) { b.Write(temp, Access::UAVCompute); }, f.Dispatch());
    graph.AddPass(
        "C", PassFlags::Compute,
        [&](PassBuilder& b)
        {
            b.Read(temp, Access::SRVCompute);
            b.Write(out, Access::UAVCompute);
        },
        f.Dispatch());
    graph.Execute();

    auto commands = f.device->TakeCapturedCommands();
    EXPECT(Contains(commands, "tex 'Temp' None -> UAVCompute discard")); // first use
    EXPECT(Contains(commands, "tex 'Temp' UAVCompute -> UAVCompute"));   // UAV barrier A->B
    EXPECT(Contains(commands, "tex 'Temp' UAVCompute -> SRVCompute"));   // B->C
    EXPECT(Contains(commands, "tex 'Output' UAVCompute -> SRVCompute")); // final state
    EXPECT(!HasValidationErrors(commands));
}

// A pass writes the group counts of the next pass's dispatch: the graph moves them to IndirectArgs, where the
// dispatch reads them; arguments from a buffer without BufferUsage::Indirect are a validation error.
TEST(RenderGraph_DispatchIndirectReadsItsArguments)
{
    for (bool indirect : {true, false})
    {
        Fixture f;
        RenderGraph graph(*f.device);
        const BufferUsage usage = BufferUsage::UnorderedAccess | BufferUsage::ShaderResource |
                                  (indirect ? BufferUsage::Indirect : BufferUsage{});
        BufferRef args = graph.CreateBuffer({.size = 16, .usage = usage, .debugName = "Args"});
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
        graph.AddPass(
            "Count", PassFlags::Compute, [&](PassBuilder& b) { b.Write(args, Access::UAVCompute); }, f.Dispatch());
        PipelineHandle pso = f.pso;
        graph.AddPass(
            "Indirect", PassFlags::Compute,
            [&](PassBuilder& b)
            {
                if (indirect)
                {
                    b.Read(args, Access::IndirectArgs);
                }
                else
                {
                    b.Read(args, Access::SRVCompute); // the graph rejects IndirectArgs without the usage
                }
                b.Write(out, Access::UAVCompute);
            },
            [=](PassContext& ctx)
            {
                ctx.cmd.SetPipeline(pso);
                ctx.cmd.DispatchIndirect(ctx.Get(args), 0);
            });
        graph.Execute();
        auto commands = f.device->TakeCapturedCommands();
        EXPECT(Contains(commands, "buf 'Args' UAVCompute -> IndirectArgs") == indirect);
        EXPECT(Contains(commands, "DispatchIndirect"));
        EXPECT(HasValidationErrors(commands) == !indirect);
    }
}

TEST(RenderGraph_AliasesNonOverlappingLifetimes)
{
    Fixture f;
    RenderGraph graph(*f.device);
    TextureRef a = graph.CreateTexture(UavTexture("A"));
    TextureRef b = graph.CreateTexture(UavTexture("B"));
    TextureRef out = graph.ImportTexture(f.output, Access::None, Access::UAVCompute);
    // A lives in passes 0-1, B in passes 2-3: they can share memory.
    graph.AddPass("WriteA", PassFlags::Compute, [&](PassBuilder& p) { p.Write(a, Access::UAVCompute); }, f.Dispatch());
    graph.AddPass(
        "ReadA", PassFlags::Compute,
        [&](PassBuilder& p)
        {
            p.Read(a, Access::SRVCompute);
            p.Write(out, Access::UAVCompute);
        },
        f.Dispatch());
    graph.AddPass("WriteB", PassFlags::Compute, [&](PassBuilder& p) { p.Write(b, Access::UAVCompute); }, f.Dispatch());
    graph.AddPass(
        "ReadB", PassFlags::Compute,
        [&](PassBuilder& p)
        {
            p.Read(b, Access::SRVCompute);
            p.Write(out, Access::UAVCompute);
        },
        f.Dispatch());
    graph.Execute();

    const auto& stats = graph.GetStats();
    EXPECT(stats.transientResourceCount == 2);
    EXPECT(stats.transientHeapSize * 2 == stats.transientBytesUnaliased);
    EXPECT(!HasValidationErrors(f.device->TakeCapturedCommands()));
}

TEST(RenderGraph_OverlappingLifetimesDoNotAlias)
{
    Fixture f;
    RenderGraph graph(*f.device);
    TextureRef a = graph.CreateTexture(UavTexture("A"));
    TextureRef b = graph.CreateTexture(UavTexture("B"));
    TextureRef out = graph.ImportTexture(f.output, Access::None, Access::UAVCompute);
    graph.AddPass("WriteA", PassFlags::Compute, [&](PassBuilder& p) { p.Write(a, Access::UAVCompute); }, f.Dispatch());
    graph.AddPass("WriteB", PassFlags::Compute, [&](PassBuilder& p) { p.Write(b, Access::UAVCompute); }, f.Dispatch());
    graph.AddPass(
        "Combine", PassFlags::Compute,
        [&](PassBuilder& p)
        {
            p.Read(a, Access::SRVCompute);
            p.Read(b, Access::SRVCompute);
            p.Write(out, Access::UAVCompute);
        },
        f.Dispatch());
    graph.Execute();
    EXPECT(graph.GetStats().transientHeapSize == graph.GetStats().transientBytesUnaliased);
}

TEST(RenderGraph_ParallelRecordingMatchesSerial)
{
    auto run = [](bool parallel)
    {
        Fixture f;
        TaskSystem tasks(4);
        RenderGraph graph(*f.device, &tasks, {.parallelRecording = parallel, .passesPerCommandList = 2});
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
        std::vector<TextureRef> chain;
        for (int i = 0; i < 16; ++i)
        {
            chain.push_back(graph.CreateTexture(UavTexture(("T" + std::to_string(i)).c_str(), 64)));
        }
        for (int i = 0; i < 16; ++i)
        {
            graph.AddPass(
                "Step" + std::to_string(i), PassFlags::Compute,
                [&, i](PassBuilder& b)
                {
                    if (i > 0)
                    {
                        b.Read(chain[i - 1], Access::SRVCompute);
                    }
                    b.Write(i == 15 ? out : chain[i], Access::UAVCompute);
                },
                f.Dispatch());
        }
        graph.Execute();
        EXPECT(graph.GetStats().commandListCount == 8);
        return f.device->TakeCapturedCommands();
    };
    const auto serial = run(false);
    const auto parallel = run(true);
    EXPECT(serial == parallel);
    EXPECT(!HasValidationErrors(parallel));
}

TEST(RenderGraph_ExtractedTextureOutlivesGraph)
{
    Fixture f;
    TextureHandle history;
    {
        RenderGraph graph(*f.device);
        TextureRef t = graph.CreateTexture(UavTexture("History"));
        graph.AddPass(
            "Write", PassFlags::Compute, [&](PassBuilder& b) { b.Write(t, Access::UAVCompute); }, f.Dispatch());
        graph.ExtractTexture(t, Access::SRVCompute, &history);
        graph.Execute();
    }
    f.device->EndFrame();
    f.device->EndFrame();
    f.device->EndFrame();
    EXPECT(history.IsValid());
    EXPECT(f.device->GetTextureDesc(history) != nullptr);
    f.device->DestroyTexture(history);
}

TEST(RenderGraph_TransientMemoryIsReleased)
{
    Fixture f;
    {
        RenderGraph graph(*f.device);
        TextureRef t = graph.CreateTexture(UavTexture("Temp"));
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::UAVCompute);
        graph.AddPass("A", PassFlags::Compute, [&](PassBuilder& b) { b.Write(t, Access::UAVCompute); }, f.Dispatch());
        graph.AddPass(
            "B", PassFlags::Compute,
            [&](PassBuilder& b)
            {
                b.Read(t, Access::SRVCompute);
                b.Write(out, Access::UAVCompute);
            },
            f.Dispatch());
        graph.Execute();
    }
    f.device->WaitIdle();
    const MemoryStats stats = f.device->GetMemoryStats();
    EXPECT(stats.liveTextures == 1); // only the fixture's Output
}

// --- Async compute ---------------------------------------------------------------------------------

// An async pass without inputs only waits for the graphics prologue (the fork), so it overlaps the
// graphics pass declared before it; its consumer waits for it.
TEST(RenderGraph_AsyncComputeOverlapsAndIsJoined)
{
    Fixture f;
    {
        RenderGraph graph(*f.device);
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
        TextureRef pattern = graph.CreateTexture(UavTexture("Pattern"));
        graph.AddPass(
            "Before", PassFlags::Compute, [&](PassBuilder& b) { b.Write(out, Access::UAVCompute); }, f.Dispatch());
        graph.AddPass(
            "Generate", PassFlags::Compute | PassFlags::AsyncCompute,
            [&](PassBuilder& b) { b.Write(pattern, Access::UAVCompute); }, f.Dispatch());
        graph.AddPass(
            "Composite", PassFlags::Compute,
            [&](PassBuilder& b)
            {
                b.Read(pattern, Access::SRVCompute);
                b.Write(out, Access::UAVCompute);
            },
            f.Dispatch());
        graph.Execute();
        EXPECT(graph.GetStats().asyncComputePassCount == 1);
        EXPECT(graph.GetStats().queueWaitCount == 2 && graph.GetStats().submissionCount == 4);
        EXPECT(graph.DumpText().find("(2) Compute: [1], waits for (0)\n") != std::string::npos); // not for "Before"
    }
    const auto lines = f.device->TakeCapturedCommands();
    EXPECT(Contains(lines, "[Compute] BeginEvent 'Generate'"));
    EXPECT(Contains(lines, "[Compute] Wait Graphics fence"));
    EXPECT(Contains(lines, "[Graphics] Wait Compute fence"));
    EXPECT(!HasValidationErrors(lines));
}

// Read after write across queues: the compute pass waits for the graphics producer, and the graphics
// consumer of its result waits for it.
TEST(RenderGraph_AsyncComputeWaitsForItsInputs)
{
    Fixture f;
    {
        RenderGraph graph(*f.device);
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
        TextureRef input = graph.CreateTexture(UavTexture("Input"));
        TextureRef result = graph.CreateTexture(UavTexture("Result"));
        graph.AddPass(
            "Produce", PassFlags::Compute, [&](PassBuilder& b) { b.Write(input, Access::UAVCompute); }, f.Dispatch());
        graph.AddPass(
            "Filter", PassFlags::Compute | PassFlags::AsyncCompute,
            [&](PassBuilder& b)
            {
                b.Read(input, Access::SRVCompute);
                b.Write(result, Access::UAVCompute);
            },
            f.Dispatch());
        graph.AddPass(
            "Consume", PassFlags::Compute,
            [&](PassBuilder& b)
            {
                b.Read(result, Access::SRVCompute);
                b.Write(out, Access::UAVCompute);
            },
            f.Dispatch());
        graph.Execute();
        EXPECT(graph.GetStats().queueWaitCount == 2);
    }
    const auto lines = f.device->TakeCapturedCommands();
    EXPECT(Contains(lines, "[Compute] Wait Graphics fence"));
    EXPECT(Contains(lines, "[Graphics] Wait Compute fence"));
    EXPECT(!HasValidationErrors(lines));
}

// A render target is in a state the compute queue cannot leave: the graphics queue makes the
// transition after rendering, and the compute pass waits for it.
TEST(RenderGraph_AsyncComputeHandsOverGraphicsOnlyStates)
{
    Fixture f;
    {
        RenderGraph graph(*f.device);
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
        TextureDesc desc = UavTexture("Rendered");
        desc.usage = desc.usage | TextureUsage::RenderTarget;
        TextureRef rendered = graph.CreateTexture(desc);
        graph.AddPass(
            "Draw", PassFlags::Raster, [&](PassBuilder& b) { b.Write(rendered, Access::RenderTarget); },
            [](PassContext&) {});
        graph.AddPass(
            "Analyse", PassFlags::Compute | PassFlags::AsyncCompute,
            [&](PassBuilder& b)
            {
                b.Read(rendered, Access::SRVCompute);
                b.Write(out, Access::UAVCompute);
            },
            f.Dispatch());
        graph.Execute();
        // The dump shows the schedule: the hand-over ends the graphics submission the compute one waits for.
        const std::string dump = graph.DumpText();
        EXPECT(dump.find("(1) Graphics: [0]\n      then barrier Rendered: RenderTarget -> SRVCompute") !=
               std::string::npos);
        EXPECT(dump.find("(2) Compute: [1], waits for (1)") != std::string::npos);
    }
    const auto lines = f.device->TakeCapturedCommands();
    EXPECT(Contains(lines, "[Graphics] Barrier [tex 'Rendered' RenderTarget -> SRVCompute]"));
    EXPECT(!Contains(lines, "[Compute] Barrier [tex 'Rendered' RenderTarget"));
    EXPECT(Contains(lines, "[Compute] Wait Graphics fence"));
    EXPECT(!HasValidationErrors(lines));
}

// A queue that waits for a fence value nobody has submitted yet hangs the GPU, or a debug layer that orders the queues
// on the CPU inside ExecuteCommandLists: the Null device reports such a wait.
TEST(RenderGraph_NullDeviceReportsWaitsOnUnsubmittedFences)
{
    Fixture f;
    f.device->QueueWait(QueueType::Graphics, QueueType::Compute, 1);
    EXPECT(Contains(f.device->TakeCapturedCommands(), "which was never submitted"));
}

// The hybrid frame's schedule (docs/architecture.md §8.34): a raster pass, compute passes that read what it drew and
// keep a history, then the trace and the composition on the graphics queue; the compute passes on the graphics queue or
// on the compute queue. Over two frames, every wait names a fence value already submitted.
TEST(RenderGraph_HybridScheduleWaitsOnlyForSubmittedWork)
{
    for (const bool async : {false, true})
    {
        Fixture f;
        TextureHandle history = f.device->CreateTexture(UavTexture("History"));
        const PassFlags flags = async ? PassFlags::Compute | PassFlags::AsyncCompute : PassFlags::Compute;
        for (int frame = 0; frame < 2; ++frame)
        {
            RenderGraph graph(*f.device);
            const Access rest = frame == 0 ? Access::None : Access::SRVCompute;
            TextureRef out = graph.ImportTexture(f.output, rest, Access::SRVCompute);
            TextureRef kept = graph.ImportTexture(history, rest, Access::SRVCompute);
            TextureDesc desc = UavTexture("Visibility");
            desc.usage = desc.usage | TextureUsage::RenderTarget;
            TextureRef visibility = graph.CreateTexture(desc);
            TextureRef sun = graph.CreateTexture(UavTexture("Sun"));
            TextureRef rays = graph.CreateTexture(UavTexture("Rays"));
            graph.AddPass(
                "Visibility", PassFlags::Raster, [&](PassBuilder& b) { b.Write(visibility, Access::RenderTarget); },
                [](PassContext&) {});
            graph.AddPass(
                "Surfaces", flags,
                [&](PassBuilder& b)
                {
                    b.Read(visibility, Access::SRVCompute);
                    b.Write(sun, Access::UAVCompute);
                    b.Write(kept, Access::UAVCompute);
                },
                f.Dispatch());
            graph.AddPass(
                "SunRays", flags,
                [&](PassBuilder& b)
                {
                    b.Read(sun, Access::SRVCompute);
                    b.Read(kept, Access::SRVCompute);
                    b.Write(rays, Access::UAVCompute);
                },
                f.Dispatch());
            graph.AddPass(
                "Trace", PassFlags::Compute,
                [&](PassBuilder& b)
                {
                    b.Read(visibility, Access::SRVCompute);
                    b.Write(out, Access::UAVCompute);
                },
                f.Dispatch());
            graph.AddPass(
                "Compose", PassFlags::Compute,
                [&](PassBuilder& b)
                {
                    b.Read(rays, Access::SRVCompute);
                    b.Write(out, Access::UAVCompute);
                },
                f.Dispatch());
            graph.Execute();
        }
        const auto lines = f.device->TakeCapturedCommands();
        EXPECT(!HasValidationErrors(lines));
        EXPECT(Contains(lines, "[Graphics] Wait Compute fence") == async);
        EXPECT(Contains(lines, "[Compute] Wait Graphics fence") == async);
        f.device->DestroyTexture(history);
    }
}

// Write after read across queues: a graphics pass overwriting what an async pass reads waits for it.
TEST(RenderGraph_GraphicsWaitsForAsyncReader)
{
    Fixture f;
    TextureHandle shared = f.device->CreateTexture(UavTexture("Shared"));
    {
        RenderGraph graph(*f.device);
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
        TextureRef input = graph.ImportTexture(shared, Access::None, Access::SRVCompute);
        graph.AddPass(
            "Init", PassFlags::Compute, [&](PassBuilder& b) { b.Write(input, Access::UAVCompute); }, f.Dispatch());
        graph.AddPass(
            "Read", PassFlags::Compute | PassFlags::AsyncCompute,
            [&](PassBuilder& b)
            {
                b.Read(input, Access::SRVCompute);
                b.Write(out, Access::UAVCompute);
            },
            f.Dispatch());
        graph.AddPass(
            "Overwrite", PassFlags::Compute, [&](PassBuilder& b) { b.Write(input, Access::UAVCompute); }, f.Dispatch());
        graph.Execute();
    }
    const auto lines = f.device->TakeCapturedCommands();
    EXPECT(Contains(lines, "[Graphics] Wait Compute fence"));
    EXPECT(!HasValidationErrors(lines));
    f.device->DestroyTexture(shared);
}

// Transients on different queues share memory only when the cross-queue waits order every use of one
// before every use of the other; declaration order says nothing about when an async pass runs.
TEST(RenderGraph_AsyncTransientsAliasOnlyWhenWaitsOrderThem)
{
    {
        // "Early" is written on the compute queue while the graphics queue uses "Late": no order.
        Fixture f;
        RenderGraph graph(*f.device);
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
        TextureRef early = graph.CreateTexture(UavTexture("Early"));
        TextureRef late = graph.CreateTexture(UavTexture("Late"));
        graph.AddPass(
            "WriteEarly", PassFlags::Compute | PassFlags::AsyncCompute,
            [&](PassBuilder& b) { b.Write(early, Access::UAVCompute); }, f.Dispatch());
        graph.AddPass(
            "WriteLate", PassFlags::Compute, [&](PassBuilder& b) { b.Write(late, Access::UAVCompute); }, f.Dispatch());
        graph.AddPass(
            "UseLate", PassFlags::Compute,
            [&](PassBuilder& b)
            {
                b.Read(late, Access::SRVCompute);
                b.Write(out, Access::UAVCompute);
            },
            f.Dispatch());
        graph.AddPass(
            "UseEarly", PassFlags::Compute,
            [&](PassBuilder& b)
            {
                b.Read(early, Access::SRVCompute);
                b.Write(out, Access::UAVCompute);
            },
            f.Dispatch());
        graph.Execute();
        EXPECT(graph.GetStats().transientHeapSize == graph.GetStats().transientBytesUnaliased);
        EXPECT(!HasValidationErrors(f.device->TakeCapturedCommands()));
    }
    {
        // "First" ends on the graphics queue before the async pass that writes "Second" starts (it
        // waits for that submission), and its reader waits for it: the two share memory.
        Fixture f;
        RenderGraph graph(*f.device);
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
        TextureRef first = graph.CreateTexture(UavTexture("First"));
        TextureRef middle = graph.CreateTexture(UavTexture("Middle"));
        TextureRef second = graph.CreateTexture(UavTexture("Second"));
        graph.AddPass(
            "WriteFirst", PassFlags::Compute, [&](PassBuilder& b) { b.Write(first, Access::UAVCompute); },
            f.Dispatch());
        graph.AddPass(
            "FirstToMiddle", PassFlags::Compute,
            [&](PassBuilder& b)
            {
                b.Read(first, Access::SRVCompute);
                b.Write(middle, Access::UAVCompute);
            },
            f.Dispatch());
        graph.AddPass(
            "MiddleToSecond", PassFlags::Compute | PassFlags::AsyncCompute,
            [&](PassBuilder& b)
            {
                b.Read(middle, Access::SRVCompute);
                b.Write(second, Access::UAVCompute);
            },
            f.Dispatch());
        graph.AddPass(
            "UseSecond", PassFlags::Compute,
            [&](PassBuilder& b)
            {
                b.Read(second, Access::SRVCompute);
                b.Write(out, Access::UAVCompute);
            },
            f.Dispatch());
        graph.Execute();
        const auto& stats = graph.GetStats();
        EXPECT(stats.asyncComputePassCount == 1);
        EXPECT(stats.transientHeapSize < stats.transientBytesUnaliased); // First and Second share
        EXPECT(!HasValidationErrors(f.device->TakeCapturedCommands()));
    }
}

// A TransientResourcePool keeps the heap and the placed resources: a second frame like the first
// creates nothing, and its first barriers start from the states the first frame left.
TEST(RenderGraph_TransientPoolReusesMemoryAcrossFrames)
{
    Fixture f;
    TransientResourcePool pool(*f.device);
    const u32 texturesBefore = f.device->GetMemoryStats().liveTextures;
    for (int frame = 0; frame < 3; ++frame)
    {
        {
            RenderGraph graph(*f.device, nullptr, {}, &pool);
            const Access initial = frame == 0 ? Access::None : Access::SRVCompute;
            TextureRef out = graph.ImportTexture(f.output, initial, Access::SRVCompute);
            TextureRef temp = graph.CreateTexture(UavTexture("Temp"));
            graph.AddPass(
                "Write", PassFlags::Compute, [&](PassBuilder& b) { b.Write(temp, Access::UAVCompute); }, f.Dispatch());
            graph.AddPass(
                "Read", PassFlags::Compute,
                [&](PassBuilder& b)
                {
                    b.Read(temp, Access::SRVCompute); // the frame leaves Temp in SRVCompute
                    b.Write(out, Access::UAVCompute);
                },
                f.Dispatch());
            graph.Execute();
            const auto& stats = graph.GetStats();
            EXPECT(stats.transientResourcesCreated == (frame == 0 ? 1u : 0u));
            EXPECT(stats.transientResourcesReused == (frame == 0 ? 0u : 1u));
        }
        f.device->EndFrame();
    }
    const auto lines = f.device->TakeCapturedCommands();
    EXPECT(Contains(lines, "Barrier [tex 'Temp' None -> UAVCompute discard]"));       // new
    EXPECT(Contains(lines, "Barrier [tex 'Temp' SRVCompute -> UAVCompute discard]")); // reused
    EXPECT(!HasValidationErrors(lines));
    EXPECT(pool.GetStats().heaps == 1 && pool.GetStats().heapsCreated == 0 && pool.GetStats().resources == 1);
    EXPECT(f.device->GetMemoryStats().liveTextures == texturesBefore + 1); // only the pooled Temp
}

namespace
{

// Frames of a pooled graph: with a transient (`size` x `size`, the pool's heap) or without (0).
struct PoolFrames
{
    Fixture& f;
    TransientResourcePool& pool;
    Access outState = Access::None;

    void operator()(u32 size)
    {
        {
            RenderGraph graph(*f.device, nullptr, {}, &pool);
            TextureRef out =
                graph.ImportTexture(f.output, std::exchange(outState, Access::UAVCompute), Access::UAVCompute);
            if (size != 0)
            {
                TextureRef temp = graph.CreateTexture(UavTexture("Temp", size));
                graph.AddPass(
                    "Write", PassFlags::Compute, [&](PassBuilder& b) { b.Write(temp, Access::UAVCompute); },
                    f.Dispatch());
                graph.AddPass(
                    "Read", PassFlags::Compute,
                    [&](PassBuilder& b)
                    {
                        b.Read(temp, Access::SRVCompute);
                        b.Write(out, Access::UAVCompute);
                    },
                    f.Dispatch());
            }
            else
            {
                graph.AddPass(
                    "Clear", PassFlags::Compute, [&](PassBuilder& b) { b.Write(out, Access::UAVCompute); },
                    f.Dispatch());
            }
            graph.Execute();
        }
        f.device->EndFrame();
    }
};

u64 EvictedDeviceBytes(Device& device)
{
    return device.GetMemoryStats().perLocation[size_t(MemoryLocation::DeviceLocal)].evictedBytes;
}

} // namespace

// While the budget is relaxed, a heap no frame uses stays resident (until its release): paging it out
// would only cost a page-in. It is marked idle, the first of the process's memory the OS may page out.
TEST(RenderGraph_TransientPoolKeepsIdleHeapsResidentWhileTheBudgetIsRelaxed)
{
    Fixture f; // 8 GiB: relaxed
    TransientResourcePool pool(*f.device, {.retireAfterFrames = 20, .evictAfterFrames = 3});
    PoolFrames frame{f, pool};
    frame(256);
    for (int i = 0; i < 10; ++i)
    {
        frame(0);
    }
    EXPECT(pool.GetStats().heaps == 1 && pool.GetStats().evictedBytes == 0 && EvictedDeviceBytes(*f.device) == 0);
    frame(256); // takes it back: nothing to page in
    EXPECT(pool.GetStats().heapsMadeResident == 0 && pool.GetStats().resourcesReused == 1);
    auto lines = f.device->TakeCapturedCommands();
    EXPECT(Contains(lines, "[Residency] Priority of heap 'RDG Transient Pool': idle"));
    EXPECT(Contains(lines, "[Residency] Priority of heap 'RDG Transient Pool': in use"));
    EXPECT(!Contains(lines, "[Residency] Evict"));
    EXPECT(!HasValidationErrors(lines));
    for (int i = 0; i < 20; ++i)
    {
        frame(0);
    }
    EXPECT(pool.GetStats().heaps == 0); // released after Config::retireAfterFrames
}

// Under pressure (80% of the budget here), a heap no frame used for Config::evictAfterFrames frames, fewer
// the closer the budget (10 -> 6), is evicted, and made resident again when a frame takes it; the device
// pages it out only after the frames in flight.
TEST(RenderGraph_TransientPoolEvictsIdleHeapsUnderPressure)
{
    u64 usage = 0; // with the pool's heap: what the pressured device uses
    {
        Fixture probe;
        TransientResourcePool pool(*probe.device);
        PoolFrames frame{probe, pool};
        frame(256);
        usage = probe.device->GetVideoMemoryBudget().usageBytes;
    }
    Fixture f(usage * 5 / 4);
    TransientResourcePool pool(*f.device, {.retireAfterFrames = 100, .evictAfterFrames = 10});
    PoolFrames frame{f, pool};
    frame(256);
    const u64 heapBytes = pool.GetStats().heapBytes;
    for (int i = 0; i < 5; ++i)
    {
        frame(0);
    }
    EXPECT(pool.GetStats().heapsEvicted == 0 && pool.GetStats().evictedBytes == 0);
    frame(0); // the sixth frame without the heap
    EXPECT(pool.GetStats().heapsEvicted == 1 && pool.GetStats().evictedBytes == heapBytes);
    const auto isHeap = [](const ResourceInfo& r) { return r.kind == ResourceInfo::Kind::Heap; };
    auto resources = f.device->GetResourceList();
    const auto heap = std::find_if(resources.begin(), resources.end(), isHeap);
    EXPECT(heap != resources.end() && !heap->resident);
    // Paged out once the frames in flight are done.
    EXPECT(EvictedDeviceBytes(*f.device) == 0);
    for (u32 i = 0; i < f.device->GetFramesInFlight(); ++i)
    {
        frame(0);
    }
    EXPECT(EvictedDeviceBytes(*f.device) == heapBytes);

    frame(256); // takes the evicted heap back
    EXPECT(pool.GetStats().heapsMadeResident == 1 && pool.GetStats().heapsCreated == 0);
    EXPECT(pool.GetStats().evictedBytes == 0 && pool.GetStats().resourcesReused == 1);
    EXPECT(EvictedDeviceBytes(*f.device) == 0);
    const auto lines = f.device->TakeCapturedCommands();
    EXPECT(Contains(lines, "[Residency] Evict heap 'RDG Transient Pool'"));
    EXPECT(Contains(lines, "[Residency] MakeResident heap 'RDG Transient Pool'"));
    EXPECT(!HasValidationErrors(lines));
}

// Over the budget, a heap no frame used is evicted after one frame and released after the frames in
// flight; a heap made because a frame outgrew the others gets no headroom.
TEST(RenderGraph_TransientPoolReleasesIdleHeapsOverTheBudget)
{
    Fixture f(1); // one byte: always over it
    TransientResourcePool pool(*f.device, {.heapGranularity = 64 << 10, .growthPercent = 50, .retireAfterFrames = 100});
    PoolFrames frame{f, pool};
    frame(256);
    frame(512); // outgrown: exactly what the frame needs (2 MiB), not 50% more
    EXPECT(pool.GetStats().heaps == 1 &&
           pool.GetStats().heapBytes == f.device->GetTextureAllocationInfo(UavTexture("Temp", 512)).size);
    frame(0);
    EXPECT(pool.GetStats().heapsEvicted == 1);
    for (u32 i = 0; i < f.device->GetFramesInFlight(); ++i)
    {
        frame(0);
    }
    EXPECT(pool.GetStats().heaps == 0 && pool.GetStats().heapsReleased == 1);
    EXPECT(!HasValidationErrors(f.device->TakeCapturedCommands()));
}

// The GPU must not touch resources in an evicted heap: the Null backend reports it. MakeResident
// before the paging happened cancels the eviction.
TEST(RenderGraph_EvictedHeapUseIsReported)
{
    Fixture f;
    const TextureDesc desc = UavTexture("Placed");
    const HeapHandle heap =
        f.device->CreateHeap(f.device->GetTextureAllocationInfo(desc).size, MemoryLocation::DeviceLocal, "Heap");
    const TextureHandle placed = f.device->CreatePlacedTexture(desc, heap, 0);
    auto use = [&](Access before, Access after)
    {
        auto cmd = f.device->CreateCommandList(QueueType::Graphics);
        cmd->Begin();
        const Barrier barrier = Barrier::Tex(placed, before, after);
        cmd->Barriers({&barrier, 1});
        cmd->End();
        CommandList* list = cmd.get();
        f.device->Submit(QueueType::Graphics, {&list, 1});
        return f.device->TakeCapturedCommands();
    };
    EXPECT(!HasValidationErrors(use(Access::None, Access::UAVCompute)));
    f.device->Evict({&heap, 1});
    EXPECT(!f.device->IsResident(heap));
    EXPECT(
        Contains(use(Access::UAVCompute, Access::SRVCompute), "VALIDATION: tex 'Placed' is used but its heap 'Heap'"));
    f.device->MakeResident({&heap, 1});
    EXPECT(f.device->IsResident(heap));
    EXPECT(!HasValidationErrors(use(Access::SRVCompute, Access::UAVCompute)));
    // The deferred page-out of the cancelled eviction does nothing.
    for (u32 i = 0; i <= f.device->GetFramesInFlight(); ++i)
    {
        f.device->EndFrame();
    }
    EXPECT(f.device->GetMemoryStats().perLocation[size_t(MemoryLocation::DeviceLocal)].evictedBytes == 0);
    f.device->DestroyTexture(placed);
    f.device->DestroyHeap(heap);
}

// A pooled transient first used on the compute queue but last read by a pixel shader ends the frame
// in common, so the compute queue can take it back next frame.
TEST(RenderGraph_TransientPoolReturnsResourcesTheComputeQueueCanTake)
{
    Fixture f;
    TransientResourcePool pool(*f.device);
    for (int frame = 0; frame < 3; ++frame)
    {
        TextureHandle drawn;
        {
            RenderGraph graph(*f.device, nullptr, {}, &pool);
            TextureDesc desc = UavTexture("Shared");
            TextureRef shared = graph.CreateTexture(desc);
            TextureDesc targetDesc = UavTexture("Target");
            targetDesc.usage = targetDesc.usage | TextureUsage::RenderTarget;
            TextureRef target = graph.CreateTexture(targetDesc);
            graph.ExtractTexture(target, Access::SRVGraphics, &drawn);
            graph.AddPass(
                "Generate", PassFlags::Compute | PassFlags::AsyncCompute,
                [&](PassBuilder& b) { b.Write(shared, Access::UAVCompute); }, f.Dispatch());
            graph.AddPass(
                "Draw", PassFlags::Raster,
                [&](PassBuilder& b)
                {
                    b.Read(shared, Access::SRVGraphics); // graphics only: the compute queue cannot leave it
                    b.Write(target, Access::RenderTarget);
                },
                [](PassContext&) {});
            graph.Execute();
            EXPECT(graph.GetStats().transientResourcesReused == (frame == 0 ? 0u : 1u));
        }
        f.device->DestroyTexture(drawn);
        f.device->EndFrame();
    }
    const auto lines = f.device->TakeCapturedCommands();
    EXPECT(Contains(lines, "[tex 'Shared' SRVGraphics -> None]")); // among the graphics queue's final barriers
    EXPECT(Contains(lines, "[Compute] Barrier [tex 'Shared' None -> UAVCompute discard]"));
    EXPECT(!HasValidationErrors(lines));
    f.device->WaitIdle();
}

// What frames stop using is released after Config::retireAfterFrames frames; a bigger frame gets a
// bigger heap.
TEST(RenderGraph_TransientPoolRetiresUnusedMemory)
{
    Fixture f;
    TransientResourcePool pool(*f.device, {.heapGranularity = 64 << 10, .retireAfterFrames = 3});
    auto frame = [&](u32 size)
    {
        RenderGraph graph(*f.device, nullptr, {}, &pool);
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::None);
        TextureDesc desc = UavTexture("Temp");
        desc.width = desc.height = size;
        TextureRef temp = graph.CreateTexture(desc);
        graph.AddPass(
            "Write", PassFlags::Compute, [&](PassBuilder& b) { b.Write(temp, Access::UAVCompute); }, f.Dispatch());
        graph.AddPass(
            "Read", PassFlags::Compute,
            [&](PassBuilder& b)
            {
                b.Read(temp, Access::SRVCompute);
                b.Write(out, Access::UAVCompute);
            },
            f.Dispatch());
        graph.Execute();
        f.device->TakeCapturedCommands();
    };
    frame(256); // needs a bigger heap than the 64 KiB granularity
    const u64 bigHeap = pool.GetStats().heapBytes;
    frame(16); // fits the big heap: no new one
    EXPECT(pool.GetStats().heaps == 1 && pool.GetStats().heapBytes == bigHeap);
    EXPECT(pool.GetStats().resources == 2); // the 256 and the 16 texture at offset 0
    for (int i = 0; i < 4; ++i)
    {
        frame(16);
    }
    EXPECT(pool.GetStats().resources == 1); // the 256 one went unused for 3 frames
    // Trim releases sooner (near the VRAM budget): here what the last frame did not use.
    frame(256);
    EXPECT(pool.GetStats().resources == 2);
    pool.Trim(2);
    EXPECT(pool.GetStats().resources == 1 && pool.GetStats().resourcesReleased == 1);
}

// Consecutive frames share one pooled heap without waiting for the GPU to finish the frame before. A
// transient only the compute queue used in one frame and a graphics transient over the same memory in
// the next are ordered by the frame's join (its last graphics batch waits for its compute work), and the
// other way round by the fork (a frame's compute work starts after its graphics prologue, so after every
// earlier graphics batch). The Null device checks those waits for every discard of aliased memory.
TEST(RenderGraph_TransientPoolSharesOneHeapAcrossFrames)
{
    Fixture f;
    TransientResourcePool pool(*f.device);
    Access outState = Access::None;
    for (int frame = 0; frame < 6; ++frame)
    {
        {
            RenderGraph graph(*f.device, nullptr, {}, &pool);
            TextureRef out =
                graph.ImportTexture(f.output, std::exchange(outState, Access::UAVCompute), Access::UAVCompute);
            const bool async = frame % 2 == 1;
            TextureRef temp = graph.CreateTexture(UavTexture(async ? "AsyncTemp" : "GraphicsTemp"));
            const PassFlags flags = async ? PassFlags::Compute | PassFlags::AsyncCompute : PassFlags::Compute;
            graph.AddPass("Write", flags, [&](PassBuilder& b) { b.Write(temp, Access::UAVCompute); }, f.Dispatch());
            graph.AddPass(
                "Read", flags,
                [&](PassBuilder& b)
                {
                    b.Read(temp, Access::SRVCompute);
                    b.Write(out, Access::UAVCompute);
                },
                f.Dispatch());
            graph.Execute();
            EXPECT(graph.GetStats().transientHeapsCreated == (frame == 0 ? 1u : 0u));
            EXPECT(graph.GetStats().asyncComputePassCount == (async ? 2u : 0u));
        }
        f.device->EndFrame();
    }
    const auto lines = f.device->TakeCapturedCommands();
    EXPECT(Contains(lines, "[Compute] Barrier [tex 'AsyncTemp' None -> UAVCompute discard]"));
    EXPECT(Contains(lines, "[Graphics] Barrier [tex 'GraphicsTemp' SRVCompute -> UAVCompute discard]"));
    EXPECT(!HasValidationErrors(lines));
    EXPECT(pool.GetStats().heaps == 1 && pool.GetStats().resources == 2); // both placed at offset 0 of one heap
}

// The Null device reports a discard that takes over memory another queue used, when that queue's use
// was not waited for: the hazard a heap shared by queues (and by frames) must not have.
TEST(RenderGraph_AliasedMemoryReusedOnAnotherQueueNeedsAWait)
{
    Fixture f;
    const TextureDesc first = UavTexture("First");
    const TextureDesc second = UavTexture("Second");
    const HeapHandle heap =
        f.device->CreateHeap(f.device->GetTextureAllocationInfo(first).size, MemoryLocation::DeviceLocal, "Shared");
    const TextureHandle a = f.device->CreatePlacedTexture(first, heap, 0);
    const TextureHandle b = f.device->CreatePlacedTexture(second, heap, 0);
    auto discard = [&](QueueType queue, TextureHandle texture, Access before)
    {
        auto cmd = f.device->CreateCommandList(queue);
        cmd->Begin();
        const Barrier barrier = Barrier::Tex(texture, before, Access::UAVCompute, /*discard*/ true);
        cmd->Barriers({&barrier, 1});
        cmd->End();
        CommandList* list = cmd.get();
        return f.device->Submit(queue, {&list, 1});
    };
    const u64 computeFence = discard(QueueType::Compute, a, Access::None);
    discard(QueueType::Graphics, b, Access::None); // the compute queue's use of the memory was not waited for
    EXPECT(Contains(f.device->TakeCapturedCommands(),
                    "VALIDATION: tex 'Second' takes over memory 'First' used last on the Compute queue"));
    // After waits, both ways: fine.
    f.device->QueueWait(QueueType::Graphics, QueueType::Compute, computeFence);
    const u64 graphicsFence = discard(QueueType::Graphics, b, Access::UAVCompute);
    f.device->QueueWait(QueueType::Compute, QueueType::Graphics, graphicsFence);
    discard(QueueType::Compute, a, Access::UAVCompute);
    EXPECT(!HasValidationErrors(f.device->TakeCapturedCommands()));
    f.device->DestroyTexture(a);
    f.device->DestroyTexture(b);
    f.device->DestroyHeap(heap);
}

// A frame that outgrows the pool's heap gets a bigger one with headroom, and the smaller idle heap goes;
// a heap far larger than the frames need for Config::shrinkAfterFrames frames is replaced by one that fits.
TEST(RenderGraph_TransientPoolGrowsAndShrinksItsHeap)
{
    Fixture f;
    TransientResourcePool pool(*f.device, {.heapGranularity = 64 << 10, .growthPercent = 50, .shrinkAfterFrames = 3});
    auto frame = [&](u32 size)
    {
        {
            RenderGraph graph(*f.device, nullptr, {}, &pool);
            TextureRef out = graph.ImportTexture(f.output, Access::None, Access::None);
            TextureDesc desc = UavTexture("Temp");
            desc.width = desc.height = size;
            TextureRef temp = graph.CreateTexture(desc);
            graph.AddPass(
                "Write", PassFlags::Compute, [&](PassBuilder& b) { b.Write(temp, Access::UAVCompute); }, f.Dispatch());
            graph.AddPass(
                "Read", PassFlags::Compute,
                [&](PassBuilder& b)
                {
                    b.Read(temp, Access::SRVCompute);
                    b.Write(out, Access::UAVCompute);
                },
                f.Dispatch());
            graph.Execute();
        }
        f.device->EndFrame();
        f.device->TakeCapturedCommands();
    };
    const u64 small = f.device->GetTextureAllocationInfo(UavTexture("Temp", 256)).size; // 512 KiB
    frame(256);
    EXPECT(pool.GetStats().heaps == 1 && pool.GetStats().heapBytes == small); // the first heap fits exactly
    frame(512);                                                               // 2 MiB: outgrown, 50% headroom
    EXPECT(pool.GetStats().heaps == 1 && pool.GetStats().heapsCreated == 1 && pool.GetStats().heapsReleased == 1);
    EXPECT(pool.GetStats().heapBytes == 3 * small * 2);
    frame(2048); // 32 MiB: a heap of 48 MiB
    const u64 large = pool.GetStats().heapBytes;
    EXPECT(large == 48ull << 20);
    for (int i = 0; i < 3; ++i)
    {
        frame(256); // more than twice and 64 MiB too large? no: only 47.5 MiB too large, kept
    }
    EXPECT(pool.GetStats().heapBytes == large && pool.GetStats().heapsCreated == 0);
    frame(4096); // 128 MiB, then smaller frames that leave more than 64 MiB unused
    const u64 huge = pool.GetStats().heapBytes;
    for (int i = 0; i < 2; ++i)
    {
        frame(256);
        EXPECT(pool.GetStats().heapBytes == huge);
    }
    frame(256); // the third such frame: replaced by one that fits
    EXPECT(pool.GetStats().heapBytes == small && pool.GetStats().heapsCreated == 1 && pool.GetStats().heaps == 1);
}

// Each frame's async pass rewrites a texture the previous frame's graphics pass read: the compute
// queue starts a frame at the graphics prologue (the fork), after the graphics queue's previous frame.
TEST(RenderGraph_AsyncComputeWaitsForThePreviousFrame)
{
    Fixture f;
    TextureHandle lut = f.device->CreateTexture(UavTexture("Lut"));
    for (int frame = 0; frame < 2; ++frame)
    {
        {
            RenderGraph graph(*f.device);
            const Access initial = frame == 0 ? Access::None : Access::SRVCompute;
            TextureRef out = graph.ImportTexture(f.output, initial, Access::SRVCompute);
            TextureRef table = graph.ImportTexture(lut, initial, Access::SRVCompute);
            graph.AddPass(
                "Update", PassFlags::Compute | PassFlags::AsyncCompute,
                [&](PassBuilder& b) { b.Write(table, Access::UAVCompute); }, f.Dispatch());
            graph.AddPass(
                "Use", PassFlags::Compute,
                [&](PassBuilder& b)
                {
                    b.Read(table, Access::SRVCompute);
                    b.Write(out, Access::UAVCompute);
                },
                f.Dispatch());
            graph.Execute();
            const std::string dump = graph.DumpText();
            EXPECT(dump.find("(0) Graphics: fork\n") != std::string::npos);
            EXPECT(dump.find("(1) Compute: [0], waits for (0)\n") != std::string::npos);
        }
        f.device->EndFrame();
    }
    EXPECT(!HasValidationErrors(f.device->TakeCapturedCommands()));
    f.device->DestroyTexture(lut);
}

// With async compute disabled every pass runs on the graphics queue, as before.
TEST(RenderGraph_AsyncComputeCanBeDisabled)
{
    Fixture f;
    {
        RenderGraph graph(*f.device, nullptr, {.enableAsyncCompute = false});
        TextureRef out = graph.ImportTexture(f.output, Access::None, Access::SRVCompute);
        graph.AddPass(
            "Generate", PassFlags::Compute | PassFlags::AsyncCompute,
            [&](PassBuilder& b) { b.Write(out, Access::UAVCompute); }, f.Dispatch());
        graph.Execute();
        EXPECT(graph.GetStats().asyncComputePassCount == 0 && graph.GetStats().queueWaitCount == 0);
    }
    const auto lines = f.device->TakeCapturedCommands();
    EXPECT(!Contains(lines, "[Compute]"));
}

// The Null device validates cross-queue use on its own: touching a resource on another queue without
// waiting for its previous use, or using a state the queue does not support, is reported.
TEST(NullDevice_ValidatesCrossQueueUse)
{
    Fixture f;
    auto submit = [&](QueueType queue, Barrier barrier)
    {
        auto cmd = f.device->CreateCommandList(queue);
        cmd->Begin();
        cmd->Barriers(std::span(&barrier, 1));
        cmd->End();
        CommandList* lists[] = {cmd.get()};
        return f.device->Submit(queue, lists);
    };
    const u64 written = submit(QueueType::Graphics, Barrier::Tex(f.output, Access::None, Access::UAVCompute));
    submit(QueueType::Compute, Barrier::Tex(f.output, Access::UAVCompute, Access::SRVCompute));
    EXPECT(Contains(f.device->TakeCapturedCommands(), "without waiting"));

    f.device->QueueWait(QueueType::Graphics, QueueType::Compute, 1);
    submit(QueueType::Graphics, Barrier::Tex(f.output, Access::SRVCompute, Access::UAVCompute));
    EXPECT(!HasValidationErrors(f.device->TakeCapturedCommands()));
    (void)written;

    submit(QueueType::Compute, Barrier::Tex(f.output, Access::UAVCompute, Access::RenderTarget));
    EXPECT(Contains(f.device->TakeCapturedCommands(), "does not support"));
}

// A dispatch holds at most 65535 thread groups in each dimension (D3D12's limit, which drivers need not check): the
// Null device reports more.
TEST(NullDevice_ValidatesDispatchGroupCounts)
{
    Fixture f;
    auto dispatch = [&](u32 x, u32 y, u32 z)
    {
        auto cmd = f.device->CreateCommandList(QueueType::Graphics);
        cmd->Begin();
        cmd->SetPipeline(f.pso);
        cmd->Dispatch(x, y, z);
        cmd->End();
        CommandList* lists[] = {cmd.get()};
        f.device->Submit(QueueType::Graphics, lists);
        return f.device->TakeCapturedCommands();
    };
    EXPECT(!HasValidationErrors(dispatch(65535, 65535, 1)));
    EXPECT(Contains(dispatch(131072, 1, 1), "more thread groups than 65535 in a dimension"));
    EXPECT(Contains(dispatch(1, 1, 65536), "more thread groups than 65535 in a dimension"));
}
