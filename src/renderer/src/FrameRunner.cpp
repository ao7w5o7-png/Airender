#include "air/renderer/FrameRunner.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Memory.h"
#include "air/renderer/Diagnostics.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/shader/UpscaleShared.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <utility>

namespace air::renderer
{

namespace
{

u32 ScaledSize(u32 size, float scale)
{
    return std::clamp(u32(std::lround(double(size) * double(scale))), 1u, size);
}

} // namespace

json::Value FrameResult::ToJson() const
{
    json::Value out = json::Value::MakeObject();
    out["frame"] = frameIndex;
    out["cpuMs"] = cpuMilliseconds;
    out["cpuWaitMs"] = cpuWaitMilliseconds;
    out["passes"] = graphStats.passCount;
    out["culledPasses"] = graphStats.culledPassCount;
    out["barriers"] = graphStats.barrierCount;
    out["commandLists"] = graphStats.commandListCount;
    out["asyncComputePasses"] = graphStats.asyncComputePassCount;
    out["submissions"] = graphStats.submissionCount;
    out["queueWaits"] = graphStats.queueWaitCount;
    out["transientResources"] = graphStats.transientResourceCount;
    out["transientHeapBytes"] = graphStats.transientHeapSize;
    out["transientBytesUnaliased"] = graphStats.transientBytesUnaliased;
    out["transientHeapsCreated"] = graphStats.transientHeapsCreated;
    out["transientResourcesCreated"] = graphStats.transientResourcesCreated;
    out["transientResourcesReused"] = graphStats.transientResourcesReused;
    json::Value& pool = out["transientPool"];
    pool["heaps"] = transientPool.heaps;
    pool["heapBytes"] = transientPool.heapBytes;
    pool["resources"] = transientPool.resources;
    pool["heapsReleased"] = transientPool.heapsReleased;
    pool["resourcesReleased"] = transientPool.resourcesReleased;
    pool["evictedBytes"] = transientPool.evictedBytes;
    pool["heapsEvicted"] = transientPool.heapsEvicted;
    pool["heapsMadeResident"] = transientPool.heapsMadeResident;
    json::Value& vram = out["videoMemory"];
    vram["usageBytes"] = videoMemory.usageBytes;
    vram["budgetBytes"] = videoMemory.budgetBytes;
    vram["pressure"] = videoMemory.Pressure().ratio;
    json::Value& upload = out["uploadMemory"];
    upload["bytes"] = uploads.bytes;
    upload["allocations"] = uploads.allocations;
    upload["copies"] = graphStats.uploadCount;
    upload["pages"] = uploads.pages;
    upload["pageBytes"] = uploads.pageBytes;
    upload["pagesUsed"] = uploads.pagesUsed;
    upload["pagesCreated"] = uploads.pagesCreated;
    upload["pagesReleased"] = uploads.pagesReleased;
    json::Value& cpu = out["cpuMemory"];
    cpu["allocations"] = cpuMemory.allocations;
    cpu["allocatedBytes"] = cpuMemory.allocatedBytes;
    cpu["frameThreadAllocations"] = cpuMemory.frameThreadAllocations;
    cpu["frameThreadBytes"] = cpuMemory.frameThreadBytes;
    cpu["liveBytes"] = cpuMemory.liveBytes;
    cpu["liveAllocations"] = cpuMemory.liveAllocations;
    json::Value errors = json::Value::MakeArray();
    for (const std::string& e : validationErrors)
    {
        errors.Push(e);
    }
    out["validationErrors"] = std::move(errors);
    if (!passCpu.empty() || gpu.frameIndex != ~0ull)
    {
        json::Value passes = json::Value::MakeArray();
        for (const auto& pass : passCpu)
        {
            json::Value p = json::Value::MakeObject();
            p["name"] = pass.name;
            p["cpuMs"] = pass.cpuMs;
            passes.Push(std::move(p));
        }
        out["passCpu"] = std::move(passes);
        out["gpu"] = renderer::ToJson(gpu);
        out["memory"] = renderer::ToJson(memory);
        out["processMemory"] = renderer::ToJson(processMemory);
    }
    return out;
}

FrameRunner::FrameRunner(rhi::Device& device, TaskSystem& tasks, FrameRunnerDesc desc)
    : mDevice(device), mTasks(tasks), mDesc(std::move(desc))
{
    if (mDesc.poolTransients)
    {
        mTransientPool = std::make_unique<rdg::TransientResourcePool>(mDevice);
    }
    mUploads = std::make_unique<rdg::UploadAllocator>(mDevice);
    mOutput = mDevice.CreateTexture(
        {.format = mDesc.outputFormat,
         .width = mDesc.width,
         .height = mDesc.height,
         // CopyDst: features that produce the frame elsewhere (dlss) copy their result back into it.
         .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource | rhi::TextureUsage::CopySrc |
                  rhi::TextureUsage::CopyDst,
         .debugName = "FrameOutput"});
    AIR_CHECK(mOutput.IsValid(), "failed to create the frame output texture");
    AIR_CHECK(mDesc.renderScale > 0.0f && mDesc.renderScale <= 1.0f, "renderScale {} must be in (0, 1]",
              mDesc.renderScale);
    mRenderWidth = ScaledSize(mDesc.width, mDesc.renderScale);
    mRenderHeight = ScaledSize(mDesc.height, mDesc.renderScale);
    if (mRenderWidth != mDesc.width || mRenderHeight != mDesc.height)
    {
        mUpscalePipeline = mDevice.CreateComputePipeline(
            {.shader = LoadShader(mDevice, mDesc.shaderRoot / "renderer", "Upscale.cs", "Main"),
             .pushConstantBytes = sizeof(gpu::UpscaleConstants),
             .debugName = "FrameRunner.Upscale"});
        AIR_CHECK(mUpscalePipeline.IsValid(), "failed to create the FrameRunner.Upscale pipeline");
    }
    if (mDesc.profile)
    {
        mDevice.SetGpuProfiling(true);
    }
    // A runner that keeps the command stream keeps its features' initialization commands too.
    mDevice.SetCommandCapture(mDesc.captureCommands);
    PublishCrashContext();
}

FrameRunner::~FrameRunner()
{
    mFeatures.clear(); // features release their resources before the output goes away
    mDevice.DestroyTexture(mOutput);
    if (mUpscalePipeline.IsValid())
    {
        mDevice.DestroyPipeline(mUpscalePipeline);
    }
}

bool FrameRunner::AddFeature(const std::string& givenName, std::unique_ptr<RenderFeature> feature)
{
    const std::string name{CurrentFeatureName(givenName)};
    AIR_CHECK(feature, "AddFeature('{}') with a null feature", name);
    AIR_CHECK(!FindFeature(name), "feature '{}' added twice", name);
    FeatureInitContext context{mDevice,      mTasks,       mDesc.shaderRoot / name, mDesc.width, mDesc.height,
                               mRenderWidth, mRenderHeight};
    if (!feature->Initialize(context))
    {
        AIR_LOG(Error, "FrameRunner", "feature '{}' failed to initialize", name);
        return false;
    }
    // Keep the list ordered by stage; within a stage, in the order features were added.
    const FeatureStage stage = feature->GetStage();
    const auto position =
        std::find_if(mFeatures.begin(), mFeatures.end(), [&](const Entry& e) { return e.feature->GetStage() > stage; });
    mFeatures.insert(position, {name, std::move(feature)});
    PublishCrashContext();
    return true;
}

void FrameRunner::PublishCrashContext()
{
    json::Value context = json::Value::MakeObject();
    json::Value& features = context["features"];
    features = json::Value::MakeArray();
    for (const Entry& e : mFeatures)
    {
        features.Push(e.name);
    }
    context["output"] = std::format("{}x{}", mDesc.width, mDesc.height);
    context["render"] = std::format("{}x{}", mRenderWidth, mRenderHeight);
    mDevice.SetCrashContext("frameRunner", std::move(context));
}

RenderFeature* FrameRunner::FindFeature(std::string_view name) const
{
    const std::string_view current = CurrentFeatureName(name);
    for (const Entry& e : mFeatures)
    {
        if (e.name == current)
        {
            return e.feature.get();
        }
    }
    return nullptr;
}

bool FrameRunner::SetParameter(std::string_view qualifiedName, std::string_view value, std::string* error)
{
    const size_t dot = qualifiedName.find('.');
    if (dot == std::string_view::npos)
    {
        if (error)
        {
            *error = std::format("parameter '{}' must be written as <feature>.<parameter>", qualifiedName);
        }
        return false;
    }
    RenderFeature* feature = FindFeature(qualifiedName.substr(0, dot));
    if (!feature)
    {
        if (error)
        {
            *error = std::format("no active feature named '{}'", qualifiedName.substr(0, dot));
        }
        return false;
    }
    return feature->Parameters().Set(qualifiedName.substr(dot + 1), value, error);
}

std::optional<std::string> FrameRunner::GetParameter(std::string_view qualifiedName) const
{
    const size_t dot = std::min(qualifiedName.find('.'), qualifiedName.size() - 1);
    const RenderFeature* feature = FindFeature(qualifiedName.substr(0, dot));
    return feature ? feature->Parameters().Get(qualifiedName.substr(dot + 1)) : std::nullopt;
}

FrameResult FrameRunner::RenderFrame(const GpuScene& scene, const Camera& camera,
                                     const std::function<void(FrameContext&)>& extraPasses)
{
    AIR_PROFILE_SCOPE("FrameRunner.RenderFrame");
    const auto start = std::chrono::steady_clock::now();
    const memory::Stats processBefore = memory::GetStats();
    const memory::Stats threadBefore = memory::GetThreadStats();
    FrameResult result;
    result.frameIndex = mFrameIndex;
    std::shared_ptr<FrameCapture> capture;
    if (std::exchange(mCaptureRequested, false))
    {
        capture = std::make_shared<FrameCapture>();
        capture->frameIndex = mFrameIndex;
        capture->width = mDesc.width;
        capture->height = mDesc.height;
        capture->renderWidth = mRenderWidth;
        capture->renderHeight = mRenderHeight;
    }
    // The command stream only for frames that keep it: formatting every command would cost each
    // recording thread more than recording it. Validation lines are collected either way.
    mDevice.SetCommandCapture(mDesc.captureCommands || capture != nullptr);

    const auto waitStart = std::chrono::steady_clock::now();
    mDevice.BeginFrame(); // waits while framesInFlight frames are still on the GPU
    result.cpuWaitMilliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waitStart).count();
    {
        rdg::RenderGraph graph(mDevice, &mTasks, mDesc.graphConfig, mTransientPool.get(), mUploads.get());
        const rhi::Access finalAccess = rhi::Access::SRVCompute;
        rdg::TextureRef output = graph.ImportTexture(mOutput, mOutputAccess, finalAccess);
        mOutputAccess = finalAccess;

        mBlackboard.Clear(); // the slots of the frame before go; their entries stay for this one
        FrameContext context{mDevice,     mTasks, graph,       scene,        camera,
                             mBlackboard, output, mDesc.width, mDesc.height, mFrameIndex};
        context.renderWidth = mRenderWidth;
        context.renderHeight = mRenderHeight;
        context.sceneColor = output;
        // Asked every frame: a feature switched off by a parameter stops consuming. The set is rebuilt
        // only when the union changed (it rarely does).
        mConsumedScratch.clear();
        for (const Entry& e : mFeatures)
        {
            for (std::string_view slot : e.feature->ConsumedSlots())
            {
                mConsumedScratch.push_back(slot);
            }
        }
        std::sort(mConsumedScratch.begin(), mConsumedScratch.end());
        mConsumedScratch.erase(std::unique(mConsumedScratch.begin(), mConsumedScratch.end()), mConsumedScratch.end());
        if (!std::equal(mConsumedScratch.begin(), mConsumedScratch.end(), mConsumedSlots.begin(), mConsumedSlots.end()))
        {
            mConsumedSlots = std::set<std::string, std::less<>>(mConsumedScratch.begin(), mConsumedScratch.end());
        }
        context.consumedSlots = &mConsumedSlots;
        const bool upscaling = mUpscalePipeline.IsValid();
        if (upscaling)
        {
            context.sceneColor =
                graph.CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                                     .width = mRenderWidth,
                                     .height = mRenderHeight,
                                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                     .debugName = "FrameRunner.SceneColor"});
        }
        if (scene.framePasses)
        {
            // The scene's own work comes first: clustered meshes stream and build this frame's TLAS.
            AIR_PROFILE_SCOPE("FrameRunner.ScenePasses");
            scene.framePasses->AskForPipelines(mDesc.shaderRoot);
            if (scene.framePasses->WaitForPipelines())
            {
                scene.framePasses->AddFramePasses(context, mDesc.shaderRoot);
            }
        }
        {
            AIR_PROFILE_SCOPE("FrameRunner.AddPasses");
            bool outputReady = !upscaling;
            for (Entry& e : mFeatures)
            {
                if (!outputReady && e.feature->GetStage() == FeatureStage::Post)
                {
                    AddFallbackUpscale(context);
                    outputReady = true;
                }
                AIR_PROFILE_SCOPE(e.name);
                e.feature->AddPasses(context);
            }
            if (!outputReady)
            {
                AddFallbackUpscale(context);
            }
            if (extraPasses)
            {
                extraPasses(context);
            }
        }
        if (mFrameIndex == 0)
        {
            // The passes wait for their pipelines anyway; all of them before the graph takes its memory, because a ray
            // tracing kernel that the driver creates after it traces about 1 % slower (docs/architecture.md §9.1).
            mDevice.WaitForPipelines();
        }
        graph.Execute();

        result.graphStats = graph.GetStats();
        result.uploads = mUploads->GetStats();
        if (mTransientPool)
        {
            result.transientPool = mTransientPool->GetStats();
        }
        if (mDesc.profile)
        {
            result.passCpu = graph.GetPassTimings();
        }
        if (mDesc.captureGraph || std::exchange(mGraphDumpRequested, false))
        {
            result.graphText = graph.DumpText();
            result.graphviz = graph.DumpGraphviz();
        }
        if (capture)
        {
            capture->graph = graph.DumpJson();
        }
    }
    for (std::string& line : mDevice.TakeCapturedCommands())
    {
        if (line.find("VALIDATION") != std::string::npos)
        {
            result.validationErrors.push_back(line);
        }
        if (capture)
        {
            capture->commands.push_back(line);
        }
        if (mDesc.captureCommands)
        {
            result.commands.push_back(std::move(line));
        }
    }
    if (capture)
    {
        capture->deviceFrame = mDevice.GetFrameIndex();
        capture->resources = mDevice.GetResourceList();
        capture->memory = mDevice.GetMemoryStats();
        result.capture = std::move(capture);
    }
    // The memory kept for reuse follows the budget by itself (docs/architecture.md §4.5): the device's
    // allocator in EndFrame, the transient pool when the graph ends.
    mDevice.EndFrame();
    ++mFrameIndex;
    result.videoMemory = mDevice.GetVideoMemoryBudget();
    if (mDesc.profile)
    {
        result.gpu = mDevice.GetGpuTimings();
        result.memory = mDevice.GetMemoryStats();
        result.processMemory = GetProcessMemory();
    }

    result.cpuMilliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const memory::Stats processAfter = memory::GetStats();
    const memory::Stats threadAfter = memory::GetThreadStats();
    result.cpuMemory.allocations = processAfter.allocations - processBefore.allocations;
    result.cpuMemory.allocatedBytes = processAfter.allocatedBytes - processBefore.allocatedBytes;
    result.cpuMemory.frameThreadAllocations = threadAfter.allocations - threadBefore.allocations;
    result.cpuMemory.frameThreadBytes = threadAfter.allocatedBytes - threadBefore.allocatedBytes;
    result.cpuMemory.liveBytes = processAfter.LiveBytes();
    result.cpuMemory.liveAllocations = processAfter.LiveAllocations();
    return result;
}

void FrameRunner::AddFallbackUpscale(FrameContext& context)
{
    if (context.outputWritten)
    {
        return; // an Upscale feature reconstructed the output
    }
    const rdg::TextureRef source = context.sceneColor;
    const rdg::TextureRef destination = context.output;
    gpu::UpscaleConstants constants{};
    constants.sourceWidth = context.renderWidth;
    constants.sourceHeight = context.renderHeight;
    constants.destinationWidth = context.width;
    constants.destinationHeight = context.height;
    const rhi::PipelineHandle pipeline = mUpscalePipeline;
    context.graph.AddPass(
        "FrameRunner.Upscale", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(source, rhi::Access::SRVCompute);
            b.Write(destination, rhi::Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx) mutable
        {
            constants.source = ctx.SRV(source);
            constants.destination = ctx.UAV(destination);
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&constants, sizeof(constants));
            ctx.cmd.Dispatch((constants.destinationWidth + 7) / 8, (constants.destinationHeight + 7) / 8, 1);
        });
    context.outputWritten = true;
}

json::Value FrameRunner::DescribeFeatures() const
{
    json::Value out = json::Value::MakeArray();
    for (const Entry& e : mFeatures)
    {
        json::Value item = json::Value::MakeObject();
        item["name"] = e.name;
        item["parameters"] = e.feature->Parameters().ToJson();
        item["status"] = e.feature->GetStatus();
        out.Push(std::move(item));
    }
    return out;
}

} // namespace air::renderer
