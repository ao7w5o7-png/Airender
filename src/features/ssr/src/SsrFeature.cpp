// Screen-space reflections (docs/architecture.md §8.24): the first surface's specular indirect light where a GI that
// adds the indirect light at the first surface leaves its specular lobe to another feature. It consumes
// slots::kExternalSpecular: probe_gi then adds the diffuse lobe alone and publishes its irradiance
// (slots::kIndirectIrradiance), which stands in for the light where the rays find nothing on screen. Run it after the
// GI and before the denoiser or the temporal filter: --features pathtracer,probe_gi,ssr,taa,tonemap (ssr.view=1 shows
// the specular light alone, as probe_gi.view=3 did; pathtracer.debugView=17 is its reference).
//
// Per 2 x 2 pixels a ray drawn from one pixel's GGX lobe (in turn) marches the depth buffer (SsrTrace); every pixel
// reuses the 3 x 3 rays around by its own lobe's density (SsrResolve), keeps a history that follows its surface,
// clipped to its neighbourhood (SsrTemporal), and adds its light times the specular albedo (SsrComposite).

#include "air/core/Log.h"
#include "air/renderer/Camera.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/shader/SceneShared.h"

#include "SsrShared.h"

#include <array>
#include <cmath>
#include <cstring>
#include <optional>

namespace air::ssr
{
namespace
{

using rhi::Access;
namespace slots = renderer::slots;

gpu::SsrCamera ToGpu(const renderer::Camera& camera, float aspect)
{
    gpu::SsrCamera out{};
    out.position = {camera.position, std::tan(camera.verticalFov * 0.5f)};
    out.forward = {camera.Forward(), aspect};
    out.right = {camera.Right(), 0.0f};
    out.up = {camera.Up(), 0.0f};
    return out;
}

class SsrFeature final : public renderer::RenderFeature
{
public:
    SsrFeature()
    {
        mParameters.Add("enabled", &mEnabled, "Screen-space reflections for the specular light a GI leaves out");
        mParameters.Add("view", &mView,
                        "0 lit, 1 the specular light alone (before the specular albedo), 2 the rays' hits", 0u, 2u);
        mParameters.Add("maxRoughness", &mMaxRoughness,
                        "Perceptual roughness up to which rays are traced (rougher: the GI's irradiance / pi)", 0.0f,
                        1.0f);
        mParameters.Add("roughnessFade", &mRoughnessFade, "Roughness over which the rays fade into the fallback", 0.01f,
                        1.0f);
        mParameters.Add("steps", &mSteps, "Depth buffer samples a ray takes", 4u, 256u);
        mParameters.Add("thickness", &mThickness,
                        "How far behind a surface (relative to its view depth) a ray still hits it", 0.001f, 1.0f);
        mParameters.Add("reach", &mReach, "Fraction of the image's width a ray may cross", 0.05f, 2.0f);
        mParameters.Add("blend", &mBlend, "Weight of a frame in the history", 0.02f, 1.0f);
    }

    ~SsrFeature() override
    {
        if (mDevice)
        {
            mDevice->WaitIdle();
            for (rhi::TextureHandle& t : mHistory)
            {
                if (t.IsValid())
                {
                    mDevice->DestroyTexture(t);
                }
            }
            for (renderer::LazyComputePipeline* p : {&mTrace, &mResolve, &mTemporal, &mComposite})
            {
                p->Destroy(*mDevice);
            }
        }
    }

    bool Initialize(const renderer::FeatureInitContext& context) override
    {
        mDevice = &context.device;
        mWidth = context.renderWidth;
        mHeight = context.renderHeight;
        const u32 bytes = sizeof(gpu::SsrConstants);
        mTrace.Load(context.device, context.shaderDir, "SsrTrace.cs", "Ssr.Trace", bytes);
        mResolve.Load(context.device, context.shaderDir, "SsrResolve.cs", "Ssr.Resolve", bytes);
        mTemporal.Load(context.device, context.shaderDir, "SsrTemporal.cs", "Ssr.Temporal", bytes);
        mComposite.Load(context.device, context.shaderDir, "SsrComposite.cs", "Ssr.Composite", bytes);
        for (renderer::LazyComputePipeline* p : {&mTrace, &mResolve, &mTemporal, &mComposite})
        {
            if (!p->IsAvailable())
            {
                AIR_LOG(Error, "SSR", "a shader of ssr is missing from {}", context.shaderDir.string());
                return false;
            }
        }
        for (u32 i = 0; i < 2; ++i)
        {
            mHistory[i] = context.device.CreateTexture(
                {.format = rhi::Format::RGBA16_FLOAT,
                 .width = mWidth,
                 .height = mHeight,
                 .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                 .debugName = i == 0 ? "Ssr.History[0]" : "Ssr.History[1]"});
        }
        return true;
    }

    renderer::FeatureStage GetStage() const override { return renderer::FeatureStage::Scene; }

    std::vector<std::string_view> ConsumedSlots() const override
    {
        if (!mEnabled)
        {
            return {};
        }
        return {slots::kExternalSpecular, slots::kNormalRoughness, slots::kViewDepth,
                slots::kMotionVectors,    slots::kSpecularAlbedo,  slots::kEmission};
    }

    json::Value GetStatus() const override
    {
        json::Value status = json::Value::MakeObject();
        status["active"] = mActive;
        status["fallback"] = mFallback;
        return status;
    }

    void AddPasses(renderer::FrameContext& context) override
    {
        mActive = false;
        const renderer::Blackboard& bb = context.blackboard;
        const auto depth = bb.FindTexture(slots::kViewDepth);
        const auto normal = bb.FindTexture(slots::kNormalRoughness);
        const auto motion = bb.FindTexture(slots::kMotionVectors);
        const auto specular = bb.FindTexture(slots::kSpecularAlbedo);
        // Only where a GI left the specular light to this feature (else the frame has it already).
        if (!mEnabled || !depth || !normal || !motion || !specular || bb.GetValue(slots::kExternalSpecular) == 0.0 ||
            bb.GetValue(slots::kOutputIsDisplay) != 0.0)
        {
            mHistoryValid = false;
            return;
        }
        mActive = true;
        rdg::RenderGraph& graph = context.graph;
        const auto emission = bb.FindTexture(slots::kEmission);
        const auto irradiance = bb.FindTexture(slots::kIndirectIrradiance);
        const auto transmittance = bb.FindTexture(slots::kSurfaceTransmittance);
        const auto specularSignal = bb.FindTexture(slots::kSpecularSignal);
        mFallback = irradiance.has_value();

        const float aspect = float(mWidth) / float(mHeight);
        gpu::SsrFrame frame{};
        frame.camera = ToGpu(context.camera, aspect);
        if (mPreviousCamera) // where it is now: the render origin may have moved (docs/architecture.md §8.29)
        {
            renderer::FollowOrigin(*mPreviousCamera, mPreviousOrigin, context.scene.origin);
        }
        mPreviousOrigin = context.scene.origin;
        frame.previousCamera = ToGpu(mPreviousCamera.value_or(context.camera), aspect);
        mPreviousCamera = context.camera;
        frame.jitter = {float(bb.GetValue(slots::kJitterX)), float(bb.GetValue(slots::kJitterY))};
        frame.width = mWidth;
        frame.height = mHeight;
        frame.frameIndex = mFrameIndex++;
        frame.exposure = float(bb.GetValue(slots::kExposure, renderer::ExposureScale(context.camera.ev100)));
        frame.maxRoughness = mMaxRoughness;
        frame.roughnessFade = mRoughnessFade;
        frame.thickness = mThickness;
        frame.steps = mSteps;
        frame.reach = mReach;
        frame.irradianceScale = float(bb.GetValue(slots::kIndirectIrradianceScale, 1.0));
        frame.historyBlend = mBlend;
        frame.view = mView;
        const bool history = mHistoryValid && bb.GetValue(slots::kHistoryReset) == 0.0;
        frame.history = history ? 1u : 0u;
        const rdg::UploadAllocator::Allocation frameData = graph.AllocateUpload(sizeof(frame), 16);
        std::memcpy(frameData.cpu, &frame, sizeof(frame));

        gpu::SsrConstants base{};
        base.frameData = frameData.srv;
        base.frameOffset = u32(frameData.offset);
        base.emission = air::gpu::kInvalidIndex;
        base.irradiance = air::gpu::kInvalidIndex;
        base.input0 = base.input1 = base.input2 = base.input3 = air::gpu::kInvalidIndex;
        base.output0 = base.output1 = air::gpu::kInvalidIndex;
        base.specularAlbedo = base.transmittance = base.specularSignal = air::gpu::kInvalidIndex;

        const u32 width = mWidth;
        const u32 height = mHeight;
        const u32 halfWidth = (width + 1) / 2;
        const u32 halfHeight = (height + 1) / 2;
        auto texture = [&](rhi::Format format, u32 w, u32 h, const char* name)
        {
            return graph.CreateTexture({.format = format,
                                        .width = w,
                                        .height = h,
                                        .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                        .debugName = name});
        };
        const rdg::TextureRef rays = texture(rhi::Format::RGBA16_FLOAT, halfWidth, halfHeight, "Ssr.Rays");
        const rdg::TextureRef directions = texture(rhi::Format::R32_UINT, halfWidth, halfHeight, "Ssr.Directions");
        const rdg::TextureRef resolved = texture(rhi::Format::RGBA16_FLOAT, width, height, "Ssr.Resolved");
        const u32 current = mCurrent;
        const rdg::TextureRef historyOut = graph.ImportTexture(mHistory[current], mAccess[current], Access::SRVCompute);
        mAccess[current] = Access::SRVCompute;
        rdg::TextureRef historyIn;
        if (history)
        {
            historyIn = graph.ImportTexture(mHistory[current ^ 1u], mAccess[current ^ 1u], Access::SRVCompute);
            mAccess[current ^ 1u] = Access::SRVCompute;
        }
        mCurrent ^= 1u;
        mHistoryValid = true;

        const rdg::TextureRef depthRef = *depth;
        const rdg::TextureRef normalRef = *normal;
        const rdg::TextureRef motionRef = *motion;
        const rdg::TextureRef specularRef = *specular;
        const rdg::TextureRef emissionRef = emission.value_or(rdg::TextureRef{});
        const rdg::TextureRef irradianceRef = irradiance.value_or(rdg::TextureRef{});
        const rdg::TextureRef transmittanceRef = transmittance.value_or(rdg::TextureRef{});
        const bool signal = specularSignal.has_value() && mView == gpu::kSsrViewLit;
        const rdg::TextureRef signalRef = signal ? *specularSignal : rdg::TextureRef{};
        const rdg::TextureRef sceneColor = context.sceneColor;

        const rhi::PipelineHandle trace = mTrace.Get(*mDevice);
        graph.AddPass(
            "Ssr.Trace", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(depthRef, Access::SRVCompute);
                b.Read(normalRef, Access::SRVCompute);
                b.Read(sceneColor, Access::SRVCompute);
                if (emissionRef.IsValid())
                {
                    b.Read(emissionRef, Access::SRVCompute);
                }
                if (irradianceRef.IsValid())
                {
                    b.Read(irradianceRef, Access::SRVCompute);
                }
                b.Write(rays, Access::UAVCompute);
                b.Write(directions, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                base.depth = ctx.SRV(depthRef);
                base.normalRoughness = ctx.SRV(normalRef);
                base.color = ctx.SRV(sceneColor);
                base.emission = emissionRef.IsValid() ? ctx.SRV(emissionRef) : air::gpu::kInvalidIndex;
                base.irradiance = irradianceRef.IsValid() ? ctx.SRV(irradianceRef) : air::gpu::kInvalidIndex;
                base.output0 = ctx.UAV(rays);
                base.output1 = ctx.UAV(directions);
                ctx.cmd.SetPipeline(trace);
                ctx.cmd.PushConstants(&base, sizeof(base));
                ctx.cmd.Dispatch((halfWidth + 7) / 8, (halfHeight + 7) / 8, 1);
            });

        const rhi::PipelineHandle resolve = mResolve.Get(*mDevice);
        graph.AddPass(
            "Ssr.Resolve", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(depthRef, Access::SRVCompute);
                b.Read(normalRef, Access::SRVCompute);
                b.Read(rays, Access::SRVCompute);
                b.Read(directions, Access::SRVCompute);
                b.Write(resolved, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                base.depth = ctx.SRV(depthRef);
                base.normalRoughness = ctx.SRV(normalRef);
                base.input0 = ctx.SRV(rays);
                base.input1 = ctx.SRV(directions);
                base.output0 = ctx.UAV(resolved);
                ctx.cmd.SetPipeline(resolve);
                ctx.cmd.PushConstants(&base, sizeof(base));
                ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            });

        const rhi::PipelineHandle temporal = mTemporal.Get(*mDevice);
        graph.AddPass(
            "Ssr.Temporal", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(depthRef, Access::SRVCompute);
                b.Read(normalRef, Access::SRVCompute);
                b.Read(motionRef, Access::SRVCompute);
                b.Read(resolved, Access::SRVCompute);
                if (irradianceRef.IsValid())
                {
                    b.Read(irradianceRef, Access::SRVCompute);
                }
                if (historyIn.IsValid())
                {
                    b.Read(historyIn, Access::SRVCompute);
                }
                b.Write(historyOut, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                base.depth = ctx.SRV(depthRef);
                base.normalRoughness = ctx.SRV(normalRef);
                base.motion = ctx.SRV(motionRef);
                base.irradiance = irradianceRef.IsValid() ? ctx.SRV(irradianceRef) : air::gpu::kInvalidIndex;
                base.input0 = ctx.SRV(resolved);
                base.input1 = historyIn.IsValid() ? ctx.SRV(historyIn) : air::gpu::kInvalidIndex;
                base.output0 = ctx.UAV(historyOut);
                ctx.cmd.SetPipeline(temporal);
                ctx.cmd.PushConstants(&base, sizeof(base));
                ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            });

        // Where another feature's view of its light replaced the frame (probe_gi's irradiance) nothing is added to
        // it, unless a view of this feature's own is asked for; its history goes on.
        if (mView == gpu::kSsrViewLit && bb.GetValue(slots::kFrameIsView) != 0.0)
        {
            mLastView = mView;
            return;
        }
        const rhi::PipelineHandle composite = mComposite.Get(*mDevice);
        graph.AddPass(
            "Ssr.Composite", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(depthRef, Access::SRVCompute);
                b.Read(normalRef, Access::SRVCompute);
                b.Read(specularRef, Access::SRVCompute);
                b.Read(historyOut, Access::SRVCompute);
                b.Read(rays, Access::SRVCompute);
                if (irradianceRef.IsValid())
                {
                    b.Read(irradianceRef, Access::SRVCompute);
                }
                if (transmittanceRef.IsValid())
                {
                    b.Read(transmittanceRef, Access::SRVCompute);
                }
                if (signal)
                {
                    b.Write(signalRef, Access::UAVCompute);
                }
                b.Write(sceneColor, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                base.color = ctx.UAV(sceneColor);
                base.depth = ctx.SRV(depthRef);
                base.normalRoughness = ctx.SRV(normalRef);
                base.specularAlbedo = ctx.SRV(specularRef);
                base.irradiance = irradianceRef.IsValid() ? ctx.SRV(irradianceRef) : air::gpu::kInvalidIndex;
                base.transmittance = transmittanceRef.IsValid() ? ctx.SRV(transmittanceRef) : air::gpu::kInvalidIndex;
                base.specularSignal = signal ? ctx.UAV(signalRef) : air::gpu::kInvalidIndex;
                base.input0 = ctx.SRV(historyOut);
                base.input1 = ctx.SRV(rays);
                ctx.cmd.SetPipeline(composite);
                ctx.cmd.PushConstants(&base, sizeof(base));
                ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            });
        if (mView != mLastView)
        {
            // TAA would blend the frame and the view into one another.
            context.blackboard.SetValue(slots::kHistoryReset, 1.0);
            mLastView = mView;
        }
    }

private:
    bool mEnabled = true;
    u32 mView = 0;
    float mMaxRoughness = 0.6f;
    float mRoughnessFade = 0.15f;
    u32 mSteps = 32;
    float mThickness = 0.03f;
    float mReach = 0.5f;
    float mBlend = 0.2f;

    rhi::Device* mDevice = nullptr;
    u32 mWidth = 0;
    u32 mHeight = 0;
    renderer::LazyComputePipeline mTrace;
    renderer::LazyComputePipeline mResolve;
    renderer::LazyComputePipeline mTemporal;
    renderer::LazyComputePipeline mComposite;
    std::array<rhi::TextureHandle, 2> mHistory;
    std::array<Access, 2> mAccess{Access::None, Access::None};
    u32 mCurrent = 0;
    u32 mFrameIndex = 0;
    u32 mLastView = 0;
    std::optional<renderer::Camera> mPreviousCamera;
    renderer::WorldPosition mPreviousOrigin;
    bool mHistoryValid = false;
    bool mActive = false;
    bool mFallback = false;
};

} // namespace
} // namespace air::ssr

namespace air::features
{

void Register_ssr(renderer::FeatureRegistry& registry)
{
    registry.Register({"ssr", "Screen-space reflections: the specular indirect light a GI leaves out (probe_gi)",
                       [] { return std::make_unique<ssr::SsrFeature>(); }});
}

} // namespace air::features
