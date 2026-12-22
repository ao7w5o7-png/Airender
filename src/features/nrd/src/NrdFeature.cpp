// NVIDIA Real-time Denoisers (NRD, docs/architecture.md §8.14) as the path tracer's default denoiser
// in real time. A Scene stage feature after the path tracer, at the render resolution:
//   NRD.Prepare    the path tracer's signals (renderer::slots::kDiffuseSignal, kSpecularSignal: the
//                  light the first surface reflects per lobe) divided by the albedos, and its guides,
//                  in NRD's encodings (Prepare.hlsl, with NRD.hlsli)
//   NRD.Denoise    NRD's own dispatches (RELAX or REBLUR, diffuse and specular), recorded here with
//                  D3D12 into the RHI's command list: a root signature and pipeline per NRD pipeline,
//                  a shader-visible descriptor heap and an upload buffer for its constants, both rings
//                  over the frames in flight. NRD's textures are the engine's: its permanent pool (its
//                  history) the device's textures, its transient pool transients of the frame's graph,
//                  which share memory with the frame's other transients
//   NRD.Composite  the frame with the denoised light in place of the noisy (Composite.hlsl)
// It steps aside when a feature that denoises the whole frame runs (one that consumes
// slots::kColorBeforeTransparency, DLSS Ray Reconstruction).
//
// D3D12 only: Initialize() refuses elsewhere.

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/shader/SceneShared.h"

#include "NrdShared.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <NRD.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <vector>

namespace air::nrdf
{
namespace
{

using Microsoft::WRL::ComPtr;
using rhi::Access;
namespace slots = renderer::slots;

constexpr nrd::Identifier kIdentifier = 1;
// The path tracer writes 65504 for the sky's view depth; surfaces are nearer.
constexpr float kDenoisingRange = 60000.0f;
constexpr u32 kMaxDispatches = 64; // per frame
constexpr float kNear = 0.01f;
constexpr float kFar = 10000.0f;

// Row-major matrices for row vectors (v * M), left-handed view space (x right, y up, z forward along
// the view depth the path tracer writes), D3D clip space: the same memory as NRD's column-major
// matrices for column vectors.
using Matrix = std::array<float, 16>;

void ViewMatrices(const renderer::Camera& camera, float aspect, Matrix& worldToView, Matrix& viewToClip)
{
    const renderer::float3 r = camera.Right();
    const renderer::float3 u = camera.Up();
    const renderer::float3 f = camera.Forward();
    const renderer::float3 p = camera.position;
    // clang-format off
    worldToView = {r.x, u.x, f.x, 0.0f,
                   r.y, u.y, f.y, 0.0f,
                   r.z, u.z, f.z, 0.0f,
                   -hlsl::dot(r, p), -hlsl::dot(u, p), -hlsl::dot(f, p), 1.0f};
    const float ys = 1.0f / std::tan(camera.verticalFov * 0.5f);
    const float xs = ys / aspect;
    const float zs = kFar / (kFar - kNear);
    viewToClip = {xs,   0.0f, 0.0f,        0.0f,
                  0.0f, ys,   0.0f,        0.0f,
                  0.0f, 0.0f, zs,          1.0f,
                  0.0f, 0.0f, -kNear * zs, 0.0f};
    // clang-format on
}

// The engine's format of an NRD pool texture: the formats NRD's denoisers ask for (Unknown: not one of
// the RHI's formats, the instance is refused).
rhi::Format ToRhiFormat(nrd::Format format)
{
    switch (format)
    {
    case nrd::Format::R8_UNORM: return rhi::Format::R8_UNORM;
    case nrd::Format::R8_UINT: return rhi::Format::R8_UINT;
    case nrd::Format::RG8_UNORM: return rhi::Format::RG8_UNORM;
    case nrd::Format::RGBA8_UNORM: return rhi::Format::RGBA8_UNORM;
    case nrd::Format::R16_UINT: return rhi::Format::R16_UINT; // REBLUR's
    case nrd::Format::R16_SFLOAT: return rhi::Format::R16_FLOAT;
    case nrd::Format::RG16_SFLOAT: return rhi::Format::RG16_FLOAT;
    case nrd::Format::RGBA16_SFLOAT: return rhi::Format::RGBA16_FLOAT;
    case nrd::Format::R32_UINT: return rhi::Format::R32_UINT;
    case nrd::Format::RG32_UINT: return rhi::Format::RG32_UINT;
    case nrd::Format::RGBA32_UINT: return rhi::Format::RGBA32_UINT;
    case nrd::Format::R32_SFLOAT: return rhi::Format::R32_FLOAT;
    case nrd::Format::RG32_SFLOAT: return rhi::Format::RG32_FLOAT;
    case nrd::Format::RGBA32_SFLOAT: return rhi::Format::RGBA32_FLOAT;
    case nrd::Format::R10_G10_B10_A2_UNORM: return rhi::Format::R10G10B10A2_UNORM;
    case nrd::Format::R11_G11_B10_UFLOAT: return rhi::Format::R11G11B10_FLOAT;
    default: return rhi::Format::Unknown;
    }
}
u32 AlignUp(u32 value, u32 alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

// The textures of one dispatch the RHI's render graph owns, in the states it declared for the pass.
struct Inputs
{
    static constexpr u32 kMaxTransient = 32;
    rdg::TextureRef motion, normalRoughness, viewDepth, diffuse, specular, outDiffuse, outSpecular;
    // NRD's transient pool: transients of this frame's graph, which share memory with the frame's other
    // transients (the path tracer's reservoirs, which are dead by then).
    std::array<rdg::TextureRef, kMaxTransient> transient{};
    u32 transientCount = 0;
};

class NrdFeature final : public renderer::RenderFeature
{
public:
    NrdFeature()
    {
        mParameters.Add("enabled", &mEnabled, "Denoise the path tracer's frame (in real time: accumulate=false)");
        mParameters.Add("denoiser", &mDenoiser, "0 RELAX, 1 REBLUR (diffuse and specular)", 0, 1);
        mParameters.Add("view", &mView, "0 the frame, 1 the global illumination alone (the indirect light, denoised)",
                        0, 1);
        mParameters.Group("Filter");
        mParameters.Add(
            "historyFrames", &mHistoryFrames,
            "Frames NRD accumulates at most (30: half a second; up to twice as many where the signals carry "
            "fewer samples a pixel, slots::kSignalSampleRate)",
            1, kMaxHistoryFrames);
        mParameters.Add("antiFirefly", &mAntiFirefly,
                        "NRD's firefly suppression (clamps bright samples: 4% of the sphere field's light)");
        mParameters.Add("fastHistorySigma", &mFastHistorySigma,
                        "RELAX: deviations of the fast history its slow history is clamped to (1 to 3)", 1.0f, 3.0f);
        mParameters.Add("phiLuminance", &mPhiLuminance, "RELAX: the diffuse a-trous luminance edge stopping", 0.0f,
                        10.0f);
        mParameters.Add("prepassBlur", &mPrepassBlur, "RELAX: the diffuse pre-pass blur radius, pixels", 0.0f, 60.0f);
        mParameters.Add("antilag", &mAntilag,
                        "RELAX: its anti-lag (history reset and acceleration where the input departs)", 0.0f, 1.0f);
    }

    ~NrdFeature() override
    {
        if (mDevice)
        {
            mDevice->WaitIdle();
            mPrepare.Destroy(*mDevice);
            mComposite.Destroy(*mDevice);
        }
        DestroyInstance();
    }

    bool Initialize(const renderer::FeatureInitContext& context) override
    {
        if (context.device.GetBackend() != rhi::Backend::D3D12)
        {
            AIR_LOG(Warning, "NRD", "the nrd feature needs the D3D12 backend (got {})",
                    rhi::ToString(context.device.GetBackend()));
            return false;
        }
        mDevice = &context.device;
        mD3d = static_cast<ID3D12Device*>(context.device.GetNativeObject(rhi::NativeObject::Device));
        mWidth = context.renderWidth;
        mHeight = context.renderHeight;
        mSlots = context.device.GetFramesInFlight() + 1;
        mPrepare.Load(context.device, context.shaderDir, "Prepare.cs", "NRD.Prepare", sizeof(gpu::NrdPrepareConstants));
        mComposite.Load(context.device, context.shaderDir, "Composite.cs", "NRD.Composite",
                        sizeof(gpu::NrdCompositeConstants));
        if (!mPrepare.IsAvailable() || !mComposite.IsAvailable())
        {
            AIR_LOG(Error, "NRD", "its shaders are missing from {}", context.shaderDir.string());
            return false;
        }
        return CreateInstance(mDenoiser);
    }

    renderer::FeatureStage GetStage() const override { return renderer::FeatureStage::Scene; }

    std::vector<std::string_view> ConsumedSlots() const override
    {
        if (!mEnabled)
        {
            return {};
        }
        return {slots::kDiffuseAlbedo, slots::kSpecularAlbedo, slots::kNormalRoughness,
                slots::kViewDepth,     slots::kMotionVectors,  slots::kMotionDepth,
                slots::kDiffuseSignal, slots::kSpecularSignal, slots::kSurfaceTransmittance};
    }

    json::Value GetStatus() const override
    {
        json::Value status = json::Value::MakeObject();
        status["denoised"] = mDenoised;
        status["denoiser"] = mInstanceKind == gpu::kNrdReblur  ? "REBLUR"
                             : mInstanceKind == gpu::kNrdRelax ? "RELAX"
                                                               : "none (its instance failed)";
        status["historyFrames"] = double(mUsedHistoryFrames);
        return status;
    }

    void AddPasses(renderer::FrameContext& context) override
    {
        mDenoised = false;
        if (!mEnabled || !mInstance || context.blackboard.GetValue(slots::kOutputIsDisplay) != 0.0)
        {
            return;
        }
        if (context.Consumes(slots::kColorBeforeTransparency))
        {
            if (!std::exchange(mWarnedOtherDenoiser, true))
            {
                AIR_LOG(Info, "NRD", "another feature denoises the whole frame: NRD steps aside");
            }
            return;
        }
        const auto diffuseSignal = context.blackboard.FindTexture(slots::kDiffuseSignal);
        const auto specularSignal = context.blackboard.FindTexture(slots::kSpecularSignal);
        const auto diffuseAlbedo = context.blackboard.FindTexture(slots::kDiffuseAlbedo);
        const auto specularAlbedo = context.blackboard.FindTexture(slots::kSpecularAlbedo);
        const auto normalRoughness = context.blackboard.FindTexture(slots::kNormalRoughness);
        const auto viewDepth = context.blackboard.FindTexture(slots::kViewDepth);
        const auto motion = context.blackboard.FindTexture(slots::kMotionVectors);
        if (!diffuseSignal || !specularSignal || !diffuseAlbedo || !specularAlbedo || !normalRoughness || !viewDepth ||
            !motion)
        {
            return; // nothing to denoise this frame (accumulating, or a debug view)
        }
        const auto surfaceTransmittance = context.blackboard.FindTexture(slots::kSurfaceTransmittance);
        // A denoiser whose instance failed is not tried again every frame (until another is chosen).
        if (mDenoiser != mInstanceKind && (mDenoiser == mFailedKind || !CreateInstance(mDenoiser)))
        {
            return;
        }
        mDenoised = true;

        rdg::RenderGraph& graph = context.graph;
        auto make = [&](rhi::Format format, const char* name)
        {
            return graph.CreateTexture({.format = format,
                                        .width = mWidth,
                                        .height = mHeight,
                                        .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                        .debugName = name});
        };
        Inputs in;
        in.motion = *motion;
        in.viewDepth = *viewDepth;
        in.normalRoughness = make(rhi::Format::R10G10B10A2_UNORM, "NRD.NormalRoughness");
        in.diffuse = make(rhi::Format::RGBA16_FLOAT, "NRD.InDiffuse");
        in.specular = make(rhi::Format::RGBA16_FLOAT, "NRD.InSpecular");
        in.outDiffuse = make(rhi::Format::RGBA16_FLOAT, "NRD.OutDiffuse");
        in.outSpecular = make(rhi::Format::RGBA16_FLOAT, "NRD.OutSpecular");
        in.transientCount = u32(mTransientDescs.size());
        for (u32 i = 0; i < in.transientCount; ++i)
        {
            in.transient[i] = graph.CreateTexture(mTransientDescs[i]);
        }
        const u32 groupsX = (mWidth + 7) / 8;
        const u32 groupsY = (mHeight + 7) / 8;
        const nrd::ReblurHitDistanceParameters hitDistance;

        {
            gpu::NrdPrepareConstants c{};
            c.width = mWidth;
            c.height = mHeight;
            c.denoiser = mInstanceKind;
            c.hitDistanceA = hitDistance.A;
            c.hitDistanceB = hitDistance.B;
            c.hitDistanceC = hitDistance.C;
            c.denoisingRange = kDenoisingRange;
            const rhi::PipelineHandle pipeline = mPrepare.Get(*mDevice);
            const rdg::TextureRef signals[] = {*diffuseSignal,  *specularSignal,  *diffuseAlbedo,
                                               *specularAlbedo, *normalRoughness, *viewDepth};
            graph.AddPass(
                "NRD.Prepare", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    for (rdg::TextureRef t : signals)
                    {
                        b.Read(t, Access::SRVCompute);
                    }
                    for (rdg::TextureRef t : {in.diffuse, in.specular, in.normalRoughness})
                    {
                        b.Write(t, Access::UAVCompute);
                    }
                },
                [=](rdg::PassContext& ctx) mutable
                {
                    c.diffuseSignal = ctx.SRV(signals[0]);
                    c.specularSignal = ctx.SRV(signals[1]);
                    c.diffuseAlbedo = ctx.SRV(signals[2]);
                    c.specularAlbedo = ctx.SRV(signals[3]);
                    c.normalRoughness = ctx.SRV(signals[4]);
                    c.viewDepth = ctx.SRV(signals[5]);
                    c.inDiffuse = ctx.UAV(in.diffuse);
                    c.inSpecular = ctx.UAV(in.specular);
                    c.inNormalRoughness = ctx.UAV(in.normalRoughness);
                    ctx.cmd.SetPipeline(pipeline);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch(groupsX, groupsY, 1);
                });
        }

        // This frame's settings, taken now (the denoise pass records later, maybe on another thread).
        nrd::CommonSettings common{};
        Matrix worldToView{};
        Matrix viewToClip{};
        ViewMatrices(context.camera, float(mWidth) / float(mHeight), worldToView, viewToClip);
        // Last frame's view where it is now: the render origin may have moved (docs/architecture.md §8.29), its
        // positions adding the old origin less the new one (the translation row: -dot(axis, position)).
        const renderer::float3 moved = (mPreviousOrigin - context.scene.origin).ToFloat();
        mPreviousOrigin = context.scene.origin;
        for (int j = 0; j < 3; ++j)
        {
            mPreviousWorldToView[12 + j] -= mPreviousWorldToView[j] * moved.x + mPreviousWorldToView[4 + j] * moved.y +
                                            mPreviousWorldToView[8 + j] * moved.z;
        }
        const bool reset = mFirstFrame || context.blackboard.GetValue(slots::kHistoryReset) != 0.0;
        mFirstFrame = false;
        if (reset)
        {
            mPreviousWorldToView = worldToView;
            mPreviousViewToClip = viewToClip;
        }
        std::memcpy(common.viewToClipMatrix, viewToClip.data(), sizeof(viewToClip));
        std::memcpy(common.viewToClipMatrixPrev, mPreviousViewToClip.data(), sizeof(viewToClip));
        std::memcpy(common.worldToViewMatrix, worldToView.data(), sizeof(worldToView));
        std::memcpy(common.worldToViewMatrixPrev, mPreviousWorldToView.data(), sizeof(worldToView));
        mPreviousWorldToView = worldToView;
        mPreviousViewToClip = viewToClip;
        // The path tracer's motion: previous minus current position in pixels.
        common.motionVectorScale[0] = 1.0f / float(mWidth);
        common.motionVectorScale[1] = 1.0f / float(mHeight);
        // With XY alone, NRD infers a static object when restoring view depth, even on a tracked hull.
        common.motionVectorScale[2] = context.blackboard.GetValue(slots::kMotionDepth) != 0.0 ? 1.0f : 0.0f;
        // It samples pixel + 0.5 + jitter.
        const float jitter[2] = {float(context.blackboard.GetValue(slots::kJitterX)),
                                 float(context.blackboard.GetValue(slots::kJitterY))};
        common.cameraJitter[0] = jitter[0];
        common.cameraJitter[1] = jitter[1];
        common.cameraJitterPrev[0] = reset ? jitter[0] : mPreviousJitter[0];
        common.cameraJitterPrev[1] = reset ? jitter[1] : mPreviousJitter[1];
        mPreviousJitter[0] = jitter[0];
        mPreviousJitter[1] = jitter[1];
        common.resourceSize[0] = common.resourceSizePrev[0] = common.rectSize[0] = common.rectSizePrev[0] = u16(mWidth);
        common.resourceSize[1] = common.resourceSizePrev[1] = common.rectSize[1] = common.rectSizePrev[1] =
            u16(mHeight);
        common.denoisingRange = kDenoisingRange;
        common.frameIndex = mFrameIndex++;
        common.accumulationMode = reset ? nrd::AccumulationMode::RESTART : nrd::AccumulationMode::CONTINUE;
        // Fewer new samples a pixel (the hybrid's GI at half the resolution: a ray per 2 x 2 pixels) are accumulated
        // longer, by 1 / sqrt of their rate, at most twice: through RELAX, sponza's flickering pixels were 4.6% at 30
        // frames and 2.9% at 60 (2.8% with a ray a pixel at 30), the frames of a moving camera as far from a still
        // one's as with a ray a pixel.
        const double sampleRate = std::clamp(context.blackboard.GetValue(slots::kSignalSampleRate, 1.0), 0.25, 1.0);
        const u32 historyFrames =
            std::min(u32(std::lround(double(mHistoryFrames) / std::sqrt(sampleRate))), kMaxHistoryFrames);
        mUsedHistoryFrames = historyFrames;
        nrd::RelaxSettings relax;
        relax.diffuseMaxAccumulatedFrameNum = historyFrames;
        relax.specularMaxAccumulatedFrameNum = historyFrames;
        relax.diffuseMaxFastAccumulatedFrameNum = std::max(historyFrames / 5, 1u);
        relax.specularMaxFastAccumulatedFrameNum = std::max(historyFrames / 5, 1u);
        relax.enableAntiFirefly = mAntiFirefly;
        relax.fastHistoryClampingSigmaScale = mFastHistorySigma;
        relax.diffusePhiLuminance = mPhiLuminance;
        relax.diffusePrepassBlurRadius = mPrepassBlur;
        relax.antilagSettings.accelerationAmount *= mAntilag;
        relax.antilagSettings.resetAmount *= mAntilag;
        nrd::ReblurSettings reblur;
        reblur.maxAccumulatedFrameNum = historyFrames;
        reblur.maxFastAccumulatedFrameNum = std::max(historyFrames / 5, 1u);
        reblur.enableAntiFirefly = mAntiFirefly;
        reblur.hitDistanceParameters = hitDistance;

        // Keep the material boundary from Prepare in both spatial taps and history.
        // NRD compares max(id, minimum), with the default minimum merging all IDs.
        relax.minMaterialForDiffuse = relax.minMaterialForSpecular = 0.0f;
        reblur.minMaterialForDiffuse = reblur.minMaterialForSpecular = 0.0f;

        graph.AddPass(
            "NRD.Denoise", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                for (rdg::TextureRef t : {in.motion, in.viewDepth, in.normalRoughness, in.diffuse, in.specular})
                {
                    b.Read(t, Access::SRVCompute);
                }
                b.Write(in.outDiffuse, Access::UAVCompute);
                b.Write(in.outSpecular, Access::UAVCompute);
                for (u32 i = 0; i < in.transientCount; ++i)
                {
                    b.Write(in.transient[i], Access::UAVCompute); // NRD's scratch: written before it is read
                }
            },
            [this, in, common, relax, reblur](rdg::PassContext& ctx)
            {
                const void* settings = mInstanceKind == gpu::kNrdReblur ? static_cast<const void*>(&reblur) : &relax;
                Denoise(ctx, in, common, settings);
            });

        {
            gpu::NrdCompositeConstants c{};
            c.width = mWidth;
            c.height = mHeight;
            c.denoiser = mInstanceKind;
            c.denoisingRange = kDenoisingRange;
            // The producer's view of one signal (the path tracer's GI lobe views) wins over this feature's own.
            const double signalView = context.blackboard.GetValue(slots::kSignalView);
            c.view = signalView == 1.0 ? 2u : signalView == 2.0 ? 3u : mView;
            c.surfaceTransmittance = air::gpu::kInvalidIndex;
            const rhi::PipelineHandle pipeline = mComposite.Get(*mDevice);
            const rdg::TextureRef reads[] = {
                *diffuseSignal, *specularSignal,
                *diffuseAlbedo, *specularAlbedo,
                *viewDepth,     in.outDiffuse,
                in.outSpecular, surfaceTransmittance ? *surfaceTransmittance : rdg::TextureRef{}};
            const rdg::TextureRef color = context.sceneColor;
            graph.AddPass(
                "NRD.Composite", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    for (rdg::TextureRef t : reads)
                    {
                        if (t.IsValid())
                        {
                            b.Read(t, Access::SRVCompute);
                        }
                    }
                    b.Write(color, Access::UAVCompute);
                },
                [=](rdg::PassContext& ctx) mutable
                {
                    c.diffuseSignal = ctx.SRV(reads[0]);
                    c.specularSignal = ctx.SRV(reads[1]);
                    c.diffuseAlbedo = ctx.SRV(reads[2]);
                    c.specularAlbedo = ctx.SRV(reads[3]);
                    c.viewDepth = ctx.SRV(reads[4]);
                    c.outDiffuse = ctx.SRV(reads[5]);
                    c.outSpecular = ctx.SRV(reads[6]);
                    if (reads[7].IsValid())
                    {
                        c.surfaceTransmittance = ctx.SRV(reads[7]);
                    }
                    c.color = ctx.UAV(color);
                    ctx.cmd.SetPipeline(pipeline);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch(groupsX, groupsY, 1);
                });
        }
    }

private:
    struct Pipeline
    {
        ComPtr<ID3D12RootSignature> rootSignature;
        ComPtr<ID3D12PipelineState> state;
        bool table = false; // has a descriptor table (root parameter 1)
    };

    // A texture of NRD's permanent pool (its history): an RHI texture placed by the device's allocator,
    // whose state NRD's dispatches change and this feature tracks.
    struct PoolTexture
    {
        rhi::TextureHandle texture;
        ID3D12Resource* resource = nullptr; // the texture's
        D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    };

    // NRD's instance for one denoiser kind, its pipelines, textures, descriptor heap and constant ring.
    bool CreateInstance(u32 kind)
    {
        if (mInstance)
        {
            mDevice->WaitIdle(); // the GPU may still read what is released
        }
        DestroyInstance();
        mInstanceKind = ~0u;
        const nrd::DenoiserDesc denoiser{kIdentifier, kind == gpu::kNrdReblur ? nrd::Denoiser::REBLUR_DIFFUSE_SPECULAR
                                                                              : nrd::Denoiser::RELAX_DIFFUSE_SPECULAR};
        nrd::InstanceCreationDesc creation{};
        creation.denoisers = &denoiser;
        creation.denoisersNum = 1;
        if (nrd::CreateInstance(creation, mInstance) != nrd::Result::SUCCESS)
        {
            AIR_LOG(Error, "NRD", "CreateInstance failed");
            mInstance = nullptr;
            mFailedKind = kind;
            return false;
        }
        // Only a whole instance is used: one that failed half way (a pipeline, a texture) is released, and the
        // frames go undenoised rather than dispatch into what is missing.
        if (!CreateResources(denoiser.denoiser))
        {
            DestroyInstance();
            mFailedKind = kind;
            return false;
        }
        mInstanceKind = kind;
        mFailedKind = ~0u;
        mFirstFrame = true;
        return true;
    }

    // The instance's pipelines, textures, descriptors and constants.
    bool CreateResources(nrd::Denoiser denoiser)
    {
        const nrd::InstanceDesc& desc = *nrd::GetInstanceDesc(*mInstance);

        // Static samplers in the constant buffer's space.
        std::vector<D3D12_STATIC_SAMPLER_DESC> samplers(desc.samplersNum);
        for (u32 i = 0; i < desc.samplersNum; ++i)
        {
            D3D12_STATIC_SAMPLER_DESC& s = samplers[i];
            s = {};
            s.Filter = desc.samplers[i] == nrd::Sampler::LINEAR_CLAMP ? D3D12_FILTER_MIN_MAG_MIP_LINEAR
                                                                      : D3D12_FILTER_MIN_MAG_MIP_POINT;
            s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            s.MaxLOD = D3D12_FLOAT32_MAX;
            s.ShaderRegister = desc.samplersBaseRegisterIndex + i;
            s.RegisterSpace = desc.constantBufferAndSamplersSpaceIndex;
            s.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }
        u32 maxDescriptors = 0;
        for (u32 p = 0; p < desc.pipelinesNum; ++p)
        {
            const nrd::PipelineDesc& pipeline = desc.pipelines[p];
            // Root parameter 0: the constants (a root CBV), 1: the textures in NRD's range order, read-only
            // then read-write, each range from the resources' base register.
            std::vector<D3D12_DESCRIPTOR_RANGE> ranges;
            u32 offset = 0;
            for (u32 r = 0; r < pipeline.resourceRangesNum; ++r)
            {
                const nrd::ResourceRangeDesc& range = pipeline.resourceRanges[r];
                D3D12_DESCRIPTOR_RANGE d{};
                d.RangeType = range.descriptorType == nrd::DescriptorType::TEXTURE ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                                                                                   : D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
                d.NumDescriptors = range.descriptorsNum;
                d.BaseShaderRegister = desc.resourcesBaseRegisterIndex;
                d.RegisterSpace = desc.resourcesSpaceIndex;
                d.OffsetInDescriptorsFromTableStart = offset;
                offset += range.descriptorsNum;
                ranges.push_back(d);
            }
            maxDescriptors = std::max(maxDescriptors, offset);
            D3D12_ROOT_PARAMETER parameters[2] = {};
            parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
            parameters[0].Descriptor.ShaderRegister = desc.constantBufferRegisterIndex;
            parameters[0].Descriptor.RegisterSpace = desc.constantBufferAndSamplersSpaceIndex;
            parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            parameters[1].DescriptorTable.NumDescriptorRanges = u32(ranges.size());
            parameters[1].DescriptorTable.pDescriptorRanges = ranges.data();
            parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC rootDesc{};
            rootDesc.NumParameters = ranges.empty() ? 1u : 2u;
            rootDesc.pParameters = parameters;
            rootDesc.NumStaticSamplers = u32(samplers.size());
            rootDesc.pStaticSamplers = samplers.data();
            ComPtr<ID3DBlob> blob;
            ComPtr<ID3DBlob> errors;
            Pipeline out;
            out.table = !ranges.empty();
            if (FAILED(D3D12SerializeRootSignature(&rootDesc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)) ||
                FAILED(mD3d->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                 IID_PPV_ARGS(&out.rootSignature))))
            {
                AIR_LOG(Error, "NRD", "root signature of pipeline {} ({}) failed: {}", p, pipeline.shaderIdentifier,
                        errors ? static_cast<const char*>(errors->GetBufferPointer()) : "");
                return false;
            }
            D3D12_COMPUTE_PIPELINE_STATE_DESC state{};
            state.pRootSignature = out.rootSignature.Get();
            state.CS = {pipeline.computeShaderDXIL.bytecode, size_t(pipeline.computeShaderDXIL.size)};
            if (FAILED(mD3d->CreateComputePipelineState(&state, IID_PPV_ARGS(&out.state))))
            {
                AIR_LOG(Error, "NRD", "pipeline {} ({}) failed to compile", p, pipeline.shaderIdentifier);
                return false;
            }
            std::wstring name(pipeline.shaderIdentifier,
                              pipeline.shaderIdentifier + std::strlen(pipeline.shaderIdentifier));
            out.state->SetName(name.c_str());
            mPipelines.push_back(std::move(out));
        }

        // NRD's own textures, at the render resolution divided by their downsample factors. The permanent
        // pool (its history) are the device's textures, placed by its allocator; the transient pool is made
        // of render graph transients every frame (AddPasses), which share memory with the frame's others.
        auto poolDesc = [&](const nrd::TextureDesc& texture, const char* pool, u32 index, rhi::TextureDesc& out)
        {
            const u32 factor = std::max<u32>(texture.downsampleFactor, 1u);
            out = {.format = ToRhiFormat(texture.format),
                   .width = (mWidth + factor - 1) / factor,
                   .height = (mHeight + factor - 1) / factor,
                   .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                   .debugName = std::format("NRD.{}[{}]", pool, index)};
            if (out.format == rhi::Format::Unknown)
            {
                AIR_LOG(Error, "NRD", "texture {} of its {} pool has a format the RHI lacks ({})", index, pool,
                        u32(texture.format));
                return false;
            }
            return true;
        };
        for (u32 i = 0; i < desc.permanentPoolSize; ++i)
        {
            rhi::TextureDesc texture;
            if (!poolDesc(desc.permanentPool[i], "Permanent", i, texture))
            {
                return false;
            }
            PoolTexture t;
            t.texture = mDevice->CreateTexture(texture);
            if (!t.texture.IsValid())
            {
                AIR_LOG(Error, "NRD", "out of video memory for '{}'", texture.debugName);
                return false;
            }
            t.resource = static_cast<ID3D12Resource*>(mDevice->GetNativeResource(t.texture));
            mPermanent.push_back(t);
        }
        AIR_CHECK(desc.transientPoolSize <= Inputs::kMaxTransient, "NRD: {} transient textures, more than {}",
                  desc.transientPoolSize, Inputs::kMaxTransient);
        for (u32 i = 0; i < desc.transientPoolSize; ++i)
        {
            rhi::TextureDesc texture;
            if (!poolDesc(desc.transientPool[i], "Transient", i, texture))
            {
                return false;
            }
            mTransientDescs.push_back(std::move(texture));
        }

        // A frame's descriptors and constants, one ring slot per frame in flight (and one more).
        mDescriptorsPerFrame = maxDescriptors * kMaxDispatches;
        D3D12_DESCRIPTOR_HEAP_DESC heapDesc{};
        heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        heapDesc.NumDescriptors = std::max(mDescriptorsPerFrame * mSlots, 1u);
        heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(mD3d->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&mHeap))))
        {
            AIR_LOG(Error, "NRD", "descriptor heap failed");
            return false;
        }
        mDescriptorSize = mD3d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        mConstantStride =
            AlignUp(std::max(desc.constantBufferMaxDataSize, 1u), D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
        D3D12_RESOURCE_DESC buffer{};
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        buffer.Width = u64(mConstantStride) * kMaxDispatches * mSlots;
        buffer.Height = 1;
        buffer.DepthOrArraySize = 1;
        buffer.MipLevels = 1;
        buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        const D3D12_HEAP_PROPERTIES upload{D3D12_HEAP_TYPE_UPLOAD};
        if (FAILED(mD3d->CreateCommittedResource(&upload, D3D12_HEAP_FLAG_NONE, &buffer,
                                                 D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                 IID_PPV_ARGS(&mConstants))) ||
            FAILED(mConstants->Map(0, nullptr, reinterpret_cast<void**>(&mConstantsMapped))))
        {
            AIR_LOG(Error, "NRD", "constant buffer failed");
            return false;
        }
        AIR_LOG(Info, "NRD", "{} at {}x{}: {} pipelines, {} + {} textures of its own", nrd::GetDenoiserString(denoiser),
                mWidth, mHeight, desc.pipelinesNum, desc.permanentPoolSize, desc.transientPoolSize);
        return true;
    }

    void DestroyInstance()
    {
        if (mConstants && mConstantsMapped)
        {
            mConstants->Unmap(0, nullptr);
        }
        mConstantsMapped = nullptr;
        mConstants.Reset();
        mHeap.Reset();
        mPipelines.clear();
        for (const PoolTexture& t : mPermanent)
        {
            mDevice->DestroyTexture(t.texture); // deferred by the device until the GPU is done with it
        }
        mPermanent.clear();
        mTransientDescs.clear();
        if (mInstance)
        {
            nrd::DestroyInstance(*mInstance);
            mInstance = nullptr;
        }
    }

    // Records NRD's dispatches for this frame into the pass's command list.
    void Denoise(rdg::PassContext& ctx, const Inputs& in, const nrd::CommonSettings& common, const void* settings)
    {
        auto* list = static_cast<ID3D12GraphicsCommandList*>(ctx.cmd.GetNativeHandle());
        auto native = [&](rdg::TextureRef t)
        { return static_cast<ID3D12Resource*>(ctx.device.GetNativeResource(ctx.Get(t))); };
        nrd::SetCommonSettings(*mInstance, common);
        nrd::SetDenoiserSettings(*mInstance, kIdentifier, settings);
        const nrd::DispatchDesc* dispatches = nullptr;
        u32 count = 0;
        nrd::GetComputeDispatches(*mInstance, &kIdentifier, 1, dispatches, count);
        AIR_CHECK(count <= kMaxDispatches, "NRD: {} dispatches, more than {}", count, kMaxDispatches);

        // The render graph's textures start (and must end) in the states the pass declared.
        struct Tracked
        {
            ID3D12Resource* resource;
            D3D12_RESOURCE_STATES state;
        };
        constexpr D3D12_RESOURCE_STATES kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        constexpr D3D12_RESOURCE_STATES kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        // The inputs and outputs, then NRD's transient pool (declared written: UNORDERED_ACCESS).
        constexpr u32 kTransientBase = 7;
        std::array<Tracked, kTransientBase + Inputs::kMaxTransient> graphTextures{{{native(in.motion), kRead},
                                                                                   {native(in.normalRoughness), kRead},
                                                                                   {native(in.viewDepth), kRead},
                                                                                   {native(in.diffuse), kRead},
                                                                                   {native(in.specular), kRead},
                                                                                   {native(in.outDiffuse), kWrite},
                                                                                   {native(in.outSpecular), kWrite}}};
        const u32 graphCount = kTransientBase + in.transientCount;
        for (u32 i = 0; i < in.transientCount; ++i)
        {
            graphTextures[kTransientBase + i] = {native(in.transient[i]), kWrite};
        }
        const std::array<Tracked, kTransientBase + Inputs::kMaxTransient> declared = graphTextures;
        auto lookup = [&](const nrd::ResourceDesc& r) -> std::pair<ID3D12Resource*, D3D12_RESOURCE_STATES*>
        {
            auto graph = [&](u32 i) { return std::pair{graphTextures[i].resource, &graphTextures[i].state}; };
            switch (r.type)
            {
            case nrd::ResourceType::IN_MV: return graph(0);
            case nrd::ResourceType::IN_NORMAL_ROUGHNESS: return graph(1);
            case nrd::ResourceType::IN_VIEWZ: return graph(2);
            case nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST: return graph(3);
            case nrd::ResourceType::IN_SPEC_RADIANCE_HITDIST: return graph(4);
            case nrd::ResourceType::OUT_DIFF_RADIANCE_HITDIST: return graph(5);
            case nrd::ResourceType::OUT_SPEC_RADIANCE_HITDIST: return graph(6);
            case nrd::ResourceType::TRANSIENT_POOL:
                AIR_CHECK(r.indexInPool < in.transientCount, "NRD: transient texture {} of {}", r.indexInPool,
                          in.transientCount);
                return graph(kTransientBase + r.indexInPool);
            case nrd::ResourceType::PERMANENT_POOL:
                return {mPermanent[r.indexInPool].resource, &mPermanent[r.indexInPool].state};
            default: AIR_CHECK(false, "NRD asks for {}", nrd::GetResourceTypeString(r.type)); return {nullptr, nullptr};
            }
        };

        const u32 slot = mFrameCounter++ % mSlots;
        u32 descriptor = slot * mDescriptorsPerFrame;
        u32 constantOffset = slot * mConstantStride * kMaxDispatches;
        D3D12_GPU_VIRTUAL_ADDRESS constants = 0;
        const D3D12_CPU_DESCRIPTOR_HANDLE cpuStart = mHeap->GetCPUDescriptorHandleForHeapStart();
        const D3D12_GPU_DESCRIPTOR_HANDLE gpuStart = mHeap->GetGPUDescriptorHandleForHeapStart();
        ID3D12DescriptorHeap* heaps[] = {mHeap.Get()};
        list->SetDescriptorHeaps(1, heaps);
        std::vector<D3D12_RESOURCE_BARRIER> barriers;
        for (u32 i = 0; i < count; ++i)
        {
            const nrd::DispatchDesc& d = dispatches[i];
            const Pipeline& pipeline = mPipelines[d.pipelineIndex];
            barriers.clear();
            D3D12_RESOURCE_BARRIER uav{};
            uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; // every earlier write lands before this dispatch reads
            barriers.push_back(uav);
            const u32 first = descriptor;
            for (u32 r = 0; r < d.resourcesNum; ++r)
            {
                const nrd::ResourceDesc& resource = d.resources[r];
                auto [texture, state] = lookup(resource);
                const bool read = resource.descriptorType == nrd::DescriptorType::TEXTURE;
                const D3D12_RESOURCE_STATES wanted = read ? kRead : kWrite;
                if (*state != wanted)
                {
                    D3D12_RESOURCE_BARRIER t{};
                    t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    t.Transition.pResource = texture;
                    t.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    t.Transition.StateBefore = *state;
                    t.Transition.StateAfter = wanted;
                    barriers.push_back(t);
                    *state = wanted;
                }
                AIR_CHECK(descriptor < (slot + 1) * mDescriptorsPerFrame, "NRD: out of descriptors");
                const D3D12_CPU_DESCRIPTOR_HANDLE handle{cpuStart.ptr + SIZE_T(descriptor) * mDescriptorSize};
                if (read)
                {
                    mD3d->CreateShaderResourceView(texture, nullptr, handle);
                }
                else
                {
                    mD3d->CreateUnorderedAccessView(texture, nullptr, nullptr, handle);
                }
                ++descriptor;
            }
            list->ResourceBarrier(u32(barriers.size()), barriers.data());
            if (d.constantBufferDataSize > 0 && (!d.constantBufferDataMatchesPreviousDispatch || constants == 0))
            {
                std::memcpy(mConstantsMapped + constantOffset, d.constantBufferData, d.constantBufferDataSize);
                constants = mConstants->GetGPUVirtualAddress() + constantOffset;
                constantOffset += mConstantStride;
            }
            list->SetComputeRootSignature(pipeline.rootSignature.Get());
            list->SetPipelineState(pipeline.state.Get());
            if (constants != 0)
            {
                list->SetComputeRootConstantBufferView(0, constants);
            }
            if (pipeline.table)
            {
                list->SetComputeRootDescriptorTable(1, {gpuStart.ptr + u64(first) * mDescriptorSize});
            }
            list->Dispatch(d.gridWidth, d.gridHeight, 1);
        }
        // The graph's textures back in the states it expects.
        barriers.clear();
        D3D12_RESOURCE_BARRIER uav{};
        uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barriers.push_back(uav);
        for (u32 i = 0; i < graphCount; ++i)
        {
            if (graphTextures[i].state != declared[i].state)
            {
                D3D12_RESOURCE_BARRIER t{};
                t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                t.Transition.pResource = graphTextures[i].resource;
                t.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                t.Transition.StateBefore = graphTextures[i].state;
                t.Transition.StateAfter = declared[i].state;
                barriers.push_back(t);
            }
        }
        list->ResourceBarrier(u32(barriers.size()), barriers.data());
    }

    bool mEnabled = true;
    u32 mDenoiser = gpu::kNrdRelax;
    static constexpr u32 kMaxHistoryFrames = 63;
    u32 mHistoryFrames = 30;
    u32 mUsedHistoryFrames = 30; // this frame's, after the signals' sample rate
    bool mAntiFirefly = false;
    float mFastHistorySigma = 2.0f; // RELAX's defaults
    float mPhiLuminance = 2.0f;
    float mPrepassBlur = 30.0f;
    float mAntilag = 1.0f; // RELAX's anti-lag amounts scaled
    u32 mView = 0;

    rhi::Device* mDevice = nullptr;
    ID3D12Device* mD3d = nullptr;
    u32 mWidth = 0;
    u32 mHeight = 0;
    u32 mSlots = 1;
    renderer::LazyComputePipeline mPrepare;
    renderer::LazyComputePipeline mComposite;

    nrd::Instance* mInstance = nullptr;
    u32 mInstanceKind = ~0u;
    u32 mFailedKind = ~0u; // the denoiser whose instance failed last
    std::vector<Pipeline> mPipelines;
    std::vector<PoolTexture> mPermanent;
    std::vector<rhi::TextureDesc> mTransientDescs; // NRD's transient pool, made in each frame's graph
    ComPtr<ID3D12DescriptorHeap> mHeap;
    u32 mDescriptorSize = 0;
    u32 mDescriptorsPerFrame = 0;
    ComPtr<ID3D12Resource> mConstants;
    u8* mConstantsMapped = nullptr;
    u32 mConstantStride = 0;
    u64 mFrameCounter = 0;

    u32 mFrameIndex = 0;
    bool mFirstFrame = true;
    Matrix mPreviousWorldToView{};
    Matrix mPreviousViewToClip{};
    renderer::WorldPosition mPreviousOrigin; // the render origin of mPreviousWorldToView
    float mPreviousJitter[2] = {};
    bool mDenoised = false;
    bool mWarnedOtherDenoiser = false;
};

} // namespace
} // namespace air::nrdf

namespace air::features
{
void Register_nrd(renderer::FeatureRegistry& registry)
{
    registry.Register({"nrd", "NVIDIA Real-time Denoisers (RELAX / REBLUR) on the path tracer's surfaces (D3D12)",
                       [] { return std::make_unique<nrdf::NrdFeature>(); }});
}
} // namespace air::features
