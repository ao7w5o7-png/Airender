#include "EditorApp.h"

#include "GameView.h"
#include "Widgets.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/renderer/Diagnostics.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/ProfileReport.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Transfer.h"
#include "air/scenes/Scenes.h"

#include <imgui.h>
#include <imgui_internal.h> // DockBuilder

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <numbers>
#include <span>
#include <utility>

namespace air::editor
{

namespace
{

constexpr size_t kMaxLogLines = 2000;
constexpr float kResizeDelaySeconds = 0.25f;
constexpr float kMaxResizeTimerStep = 1.0f / 30.0f; // a slow frame counts as at most this
constexpr u32 kResizeSettleFrames = 5;
constexpr u32 kMaxShaderLogLines = 40;
// Metres around a scene's camera whose geometry the default clouds open above.
constexpr float kCloudsAround = 2000.0f;
constexpr float kCloudClearance = 200.0f;
constexpr const char* kFullViewport = "##Viewport without the panels";
constexpr double kLongestCall = 5.0; // s that a game's scripts may take for a call: an endless loop ends the game

// Leave the sun, wind, seed and high ice layer alone when changing the lower clouds.
void ConfigureCloudLayer(renderer::Clouds& c, EditorApp::CloudLayer layer, float terrain)
{
    using Layer = EditorApp::CloudLayer;
    using Profile = renderer::CloudProfile;
    c.enabled = true;
    switch (layer)
    {
    case Layer::Cumulus:
        c.profile = Profile::Cumulus;
        c.bottom = 1200.0f;
        c.top = 5500.0f;
        c.coverage = 0.29f;
        c.towering = 0.25f;
        c.scale = 1.0f;
        c.extinction = 0.05f;
        break;
    case Layer::Maritime:
        c.profile = Profile::Maritime;
        c.bottom = 1090.0f;
        c.top = 5900.0f;
        c.coverage = 0.255f;
        c.towering = 0.27f;
        c.scale = 1.32f;
        c.extinction = 0.020f;
        break;
    case Layer::Stratocumulus:
        c.profile = Profile::Stratocumulus;
        c.bottom = 840.0f;
        c.top = 2690.0f;
        c.coverage = 0.89f;
        c.towering = 0.0f;
        c.scale = 1.24f;
        c.extinction = 0.022f;
        break;
    case Layer::Cirrus:
        c.profile = Profile::Cumulus;
        c.coverage = 0.0f;
        c.cirrus = 0.62f;
        c.cirrusDepth = 0.48f;
        break;
    }
    const float lift = std::max(0.0f, terrain + kCloudClearance - c.bottom);
    c.bottom += lift;
    c.top += lift;
    c.cirrusAltitude = std::max(c.cirrusAltitude, c.top + 100.0f);
}

std::string ParameterText(const renderer::ParameterSet::Entry& entry)
{
    if (const auto* b = std::get_if<bool*>(&entry.value))
    {
        return **b ? "true" : "false";
    }
    if (const auto* u = std::get_if<u32*>(&entry.value))
    {
        return std::to_string(**u);
    }
    return std::format("{}", **std::get_if<float*>(&entry.value));
}

ImTextureID TextureId(rhi::Device& device, rhi::TextureHandle texture)
{
    // ImGui's DX12 backend binds a GPU descriptor handle; the bindless heap is the one it draws with.
    return ImTextureID(device.GetBindlessDescriptor(device.GetBindlessSRV(texture)).gpu);
}

float Degrees(float radians)
{
    return radians * 180.0f / std::numbers::pi_v<float>;
}

float Radians(float degrees)
{
    return degrees * std::numbers::pi_v<float> / 180.0f;
}

} // namespace

EditorApp::EditorApp(rhi::Device& device, TaskSystem& tasks, EditorOptions options)
    : mDevice(device), mTasks(tasks), mOptions(std::move(options))
{
    for (std::string& name : mOptions.features)
    {
        name = renderer::CurrentFeatureName(name);
    }
    mFocusWindow = mOptions.focusWindow;
    SetLogSink(
        [this](LogLevel level, std::string_view category, std::string_view message)
        {
            std::lock_guard lock(mLogMutex);
            mLog.push_back({level, std::format("[{}] {}", category, message)});
            if (mLog.size() > kMaxLogLines)
            {
                mLog.pop_front();
            }
        });
    Profiler::Get().SetEnabled(true);
    if (mOptions.game)
    {
        stage::PlayerDesc game = *mOptions.game;
        game.session.tasks = &mTasks;
        game.session.watch = true;
        game.session.callLimit = kLongestCall;
        game.scene.makeLevel = scenes::MakeScene;
        for (const auto& [name, value] : mOptions.parameters)
        {
            game.kept.insert(name);
        }
        mGame = std::make_unique<GameView>(game, mOptions.gameFont);
        StartGame();
        mFocusWindow = mFocusWindow.empty() ? "Viewport" : mFocusWindow;
    }
    else if (!LoadScene(mOptions.scene))
    {
        LoadScene("cornell_box");
    }
    CreateRunner(mOptions.width, mOptions.height);
    mShaderReload = std::make_unique<renderer::ShaderHotReload>(mOptions.shaderRoot);
    if (mShaderReload->IsAvailable())
    {
        AIR_LOG(Info, "Shaders", "hot reload: watching {} files of {} shaders (Ctrl+R recompiles all)",
                mShaderReload->GetWatchedFileCount(), mShaderReload->GetShaderCount());
    }
    else
    {
        AIR_LOG(Info, "Shaders", "hot reload unavailable: {}", mShaderReload->GetUnavailableReason());
    }
}

EditorApp::~EditorApp()
{
    mDevice.WaitIdle();
    mGame.reset();
    mRunner.reset();
    mScene.reset();
    SetLogSink({});
}

bool EditorApp::LoadScene(const std::string& name)
{
    std::string problem;
    std::optional<renderer::SceneDesc> desc = scenes::MakeScene(name, &problem);
    if (!desc)
    {
        AIR_LOG(Error, "Editor", "{}", problem);
        return false;
    }
    return LoadScene(name, std::move(*desc));
}

std::string EditorApp::FindFault(const renderer::SceneDesc& desc) const
{
    if ((!desc.clusterInstances.empty() || desc.world || desc.terrain || desc.sea.enabled) &&
        !mDevice.GetCapabilities().clusteredGeometry)
    {
        return "it has clustered meshes, a terrain or a sea: they need DXR clustered geometry (D3D12 with the preview "
               "Agility SDK and a driver that supports it; docs/architecture.md §8.22, §8.30, §8.36)";
    }
    return {};
}

bool EditorApp::LoadScene(const std::string& name, renderer::SceneDesc desc)
{
    std::error_code ec;
    const std::filesystem::file_time_type fileTime =
        renderer::IsModelFile(name) ? std::filesystem::last_write_time(name, ec) : std::filesystem::file_time_type{};
    if (const std::string fault = FindFault(desc); !fault.empty())
    {
        AIR_LOG(Error, "Editor", "scene '{}': {}", name, fault);
        return false;
    }
    if (std::exchange(mGameShown, false))
    {
        mGame->Leave(*mRunner);
    }
    // The default clouds over a sky that has none, at the layer's own default heights unless the scene around its
    // camera stands higher: then 200 m above it. A backdrop of mountains further out reaches into the layer, as real
    // mountains do (lifted over Zorah's, up to 13.8 km, its clouds stood at 14 - 19 km, scattered puffs).
    if (mOptions.defaultClouds && desc.sky.physical && !desc.clouds.enabled)
    {
        renderer::Clouds& clouds = desc.clouds;
        const float around = renderer::HighestPointNear(desc, desc.camera.position, kCloudsAround);
        const float lift = std::max(around + kCloudClearance - clouds.bottom, 0.0f);
        clouds.enabled = true;
        clouds.bottom += lift;
        clouds.top += lift;
        clouds.cirrusAltitude += lift;
    }
    // On reload, restore wind and walker settings and replay leaf drops while leaves are still
    // the last instances. Append the throwable balls afterwards.
    const bool sameScene = mScene && name == mSceneName;
    std::vector<LeafDrop> drops = sameScene ? mLeafDrops : std::vector<LeafDrop>{};
    renderer::Dynamics& dynamics = desc.dynamics;
    if (sameScene)
    {
        dynamics.wind = mScene->Desc().dynamics.wind;
        dynamics.walker = mScene->Desc().dynamics.walker;
    }
    if (!drops.empty())
    {
        if (dynamics.ballCount > 0 ||
            (dynamics.leafCount > 0 && u64(dynamics.firstLeaf) + dynamics.leafCount != desc.instances.size()))
        {
            AIR_LOG(Warning, "Editor", "scene '{}': its leaves are not its last instances, so none are dropped", name);
            drops.clear();
        }
        else
        {
            const renderer::LeafKinds kinds = renderer::AddLeafKinds(desc);
            for (const LeafDrop& drop : drops)
            {
                renderer::ScatterLeaves(desc, kinds, drop.centre, drop.radius, drop.count, drop.seed);
            }
        }
    }
    if (!desc.forest) // a forest takes no dynamics (renderer::Validate)
    {
        renderer::AddBalls(desc, gpu::kMaxBalls);
    }
    SetScene(name, std::move(desc));
    mSceneFileTime = fileTime;
    mLeafDrops = std::move(drops);
    return true;
}

void EditorApp::SetScene(const std::string& name, renderer::SceneDesc desc)
{
    mDevice.WaitIdle(); // the GPU may still read the old scene
    mScene.reset();
    mScene = std::make_unique<renderer::Scene>(mDevice, std::move(desc), mOptions.clusters);
    mScene->SetAsyncRebuilds(mOptions.asyncSceneRebuilds);
    mSceneName = name;
    mLeafDrops.clear();
    mDevice.SetCrashContext("scene", name); // named in a GPU crash dump
    mCamera = mScene->Desc().camera;
    mSceneFileCamera = mCamera;
    mSceneTop = renderer::HighestPointNear(mScene->Desc(), mScene->Desc().camera.position, kCloudsAround);
    mInitialSky = mScene->Desc().sky;
    mInitialClouds = mScene->Desc().clouds;
    mWeather = WeatherPreset::Scene;
    mCloudTimeLapse = 2.0f;
    mSkyEdit.reset();
    mCloudsEdit.reset();
    mVolumesEdit.reset();
    AIR_LOG(Info, "Editor", "scene '{}': {} triangles, {} instances, {} clustered instances, {} materials", name,
            mScene->GetTriangleCount(), mScene->Desc().instances.size(), mScene->Desc().clusterInstances.size(),
            mScene->Desc().materials.size());
}

bool EditorApp::StartGame()
{
    if (!mGame)
    {
        return false;
    }
    stage::Player& player = mGame->GetPlayer();
    if (mGameShown && player.IsLoaded() && !player.NeedsLoad())
    {
        return player.Start();
    }
    std::optional<renderer::Camera> flown; // the free camera's place in a scene that is only made again
    if (mGameShown && mGame->IsCameraFree())
    {
        flown = mCamera;
        flown->position = ToDescription(mCamera.position);
    }
    std::optional<renderer::SceneDesc> desc = player.Load();
    if (const std::string fault = desc ? FindFault(*desc) : std::string(); !fault.empty())
    {
        player.Refuse(std::format("scene: {}", fault));
        desc.reset();
    }
    mGameShown = true; // scripts that failed are tried again where the game would be
    const bool loaded = desc.has_value();
    if (!loaded && !mScene)
    {
        std::string error;
        std::optional<stage::StageScene> sky = stage::StageScene::Make({}, {}, error); // something has to be seen
        AIR_CHECK(sky, "a game without a scene: {}", error);
        desc = sky->TakeDesc();
    }
    if (desc)
    {
        SetScene("game", std::move(*desc));
        if (flown)
        {
            flown->ev100 = mCamera.ev100; // it may have another sky than the last one
            mCamera = *flown;
        }
    }
    return loaded && player.Start();
}

void EditorApp::UpdateGame(float deltaSeconds)
{
    if (mGame && (mGame->TakeRestart() || (mGameShown && mGame->GetPlayer().NeedsLoad())))
    {
        StartGame();
    }
    if (mGameShown)
    {
        mGame->Update(deltaSeconds, {*mScene, mCamera, *mRunner});
    }
}

bool EditorApp::ReloadScene()
{
    renderer::Camera camera = mCamera;
    camera.position = ToDescription(camera.position); // the new scene's origin starts at the description's zero
    if (!LoadScene(mSceneName))
    {
        return false;
    }
    mCamera = camera;
    return true;
}

bool EditorApp::ThrowBall()
{
    // From just below the eyes and ahead of them, overhand: along the view and a little up.
    const renderer::float3 forward = mCamera.Forward();
    const renderer::float3 position = mCamera.position + forward * 0.4f - renderer::float3(0.0f, 0.15f, 0.0f);
    const renderer::float3 velocity = forward * 9.0f + renderer::float3(0.0f, 1.5f, 0.0f);
    return mScene && mScene->Throw(position, velocity, 0.11f);
}

bool EditorApp::DropLeaves(u32 count, float radius)
{
    if (!mScene || mScene->Desc().forest || mGameShown || count == 0 || !(radius > 0.0f))
    {
        return false;
    }
    // Around the point beyond the disc's edge ahead of the camera, from its height onto what lies below.
    renderer::float3 ahead = mCamera.Forward();
    ahead.y = 0.0f;
    const float length = hlsl::length(ahead);
    ahead = length > 1e-3f ? ahead / length : renderer::float3(0.0f, 0.0f, -1.0f);
    LeafDrop drop;
    drop.centre = ToDescription(mCamera.position + ahead * (radius + 1.0f));
    drop.radius = radius;
    drop.count = count;
    drop.seed = u32(mLeafDrops.size()) * 7919u + 17u;
    mLeafDrops.push_back(drop);
    if (!ReloadScene())
    {
        mLeafDrops.pop_back();
        return false;
    }
    return !mLeafDrops.empty();
}

bool EditorApp::ClearLeaves()
{
    mLeafDrops.clear();
    return ReloadScene();
}

void EditorApp::SetClusterLodError(float pixels, float shadowPixels)
{
    mOptions.clusters.lodPixels = std::clamp(pixels, 0.1f, 64.0f);
    mOptions.clusters.shadowLodPixels = std::clamp(shadowPixels, 0.1f, 64.0f);
    if (mScene)
    {
        mScene->SetClusterSettings(mOptions.clusters);
    }
}

void EditorApp::CreateRunner(u32 width, u32 height)
{
    width = std::max(width, 8u);
    height = std::max(height, 8u);
    // Keep parameter values and render graph settings across the rebuild; the first runner takes
    // the startup ones.
    const bool first = !mRunner;
    // Real time under NRD (the default with nrd among the features): the path tracer renders at
    // mRenderScale of the viewport and TAA upsamples.
    const bool nrdRealTime =
        mRunner ? GetDenoiser() == Denoiser::Nrd
                : std::find(mOptions.features.begin(), mOptions.features.end(), "nrd") != mOptions.features.end();
    std::vector<std::pair<std::string, std::string>> saved = mRunner ? decltype(saved){} : mOptions.parameters;
    rdg::RenderGraph::Config graphConfig;
    if (mRunner)
    {
        graphConfig = mRunner->GetDesc().graphConfig;
        for (const std::string& name : mActiveFeatures)
        {
            if (renderer::RenderFeature* feature = mRunner->FindFeature(name))
            {
                for (const auto& entry : feature->Parameters().Entries())
                {
                    saved.emplace_back(name + "." + entry.name, ParameterText(entry));
                }
            }
        }
    }
    mDevice.WaitIdle();
    mRunner.reset();

    renderer::FrameRunnerDesc desc;
    desc.width = width;
    desc.height = height;
    // With DLSS the path tracer renders below the output size and Ray Reconstruction upscales; under NRD
    // at mRenderScale, upsampled by TAA.
    desc.renderScale = IsDlssEnabled() ? kDlssModes[ResolveDlssMode(mOptions.dlssMode, height)].renderScale
                       : nrdRealTime   ? mRenderScale
                                       : 1.0f;
    desc.shaderRoot = mOptions.shaderRoot;
    desc.graphConfig = graphConfig;
    desc.profile = true;
    mRunner = std::make_unique<renderer::FrameRunner>(mDevice, mTasks, desc);
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    mActiveFeatures.clear();
    for (const std::string& name : mOptions.features)
    {
        auto feature = registry.Create(name);
        if (!feature)
        {
            AIR_LOG(Error, "Editor", "unknown feature '{}'", name);
            continue;
        }
        if (mRunner->AddFeature(name, std::move(feature)))
        {
            mActiveFeatures.push_back(name);
        }
    }
    if (first && !IsDlssEnabled() &&
        std::find(mActiveFeatures.begin(), mActiveFeatures.end(), "nrd") != mActiveFeatures.end())
    {
        // Real-time frames where a real-time denoiser runs (before the startup parameters, which may
        // say otherwise).
        SetParameter("raytracing.accumulate", "false");
        SetParameter("raytracing.spp", "1");
    }
    // The hybrid frame (raytracing.hybrid, docs/architecture.md §8.34, §8.35) where the device can run it, else the
    // paths as before (GetHybridFallback() says why); the startup parameters may say otherwise.
    renderer::RenderFeature* tracer = mRunner->FindFeature("raytracing");
    if (first && tracer && tracer->GetStatus()["hybridSupport"].AsString() == "yes")
    {
        SetHybrid(true);
    }
    for (const auto& [name, value] : saved)
    {
        SetParameter(name, value);
    }
    mPendingWidth = width;
    mPendingHeight = height;
    AIR_LOG(Info, "Editor", "rendering at {}x{} (scene {}x{}) with {}", width, height, mRunner->GetRenderWidth(),
            mRunner->GetRenderHeight(),
            [&]
            {
                std::string list;
                for (const std::string& f : mActiveFeatures)
                {
                    list += (list.empty() ? "" : ", ") + f;
                }
                return list;
            }());
}

void EditorApp::Resize(u32 width, u32 height)
{
    const auto& desc = mRunner->GetDesc();
    if (width != desc.width || height != desc.height)
    {
        CreateRunner(width, height);
    }
}

std::string EditorApp::SetParameter(const std::string& qualified, const std::string& value)
{
    std::string error;
    if (!mRunner->SetParameter(qualified, value, &error))
    {
        return error;
    }
    return {};
}

std::string EditorApp::GetParameter(std::string_view feature, std::string_view name) const
{
    if (renderer::RenderFeature* f = mRunner->FindFeature(std::string(feature)))
    {
        for (const auto& entry : f->Parameters().Entries())
        {
            if (entry.name == name)
            {
                return ParameterText(entry);
            }
        }
    }
    return {};
}

void EditorApp::SetDlssMode(u32 mode)
{
    mode = std::min<u32>(mode, u32(std::size(kDlssModes)) - 1);
    if (mode == mOptions.dlssMode)
    {
        return;
    }
    mOptions.dlssMode = mode;
    if (IsDlssEnabled())
    {
        const auto& desc = mRunner->GetDesc();
        CreateRunner(desc.width, desc.height);
    }
}

bool EditorApp::IsDlssEnabled() const
{
    return std::find(mOptions.features.begin(), mOptions.features.end(), "dlss") != mOptions.features.end();
}

void EditorApp::SetDlssEnabled(bool enabled)
{
    if (enabled == IsDlssEnabled())
    {
        return;
    }
    std::erase(mOptions.features, std::string("dlss"));
    if (enabled)
    {
        // RR denoises single jittered frames. Remember the accumulation settings to restore them:
        // without a denoiser those frames would shimmer.
        mPreDlssAccumulate = mRunner ? GetParameter("raytracing", "accumulate") : "false";
        mPreDlssSpp = mRunner ? GetParameter("raytracing", "spp") : "1";
        // RR replaces NRD and TAA (it denoises, anti-aliases and upscales the whole frame): they leave the
        // chain rather than stepping aside every frame, and come back where they were without it.
        mPreDlssDenoisers.clear();
        for (const char* name : {"nrd", "taa"})
        {
            const auto it = std::find(mOptions.features.begin(), mOptions.features.end(), name);
            if (it != mOptions.features.end())
            {
                const bool active =
                    std::find(mActiveFeatures.begin(), mActiveFeatures.end(), name) != mActiveFeatures.end();
                mPreDlssDenoisers.push_back({u32(it - mOptions.features.begin()), name, active});
                mOptions.features.erase(it);
            }
        }
        const auto pt = std::find(mOptions.features.begin(), mOptions.features.end(), "raytracing");
        mOptions.features.insert(pt == mOptions.features.end() ? mOptions.features.begin() : pt + 1, "dlss");
    }
    else
    {
        // In the order they were taken out, each at its old position (nrd before taa).
        for (auto it = mPreDlssDenoisers.rbegin(); it != mPreDlssDenoisers.rend(); ++it)
        {
            const size_t position = std::min<size_t>(it->position, mOptions.features.size());
            mOptions.features.insert(mOptions.features.begin() + std::ptrdiff_t(position), it->name);
        }
        mPreDlssDenoisers.clear();
    }
    CreateRunner(mRunner ? mRunner->GetDesc().width : mOptions.width,
                 mRunner ? mRunner->GetDesc().height : mOptions.height);
    if (enabled)
    {
        SetParameter("raytracing.accumulate", "false");
        SetParameter("raytracing.spp", "1");
    }
    else
    {
        SetParameter("raytracing.accumulate", mPreDlssAccumulate.empty() ? "true" : mPreDlssAccumulate);
        if (!mPreDlssSpp.empty())
        {
            SetParameter("raytracing.spp", mPreDlssSpp);
        }
    }
}

EditorApp::Denoiser EditorApp::GetDenoiser() const
{
    if (IsDlssEnabled())
    {
        return Denoiser::Dlss;
    }
    const bool nrd = std::find(mActiveFeatures.begin(), mActiveFeatures.end(), "nrd") != mActiveFeatures.end();
    return nrd && GetParameter("nrd", "enabled") == "true" && GetParameter("raytracing", "accumulate") == "false"
               ? Denoiser::Nrd
               : Denoiser::Accumulate;
}

bool EditorApp::IsNrdAvailable() const
{
    if (std::find(mActiveFeatures.begin(), mActiveFeatures.end(), "nrd") != mActiveFeatures.end())
    {
        return true;
    }
    // Under DLSS nrd is out of the chain (SetDlssEnabled): it is a choice wherever it ran before.
    return IsDlssEnabled() && std::any_of(mPreDlssDenoisers.begin(), mPreDlssDenoisers.end(),
                                          [](const TakenOutFeature& f) { return f.name == "nrd" && f.active; });
}

bool EditorApp::IsHybrid() const
{
    return GetParameter("raytracing", "hybrid") == "true";
}

void EditorApp::SetHybrid(bool enabled)
{
    SetParameter("raytracing.hybrid", enabled ? "true" : "false");
}

std::string EditorApp::GetHybridFallback() const
{
    renderer::RenderFeature* feature = mRunner->FindFeature("raytracing");
    if (!feature)
    {
        return {};
    }
    auto status = feature->GetStatus();
    if (!IsHybrid())
    {
        // Off where the device cannot run it (the editor starts without it there): why.
        const std::string support = status["hybridSupport"].AsString();
        return support.starts_with("no: ") ? support.substr(4) : std::string();
    }
    const std::string direct = status["hybrid"]["direct"].AsString();
    return direct.starts_with("off: ") ? direct.substr(5) : std::string();
}

void EditorApp::SetDenoiser(Denoiser denoiser)
{
    if (denoiser == GetDenoiser())
    {
        return;
    }
    if (denoiser == Denoiser::Dlss)
    {
        SetDlssEnabled(true);
        return;
    }
    SetDlssEnabled(false);
    if (denoiser == Denoiser::Nrd)
    {
        SetParameter("nrd.enabled", "true");
        SetParameter("raytracing.accumulate", "false");
        SetParameter("raytracing.spp", "1");
    }
    else
    {
        SetParameter("raytracing.accumulate", "true");
        if (GetParameter("raytracing", "spp") == "1")
        {
            SetParameter("raytracing.spp", "4"); // the path tracer's default for progressive frames
        }
    }
    if (mRenderScale != 1.0f) // the render scale applies under NRD only
    {
        CreateRunner(mRunner->GetDesc().width, mRunner->GetDesc().height);
    }
}

// --- Frame ---------------------------------------------------------------------------------------

void EditorApp::RenderFrame(const std::function<void(renderer::FrameContext&)>& uiPass)
{
    const auto now = std::chrono::steady_clock::now();
    const double wallMs =
        mLastFrameTime ? std::chrono::duration<double, std::milli>(now - *mLastFrameTime).count() : 0.0;
    mLastFrameTime = now;

    // The dynamics advance by the wall time between frames (Scene::SetTimeStep holds them to 50 ms of it: a stall
    // does not fling the leaves about).
    mScene->SetTimeStep(float(wallMs * 0.001));
    mScene->FollowCamera(mCamera); // the render origin follows it (docs/architecture.md §8.29)
    mScene->Update();
    // The clouds' clock follows the frames' wall time (times the time-lapse), not a fixed 60 a second.
    if (mScene->Desc().clouds.enabled && wallMs > 0.0)
    {
        mRunner->SetParameter("raytracing.cloudWindStep",
                              std::format("{}", std::min(wallMs * 0.001, 0.1) * double(mCloudTimeLapse)));
    }
    // A report requested while a capture still waits for its GPU timings uses that capture.
    u32 captureTargets = 0;
    if (mReportRequest != 0 && mPendingCapture)
    {
        mPendingTargets |= std::exchange(mReportRequest, 0u);
    }
    else if (mReportRequest != 0)
    {
        mRunner->RequestCapture();
        captureTargets = std::exchange(mReportRequest, 0u);
    }
    Profiler::Get().BeginFrame();
    mLastResult = mRunner->RenderFrame(mScene->Get(), mCamera, uiPass);
    Profiler::Get().EndFrame();
    for (const std::string& error : mLastResult.validationErrors)
    {
        AIR_LOG(Error, "Validation", "{}", error);
    }
    if (mLastResult.capture)
    {
        mPendingCapture = mLastResult.capture;
        mPendingTargets = captureTargets;
        mPendingCaptureFrames = 0;
    }
    if (mPendingCapture)
    {
        FinishProfileReport();
    }
    // Samples traced this frame: spp when the trace pass ran (it stops once converged).
    u32 samples = 0;
    const bool traced = std::any_of(mLastResult.passCpu.begin(), mLastResult.passCpu.end(),
                                    [](const auto& pass) { return pass.name == "PathTracer.Trace"; });
    if (renderer::RenderFeature* pt = mRunner->FindFeature("raytracing"); traced && pt)
    {
        for (const auto& entry : pt->Parameters().Entries())
        {
            if (entry.name == "spp")
            {
                samples = **std::get_if<u32*>(&entry.value);
            }
        }
    }
    const auto& desc = mRunner->GetDesc();
    mDiagnostics.Update(mLastResult, wallMs, samples * desc.width * desc.height);
}

void EditorApp::ExportProfileReport()
{
    mReportRequest |= kReportFile;
    mDiagnostics.SetReportStatus("capturing the next frame...");
}

void EditorApp::FinishProfileReport()
{
    // The captured frame's GPU timings resolve a few frames after it; report without them if they
    // never come (GPU profiling off, device lost).
    const rhi::GpuFrameTimings& gpu = mLastResult.gpu;
    const bool arrived = gpu.frameIndex != ~0ull && gpu.frameIndex >= mPendingCapture->deviceFrame;
    if (!arrived && ++mPendingCaptureFrames < 16)
    {
        return;
    }
    const json::Value report = renderer::MakeProfileReport({.capture = mPendingCapture.get(),
                                                            .gpu = arrived ? gpu : rhi::GpuFrameTimings{},
                                                            .backend = rhi::ToString(mDevice.GetBackend()),
                                                            .adapter = mDevice.GetCapabilities().adapterName,
                                                            .scene = mSceneName,
                                                            .features = mRunner->DescribeFeatures()});
    const u64 frame = mPendingCapture->frameIndex;
    const u32 targets = std::exchange(mPendingTargets, 0u);
    mPendingCapture.reset();
    if ((targets & kReportPanel) && mHtmlView)
    {
        mHtmlView->PostJson(report.Dump(0));
    }
    if (!(targets & kReportFile))
    {
        return;
    }
    const std::filesystem::path path = mOptions.profileDirectory / std::format("{}-frame{}.html", mSceneName, frame);
    if (!renderer::WriteProfileHtml(path, report))
    {
        AIR_LOG(Error, "Editor", "could not write the profile report {}", path.string());
        mDiagnostics.SetReportStatus("could not write " + path.string());
        return;
    }
    mLastProfileReport = std::filesystem::absolute(path);
    AIR_LOG(Info, "Editor", "profile report: {}", mLastProfileReport.string());
    mDiagnostics.SetReportStatus("wrote " + path.generic_string());
    if (mOptions.openFile)
    {
        mOptions.openFile(mLastProfileReport);
    }
}

bool EditorApp::CaptureGpuFrame()
{
    if (!mOptions.captureGpuFrame)
    {
        return false;
    }
    std::error_code error;
    std::filesystem::create_directories(mOptions.captureDirectory, error);
    const std::filesystem::path path = std::filesystem::absolute(
        mOptions.captureDirectory / std::format("{}-{:03}.wpix", mSceneName, mGpuCaptureCounter++));
    if (!mOptions.captureGpuFrame(path))
    {
        AIR_LOG(Error, "Editor", "GPU capture into {} failed", path.string());
        return false;
    }
    AIR_LOG(Info, "Editor", "GPU capture of the next frame: {}", path.string());
    return true;
}

bool EditorApp::SaveScreenshot(const std::filesystem::path& path)
{
    mDevice.WaitIdle();
    const std::optional<Image> image =
        renderer::ReadbackTexture(mDevice, mRunner->GetOutput(), rhi::Access::SRVCompute);
    if (!image)
    {
        return false;
    }
    std::filesystem::path ppm = path, pfm = path;
    ppm.replace_extension(".ppm");
    pfm.replace_extension(".pfm");
    // The output is display-encoded when the tonemap feature ran last.
    const bool displayEncoded = !mActiveFeatures.empty() && mActiveFeatures.back() == "tonemap";
    const bool ok = WritePpm(ppm, *image, !displayEncoded) && WritePfm(pfm, *image);
    // The camera in `aircli render --camera` syntax: the view can be rendered again.
    const renderer::float3 eye = ToDescription(mCamera.position);
    const renderer::float3 target = eye + mCamera.Forward();
    AIR_LOG(Info, "Editor", "{} {} and {} (--camera {:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.1f})",
            ok ? "saved" : "could not save", ppm.string(), pfm.string(), eye.x, eye.y, eye.z, target.x, target.y,
            target.z, mCamera.verticalFov * 180.0f / 3.14159265f);
    return ok;
}

// --- UI ------------------------------------------------------------------------------------------

void EditorApp::PollShaderReload()
{
    if (!mShaderReload->IsAvailable() ||
        !(mShaderHotReload || mShaderRecompileRequested || mShaderReload->IsCompiling()))
    {
        return;
    }
    std::optional<renderer::ShaderCompileResult> result = mShaderReload->Poll();
    if (!result)
    {
        return;
    }
    mShaderRecompileRequested = false;
    if (!result->success)
    {
        // One log line per compiler line, so the Log panel shows them in red.
        mShaderFailed = true;
        mShaderStatus.clear();
        std::string_view log = result->log;
        u32 lines = 0;
        while (!log.empty() && lines < kMaxShaderLogLines)
        {
            const size_t end = log.find('\n');
            std::string_view line = log.substr(0, end);
            log = end == std::string_view::npos ? std::string_view() : log.substr(end + 1);
            if (!line.empty() && line.back() == '\r')
            {
                line.remove_suffix(1);
            }
            if (line.empty())
            {
                continue;
            }
            AIR_LOG(Error, "Shaders", "{}", line);
            if (mShaderStatus.empty() && line.find("error") != std::string_view::npos)
            {
                mShaderStatus = line;
            }
            ++lines;
        }
        AIR_LOG(Error, "Shaders", "compile failed; the previous shaders keep running");
        if (mShaderStatus.empty())
        {
            mShaderStatus = "compile failed";
        }
        return;
    }
    mShaderFailed = false;
    AIR_LOG(Info, "Shaders", "{} cache hits, {} compiled, {} restored in {:.0f} ms", result->cacheHits,
            result->compiled, result->restored, result->milliseconds);
    for (const auto& id : result->removed)
    {
        AIR_LOG(Info, "Shaders", "unregistered {}", id);
    }
    if (result->shaders.empty())
    {
        // Keep already-created device objects alive while an editor is moving or replacing source files.
        mShaderStatus = result->removed.empty() ? "shaders up to date"
                                                : std::format("{} shaders unregistered", result->removed.size());
        return;
    }
    std::string names;
    for (const std::string& name : result->shaders)
    {
        names += (names.empty() ? "" : ", ") + name;
    }
    mShaderStatus = std::format("{} shader{} reloaded in {:.0f} ms", result->shaders.size(),
                                result->shaders.size() == 1 ? "" : "s", result->milliseconds);
    AIR_LOG(Info, "Shaders", "{}: {}", mShaderStatus, names);
    if (result->sharedHeaderChanged)
    {
        AIR_LOG(Warning, "Shaders",
                "a *Shared.h header changed: rebuild the editor if a struct layout changed (C++ and HLSL must agree)");
    }
    if (std::any_of(result->shaders.begin(), result->shaders.end(),
                    [](const auto& name) { return name.starts_with("renderer/"); }))
    {
        renderer::InvalidateSceneShaders();
    }
    const auto& desc = mRunner->GetDesc();
    CreateRunner(desc.width, desc.height); // every feature reloads its shaders; parameters are kept
}

void EditorApp::PollSceneFile(float deltaSeconds)
{
    mSceneFileTimer += deltaSeconds;
    if (!renderer::IsModelFile(mSceneName) || mSceneFileTimer < 0.5f)
    {
        return;
    }
    mSceneFileTimer = 0.0f;
    std::error_code ec;
    const std::filesystem::file_time_type time = std::filesystem::last_write_time(mSceneName, ec);
    if (ec || time == mSceneFileTime)
    {
        return;
    }
    AIR_LOG(Info, "Editor", "'{}' changed: loading it again", mSceneName);
    // The view follows the file's camera until it is moved here; then it stays where it was moved.
    const renderer::Camera camera = mCamera;
    const bool following = mCamera == mSceneFileCamera;
    if (!LoadScene(mSceneName))
    {
        mSceneFileTime = time; // tried: wait for the next change
        return;
    }
    if (!following)
    {
        mCamera = camera;
    }
}

void EditorApp::BuildUi(float deltaSeconds)
{
    // Before any window is built, like the resize below: a reload recreates the runner.
    PollShaderReload();
    PollSceneFile(deltaSeconds);
    // Apply a viewport resize once the size stopped changing, for both a while and a few frames: one
    // slow frame (pipelines compiling at startup) must not commit a transient layout size such as
    // 1328x20. Done before any window is built so this frame's draw data only references the new
    // output texture.
    const auto& desc = mRunner->GetDesc();
    if (mPendingWidth != mSettlingWidth || mPendingHeight != mSettlingHeight)
    {
        mSettlingWidth = mPendingWidth;
        mSettlingHeight = mPendingHeight;
        mResizeTimer = 0.0f;
        mSettledFrames = 0;
    }
    if (!mLockResolution && (mPendingWidth != desc.width || mPendingHeight != desc.height))
    {
        mResizeTimer += std::min(deltaSeconds, kMaxResizeTimerStep);
        ++mSettledFrames;
        if (mResizeTimer >= kResizeDelaySeconds && mSettledFrames >= kResizeSettleFrames &&
            !ImGui::IsMouseDown(ImGuiMouseButton_Left))
        {
            CreateRunner(mPendingWidth, mPendingHeight);
            mResizeTimer = 0.0f;
            mSettledFrames = 0;
        }
    }
    else
    {
        mResizeTimer = 0.0f;
        mSettledFrames = 0;
    }
    UpdateGame(deltaSeconds);
    HandleShortcuts();
    if (mOptions.panels)
    {
        BuildMenuBar();
    }
    // Hidden panels keep their places.
    const ImGuiID dockspace = ImGui::DockSpaceOverViewport(
        0, ImGui::GetMainViewport(), mOptions.panels ? ImGuiDockNodeFlags_None : ImGuiDockNodeFlags_KeepAliveOnly);
    if (!mDockLayoutBuilt && mOptions.panels)
    {
        mDockLayoutBuilt = true;
        // Default layout on first run (imgui.ini overrides it afterwards).
        if (ImGui::DockBuilderGetNode(dockspace) && ImGui::DockBuilderGetNode(dockspace)->IsLeafNode() &&
            ImGui::FindWindowSettingsByID(ImHashStr("Viewport")) == nullptr)
        {
            ImGuiID left = 0, right = 0, bottom = 0, center = dockspace;
            ImGui::DockBuilderSplitNode(center, ImGuiDir_Right, 0.28f, &right, &center);
            ImGui::DockBuilderSplitNode(center, ImGuiDir_Down, 0.30f, &bottom, &center);
            ImGui::DockBuilderSplitNode(center, ImGuiDir_Left, 0.22f, &left, &center);
            if (mGame)
            {
                ImGuiID above = 0;
                ImGui::DockBuilderSplitNode(left, ImGuiDir_Up, 0.5f, &above, &left);
                ImGui::DockBuilderDockWindow("Game", above);
            }
            ImGui::DockBuilderDockWindow("Viewport", center);
            ImGui::DockBuilderDockWindow("Scene", left);
            ImGui::DockBuilderDockWindow("Render", right);
            ImGui::DockBuilderDockWindow("Debug", right);
            ImGui::DockBuilderDockWindow("Profiler", bottom);
            ImGui::DockBuilderDockWindow(kHtmlProfilerWindow, bottom);
            ImGui::DockBuilderDockWindow("Memory", bottom);
            ImGui::DockBuilderDockWindow("Log", bottom);
            ImGui::DockBuilderFinish(dockspace);
        }
    }
    BuildViewport(deltaSeconds);
    if (mOptions.panels)
    {
        BuildPanels();
    }
    else if (mHtmlView)
    {
        mHtmlView->SetBounds(0, 0, 0, 0, false);
    }
    // Once the window exists (it may take a frame), focus it: a docked window's tab gets selected.
    if (!mFocusWindow.empty() && ImGui::FindWindowByName(mFocusWindow.c_str()))
    {
        ImGui::SetWindowFocus(mFocusWindow.c_str());
        mFocusWindow.clear();
    }
}

void EditorApp::BuildPanels()
{
    if (mGame && mShowGame)
    {
        // A layout saved before there was a game: with the scene's.
        if (const ImGuiWindow* scene = ImGui::FindWindowByName("Scene"); scene && scene->DockId != 0)
        {
            ImGui::SetNextWindowDockID(scene->DockId, ImGuiCond_FirstUseEver);
        }
        mGame->BuildWindow(&mShowGame);
    }
    if (mShowScene)
    {
        BuildScenePanel();
    }
    if (mShowRender)
    {
        BuildRenderPanel();
    }
    if (mShowDebug)
    {
        BuildDebugPanel();
    }
    if (mShowProfiler)
    {
        mDiagnostics.BuildProfiler(&mShowProfiler);
        if (mDiagnostics.TakeReportRequest())
        {
            ExportProfileReport();
        }
    }
    if (mShowHtmlProfiler)
    {
        BuildHtmlProfiler();
    }
    else if (mHtmlView)
    {
        mHtmlView->SetBounds(0, 0, 0, 0, false);
    }
    if (mShowMemory)
    {
        mDiagnostics.BuildMemory(mDevice, &mShowMemory);
    }
    if (mShowLog)
    {
        BuildLogPanel();
    }
    if (mShowImGuiDemo)
    {
        ImGui::ShowDemoWindow(&mShowImGuiDemo);
    }
}

// The profile report of §9.2 in a web view over this panel, refreshed while visible.
void EditorApp::BuildHtmlProfiler()
{
    // A layout saved before this panel existed: dock it next to the ImGui profiler.
    if (const ImGuiWindow* profiler = ImGui::FindWindowByName("Profiler"); profiler && profiler->DockId != 0)
    {
        ImGui::SetNextWindowDockID(profiler->DockId, ImGuiCond_FirstUseEver);
    }
    bool visible = false;
    ImVec2 origin(0.0f, 0.0f), size(0.0f, 0.0f);
    if (ImGui::Begin(kHtmlProfilerWindow, &mShowHtmlProfiler))
    {
        ImGui::Checkbox("Live", &mHtmlLive);
        ImGui::SetItemTooltip("Capture a frame for the page every %.1f s while this panel is visible; the "
                              "profiler's Pause (P) holds it.",
                              mOptions.htmlProfilerInterval);
        ImGui::SameLine();
        if (ImGui::Button("Capture"))
        {
            mReportRequest |= kReportPanel;
        }
        ImGui::SameLine();
        if (ImGui::Button("Open in browser"))
        {
            ExportProfileReport();
        }
        if (mHtmlView)
        {
            ImGui::SameLine();
            ImGui::TextDisabled("%s", mHtmlView->GetStatus().c_str());
        }
        origin = ImGui::GetCursorScreenPos();
        size = ImGui::GetContentRegionAvail();
        if (!mOptions.createHtmlView)
        {
            ImGui::TextWrapped("No web view on this platform: Open in browser shows the same report.");
        }
        else
        {
            if (!mHtmlView)
            {
                mHtmlView = mOptions.createHtmlView();
                mHtmlView->LoadPage(renderer::MakeProfileHtml(json::Value())); // waits for the first capture
            }
            ImGui::Dummy(size); // the page covers this area
            // A popup (a menu, a combo) under the web view would be hidden by it.
            visible = size.x >= 16.0f && size.y >= 16.0f &&
                      !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
            const auto now = std::chrono::steady_clock::now();
            if (visible && mHtmlLive && !mDiagnostics.IsPaused() && !mPendingCapture && mReportRequest == 0 &&
                now - mLastHtmlCapture >= std::chrono::duration<float>(mOptions.htmlProfilerInterval))
            {
                mReportRequest |= kReportPanel;
                mLastHtmlCapture = now;
            }
        }
    }
    ImGui::End();
    if (mHtmlView)
    {
        mHtmlView->SetBounds(int(origin.x), int(origin.y), int(size.x), int(size.y), visible);
    }
}

void EditorApp::BuildMenuBar()
{
    if (!ImGui::BeginMainMenuBar())
    {
        return;
    }
    if (ImGui::BeginMenu("File"))
    {
        if (ImGui::MenuItem("Save screenshot", "F12"))
        {
            SaveScreenshot(std::format("airender_{:03}", mScreenshotCounter++));
        }
        if (ImGui::MenuItem("Export frame profile (HTML)"))
        {
            ExportProfileReport();
        }
        if (ImGui::MenuItem("Capture GPU frame (PIX)", "F11", false, bool(mOptions.captureGpuFrame)))
        {
            CaptureGpuFrame();
        }
        if (!mOptions.captureGpuFrame)
        {
            ImGui::SetItemTooltip("Start the editor with --pix (PIX installed) to capture frames.");
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Quit", "Alt+F4"))
        {
            mQuit = true;
        }
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Scene"))
    {
        if (mGame && ImGui::MenuItem("Game", nullptr, mGameShown))
        {
            StartGame();
        }
        for (const std::string& name : scenes::SceneNames())
        {
            if (ImGui::MenuItem(name.c_str(), nullptr, name == mSceneName))
            {
                LoadScene(name);
            }
        }
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Window"))
    {
        ImGui::MenuItem("All windows", "F1", &mOptions.panels);
        ImGui::Separator();
        if (mGame)
        {
            ImGui::MenuItem("Game", nullptr, &mShowGame);
        }
        ImGui::MenuItem("Scene", nullptr, &mShowScene);
        ImGui::MenuItem("Render", nullptr, &mShowRender);
        ImGui::MenuItem("Debug", nullptr, &mShowDebug);
        ImGui::MenuItem("Profiler", nullptr, &mShowProfiler);
        ImGui::MenuItem(kHtmlProfilerWindow, nullptr, &mShowHtmlProfiler);
        ImGui::MenuItem("Memory", nullptr, &mShowMemory);
        ImGui::MenuItem("Log", nullptr, &mShowLog);
        ImGui::Separator();
        ImGui::MenuItem("ImGui demo", nullptr, &mShowImGuiDemo);
        ImGui::EndMenu();
    }
    const std::string stats =
        std::format("{}{} | {:.1f} fps{} | GPU {} ", mDiagnostics.IsPaused() ? "PROFILER PAUSED | " : "",
                    mDevice.GetCapabilities().adapterName, mDiagnostics.GetFps(), mOptions.vsync ? "" : " (uncapped)",
                    FormatMs(mDiagnostics.GetGpuBusyMs()));
    ImGui::SameLine(ImGui::GetWindowWidth() - ImGui::CalcTextSize(stats.c_str()).x - 12.0f);
    ImGui::TextDisabled("%s", stats.c_str());
    ImGui::EndMainMenuBar();
}

void EditorApp::HandleShortcuts()
{
    if (ImGui::IsKeyPressed(ImGuiKey_F1, false))
    {
        mOptions.panels = !mOptions.panels;
        mFocusWindow = mOptions.panels ? "Viewport" : kFullViewport;
        if (mGame && mOptions.panels)
        {
            mGame->GiveMouseBack(); // the panels are no use without it
        }
    }
    if (ImGui::IsKeyPressed(ImGuiKey_F12, false))
    {
        SaveScreenshot(std::format("airender_{:03}", mScreenshotCounter++));
    }
    if (ImGui::IsKeyPressed(ImGuiKey_F11, false))
    {
        CaptureGpuFrame();
    }
    if (mGame && mGame->IsPlayed())
    {
        return; // the other keys are the game's
    }
    // P is a plain letter: ignore it while a text field has focus.
    if (ImGui::IsKeyPressed(ImGuiKey_Pause, false) ||
        (!ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_P, false)))
    {
        mDiagnostics.SetPaused(!mDiagnostics.IsPaused());
    }
    if (ImGui::GetIO().KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_R, false) && mShaderReload->IsAvailable())
    {
        mShaderReload->RecompileAll();
        mShaderRecompileRequested = true;
    }
}

void EditorApp::BuildViewport(float deltaSeconds)
{
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    bool visible = true;
    if (mOptions.panels)
    {
        visible = ImGui::Begin("Viewport");
    }
    else
    {
        // A window of its own, so that the docked one keeps its place.
        const ImGuiViewport* window = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(window->Pos);
        ImGui::SetNextWindowSize(window->Size);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::Begin(kFullViewport, nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoDocking);
        ImGui::PopStyleVar(2);
    }
    ImGui::PopStyleVar();
    if (!visible)
    {
        mViewportHovered = false;
        ImGui::End();
        return;
    }
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    mPendingWidth = u32(std::max(avail.x * mResolutionScale, 8.0f));
    mPendingHeight = u32(std::max(avail.y * mResolutionScale, 8.0f));

    // Fit the rendered image into the window, keeping its aspect ratio.
    const auto& desc = mRunner->GetDesc();
    const float aspect = float(desc.width) / float(desc.height);
    ImVec2 size = avail;
    if (size.x / std::max(size.y, 1.0f) > aspect)
    {
        size.x = size.y * aspect;
    }
    else
    {
        size.y = size.x / aspect;
    }
    const ImVec2 cursor = ImGui::GetCursorPos();
    ImGui::SetCursorPos(ImVec2(cursor.x + (avail.x - size.x) * 0.5f, cursor.y + (avail.y - size.y) * 0.5f));
    const ImVec2 imageMin = ImGui::GetCursorScreenPos();
    ImGui::Image(ImTextureRef(TextureId(mDevice, mRunner->GetOutput())), size);
    mViewportHovered = ImGui::IsItemHovered();
    if (mGameShown)
    {
        mGame->BuildPicture(imageMin, size);
    }
    const bool flying = !mGameShown || mGame->IsCameraFree();

    // Overlay: progress and the controls hint, unless the picture is to be seen as it is.
    const bool overlaid = flying && mOptions.panels;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    if (overlaid)
    {
        const std::string overlay = DescribePicture();
        draw->AddRectFilled(ImVec2(imageMin.x, imageMin.y),
                            ImVec2(imageMin.x + ImGui::CalcTextSize(overlay.c_str()).x + 12.0f, imageMin.y + 22.0f),
                            IM_COL32(0, 0, 0, 140));
        draw->AddText(ImVec2(imageMin.x + 6.0f, imageMin.y + 4.0f), IM_COL32(230, 230, 230, 255), overlay.c_str());
    }
    if (mShaderFailed)
    {
        const std::string banner =
            std::format("shader compile failed: {}  (see Log; the previous shaders keep running)", mShaderStatus);
        draw->AddRectFilled(ImVec2(imageMin.x, imageMin.y + 24.0f),
                            ImVec2(imageMin.x + ImGui::CalcTextSize(banner.c_str()).x + 12.0f, imageMin.y + 46.0f),
                            IM_COL32(150, 20, 20, 220));
        draw->AddText(ImVec2(imageMin.x + 6.0f, imageMin.y + 28.0f), IM_COL32(255, 235, 235, 255), banner.c_str());
    }
    if (mViewportHovered && overlaid)
    {
        ImGui::SetItemTooltip("WASD/QE: move, hold right mouse: look around, wheel: speed, Shift: fast");
    }
    if (flying)
    {
        UpdateCamera(deltaSeconds);
    }
    ImGui::End();
}

std::string EditorApp::DescribePicture() const
{
    const auto& desc = mRunner->GetDesc();
    std::string text = std::format("{}x{}", desc.width, desc.height);
    if (mRunner->GetRenderWidth() != desc.width || mRunner->GetRenderHeight() != desc.height)
    {
        text = std::format("scene {}x{} -> {}", mRunner->GetRenderWidth(), mRunner->GetRenderHeight(), text);
    }
    if (renderer::RenderFeature* pt = mRunner->FindFeature("raytracing"))
    {
        text += "  " + pt->GetStatus().Dump(0);
    }
    return text + std::format("  |  {:.1f} Mspp/s", mDiagnostics.GetSamplesPerSecond() / 1e6f);
}

void EditorApp::UpdateCamera(float deltaSeconds)
{
    ImGuiIO& io = ImGui::GetIO();
    if (mViewportHovered && io.MouseWheel != 0.0f)
    {
        mMoveSpeed = std::clamp(mMoveSpeed * std::pow(1.2f, io.MouseWheel), 0.01f, 1000.0f);
    }
    // The right mouse button turns the camera; WASD / QE move it without it, while the viewport is hovered or has
    // the focus (not while a text field takes the keys, nor with Ctrl, which the shortcuts hold).
    const bool looking = ImGui::IsMouseDown(ImGuiMouseButton_Right) && (mViewportHovered || io.WantCaptureMouse) &&
                         (mViewportHovered || ImGui::IsMouseDragging(ImGuiMouseButton_Right));
    const bool moving =
        (looking || mViewportHovered || ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)) &&
        !io.WantTextInput && !io.KeyCtrl;
    if (!looking && !moving)
    {
        return;
    }
    renderer::Camera camera = mCamera;
    if (looking)
    {
        const float sensitivity = 0.0035f;
        camera.yaw -= io.MouseDelta.x * sensitivity;
        camera.pitch = std::clamp(camera.pitch - io.MouseDelta.y * sensitivity, -1.55f, 1.55f);
    }
    if (moving)
    {
        renderer::float3 move(0.0f);
        if (ImGui::IsKeyDown(ImGuiKey_W))
        {
            move += camera.Forward();
        }
        if (ImGui::IsKeyDown(ImGuiKey_S))
        {
            move -= camera.Forward();
        }
        if (ImGui::IsKeyDown(ImGuiKey_D))
        {
            move += camera.Right();
        }
        if (ImGui::IsKeyDown(ImGuiKey_A))
        {
            move -= camera.Right();
        }
        if (ImGui::IsKeyDown(ImGuiKey_E))
        {
            move += renderer::float3(0.0f, 1.0f, 0.0f);
        }
        if (ImGui::IsKeyDown(ImGuiKey_Q))
        {
            move -= renderer::float3(0.0f, 1.0f, 0.0f);
        }
        const float speed = mMoveSpeed * (io.KeyShift ? 4.0f : 1.0f) * deltaSeconds;
        camera.position += move * speed;
        if (ImGui::IsKeyPressed(ImGuiKey_B, false))
        {
            ThrowBall();
        }
    }
    mCamera = camera; // the path tracer restarts accumulation when the camera changes
}

void EditorApp::SetWeather(WeatherPreset preset)
{
    if (!mScene || preset == WeatherPreset::Custom)
        return;
    renderer::Sky sky = mInitialSky;
    renderer::Clouds clouds = mInitialClouds;
    if (preset != WeatherPreset::Scene)
    {
        // Keep the scene's light direction in azimuth and the camera's exposure.
        sky.physical = true;
        clouds.flow = 210.0f;
        clouds.flowPeriod = 18.0f;
        clouds.cirrusDepth = 0.40f;
        switch (preset)
        {
        case WeatherPreset::Clear:
            clouds.enabled = false;
            sky.sunElevation = 42.0f;
            sky.aerosolDepth = 0.015f;
            break;
        case WeatherPreset::Fair:
            ConfigureCloudLayer(clouds, CloudLayer::Cumulus, mSceneTop);
            sky.sunElevation = 45.0f;
            sky.aerosolDepth = 0.035f;
            clouds.windSpeed = 10.0f;
            clouds.cirrus = 0.12f;
            break;
        case WeatherPreset::Coastal:
            ConfigureCloudLayer(clouds, CloudLayer::Maritime, mSceneTop);
            sky.sunElevation = 31.0f;
            sky.aerosolDepth = 0.069f;
            clouds.windSpeed = 13.0f;
            clouds.cirrus = 0.34f;
            break;
        case WeatherPreset::Overcast:
            ConfigureCloudLayer(clouds, CloudLayer::Stratocumulus, mSceneTop);
            sky.sunElevation = 38.0f;
            sky.aerosolDepth = 0.12f;
            clouds.windSpeed = 16.0f;
            clouds.cirrus = 0.27f;
            break;
        case WeatherPreset::Towers:
            ConfigureCloudLayer(clouds, CloudLayer::Cumulus, mSceneTop);
            sky.sunElevation = 24.0f;
            sky.aerosolDepth = 0.065f;
            clouds.towering = 0.85f;
            clouds.coverage = 0.54f;
            clouds.windSpeed = 18.0f;
            clouds.cirrus = 0.21f;
            break;
        case WeatherPreset::Sunset:
            ConfigureCloudLayer(clouds, CloudLayer::Cumulus, mSceneTop);
            sky.sunElevation = 7.0f;
            sky.aerosolDepth = 0.035f;
            clouds.coverage = 0.22f;
            clouds.windSpeed = 9.0f;
            clouds.cirrus = 0.46f;
            break;
        default: break;
        }
    }
    mScene->SetSky(sky);
    mScene->SetClouds(clouds);
    mSkyEdit.reset();
    mCloudsEdit.reset();
    mWeather = preset;
}

void EditorApp::SetCloudLayer(CloudLayer layer)
{
    if (!mScene)
        return;
    renderer::Clouds clouds = mScene->Desc().clouds;
    ConfigureCloudLayer(clouds, layer, mSceneTop);
    mScene->SetClouds(clouds);
    mCloudsEdit.reset();
    mWeather = WeatherPreset::Custom;
}

void EditorApp::BuildScenePanel()
{
    if (!ImGui::Begin("Scene", &mShowScene))
    {
        ImGui::End();
        return;
    }
    if (ImGui::BeginCombo("Scene", mSceneName.c_str()))
    {
        for (const std::string& name : scenes::SceneNames())
        {
            if (ImGui::Selectable(name.c_str(), name == mSceneName))
            {
                LoadScene(name);
            }
        }
        ImGui::EndCombo();
    }
    ImGui::Text("%u triangles, %zu instances", mScene->GetTriangleCount(), mScene->Desc().instances.size());
    if (!mScene->Desc().clusterInstances.empty())
    {
        const renderer::ClusterStats clusters = mScene->GetClusterStats();
        ImGui::Text("Clustered: %zu instances, %.1f M triangles resident, %u groups loading",
                    mScene->Desc().clusterInstances.size(), double(clusters.residentTriangles) / 1e6, clusters.loading);
        float pixels = mOptions.clusters.lodPixels;
        float shadowPixels = mOptions.clusters.shadowLodPixels;
        bool changed = ImGui::SliderFloat("LOD error", &pixels, 0.25f, 8.0f, "%.2f px", ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("The error a level of detail may show, in pixels of the render height (below the\n"
                              "output's under DLSS): larger draws and keeps fewer triangles");
        changed |= ImGui::SliderFloat("Shadow LOD error", &shadowPixels, 0.25f, 16.0f, "%.2f px",
                                      ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("The sun's shadow maps' casters (raytracing.raster), in pixels of the output height;\n"
                              "never finer than the view's level of detail");
        if (changed)
        {
            SetClusterLodError(pixels, shadowPixels);
        }
        if (clusters.lodScale > 1.005f)
        {
            ImGui::TextDisabled("Level of detail %.2fx coarser to fit the cluster pools", double(clusters.lodScale));
        }
    }
    ImGui::Text("Geometry %s, %u emissive triangles, light power %.1f",
                renderer::FormatBytes(mScene->GetGeometryBytes()).c_str(), mScene->Get().lightCount,
                mScene->Get().lightPower);
    if (mScene->IsRebuilding())
    {
        ImGui::TextDisabled("rebuilding the sky, clouds or volumes in the background...");
    }

    ImGui::SeparatorText("Camera");
    ImGui::DragFloat3("Position", &mCamera.position.x, 0.01f);
    float yaw = Degrees(mCamera.yaw), pitch = Degrees(mCamera.pitch), fov = Degrees(mCamera.verticalFov);
    if (ImGui::DragFloat("Yaw", &yaw, 0.2f))
    {
        mCamera.yaw = Radians(yaw);
    }
    if (ImGui::DragFloat("Pitch", &pitch, 0.2f, -89.0f, 89.0f))
    {
        mCamera.pitch = Radians(pitch);
    }
    if (ImGui::SliderFloat("Vertical FOV", &fov, 5.0f, 120.0f, "%.1f deg"))
    {
        mCamera.verticalFov = Radians(fov);
    }
    ImGui::SliderFloat("EV100", &mCamera.ev100, -6.0f, 20.0f, "%.2f");
    ImGui::SetItemTooltip("Exposure value at ISO 100. Exposure scale = 1 / (1.2 * 2^EV100).\n"
                          "Sunny day ~15, overcast ~12, office ~7, living room ~5.\n"
                          "With exposure.autoExposure on, the exposure feature meters the frame instead\n"
                          "(exposure.compensation shifts it; its status shows the EV100 it chose).");
    ImGui::DragFloat("Move speed", &mMoveSpeed, 0.05f, 0.01f, 1000.0f, "%.2f m/s", ImGuiSliderFlags_Logarithmic);
    if (ImGui::Button("Reset camera"))
    {
        if (mGameShown)
        {
            mGame->ResetCamera();
        }
        else
        {
            mCamera = mScene->Desc().camera;
            mCamera.position = FromDescription(mCamera.position);
        }
    }

    ImGui::SeparatorText("Weather");
    const char* const presets[] = {"Scene default", "Clear",           "Fair weather", "Coastal breeze",
                                   "Overcast",      "Towering clouds", "Sunset",       "Custom"};
    if (ImGui::BeginCombo("Weather preset", presets[int(mWeather)]))
    {
        for (int i = 0; i < int(WeatherPreset::Custom); ++i)
        {
            if (ImGui::Selectable(presets[i], i == int(mWeather)))
                SetWeather(WeatherPreset(i));
        }
        ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Changes sunlight, haze, cloud cover and wind. Scene default restores the original sky.");
    const auto& c = mScene->Desc().clouds;
    const char* const layers[] = {"Cumulus", "Maritime cumulus", "Stratocumulus", "High cirrus only"};
    const bool highOnly = c.coverage == 0.0f && c.cirrus > 0.0f;
    const int layer = highOnly ? int(CloudLayer::Cirrus) : int(c.profile);
    if (ImGui::BeginCombo("Cloud layer", c.enabled ? layers[layer] : "Off"))
    {
        for (int i = 0; i < int(std::size(layers)); ++i)
        {
            if (ImGui::Selectable(layers[i], c.enabled && i == layer))
                SetCloudLayer(CloudLayer(i));
        }
        ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Changes the cloud shape and height. Use Cirrus below to add high clouds over a layer.");

    ImGui::SeparatorText("Sky");
    renderer::Sky sky = mSkyEdit.value_or(mScene->Desc().sky);
    bool apply = ImGui::Checkbox("Physical sky and sun", &sky.physical);
    ImGui::SetItemTooltip("An Earth-like atmosphere lit by the sun, computed spectrally (docs/architecture.md, "
                          "section 8.9).\nOff: a uniform environment and no sun.");
    bool edited = apply;
    if (sky.physical)
    {
        auto slider = [&](const char* label, float* value, float lo, float hi, const char* format, int flags = 0)
        {
            edited |= ImGui::SliderFloat(label, value, lo, hi, format, flags);
            apply |= ImGui::IsItemDeactivatedAfterEdit();
        };
        slider("Sun elevation", &sky.sunElevation, -10.0f, 90.0f, "%.1f deg");
        slider("Sun azimuth", &sky.sunAzimuth, -180.0f, 180.0f, "%.1f deg");
        slider("Aerosol depth", &sky.aerosolDepth, 0.001f, 2.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("Haze optical depth at 550 nm: 0.005 pristine, 0.05 clear, 0.3 and up hazy.");
        slider("Sun radius", &sky.sunAngularRadius, 0.05f, 5.0f, "%.3f deg", ImGuiSliderFlags_Logarithmic);
        slider("Ground albedo", &sky.groundAlbedo, 0.0f, 1.0f, "%.2f");
        ImGui::SetItemTooltip("Of the planet seen below the horizon, beyond the scene.");
    }
    else
    {
        renderer::float3 env = mScene->Desc().environment;
        float envNits = std::max({env.x, env.y, env.z});
        renderer::float3 envColor = envNits > 0.0f ? env / envNits : renderer::float3(1.0f);
        bool envChanged = ImGui::ColorEdit3("Color##env", &envColor.x, ImGuiColorEditFlags_Float);
        envChanged |=
            ImGui::DragFloat("Radiance (nits)##env", &envNits, 1.0f, 0.0f, 1e6f, "%.1f", ImGuiSliderFlags_Logarithmic);
        if (envChanged)
        {
            mScene->SetEnvironment(envColor * envNits);
        }
    }
    if (apply)
    {
        mScene->SetSky(sky);
        mSkyEdit.reset();
        mWeather = WeatherPreset::Custom;
    }
    else if (edited)
    {
        mSkyEdit = sky;
    }

    ImGui::SeparatorText("Clouds");
    renderer::Clouds clouds = mCloudsEdit.value_or(mScene->Desc().clouds);
    bool applyClouds = ImGui::Checkbox("Volumetric clouds", &clouds.enabled);
    ImGui::SetItemTooltip("A layer of cumulus above the scene, path traced through (docs/architecture.md, "
                          "section 8.10).\nThe physical sky's sun lights them.");
    bool cloudsEdited = applyClouds;
    if (clouds.enabled)
    {
        auto slider = [&](const char* label, float* value, float lo, float hi, const char* format, int flags = 0)
        {
            cloudsEdited |= ImGui::SliderFloat(label, value, lo, hi, format, flags);
            applyClouds |= ImGui::IsItemDeactivatedAfterEdit();
        };
        slider("Coverage", &clouds.coverage, 0.0f, 1.0f, "%.2f");
        ImGui::SetItemTooltip("Fraction of the sky under the clouds' outlines.");
        slider("Cloud base", &clouds.bottom, std::max(mSceneTop + 1.0f, 50.0f), 6000.0f, "%.0f m");
        slider("Cloud tops", &clouds.top, clouds.bottom + 100.0f, 12000.0f, "%.0f m");
        ImGui::SetItemTooltip("The highest tops: the towers of congestus reach up to them; the other cumulus stay "
                              "within 2 km of the base.");
        slider("Towering", &clouds.towering, 0.0f, 1.0f, "%.2f");
        ImGui::SetItemTooltip("The share of the large cumulus that grow into congestus: towers of rising bubbles 2 "
                              "to 5 km over the base\n(as high as the tops let them). 0: fair-weather cumulus only.");
        slider("Extinction", &clouds.extinction, 0.005f, 0.3f, "%.3f /m", ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("Per metre where the density is 1. Cumulus: 0.02 to 0.1 (a mean free path of 10 to "
                              "50 m).\nDenser clouds are whiter, darker below, and slower to render.");
        slider("Droplet size", &clouds.dropletDiameter, 5.0f, 50.0f, "%.1f um");
        ImGui::SetItemTooltip("Effective droplet diameter: shapes the phase function (Jendersie and d'Eon 2023).");
        slider("Shape scale", &clouds.scale, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
        slider("Wind", &clouds.windSpeed, 0.0f, 60.0f, "%.0f m/s");
        slider("Wind heading", &clouds.windHeading, -180.0f, 180.0f, "%.0f deg");
        slider("Flow", &clouds.flow, 0.0f, 800.0f, "%.0f m");
        ImGui::SetItemTooltip("How far the clouds' fringe swirls and rises as it churns in place (0: it only\n"
                              "drifts with the wind).");
        slider("Flow period", &clouds.flowPeriod, 2.0f, 120.0f, "%.0f s", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Time-lapse", &mCloudTimeLapse, 0.0f, 100.0f, "%.1fx",
                           ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetItemTooltip("Scales both wind drift and internal flow in real time. Zero pauses the clouds.");
        if (ImGui::Button("Pause##clouds"))
            mCloudTimeLapse = 0.0f;
        for (int rate : {1, 2, 5, 10})
        {
            ImGui::SameLine();
            if (ImGui::Button(std::format("{}x##clouds", rate).c_str()))
                mCloudTimeLapse = float(rate);
        }
        slider("Cirrus", &clouds.cirrus, 0.0f, 1.0f, "%.2f");
        ImGui::SetItemTooltip("Fraction of the sky under the high cirrus, a thin sheet of ice crystals above the "
                              "layer (0: none).");
        slider("Cirrus altitude", &clouds.cirrusAltitude, clouds.top + 100.0f, 14000.0f, "%.0f m");
        slider("Cirrus depth", &clouds.cirrusDepth, 0.02f, 3.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("Vertical optical depth where the cirrus is thickest (0.03 to 3).");
        int seed = int(clouds.seed);
        cloudsEdited |= ImGui::DragInt("Seed##clouds", &seed, 0.2f, 0, 1 << 20);
        applyClouds |= ImGui::IsItemDeactivatedAfterEdit();
        clouds.seed = u32(std::max(seed, 0));
        applyClouds |= ImGui::Checkbox("Exact phase function", &clouds.exactPhase);
        ImGui::SetItemTooltip("Keep the diffraction peak as scattering (the reference, much noisier in sunlit "
                              "clouds).\nOff: it counts as unscattered light (delta-M scaling), which only changes "
                              "the image within a degree or so of the sun.");
    }
    // A valid layer: above the scene around its camera, at least 100 m (times the shape scale) thick.
    clouds.bottom = std::max(clouds.bottom, mSceneTop + 1.0f);
    clouds.top = std::max(clouds.top, clouds.bottom + 100.0f * clouds.scale);
    clouds.cirrusAltitude = std::max(clouds.cirrusAltitude, clouds.top + 100.0f);
    if (applyClouds)
    {
        mScene->SetClouds(clouds);
        mCloudsEdit.reset();
        mWeather = WeatherPreset::Custom;
    }
    else if (cloudsEdited)
    {
        mCloudsEdit = clouds;
    }

    BuildFogSection();
    BuildDynamicsSection();

    ImGui::SeparatorText("Volumes");
    std::vector<renderer::Volume> volumes = mVolumesEdit.value_or(mScene->Desc().volumes);
    bool applyVolume = false;
    bool volumeEdited = false;
    std::optional<size_t> removeVolume;
    for (size_t i = 0; i < volumes.size(); ++i)
    {
        renderer::Volume& volume = volumes[i];
        ImGui::PushID(int(i));
        const std::string name =
            volume.file.empty() ? std::string("plume") : std::filesystem::path(volume.file).filename().string();
        const bool open =
            ImGui::TreeNodeEx("##volume", ImGuiTreeNodeFlags_DefaultOpen, "Volume %zu: %s", i, name.c_str());
        if (!open)
        {
            ImGui::PopID();
            continue;
        }
        applyVolume |= ImGui::Checkbox("Enabled##volume", &volume.enabled);
        ImGui::SetItemTooltip("A box of voxels among the surfaces that absorbs and scatters light, path traced "
                              "through (docs/architecture.md, section 8.12):\na grid of an OpenVDB file, or a "
                              "procedural plume of smoke. Volumes may overlap.");
        ImGui::SameLine();
        if (ImGui::SmallButton("Remove##volume"))
        {
            removeVolume = i;
        }
        auto text = [&](const char* label, std::string& value)
        {
            char buffer[1024];
            std::snprintf(buffer, sizeof(buffer), "%s", value.c_str());
            if (ImGui::InputText(label, buffer, sizeof(buffer)))
            {
                value = buffer;
                volumeEdited = true;
            }
            applyVolume |= ImGui::IsItemDeactivatedAfterEdit();
        };
        text("OpenVDB file", volume.file);
        ImGui::SetItemTooltip("A .vdb file (aircli vdb FILE lists its grids). Empty: the procedural plume.");
        if (!volume.file.empty())
        {
            text("Grid", volume.grid);
            ImGui::SetItemTooltip("The grid to render; \"density\" falls back to the file's first grid of densities.");
        }
        auto slider = [&](const char* label, float* value, float lo, float hi, const char* format, int flags = 0)
        {
            volumeEdited |= ImGui::SliderFloat(label, value, lo, hi, format, flags);
            applyVolume |= ImGui::IsItemDeactivatedAfterEdit();
        };
        slider("Extinction##volume", &volume.extinction, 0.001f, 1000.0f, "%.3f /m", ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("Per metre where the density is 1. Smoke: 5 to 50; a cloud of hundreds of metres: "
                              "0.02 to 0.1.");
        slider("Albedo##volume", &volume.albedo, 0.0f, 1.0f, "%.3f");
        ImGui::SetItemTooltip("The share of the light a collision scatters rather than absorbs (smoke 0.5 to 0.95, "
                              "clouds 1).");
        slider("Anisotropy", &volume.anisotropy, -0.95f, 0.95f, "%.2f");
        ImGui::SetItemTooltip("Henyey-Greenstein g: 0 scatters evenly, towards 1 forwards (clouds about 0.85).");
        volumeEdited |= ImGui::DragFloat3("Position##volume", &volume.position.x, 0.05f);
        applyVolume |= ImGui::IsItemDeactivatedAfterEdit();
        slider("Size##volume", &volume.size, 0.0f, 5000.0f, volume.size > 0.0f ? "%.2f m" : "as stored",
               ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("Its longest side, its bottom centred on the position.\n0: the file's own size and "
                              "place, moved by the position.");
        int resolution = int(volume.maxResolution);
        volumeEdited |=
            ImGui::SliderInt("Max resolution", &resolution, 8, 2048, "%d voxels", ImGuiSliderFlags_Logarithmic);
        applyVolume |= ImGui::IsItemDeactivatedAfterEdit();
        volume.maxResolution = u32(std::clamp(resolution, 8, 2048));
        ImGui::SetItemTooltip("Longest side on the GPU; larger grids are averaged down.");
        if (volume.file.empty())
        {
            int seed = int(volume.seed);
            volumeEdited |= ImGui::DragInt("Seed##volume", &seed, 0.2f, 0, 1 << 20);
            applyVolume |= ImGui::IsItemDeactivatedAfterEdit();
            volume.seed = u32(std::max(seed, 0));
        }
        const std::string_view error = mScene->VolumeError(i);
        if (!mVolumesEdit && !error.empty())
        {
            ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.3f, 1.0f), "%.*s", int(error.size()), error.data());
        }
        ImGui::TreePop();
        ImGui::PopID();
    }
    if (removeVolume)
    {
        volumes.erase(volumes.begin() + std::ptrdiff_t(*removeVolume));
        applyVolume = true;
    }
    if (volumes.size() < gpu::kMaxVolumes && ImGui::Button("Add volume"))
    {
        // A plume of smoke 2 m tall, a few metres in front of the camera.
        renderer::Volume added{.enabled = true, .size = 2.0f};
        added.position = ToDescription(mCamera.position + mCamera.Forward() * 4.0f);
        added.position.y -= 1.0f;
        volumes.push_back(added);
        applyVolume = true;
    }
    if (applyVolume)
    {
        mScene->SetVolumes(volumes);
        mVolumesEdit.reset();
    }
    else if (volumeEdited)
    {
        mVolumesEdit = volumes;
    }

    ImGui::SeparatorText("Materials");
    const auto& materials = mScene->Desc().materials;
    for (u32 i = 0; i < materials.size(); ++i)
    {
        renderer::Material m = materials[i];
        if (!ImGui::TreeNode(&materials[i], "%s", m.name.c_str()))
        {
            continue;
        }
        bool changed = ImGui::ColorEdit3("Base color", &m.baseColor.x, ImGuiColorEditFlags_Float);
        changed |= ImGui::SliderFloat("Roughness", &m.roughness, 0.0f, 1.0f);
        changed |= ImGui::SliderFloat("Metallic", &m.metallic, 0.0f, 1.0f);
        changed |= ImGui::SliderFloat("Ripples", &m.ripples, 0.0f, 0.15f, "%.3f");
        ImGui::SetItemTooltip("Small waves on still water: the root mean square of their slopes (0: none). The\n"
                              "scene's wind moves them, its speed raises them and its gusts gather them in patches.");
        changed |= ImGui::ColorEdit3("Emission color", &m.emissionColor.x);
        changed |= ImGui::DragFloat("Emission (nits)", &m.emissionNits, 5.0f, 0.0f, 1e7f, "%.1f",
                                    ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::Checkbox("Clear coat", &m.coat);
        ImGui::SetItemTooltip("A clear coat over the material: a rough dielectric over a layer that absorbs.\n"
                              "raytracing.coatModel chooses how the light it lets in and out is evaluated:\n"
                              "1 a random walk (the reference, noisy), 2 an analytic approximation (the default).");
        if (m.coat)
        {
            changed |= ImGui::SliderFloat("Coat roughness", &m.coatRoughness, 0.0f, 1.0f);
            changed |= ImGui::ColorEdit3("Coat color", &m.coatColor.x, ImGuiColorEditFlags_Float);
            m.coatColor = hlsl::saturate(m.coatColor);
            changed |= ImGui::SliderFloat("Flakes", &m.flakes, 0.0f, 1.0f);
            ImGui::SetItemTooltip("Metallic flakes under the coat (car paint): their share of what the light meets\n"
                                  "there, the rest being the material's own colour (its pigment).");
            if (m.flakes > 0.0f)
            {
                changed |= ImGui::SliderFloat("Flake roughness", &m.flakeRoughness, 0.0f, 1.0f);
                changed |= ImGui::ColorEdit3("Flake color", &m.flakeColor.x, ImGuiColorEditFlags_Float);
                m.flakeColor = hlsl::saturate(m.flakeColor);
            }
        }
        if (!m.coat && m.metallic == 0.0f)
        {
            // In centimetres: skin a few millimetres, marble and jade centimetres.
            renderer::float3 radius = m.subsurfaceRadius * 100.0f;
            if (ImGui::DragFloat3("Subsurface radius (cm)", &radius.x, 0.02f, 0.0f, 50.0f, "%.2f"))
            {
                m.subsurfaceRadius = hlsl::max(radius, renderer::float3(0.0f)) * 0.01f;
                changed = true;
            }
            ImGui::SetItemTooltip("Subsurface scattering: how far light spreads beneath the surface per channel\n"
                                  "(0: none). The base colour stays what the material reflects in all.\n"
                                  "raytracing.subsurfaceModel: 1 a random walk inside the mesh (exact, the\n"
                                  "default), 2 Burley's profile.");
            if (m.subsurfaceRadius != renderer::float3(0.0f))
            {
                changed |= ImGui::SliderFloat("Subsurface anisotropy", &m.subsurfaceAnisotropy, 0.0f, 0.9f);
            }
        }
        if (changed)
        {
            mScene->SetMaterial(i, m);
        }
        ImGui::TreePop();
    }
    ImGui::End();
}

void EditorApp::BuildFogSection()
{
    ImGui::SeparatorText("Fog");
    renderer::Fog fog = mScene->Desc().fog;
    bool changed = false;
    auto slider = [&](const char* label, float* value, float lo, float hi, const char* format, int flags = 0)
    { changed |= ImGui::SliderFloat(label, value, lo, hi, format, flags); };
    // Where a new volume or fluid goes: on what lies a few metres ahead of the camera.
    auto ahead = [&](float distance)
    {
        renderer::float3 forward = mCamera.Forward();
        forward.y = 0.0f;
        const float length = hlsl::length(forward);
        forward = length > 1e-3f ? forward / length : renderer::float3(0.0f, 0.0f, -1.0f);
        renderer::float3 p = ToDescription(mCamera.position + forward * distance);
        p.y = ToDescription(mCamera.position).y - 1.7f;
        return p;
    };
    changed |= ImGui::Checkbox("Height fog", &fog.layer.enabled);
    ImGui::SetItemTooltip("Fog that thins with height over the whole scene (docs/architecture.md, section 8.38): the\n"
                          "sun's shafts through it where things shadow it (god rays), the lamps' light in it.\n"
                          "Accumulating, the paths track it; in real time froxels light it (raytracing.fog).");
    if (fog.layer.enabled)
    {
        renderer::FogLayer& l = fog.layer;
        slider("Density##fog", &l.density, 0.0005f, 0.5f, "%.4f /m", ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("Extinction per metre at its height and below: you see about 3 / density metres.");
        slider("Height##fog", &l.height, -100.0f, 500.0f, "%.1f m");
        slider("Falloff##fog", &l.falloff, 0.5f, 500.0f, "%.1f m", ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("Above its height the density falls by e every falloff metres.");
        slider("Albedo##fog", &l.albedo, 0.0f, 1.0f, "%.2f");
        slider("Anisotropy##fog", &l.anisotropy, -0.5f, 0.95f, "%.2f");
        ImGui::SetItemTooltip("Henyey-Greenstein g: water droplets scatter forwards (0.6 - 0.8): bright towards the "
                              "sun.");
        slider("Patchiness##fog", &l.noise, 0.0f, 1.0f, "%.2f");
        slider("Patch size##fog", &l.noiseScale, 1.0f, 200.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        slider("Drift##fog", &fog.drift, 0.0f, 2.0f, "%.2f");
        ImGui::SetItemTooltip("How fast its patches drift with the wind (times the wind's speed).");
    }
    if (ImGui::Button("Add fog volume ahead"))
    {
        renderer::FogVolume v;
        v.position = ahead(8.0f) + renderer::float3(0.0f, 1.5f, 0.0f);
        v.size = {8.0f, 3.0f, 8.0f};
        v.density = 0.3f;
        v.edge = 1.0f;
        fog.volumes.push_back(v);
        changed = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Add fluid ahead"))
    {
        renderer::Fluid f;
        f.position = ahead(10.0f) - renderer::float3(0.0f, 0.2f, 0.0f);
        f.size = {16.0f, 5.0f, 16.0f};
        f.resolution = 64;
        f.density = 0.6f;
        f.initialDensity = 0.7f;
        f.buoyancy = 0.5f;
        f.weight = 0.2f;
        fog.fluids.push_back(f);
        changed = true;
    }
    ImGui::SetItemTooltip("A box of fog a simulation moves (Fluid): the wind carries it, bodies stir it, sources\n"
                          "add to it. Thrown balls and the feet under the camera push it about.");
    for (size_t i = 0; i < fog.volumes.size();)
    {
        renderer::FogVolume& v = fog.volumes[i];
        ImGui::PushID(int(i));
        bool remove = false;
        if (ImGui::TreeNode("Fog volume", "Fog volume %zu", i))
        {
            changed |= ImGui::Checkbox("Enabled", &v.enabled);
            int shape = v.shape == renderer::FogShape::Ellipsoid ? 1 : 0;
            if (ImGui::Combo("Shape", &shape, "Box\0Ellipsoid\0"))
            {
                v.shape = shape == 1 ? renderer::FogShape::Ellipsoid : renderer::FogShape::Box;
                changed = true;
            }
            changed |= ImGui::DragFloat3("Position", &v.position.x, 0.05f);
            changed |= ImGui::DragFloat3("Size", &v.size.x, 0.05f, 0.1f, 1000.0f);
            slider("Yaw", &v.yaw, -180.0f, 180.0f, "%.0f deg");
            slider("Density", &v.density, 0.001f, 5.0f, "%.3f /m", ImGuiSliderFlags_Logarithmic);
            slider("Edge", &v.edge, 0.0f, 10.0f, "%.2f m");
            ImGui::SetItemTooltip("How far in from its surface the density fades in.");
            slider("Albedo", &v.albedo, 0.0f, 1.0f, "%.2f");
            slider("Anisotropy", &v.anisotropy, -0.5f, 0.95f, "%.2f");
            slider("Patchiness", &v.noise, 0.0f, 1.0f, "%.2f");
            slider("Patch size", &v.noiseScale, 0.2f, 50.0f, "%.1f m", ImGuiSliderFlags_Logarithmic);
            remove = ImGui::Button("Remove");
            ImGui::TreePop();
        }
        ImGui::PopID();
        if (remove)
        {
            fog.volumes.erase(fog.volumes.begin() + std::ptrdiff_t(i));
            changed = true;
            continue;
        }
        ++i;
    }
    const renderer::FluidStats stats = mScene->GetFluidStats();
    for (size_t i = 0; i < fog.fluids.size();)
    {
        renderer::Fluid& f = fog.fluids[i];
        ImGui::PushID(int(1000 + i));
        bool remove = false;
        if (ImGui::TreeNode("Fluid", "Fluid %zu", i))
        {
            changed |= ImGui::Checkbox("Enabled", &f.enabled);
            changed |= ImGui::DragFloat3("Position", &f.position.x, 0.05f);
            ImGui::SetItemTooltip("The centre of its bottom face. Changing the box starts the simulation again.");
            changed |= ImGui::DragFloat3("Size", &f.size.x, 0.05f, 1.0f, 200.0f);
            int resolution = int(f.resolution);
            if (ImGui::SliderInt("Resolution", &resolution, 16, 160))
            {
                f.resolution = u32(resolution);
                changed = true;
            }
            ImGui::SetItemTooltip("Cells along its longest side.");
            slider("Density", &f.density, 0.01f, 10.0f, "%.2f /m", ImGuiSliderFlags_Logarithmic);
            slider("Albedo", &f.albedo, 0.0f, 1.0f, "%.2f");
            slider("Anisotropy", &f.anisotropy, -0.5f, 0.95f, "%.2f");
            slider("Buoyancy", &f.buoyancy, 0.0f, 10.0f, "%.2f");
            slider("Weight", &f.weight, 0.0f, 2.0f, "%.2f");
            ImGui::SetItemTooltip("Cold fog sinks and pools in hollows.");
            slider("Vorticity", &f.vorticity, 0.0f, 10.0f, "%.2f");
            slider("Dissipation", &f.dissipation, 0.0f, 1.0f, "%.3f /s");
            slider("Wind drag", &f.windDrag, 0.0f, 2.0f, "%.2f /s");
            slider("Initial layer", &f.initialDensity, 0.0f, 1.0f, "%.2f");
            changed |= ImGui::Checkbox("Bodies stir it", &f.bodies);
            if (ImGui::Button("Add source"))
            {
                f.sources.push_back({.position = f.position + renderer::float3(0.0f, 0.5f, 0.0f), .radius = 0.6f});
                changed = true;
            }
            for (size_t s = 0; s < f.sources.size();)
            {
                renderer::FluidSource& src = f.sources[s];
                ImGui::PushID(int(s));
                ImGui::Text("Source %zu", s);
                changed |= ImGui::DragFloat3("Position", &src.position.x, 0.05f);
                slider("Radius", &src.radius, 0.05f, 5.0f, "%.2f m");
                slider("Rate", &src.rate, 0.0f, 10.0f, "%.2f /s");
                slider("Heat", &src.temperature, 0.0f, 10.0f, "%.2f /s");
                changed |= ImGui::DragFloat3("Velocity", &src.velocity.x, 0.05f);
                const bool drop = ImGui::Button("Remove source");
                ImGui::PopID();
                if (drop)
                {
                    f.sources.erase(f.sources.begin() + std::ptrdiff_t(s));
                    changed = true;
                    continue;
                }
                ++s;
            }
            remove = ImGui::Button("Remove fluid");
            ImGui::TreePop();
        }
        ImGui::PopID();
        if (remove)
        {
            fog.fluids.erase(fog.fluids.begin() + std::ptrdiff_t(i));
            changed = true;
            continue;
        }
        ++i;
    }
    if (!fog.fluids.empty())
    {
        ImGui::TextDisabled("%u fluids, %u cells, %u steps this frame%s", stats.fluids, stats.cells, stats.steps,
                            stats.simulated ? "" : " (not simulated: no shaders)");
    }
    if (changed)
    {
        mScene->SetFog(fog);
    }
}

void EditorApp::BuildDynamicsSection()
{
    ImGui::SeparatorText("Wind and leaves");
    const renderer::Dynamics& dynamics = mScene->Desc().dynamics;
    renderer::Wind wind = dynamics.wind;
    bool windChanged = ImGui::SliderFloat("Wind speed", &wind.speed, 0.0f, 20.0f, "%.1f m/s");
    ImGui::SetItemTooltip("The mean wind 2 m above the ground (0: still air; docs/architecture.md, section 8.28).\n"
                          "Near the ground it blows slower, in gusts and eddies: dry leaves start to slide in\n"
                          "it from about 4 m/s and fly about from about 7 m/s.");
    windChanged |= ImGui::SliderFloat("Wind direction", &wind.heading, -180.0f, 180.0f, "%.0f deg");
    ImGui::SetItemTooltip("Where it blows to, in degrees from +x towards +z.");
    windChanged |= ImGui::SliderFloat("Gustiness", &wind.gustiness, 0.0f, 1.5f, "%.2f");
    ImGui::SetItemTooltip("The gusts' spread of the speed, relative to the mean.");
    windChanged |= ImGui::SliderFloat("Turbulence", &wind.turbulence, 0.0f, 1.0f, "%.2f");
    ImGui::SetItemTooltip("The eddies' speeds, relative to the gusting mean: they swirl the leaves about.");
    if (windChanged)
    {
        mScene->SetWind(wind);
    }
    if (mScene->Desc().forest)
    {
        ImGui::TextDisabled("A forest's plants sway in this wind; it takes no leaves, balls or walker.");
        return;
    }
    if (mGameShown)
    {
        ImGui::TextDisabled("A game says itself what there is: no leaves, balls or walker from here.");
        return;
    }
    bool walker = dynamics.walker;
    if (ImGui::Checkbox("Feet under the camera", &walker))
    {
        mScene->SetWalker(walker);
    }
    ImGui::SetItemTooltip("A walker's feet step on the ground under the camera (within 2.5 m of it) as the camera\n"
                          "moves, and kick the leaves they meet aside.");
    if (dynamics.ballCount > 0)
    {
        ImGui::SameLine();
        if (ImGui::Button("Throw a ball"))
        {
            ThrowBall();
        }
        ImGui::SetItemTooltip("From the camera along its view (B in the viewport): it bounces and rolls through the\n"
                              "leaves, and pushes them and the air about.");
    }
    ImGui::SliderInt("Leaves to drop", &mDropCount, 50, 5000, "%d", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Drop radius", &mDropRadius, 0.5f, 10.0f, "%.1f m", ImGuiSliderFlags_Logarithmic);
    if (ImGui::Button("Drop leaves ahead"))
    {
        DropLeaves(u32(mDropCount), mDropRadius);
    }
    ImGui::SetItemTooltip("Loads the scene again with that many dry leaves dropped onto what lies below a disc\n"
                          "ahead of the camera, kept until another scene loads.");
    if (!mLeafDrops.empty())
    {
        ImGui::SameLine();
        if (ImGui::Button("Clear leaves"))
        {
            ClearLeaves();
        }
    }
    const renderer::DynamicsStats stats = mScene->GetDynamicsStats();
    if (dynamics.leafCount > 0 && stats.simulated)
    {
        ImGui::Text("%u leaves: %u stirring, %u in the air (fastest %.1f m/s)", stats.leaves, stats.awakeLeaves,
                    stats.airborneLeaves, double(stats.fastestLeaf));
    }
    else if (dynamics.Any() && !stats.simulated)
    {
        ImGui::TextDisabled("The dynamics need ray tracing: everything stays where it lies.");
    }
}

void EditorApp::BuildRenderPanel()
{
    if (!ImGui::Begin("Render", &mShowRender))
    {
        ImGui::End();
        return;
    }
    const auto& desc = mRunner->GetDesc();
    ImGui::Text("Backend %s on %s", rhi::ToString(mDevice.GetBackend()), mDevice.GetCapabilities().adapterName.c_str());
    ImGui::Text("Resolution %ux%u", desc.width, desc.height);
    ImGui::Checkbox("VSync", &mOptions.vsync);
    ImGui::SetItemTooltip("Off: frames are presented as fast as the GPU renders them (uncapped frame rate).");
    ImGui::Checkbox("Lock resolution", &mLockResolution);
    ImGui::SetItemTooltip("Unlocked, the render resolution follows the viewport size.");
    ImGui::SliderFloat("Resolution scale", &mResolutionScale, 0.25f, 2.0f, "%.2f");

    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    const bool nrdAvailable = IsNrdAvailable();
    const bool dlssAvailable = registry.Find("dlss") != nullptr;
    if (nrdAvailable || dlssAvailable)
    {
        constexpr const char* kNames[] = {"Accumulate (no denoiser)", "NRD (real time)", "DLSS Ray Reconstruction"};
        const Denoiser denoiser = GetDenoiser();
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 12.0f);
        if (ImGui::BeginCombo("Denoiser", kNames[u32(denoiser)]))
        {
            for (u32 i = 0; i < std::size(kNames); ++i)
            {
                if ((i == u32(Denoiser::Nrd) && !nrdAvailable) || (i == u32(Denoiser::Dlss) && !dlssAvailable))
                {
                    continue;
                }
                if (ImGui::Selectable(kNames[i], i == u32(denoiser)))
                {
                    SetDenoiser(Denoiser(i));
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SetItemTooltip("Accumulate: the frames average while nothing moves (moving restarts them).\n"
                              "NRD: single jittered frames denoised by NVIDIA's NRD (RELAX), edges by TAA.\n"
                              "DLSS Ray Reconstruction: denoises, anti-aliases and upscales (NVIDIA RTX).");
        if (denoiser == Denoiser::Dlss)
        {
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 10.0f);
            const u32 resolved = ResolveDlssMode(mOptions.dlssMode, mRunner->GetDesc().height);
            const std::string current = mOptions.dlssMode == kDlssAuto
                                            ? std::string("Auto (") + kDlssModes[resolved].name + ")"
                                            : std::string(kDlssModes[mOptions.dlssMode].name);
            if (ImGui::BeginCombo("DLSS mode", current.c_str()))
            {
                for (u32 i = 0; i < std::size(kDlssModes); ++i)
                {
                    if (ImGui::Selectable(kDlssModes[i].name, i == mOptions.dlssMode))
                    {
                        SetDlssMode(i);
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::SetItemTooltip("The path tracer renders at the mode's fraction of the viewport and Ray\n"
                                  "Reconstruction denoises and upscales. DLAA renders at full size: best quality,\n"
                                  "highest cost. Quality traces 44%% of the pixels with nearly the same image.");
        }
        // ReSTIR on and off, for comparison (raytracing.restirDi / restirGi: 1 in real time, 0 off).
        bool restirDi = GetParameter("raytracing", "restirDi") != "0";
        if (ImGui::Checkbox("ReSTIR DI", &restirDi))
        {
            SetParameter("raytracing.restirDi", restirDi ? "1" : "0");
        }
        ImGui::SetItemTooltip("Direct light from emissive triangles resampled across pixels and frames; off:\n"
                              "one light sample per pixel. (The sun is sampled directly either way.)");
        ImGui::SameLine();
        // The hybrid frame's GI is ray traced in its place.
        bool hybrid = IsHybrid();
        ImGui::BeginDisabled(hybrid);
        bool restirGi = GetParameter("raytracing", "restirGi") != "0";
        if (ImGui::Checkbox("ReSTIR GI", &restirGi))
        {
            SetParameter("raytracing.restirGi", restirGi ? "1" : "0");
        }
        ImGui::EndDisabled();
        ImGui::SetItemTooltip(hybrid ? "Indirect light resampled across pixels and frames. Stands aside while Hybrid\n"
                                       "is on: its GI is ray traced instead."
                                     : "Indirect light resampled across pixels and frames; off: one path per pixel.");
        if (ImGui::Checkbox("Hybrid", &hybrid))
        {
            SetHybrid(hybrid);
        }
        ImGui::SetItemTooltip("Real time: the first surface rasterized, its direct light computed over it with the\n"
                              "sun's shadows from rays across its disc denoised as visibility, its GI ray traced, its\n"
                              "reflections screen-space and traced (raytracing.hybrid). Accumulating it stands aside\n"
                              "for the path tracer, the reference. Off: the paths light every surface.");
        if (const std::string fallback = GetHybridFallback(); !fallback.empty())
        {
            ImGui::SameLine();
            ImGui::TextDisabled("(off: %s)", fallback.c_str());
        }
        if (denoiser == Denoiser::Nrd)
        {
            bool denoiseDirect = GetParameter("raytracing", "denoiseDirect") == "true";
            if (ImGui::Checkbox("Denoise direct light", &denoiseDirect))
            {
                SetParameter("raytracing.denoiseDirect", denoiseDirect ? "true" : "false");
            }
            ImGui::SetItemTooltip("The first surface's direct light (the sun, emissive triangles) goes to NRD with\n"
                                  "the indirect light: smooth shadows. Off: it passes NRD, TAA alone smooths it.");
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 10.0f);
            ImGui::SliderFloat("Render scale", &mRenderScale, 0.33f, 1.0f, "%.2f");
            if (ImGui::IsItemDeactivatedAfterEdit())
            {
                CreateRunner(desc.width, desc.height);
            }
            ImGui::SetItemTooltip("The path tracer renders at this fraction of the viewport's width and height and\n"
                                  "TAA upsamples: 0.67 renders 44%% of the pixels, about half the frame time, with\n"
                                  "nearly the same image. Resolution scale above sizes the viewport itself.");
            bool giOnly = GetParameter("nrd", "view") == "1";
            if (ImGui::Checkbox("GI only (denoised)", &giOnly))
            {
                SetParameter("nrd.view", giOnly ? "1" : "0");
                // The view shows NRD's signals: the direct light leaves them meanwhile.
                if (giOnly)
                {
                    mDenoiseDirectBeforeGiView = GetParameter("raytracing", "denoiseDirect");
                    SetParameter("raytracing.denoiseDirect", "false");
                }
                else if (!mDenoiseDirectBeforeGiView.empty())
                {
                    SetParameter("raytracing.denoiseDirect", mDenoiseDirectBeforeGiView);
                }
            }
            ImGui::SetItemTooltip("Shows the global illumination alone: the light the surfaces reflect after one\n"
                                  "bounce or more, as NRD denoised it (raytracing.debugView 9 shows it before).");
        }
    }
    ImGui::SeparatorText("Render Settings");
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::InputTextWithHint("##filter", "Find a category or setting", mParameterFilter, sizeof(mParameterFilter));
    const std::string_view filter = mParameterFilter;
    bool matched = false;
    for (const std::string& name : mActiveFeatures)
    {
        renderer::RenderFeature* feature = mRunner->FindFeature(name);
        if (!feature)
        {
            continue;
        }
        ImGui::PushID(name.c_str());
        matched |= EditParameters(name, feature->Parameters(), filter,
                                  [&](std::string_view parameter) { return IsEditedElsewhere(name, parameter); });
        ImGui::PopID();
    }
    if (!matched && !filter.empty())
        ImGui::TextDisabled("No matching settings");
    if (filter.empty())
    {
        BuildShaderSection();
        if (ImGui::CollapsingHeader("Feature Status"))
        {
            for (const auto& name : mActiveFeatures)
            {
                if (auto* feature = mRunner->FindFeature(name))
                {
                    const std::string status = feature->GetStatus().Dump(2);
                    if (status != "null" && ImGui::TreeNode(name.c_str()))
                    {
                        ImGui::TextDisabled("%s", status.c_str());
                        ImGui::TreePop();
                    }
                }
            }
        }
    }
    ImGui::End();
}

bool EditorApp::IsEditedElsewhere(std::string_view feature, std::string_view parameter)
{
    // The Render panel's denoiser controls and the Debug panel's views and checks.
    static constexpr std::pair<std::string_view, std::string_view> kElsewhere[] = {{"raytracing", "accumulate"},
                                                                                   {"raytracing", "restirDi"},
                                                                                   {"raytracing", "restirGi"},
                                                                                   {"raytracing", "denoiseDirect"},
                                                                                   {"raytracing", "debugView"},
                                                                                   {"raytracing", "debugScale"},
                                                                                   {"raytracing", "furnace"},
                                                                                   {"raytracing", "nee"},
                                                                                   {"raytracing", "hybrid"},
                                                                                   {"nrd", "enabled"},
                                                                                   {"nrd", "view"}};
    return std::find(std::begin(kElsewhere), std::end(kElsewhere), std::pair(feature, parameter)) !=
           std::end(kElsewhere);
}

void EditorApp::BuildShaderSection()
{
    ImGui::SeparatorText("Shaders");
    if (!mShaderReload->IsAvailable())
    {
        ImGui::TextDisabled("Hot reload unavailable: %s", mShaderReload->GetUnavailableReason().c_str());
        return;
    }
    ImGui::Checkbox("Hot reload", &mShaderHotReload);
    ImGui::SetItemTooltip("Watching %zu source files for %zu shaders. New entry points in registered folders are\n"
                          "discovered automatically. Saving a file recompiles the shaders that use it\n"
                          "with the build's dxc command line and reloads them. A compile error keeps the\n"
                          "previous shaders running and is listed in the Log.",
                          mShaderReload->GetWatchedFileCount(), mShaderReload->GetShaderCount());
    ImGui::SameLine();
    if (ImGui::Button("Recompile all"))
    {
        mShaderReload->RecompileAll();
        mShaderRecompileRequested = true;
    }
    ImGui::SetItemTooltip("Ctrl+R");
    if (mShaderReload->IsCompiling())
    {
        ImGui::SameLine();
        ImGui::TextDisabled("compiling...");
    }
    if (!mShaderStatus.empty())
    {
        ImGui::TextColored(mShaderFailed ? ImVec4(1.0f, 0.4f, 0.35f, 1.0f) : ImVec4(0.5f, 0.9f, 0.5f, 1.0f), "%s",
                           mShaderStatus.c_str());
    }
}

void EditorApp::BuildDebugPanel()
{
    if (!ImGui::Begin("Debug", &mShowDebug))
    {
        ImGui::End();
        return;
    }
    renderer::RenderFeature* pt = mRunner->FindFeature("raytracing");
    if (pt)
    {
        // raytracing.debugView values, in two lists: what any renderer could show of the surfaces and volumes,
        // and what only the path tracer has (its light by path, its acceleration structure, its GI's
        // references).
        struct ViewEntry
        {
            const char* name;
            u32 value;
            const char* tooltip;
        };
        static const ViewEntry kSurfaceViews[] = {
            {"Off", 0, nullptr},
            {"Normals", 1, nullptr},
            {"Base color", 2, nullptr},
            {"Roughness", 3, nullptr},
            {"Metallic", 4, nullptr},
            {"Depth", 5, "Distance to the first hit / debug scale."},
            {"Volume steps", 11, "The real-time volumes' ray march: lit steps / debug scale."},
            {"Volume rate", 12, "The march's lighting rate: blue every pixel, green per 2 x 2, red per 4 x 4."},
            {"Volumes per ray", 13, nullptr}};
        static const ViewEntry kPathTracerViews[] = {
            {"Lit", 0, nullptr},
            {"Intersections", 6, "Triangles the camera ray's traversal tested (heatmap)."},
            {"Bounces", 7, "Path length / max bounces (heatmap)."},
            {"Direct light", 8, "Paths of at most one bounce: emission and direct light."},
            {"Indirect light", 9, "The rest: the global illumination (noisy; Denoiser > GI only shows it denoised)."},
            {"External GI", 15, "The light an external GI (probegi) adds: its reference."},
            {"GI irradiance", 16,
             "That light's diffuse irradiance / pi, as if the surfaces were white (probegi view 2's reference).\n"
             "Denoised by NRD in real time; accumulated, the converged reference."},
            {"GI specular", 17,
             "That light's specular part before the specular albedo (probegi view 3's reference).\n"
             "Denoised by NRD in real time; accumulated, the converged reference."},
            {"Clusters", 18, "Each cluster of the clustered meshes in a colour of its own (other meshes grey)."},
            {"Cluster LOD level", 19,
             "The level of detail each clustered triangle comes from: blue the original triangles, through cyan,\n"
             "green and yellow to red 8 levels coarser (other meshes grey)."},
            {"Triangles", 20, "Each triangle in a colour of its own: how dense the geometry is on screen."},
            {"Virtual shadow pages", 21,
             "With a rasterized first surface, the sun's virtual shadow maps: the level each pixel reads (blue the\n"
             "finest, through green to red 8 levels coarser), page borders dark, pages rendered this frame bright,\n"
             "missing ones magenta."},
            {"Alpha tests", 22,
             "The alpha tests of the camera ray and of a ray from its first hit to the sun / debug scale: what the\n"
             "opacity micromaps leave to the shaders (aircli --no-opacity-micromaps turns them off to compare)."}};
        u32* view = nullptr;
        float* scale = nullptr;
        bool* furnace = nullptr;
        bool* nee = nullptr;
        for (const auto& entry : pt->Parameters().Entries())
        {
            if (entry.name == "debugView")
            {
                view = *std::get_if<u32*>(&entry.value);
            }
            else if (entry.name == "debugScale")
            {
                scale = *std::get_if<float*>(&entry.value);
            }
            else if (entry.name == "furnace")
            {
                furnace = *std::get_if<bool*>(&entry.value);
            }
            else if (entry.name == "nee")
            {
                nee = *std::get_if<bool*>(&entry.value);
            }
        }
        bool changed = false;
        // One combo per list; a view of the other list shows as the first entry.
        auto viewCombo = [&](const char* label, std::span<const ViewEntry> entries)
        {
            const ViewEntry* current = &entries[0];
            for (const ViewEntry& entry : entries)
            {
                current = *view == entry.value ? &entry : current;
            }
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 12.0f);
            if (ImGui::BeginCombo(label, current->name))
            {
                for (const ViewEntry& entry : entries)
                {
                    if (ImGui::Selectable(entry.name, &entry == current))
                    {
                        *view = entry.value;
                        changed = true;
                    }
                    if (entry.tooltip)
                    {
                        ImGui::SetItemTooltip("%s", entry.tooltip);
                    }
                }
                ImGui::EndCombo();
            }
        };
        if (view)
        {
            ImGui::SeparatorText("View");
            viewCombo("Surfaces and volumes", kSurfaceViews);
            ImGui::SeparatorText("Path tracer view");
            viewCombo("Path tracer", kPathTracerViews);
            if (scale)
            {
                ImGui::SetNextItemWidth(ImGui::GetFontSize() * 12.0f);
                changed |= ImGui::DragFloat("Heatmap scale", scale, 0.05f, 1e-3f, 1e6f, "%.3f",
                                            ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
                ImGui::SetItemTooltip("Full scale of the depth (metres), intersection and volume step views.");
            }
        }
        ImGui::SeparatorText("Energy and sampling checks");
        if (furnace && ImGui::Checkbox("White furnace", furnace))
        {
            changed = true;
        }
        ImGui::SetItemTooltip("Every material white, lights off, environment mapped to 18%% grey.\n"
                              "An energy-conserving renderer shows a flat grey image: darker objects lose\n"
                              "energy, brighter ones create it. Best with Scene > furnace.");
        if (nee && ImGui::Checkbox("Next event estimation + MIS", nee))
        {
            changed = true;
        }
        ImGui::SetItemTooltip("Off: BSDF sampling only. Both converge to the same image; NEE is less noisy.");
        if (changed)
        {
            pt->Parameters().Touch();
        }
    }
    ImGui::SeparatorText("Frame");
    const auto& stats = mLastResult.graphStats;
    ImGui::Text("Render graph: %u passes (%u culled), %u barriers, %u command lists", stats.passCount,
                stats.culledPassCount, stats.barrierCount, stats.commandListCount);
    ImGui::Text("Transient memory: %s (%s without aliasing)", renderer::FormatBytes(stats.transientHeapSize).c_str(),
                renderer::FormatBytes(stats.transientBytesUnaliased).c_str());
    if (mRunner)
    {
        rdg::RenderGraph::Config config = mRunner->GetDesc().graphConfig;
        if (ImGui::Checkbox("Async compute", &config.enableAsyncCompute))
        {
            mRunner->SetGraphConfig(config);
        }
        ImGui::SetItemTooltip("Run passes marked AsyncCompute on the compute queue, overlapping graphics work.\n"
                              "Off: they run on the graphics queue in declaration order (for A/B timing).");
        ImGui::SameLine();
        ImGui::TextDisabled("%u async passes, %u submissions, %u queue waits", stats.asyncComputePassCount,
                            stats.submissionCount, stats.queueWaitCount);
        const auto& pool = mLastResult.transientPool;
        ImGui::Text("Transients: %u in %s (%s unaliased); pool %u heaps, %s, %u resources",
                    stats.transientResourceCount, renderer::FormatBytes(stats.transientHeapSize).c_str(),
                    renderer::FormatBytes(stats.transientBytesUnaliased).c_str(), pool.heaps,
                    renderer::FormatBytes(pool.heapBytes).c_str(), pool.resources);
        ImGui::SetItemTooltip("Transient memory comes from a pool kept across frames: this frame created %u heaps and "
                              "%u resources and reused %u resources of earlier frames.",
                              stats.transientHeapsCreated, stats.transientResourcesCreated,
                              stats.transientResourcesReused);
    }
    ImGui::Text("Validation errors this frame: %zu", mLastResult.validationErrors.size());
    ImGui::End();
}

void EditorApp::BuildLogPanel()
{
    if (!ImGui::Begin("Log", &mShowLog))
    {
        ImGui::End();
        return;
    }
    if (ImGui::Button("Clear"))
    {
        std::lock_guard lock(mLogMutex);
        mLog.clear();
    }
    ImGui::SameLine();
    ImGui::Checkbox("Auto-scroll", &mLogAutoScroll);
    ImGui::BeginChild("lines", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar);
    {
        std::lock_guard lock(mLogMutex);
        for (const LogLine& line : mLog)
        {
            const ImVec4 color = line.level >= LogLevel::Error     ? ImVec4(1.0f, 0.4f, 0.35f, 1.0f)
                                 : line.level == LogLevel::Warning ? ImVec4(1.0f, 0.8f, 0.3f, 1.0f)
                                                                   : ImGui::GetStyleColorVec4(ImGuiCol_Text);
            ImGui::TextColored(color, "%s", line.text.c_str());
        }
    }
    if (mLogAutoScroll && ImGui::GetScrollY() >= ImGui::GetScrollMaxY())
    {
        ImGui::SetScrollHereY(1.0f);
    }
    ImGui::EndChild();
    ImGui::End();
}

} // namespace air::editor
