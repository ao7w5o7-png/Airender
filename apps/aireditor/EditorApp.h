#pragma once

// The editor's platform-independent core: owns the scene, the camera and the FrameRunner, builds
// every ImGui window and drives one frame at a time. The platform layer (MainWin32.cpp) only
// provides the window, the swapchain and the ImGui backends; tests drive it headless on the Null
// device.
//
//   EditorApp app(device, tasks, options);
//   per frame: ImGui::NewFrame(); app.BuildUi(dt); ImGui::Render();
//              app.RenderFrame([&](FrameContext& c) { /* add the swapchain UI pass */ });

#include "DiagnosticsPanels.h"
#include "HtmlView.h"
#include "ParticlePanel.h"

#include "air/core/Image.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/FrameRunner.h"
#include "air/renderer/Scene.h"
#include "air/renderer/ShaderHotReload.h"
#include "air/scenes/Scenes.h"
#include "air/stage/Player.h"

#include <chrono>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct ImFont;

namespace air::editor
{

class GameView;

// DLSS Ray Reconstruction modes: output / render ratio as in NGX (DLAA renders at the output size). Auto picks
// one by the output's height as NVIDIA recommends: Quality up to 1080 lines, Balanced up to 1440, Performance
// above (a maximized editor on a 4K display, 2576 x 1683, traced 1717 x 1122 in Quality: 35 ms a frame of Zorah).
struct DlssMode
{
    const char* name;
    float renderScale; // 0: Auto
};
inline constexpr DlssMode kDlssModes[] = {
    {"DLAA", 1.0f},        {"Quality", 1.0f / 1.5f},           {"Balanced", 0.58f},
    {"Performance", 0.5f}, {"Ultra Performance", 1.0f / 3.0f}, {"Auto", 0.0f},
};
inline constexpr u32 kDlssAuto = 5;
// The mode `mode` is at an output `height` lines tall (Auto's choice, else itself).
inline u32 ResolveDlssMode(u32 mode, u32 height)
{
    return mode != kDlssAuto ? mode : height <= 1080 ? 1u : height <= 1440 ? 2u : 3u;
}

struct EditorOptions
{
    std::filesystem::path shaderRoot = AIR_DEFAULT_SHADER_DIR;
    std::string scene = "cornell_box";
    // NRD denoises real-time frames and TAA smooths their edges by default (where they run: D3D12);
    // "dlss" is inserted in their place when chosen. particles draws the scene's sprites over the finished frame;
    // exposure adapts the exposure to the view and moves bright and dark regions towards middle grey before the tone
    // curve.
    std::vector<std::string> features = {"raytracing", "nrd", "taa", "particles", "exposure", "tonemap"};
    u32 width = 1280; // initial render resolution; follows the viewport afterwards
    u32 height = 720;
    bool vsync = true;        // off: present as fast as possible (uncapped frame rate, tearing when supported)
    u32 dlssMode = kDlssAuto; // index into kDlssModes, used while dlss is enabled
    // Opens a written file (the profile report) in the system's default application. Unset in tests.
    std::function<void(const std::filesystem::path&)> openFile;
    std::filesystem::path profileDirectory = "out/profiles"; // where ExportProfileReport() writes
    // Captures the GPU's next frame into a file (PIX's capturer, aireditor --pix); unset, there is no capture.
    std::function<bool(const std::filesystem::path&)> captureGpuFrame;
    std::filesystem::path captureDirectory = "out/captures"; // where CaptureGpuFrame() writes
    // The web view of the HTML profiler panel (WebView2 on Windows); unset, the panel offers the browser.
    std::function<std::unique_ptr<HtmlView>()> createHtmlView;
    float htmlProfilerInterval = 1.0f; // seconds between the panel's live captures
    std::string focusWindow;           // a window brought to front at startup (selects its dock tab)
    // Feature parameters set at startup ("feature.parameter", value), as aircli's --set.
    std::vector<std::pair<std::string, std::string>> parameters;
    // Rebuilds of the sky, the clouds and the volumes run as Background tasks while the previous ones
    // are drawn (renderer::Scene::SetAsyncRebuilds): moving their sliders does not stall the frame.
    bool asyncSceneRebuilds = true;
    // How clustered meshes are drawn and streamed, given to every scene loaded; the Scene panel edits the levels
    // of detail's errors (SetClusterLodError).
    renderer::ClusterSettings clusters;
    // A scene under the physical sky without clouds of its own gets the default layer of cumulus over it
    // (renderer::Clouds, docs/architecture.md §8.10), its base above the scene's highest point; the Scene panel's
    // checkbox takes it away. aireditor --no-clouds: none.
    bool defaultClouds = true;
    // A game made of scripts in place of `scene`: its scripts, its assets and what it is heard through
    // (docs/architecture.md §12.4). They are watched, and changed ones are taken over while it runs.
    std::optional<stage::PlayerDesc> game;
    ImFont* gameFont = nullptr; // of the words that a game writes over its picture; null: the panels' own
    bool panels = true;         // off: the viewport fills the window, until F1 brings the panels
};

inline constexpr const char* kHtmlProfilerWindow = "Profiler (HTML)";

struct LogLine
{
    LogLevel level = LogLevel::Info;
    std::string text;
};

class EditorApp
{
public:
    EditorApp(rhi::Device& device, TaskSystem& tasks, EditorOptions options);
    ~EditorApp();
    EditorApp(const EditorApp&) = delete;
    EditorApp& operator=(const EditorApp&) = delete;

    // Builds all windows. Call between ImGui::NewFrame() and ImGui::Render().
    void BuildUi(float deltaSeconds);
    // Updates the scene, renders a frame and lets `uiPass` add passes (the swapchain UI) to the graph.
    void RenderFrame(const std::function<void(renderer::FrameContext&)>& uiPass = {});

    bool WantsQuit() const { return mQuit; }
    // Presentation sync chosen in the UI; the platform layer applies it to its swapchain.
    bool GetVsync() const { return mOptions.vsync; }
    void SetVsync(bool vsync) { mOptions.vsync = vsync; }
    DiagnosticsPanels& Diagnostics() { return mDiagnostics; }
    ParticlePanel& Particles() { return *mParticlePanel; }
    rhi::TextureHandle GetOutput() const { return mRunner ? mRunner->GetOutput() : rhi::TextureHandle{}; }
    renderer::FrameRunner* GetRunner() const { return mRunner.get(); }
    const renderer::Scene* GetScene() const { return mScene.get(); }
    renderer::Camera& MutableCamera() { return mCamera; }
    const renderer::FrameResult& GetLastResult() const { return mLastResult; }
    const std::vector<std::string>& GetActiveFeatures() const { return mActiveFeatures; }

    // Saves the displayed frame as <path>.ppm (display-encoded) and <path>.pfm.
    bool SaveScreenshot(const std::filesystem::path& path);
    // Captures the next frame and, once its GPU timings arrive a few frames later, writes its HTML
    // profile report (renderer/ProfileReport.h) to <profileDirectory>/<scene>-frame<N>.html and opens it.
    void ExportProfileReport();
    const std::filesystem::path& GetLastProfileReport() const { return mLastProfileReport; } // empty until written
    // Captures the next frame on the GPU into <captureDirectory>/<scene>-<N>.wpix (open it in PIX), when
    // EditorOptions::captureGpuFrame is set.
    bool CaptureGpuFrame();
    // The HTML profiler panel shows the same report in a web view, refreshed every
    // htmlProfilerInterval seconds while it is visible ("Live") and the profiler is not paused.
    void SetHtmlProfilerLive(bool live) { mHtmlLive = live; }
    HtmlView* GetHtmlView() const { return mHtmlView.get(); }
    // Brings a window to front on the next frame; for a docked one this selects its tab.
    void FocusWindow(std::string name) { mFocusWindow = std::move(name); }
    // Applies a resolution change now (the UI otherwise waits until the viewport stops resizing).
    void Resize(u32 width, u32 height);
    // A scene by name (scenes::MakeScene: a built-in scene or a model file's path), or one made elsewhere under a
    // name (a test's); false, and the scene kept, where it cannot be loaded.
    bool LoadScene(const std::string& name);
    bool LoadScene(const std::string& name, renderer::SceneDesc desc);
    // The game of EditorOptions::game; null: there is none. StartGame begins it anew, in a new scene where it takes
    // one, and brings it back into a viewport that shows another. False: its scripts failed, and are tried again when
    // they have been mended.
    GameView* GetGame() const { return mGame.get(); }
    bool StartGame();
    enum class WeatherPreset
    {
        Scene,
        Clear,
        Fair,
        Coastal,
        Overcast,
        Towers,
        Sunset,
        Custom
    };
    enum class CloudLayer
    {
        Cumulus,
        Maritime,
        Stratocumulus,
        Cirrus
    };
    void SetWeather(WeatherPreset preset);
    void SetCloudLayer(CloudLayer layer);
    float CloudTimeScale() const { return mCloudTimeLapse; }
    // Inserts or removes the dlss feature after raytracing. Enabling switches the path tracer to
    // jittered single frames (accumulate=false, spp=1); disabling restores what was set before.
    void SetDlssEnabled(bool enabled);
    bool IsDlssEnabled() const;
    // Index into kDlssModes; recreates the runner at the mode's render scale while dlss is enabled.
    void SetDlssMode(u32 mode);
    u32 GetDlssMode() const { return mOptions.dlssMode; }
    // The clustered meshes' level of detail errors (renderer::ClusterSettings::lodPixels, pixels of the render
    // height, and shadowLodPixels, of the output height), applied from the next frame and kept for later scenes.
    void SetClusterLodError(float pixels, float shadowPixels);
    const renderer::ClusterSettings& GetClusterSettings() const { return mOptions.clusters; }
    // What turns the path tracer's samples into the image: accumulation over frames (progressive, no
    // denoiser), NRD on real-time frames (with TAA), or DLSS Ray Reconstruction.
    enum class Denoiser
    {
        Accumulate,
        Nrd,
        Dlss
    };
    Denoiser GetDenoiser() const;
    void SetDenoiser(Denoiser denoiser);
    // Whether NRD can be chosen: it runs in the chain, or it ran there before DLSS took it out (it comes back with
    // SetDenoiser(Denoiser::Nrd)). The device decides: nrd declines where it cannot run (D3D12 only).
    bool IsNrdAvailable() const;
    // The hybrid frame (raytracing.hybrid, docs/architecture.md §8.34, §8.35): in real time the first surface
    // rasterized, its direct light computed over it with the sun's shadows ray traced, its GI ray traced and its
    // reflections screen-space and traced; accumulating, the paths (the reference). On from the start where the device
    // can run it (the path tracer's status, hybridSupport). GetHybridFallback() says why the last frame did not use it
    // while it is on, or why the device cannot run it while it is off ("" when it ran, or is off by choice).
    void SetHybrid(bool enabled);
    bool IsHybrid() const;
    std::string GetHybridFallback() const;
    // A feature parameter as text ("" if the feature or parameter is missing).
    std::string GetParameter(std::string_view feature, std::string_view name) const;
    // The dynamics (docs/architecture.md §8.28): every scene loaded here gets balls to throw (hidden until thrown),
    // except a forest, which takes no dynamics (§8.42): its plants sway in the wind alone.
    // ThrowBall() throws the next from the camera along its view (B in the viewport; false without one free);
    // DropLeaves() loads the scene again with `count` more dry leaves dropped onto what lies below a disc of `radius`
    // metres ahead of the camera, kept until another scene loads or ClearLeaves() takes them away. The simulation
    // advances by the wall time between frames (at most 50 ms).
    bool ThrowBall();
    bool DropLeaves(u32 count, float radius);
    bool ClearLeaves();
    // Shader hot reload: polled every BuildUi(); a successful compile recreates the runner.
    renderer::ShaderHotReload& GetShaderReload() { return *mShaderReload; }
    bool HasShaderError() const { return mShaderFailed; }

private:
    void CreateRunner(u32 width, u32 height);
    // Shows this scene as it is, under this name.
    void SetScene(const std::string& name, renderer::SceneDesc desc);
    // Why the device cannot draw a scene; empty: it can.
    std::string FindFault(const renderer::SceneDesc& desc) const;
    void UpdateGame(float deltaSeconds);
    void HandleShortcuts();
    void BuildMenuBar();
    void BuildPanels();
    void BuildViewport(float deltaSeconds);
    std::string DescribePicture() const;
    void BuildScenePanel();
    void BuildRenderPanel();
    void BuildDebugPanel();
    void BuildLogPanel();
    void UpdateCamera(float deltaSeconds);
    void PollShaderReload();
    // A scene loaded from a model file is loaded again when the file changes (tools/blender's add-on writes
    // it anew after every edit; docs/architecture.md §8.25), checked every half second.
    void PollSceneFile(float deltaSeconds);
    void BuildShaderSection();
    void BuildDynamicsSection();
    void BuildFogSection();
    // Loads the scene again (the dropped leaves changed), keeping the view.
    bool ReloadScene();
    // The scene again from a description that differs from its own (particle effects brought meshes), keeping the view.
    void RebuildScene(renderer::SceneDesc desc);
    // A world's render origin follows the camera (Scene::FollowCamera, docs/architecture.md §8.29): mCamera is relative
    // to it, the description's places (its camera, leaves, volumes, aircli's --camera) are not.
    renderer::float3 ToDescription(renderer::float3 p) const { return (mScene->RenderOrigin() + p).ToFloat(); }
    renderer::float3 FromDescription(renderer::float3 p) const
    {
        return (renderer::WorldPosition{} + p - mScene->RenderOrigin()).ToFloat();
    }
    // Parameters the panels edit with their own controls: left out of the Render panel's feature lists.
    static bool IsEditedElsewhere(std::string_view feature, std::string_view parameter);
    void BuildHtmlProfiler();
    void FinishProfileReport();
    std::string SetParameter(const std::string& qualified, const std::string& value);
    float mCloudTimeLapse = 2.0f; // the clouds' clock against the wall clock
    WeatherPreset mWeather = WeatherPreset::Scene;
    renderer::Sky mInitialSky;
    renderer::Clouds mInitialClouds;
    std::string mDenoiseDirectBeforeGiView; // raytracing.denoiseDirect while the GI view shows

    rhi::Device& mDevice;
    TaskSystem& mTasks;
    EditorOptions mOptions;
    std::unique_ptr<renderer::Scene> mScene;
    std::string mSceneName;
    // Of a scene from a model file: the file's write time when it was read, the seconds since that was last
    // checked, and the camera the file gave (a reload takes the file's camera again unless the view was moved
    // away from it here).
    std::filesystem::file_time_type mSceneFileTime{};
    float mSceneFileTimer = 0.0f;
    renderer::Camera mSceneFileCamera;
    renderer::Camera mCamera;
    std::unique_ptr<GameView> mGame;
    bool mGameShown = false; // the viewport is the game's, or waits for its scripts to be mended
    std::unique_ptr<renderer::FrameRunner> mRunner;
    std::vector<std::string> mActiveFeatures;
    renderer::FrameResult mLastResult;
    std::optional<std::chrono::steady_clock::time_point> mLastFrameTime;
    DiagnosticsPanels mDiagnostics;
    std::unique_ptr<ParticlePanel> mParticlePanel;

    // Viewport and camera control.
    u32 mPendingWidth = 0;
    u32 mPendingHeight = 0;
    float mResizeTimer = 0.0f;
    u32 mSettledFrames = 0; // frames the pending size has been unchanged
    u32 mSettlingWidth = 0; // pending size the timer is running for
    u32 mSettlingHeight = 0;
    bool mLockResolution = false;
    char mParameterFilter[64] = {}; // the Render panel's filter of the features' parameters
    float mResolutionScale = 1.0f;
    float mRenderScale = 0.67f; // of the path tracer under NRD, upsampled by TAA
    float mMoveSpeed = 1.5f;    // metres per second
    bool mViewportHovered = false;
    // The sky as being edited: applied to the scene when a control is released, since every change
    // rebuilds the sky table (Scene::SetSky).
    std::optional<renderer::Sky> mSkyEdit;
    // Likewise the clouds (Scene::SetClouds rebakes them), whose base stays above mSceneTop: the highest point
    // within kCloudsAround of the scene's camera.
    std::optional<renderer::Clouds> mCloudsEdit;
    // And the volumes (Scene::SetVolumes rebuilds the ones that changed).
    std::optional<std::vector<renderer::Volume>> mVolumesEdit;
    // Leaves dropped onto the loaded scene (DropLeaves), scattered again whenever it loads, and the next drop's
    // count and radius.
    struct LeafDrop
    {
        renderer::float3 centre{0.0f};
        float radius = 1.0f;
        u32 count = 0;
        u32 seed = 1;
    };
    std::vector<LeafDrop> mLeafDrops;
    int mDropCount = 600;
    float mDropRadius = 2.5f;
    float mSceneTop = 0.0f;
    // Path tracer settings from before DLSS was enabled, restored when it is disabled.
    std::string mPreDlssAccumulate;
    std::string mPreDlssSpp;
    // nrd / taa with their positions in the chain, taken out while DLSS replaces them, and whether the device ran them.
    struct TakenOutFeature
    {
        u32 position = 0;
        std::string name;
        bool active = false;
    };
    std::vector<TakenOutFeature> mPreDlssDenoisers;

    // Shader hot reload of the build's HLSL sources (see renderer::ShaderHotReload).
    std::unique_ptr<renderer::ShaderHotReload> mShaderReload;
    bool mShaderHotReload = true;           // watch the sources
    bool mShaderRecompileRequested = false; // Recompile all / Ctrl+R, also while not watching
    bool mShaderFailed = false;             // the last compile failed; the previous shaders still run
    std::string mShaderStatus;

    // Profile reports: where the next capture goes, and the captured frame waiting for its GPU timings.
    static constexpr u32 kReportFile = 1;  // written and opened (ExportProfileReport)
    static constexpr u32 kReportPanel = 2; // sent to the HTML profiler panel
    u32 mReportRequest = 0;
    u32 mPendingTargets = 0;
    std::shared_ptr<const renderer::FrameCapture> mPendingCapture;
    u32 mPendingCaptureFrames = 0;
    std::filesystem::path mLastProfileReport;
    std::unique_ptr<HtmlView> mHtmlView;
    bool mHtmlLive = true;
    std::chrono::steady_clock::time_point mLastHtmlCapture;
    std::string mFocusWindow;

    // Windows.
    bool mShowGame = true;
    bool mShowScene = true;
    bool mShowRender = true;
    bool mShowDebug = true;
    bool mShowProfiler = true;
    bool mShowHtmlProfiler = true;
    bool mShowMemory = true;
    bool mShowLog = true;
    bool mShowParticles = false;
    bool mShowImGuiDemo = false;
    bool mQuit = false;
    bool mDockLayoutBuilt = false;
    u32 mScreenshotCounter = 0;
    u32 mGpuCaptureCounter = 0;

    // Log lines come from any thread through the log sink.
    std::mutex mLogMutex;
    std::deque<LogLine> mLog;
    bool mLogAutoScroll = true;
};

} // namespace air::editor
