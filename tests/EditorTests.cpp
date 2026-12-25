// Drives the editor UI headless: a Dear ImGui context without platform/renderer backends, the
// Null device, and the real EditorApp. Catches ImGui asserts (ID clashes, unbalanced Begin/End),
// broken panels and render graph validation errors in editor-driven frames.

#include "Await.h"
#include "TestHelpers.h"

#include "EditorApp.h"
#include "GameView.h"
#include "Widgets.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/World.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <imgui.h>
#include <imgui_internal.h> // FindWindowByName, ActivateItemByID
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace air;
using namespace airtest;

namespace
{

class HeadlessUi
{
public:
    HeadlessUi()
    {
        IMGUI_CHECKVERSION();
        mContext = ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        io.DisplaySize = ImVec2(1600.0f, 900.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures; // texture requests are simply not uploaded
    }
    ~HeadlessUi() { ImGui::DestroyContext(mContext); }
    HeadlessUi(const HeadlessUi&) = delete;
    HeadlessUi& operator=(const HeadlessUi&) = delete;

    void Frame(editor::EditorApp& app, float deltaSeconds = 1.0f / 60.0f)
    {
        ImGui::GetIO().DeltaTime = deltaSeconds;
        ImGui::NewFrame();
        app.BuildUi(deltaSeconds);
        ImGui::Render();
        // Pretend the backend uploaded every requested texture.
        for (ImTextureData* texture : ImGui::GetPlatformIO().Textures)
        {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates)
            {
                texture->SetTexID(ImTextureID(1));
                texture->SetStatus(ImTextureStatus_OK);
            }
            else if (texture->Status == ImTextureStatus_WantDestroy)
            {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
        app.RenderFrame();
    }

private:
    ImGuiContext* mContext = nullptr;
};

editor::EditorOptions SmallOptions()
{
    editor::EditorOptions options;
    options.width = 96;
    options.height = 64;
    return options;
}

} // namespace

TEST(Editor_RenderCategories)
{
    using editor::RenderCategory;
    EXPECT(RenderCategory("raytracing", "", "spp") == "Path Tracing");
    EXPECT(RenderCategory("raytracing", "Sampling", "ser") == "Path Tracing");
    EXPECT(RenderCategory("raytracing", "Clouds", "cloudNeuralSegments") == "Clouds");
    EXPECT(RenderCategory("raytracing", "Fog", "fog") == "Fog");
    EXPECT(RenderCategory("raytracing", "Raster", "raster") == "Raster");
    EXPECT(RenderCategory("raytracing", "Raster", "virtualShadows") == "Shadows");
    EXPECT(RenderCategory("raytracing", "Raster", "grass") == "Grass");
    EXPECT(RenderCategory("raytracing", "Materials", "glassView") == "Materials");
    EXPECT(RenderCategory("raytracing", "Materials", "waterRefract") == "Water");
    EXPECT(RenderCategory("other", "Raster", "grass") == "other");
}

TEST(Editor_RunsFramesHeadless)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    {
        HeadlessUi ui;
        editor::EditorApp app(*device, tasks, SmallOptions());
        // nrd needs D3D12 and declines here: raytracing, taa, exposure, tonemap.
        EXPECT(app.GetActiveFeatures().size() == 4);
        for (int i = 0; i < 4; ++i)
        {
            ui.Frame(app);
            EXPECT(app.GetLastResult().validationErrors.empty());
        }
        EXPECT(app.GetLastResult().graphText.empty()); // the editor does not capture graph dumps
        EXPECT(!app.GetLastResult().passCpu.empty());
    }
    device->WaitIdle();
    EXPECT(device->GetMemoryStats().liveTextures == 0);
}

TEST(Editor_StartsWithParameters)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorOptions options = SmallOptions();
    options.parameters = {{"raytracing.maxBounces", "5"}, {"raytracing.volumeMarch", "2"}};
    editor::EditorApp app(*device, tasks, options);
    EXPECT(app.GetParameter("raytracing", "maxBounces") == "5");
    EXPECT(app.GetParameter("raytracing", "volumeMarch") == "2");
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
    app.Resize(128, 72); // later runners keep the current values
    EXPECT(app.GetParameter("raytracing", "volumeMarch") == "2");
}

TEST(Editor_ResizeKeepsParameters)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.GetRunner()->SetParameter("raytracing.maxBounces", "3"));
    EXPECT(app.GetRunner()->SetParameter("tonemap.operator", "2"));
    rdg::RenderGraph::Config graphConfig = app.GetRunner()->GetDesc().graphConfig;
    graphConfig.enableAsyncCompute = false; // the Debug panel's "Async compute" checkbox
    app.GetRunner()->SetGraphConfig(graphConfig);
    app.Resize(128, 72);
    EXPECT(app.GetRunner()->GetDesc().width == 128 && app.GetRunner()->GetDesc().height == 72);
    EXPECT(!app.GetRunner()->GetDesc().graphConfig.enableAsyncCompute);
    for (const auto& entry : app.GetRunner()->FindFeature("raytracing")->Parameters().Entries())
    {
        if (entry.name == "maxBounces")
        {
            EXPECT(**std::get_if<u32*>(&entry.value) == 3);
        }
    }
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

TEST(Editor_SwitchesScenesAndDebugViews)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.LoadScene("furnace"));
    EXPECT(!app.LoadScene("missing"));
    EXPECT(app.GetRunner()->SetParameter("raytracing.furnace", "true"));
    for (int view = 0; view < 10; ++view)
    {
        EXPECT(app.GetRunner()->SetParameter("raytracing.debugView", std::to_string(view)));
        ui.Frame(app);
        EXPECT(app.GetLastResult().validationErrors.empty());
    }
    app.MutableCamera().yaw += 0.5f;
    ui.Frame(app);
    const auto path = std::filesystem::temp_directory_path() / "airender_editor_test";
    EXPECT(app.SaveScreenshot(path));
    EXPECT(std::filesystem::exists(path.string() + ".ppm") && std::filesystem::exists(path.string() + ".pfm"));
}

// A terrain, like clustered meshes and a world, needs DXR clustered geometry: without it the editor refuses the scene
// and keeps the one it shows, rather than stopping at the terrain's first cluster operation.
TEST(Editor_RefusesScenesThatNeedClusteredGeometry)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null, .clusteredGeometry = false});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(!app.LoadScene("terrain"));
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// The dynamics' controls: every scene has balls to throw; dropped leaves load the scene again with them (the view
// kept) and stay on it until another scene loads.
TEST(Editor_ThrowsBallsAndDropsLeaves)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.GetScene()->Desc().dynamics.ballCount == gpu::kMaxBalls);
    ui.Frame(app);
    EXPECT(app.ThrowBall());
    app.MutableCamera().yaw += 0.3f;
    const float yaw = app.MutableCamera().yaw;
    EXPECT(app.DropLeaves(120, 0.6f));
    EXPECT(app.GetScene()->Desc().dynamics.leafCount == 120);
    EXPECT(app.GetScene()->Desc().dynamics.ballCount == gpu::kMaxBalls);
    EXPECT(app.MutableCamera().yaw == yaw);
    for (int i = 0; i < 4; ++i)
    {
        ui.Frame(app);
        EXPECT(app.GetLastResult().validationErrors.empty());
    }
    EXPECT(app.GetScene()->GetDynamicsStats().simulated);
    EXPECT(app.DropLeaves(30, 0.4f));
    EXPECT(app.GetScene()->Desc().dynamics.leafCount == 150);
    ui.Frame(app);
    EXPECT(app.LoadScene("furnace"));
    EXPECT(app.GetScene()->Desc().dynamics.leafCount == 0);
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// A forest takes no dynamics (docs/architecture.md §8.42): the editor loads one without its balls (they had failed the
// scene's validation) and drops no leaves onto it; its wind still reaches the plants.
TEST(Editor_LoadsAForestWithoutDynamics)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.LoadScene("forest_test", ForestScene()));
    const renderer::SceneDesc& desc = app.GetScene()->Desc();
    EXPECT(desc.forest && !desc.dynamics.Any());
    EXPECT(!app.ThrowBall());
    EXPECT(!app.DropLeaves(100, 1.0f));
    EXPECT(app.GetScene()->Desc().dynamics.leafCount == 0);
    for (int i = 0; i < 4; ++i)
    {
        ui.Frame(app);
        EXPECT(app.GetLastResult().validationErrors.empty());
    }
    EXPECT(app.GetScene()->GetForestStats().has_value());
    EXPECT(app.LoadScene("furnace"));
    EXPECT(app.GetScene()->Desc().dynamics.ballCount == gpu::kMaxBalls);
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// A world's render origin follows the camera (docs/architecture.md §8.29): the view the editor keeps across a reload
// of the scene, and the leaves it drops, stay where they were in the description, not that far from its zero.
TEST(Editor_KeepsPlacesAcrossRenderOriginMoves)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorOptions options = SmallOptions();
    options.scene = "prop_world";
    editor::EditorApp app(*device, tasks, options);
    EXPECT(app.GetScene()->Desc().world != nullptr);
    ui.Frame(app);
    app.MutableCamera().position.x += 1500.0f; // past the reach (1024 m): the origin moves by its step
    ui.Frame(app);
    const renderer::WorldPosition eye = app.GetScene()->RenderOrigin() + app.MutableCamera().position;
    EXPECT(app.GetScene()->RenderOrigin().x != 0.0);
    const auto kept = [&](const renderer::WorldPosition& at)
    {
        const renderer::WorldPosition d = app.GetScene()->RenderOrigin() + app.MutableCamera().position - at;
        return std::abs(d.x) < 0.01 && std::abs(d.y) < 0.01 && std::abs(d.z) < 0.01;
    };
    EXPECT(app.DropLeaves(8, 0.5f)); // loads the scene again
    EXPECT(kept(eye));
    const renderer::SceneDesc& desc = app.GetScene()->Desc();
    EXPECT(desc.dynamics.leafCount == 8);
    for (u32 i = 0; i < desc.dynamics.leafCount; ++i)
    {
        const float(&t)[3][4] = desc.instances[desc.dynamics.firstLeaf + i].transform;
        EXPECT(std::hypot(double(t[0][3]) - eye.x, double(t[2][3]) - eye.z) < 2.5); // ahead, by the disc's edge
    }
    ui.Frame(app);
    EXPECT(kept(eye) && app.GetScene()->RenderOrigin().x != 0.0);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// The smoke scene: its volume in the Scene panel (and its controls' IDs clash with no others) and
// in the frames.
TEST(Editor_ShowsTheSmokeScenesVolume)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.LoadScene("smoke"));
    for (int i = 0; i < 3; ++i)
    {
        ui.Frame(app);
        EXPECT(app.GetLastResult().validationErrors.empty());
    }
}

// Paused, the profiler keeps the captured frame while frames keep rendering; Step captures one more.
TEST(Editor_ProfilerPauseFreezesCapturedFrame)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    for (int i = 0; i < 3; ++i)
    {
        ui.Frame(app);
    }
    editor::DiagnosticsPanels& diagnostics = app.Diagnostics();
    diagnostics.SetPaused(true);
    const u64 captured = diagnostics.GetCapturedFrame();
    for (int i = 0; i < 3; ++i)
    {
        ui.Frame(app); // the panels are built paused: no ImGui asserts, no validation errors
        EXPECT(app.GetLastResult().validationErrors.empty());
    }
    EXPECT(diagnostics.GetCapturedFrame() == captured);
    diagnostics.StepFrame();
    ui.Frame(app);
    EXPECT(diagnostics.GetCapturedFrame() == captured + 4);
    ui.Frame(app);
    EXPECT(diagnostics.GetCapturedFrame() == captured + 4); // still paused after the step
    EXPECT(diagnostics.GetFps() > 0.0f);                    // the live frame rate keeps updating
    diagnostics.SetPaused(false);
    ui.Frame(app);
    EXPECT(diagnostics.GetCapturedFrame() == captured + 6);
}

// Export HTML captures the next frame and writes its report once the frame's GPU timings arrive (on
// the Null device right away), then opens it.
TEST(Editor_ExportsAProfileReport)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorOptions options = SmallOptions();
    options.profileDirectory = std::filesystem::temp_directory_path() / "airender_editor_profiles";
    std::filesystem::path opened;
    options.openFile = [&](const std::filesystem::path& path) { opened = path; };
    editor::EditorApp app(*device, tasks, options);
    ui.Frame(app);
    EXPECT(app.GetLastProfileReport().empty());
    app.ExportProfileReport();
    for (int i = 0; i < 4 && app.GetLastProfileReport().empty(); ++i)
    {
        ui.Frame(app);
    }
    EXPECT(!app.GetLastProfileReport().empty() && std::filesystem::exists(app.GetLastProfileReport()));
    EXPECT(opened == app.GetLastProfileReport());
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// A GPU capture (PIX's capturer, aireditor --pix) is asked for the next frame into a numbered file per
// scene in the capture directory; without the capturer there is none.
TEST(Editor_CapturesGpuFrames)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorOptions options = SmallOptions();
    {
        editor::EditorApp app(*device, tasks, options);
        EXPECT(!app.CaptureGpuFrame());
    }
    options.captureDirectory = std::filesystem::temp_directory_path() / "airender_editor_captures";
    std::vector<std::filesystem::path> captures;
    options.captureGpuFrame = [&](const std::filesystem::path& path)
    {
        captures.push_back(path);
        return true;
    };
    editor::EditorApp app(*device, tasks, options);
    ui.Frame(app);
    EXPECT(app.CaptureGpuFrame() && app.CaptureGpuFrame());
    EXPECT(captures.size() == 2 && captures[0] != captures[1]);
    EXPECT(captures[0].parent_path() == std::filesystem::absolute(options.captureDirectory));
    EXPECT(captures[0].extension() == ".wpix" && std::filesystem::is_directory(options.captureDirectory));
}

// The HTML profiler panel shows the report in the platform's web view: the page loads once, then a
// report is posted per capture while the panel is visible and live; the profiler's Pause holds it.
TEST(Editor_HtmlProfilerPanelPostsLiveReports)
{
    struct FakeView final : editor::HtmlView
    {
        void SetBounds(int, int, int width, int height, bool visible) override
        {
            shown = visible && width > 0 && height > 0;
        }
        void LoadPage(const std::string& html) override { pages.push_back(html); }
        void PostJson(const std::string& json) override { posts.push_back(json); }
        std::string GetStatus() const override { return "fake"; }
        bool shown = false;
        std::vector<std::string> pages;
        std::vector<std::string> posts;
    };
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorOptions options = SmallOptions();
    FakeView* view = nullptr;
    options.createHtmlView = [&]
    {
        auto fake = std::make_unique<FakeView>();
        view = fake.get();
        return fake;
    };
    options.htmlProfilerInterval = 0.0f;               // capture whenever no capture is waiting
    options.focusWindow = editor::kHtmlProfilerWindow; // its dock tab is selected, so it is visible
    editor::EditorApp app(*device, tasks, options);
    for (int i = 0; i < 6; ++i)
    {
        ui.Frame(app);
    }
    EXPECT(view != nullptr);
    if (!view)
    {
        return;
    }
    EXPECT(view->shown);
    EXPECT(view->pages.size() == 1 && view->pages[0].find("report-data") != std::string::npos);
    EXPECT(view->posts.size() >= 2);
    if (!view->posts.empty())
    {
        const std::optional<json::Value> report = json::Parse(view->posts.back());
        EXPECT(report && report->Find("graph") && report->Find("frame")->Find("scene")->AsString() == "cornell_box");
    }
    app.Diagnostics().SetPaused(true);
    ui.Frame(app);
    const size_t posts = view->posts.size();
    for (int i = 0; i < 3; ++i)
    {
        ui.Frame(app);
    }
    EXPECT(view->posts.size() == posts);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

TEST(Editor_VsyncOption)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorOptions options = SmallOptions();
    options.vsync = false;
    editor::EditorApp app(*device, tasks, options);
    EXPECT(!app.GetVsync());
    ui.Frame(app);
    app.SetVsync(true);
    EXPECT(app.GetVsync());
    ui.Frame(app);
}

// Turning DLSS off must restore progressive accumulation: jittered 1 spp frames shimmer without it.
TEST(Editor_DlssToggleRestoresAccumulation)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.GetRunner()->SetParameter("raytracing.spp", "8"));
    app.SetDlssEnabled(true); // on the Null device the dlss feature declines to initialize
    EXPECT(app.IsDlssEnabled());
    EXPECT(app.GetParameter("raytracing", "accumulate") == "false" && app.GetParameter("raytracing", "spp") == "1");
    ui.Frame(app);
    app.SetDlssEnabled(false);
    EXPECT(!app.IsDlssEnabled());
    EXPECT(app.GetParameter("raytracing", "accumulate") == "true" && app.GetParameter("raytracing", "spp") == "8");
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// The denoiser choice: without nrd (it declines on the Null device) the editor accumulates; choosing
// DLSS inserts it and switches to real-time frames, choosing accumulation again restores progressive
// frames.
TEST(Editor_DenoiserChoice)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.GetDenoiser() == editor::EditorApp::Denoiser::Accumulate);
    EXPECT(app.GetParameter("raytracing", "accumulate") == "true");
    auto active = [&](const char* name)
    {
        const auto& features = app.GetActiveFeatures();
        return std::find(features.begin(), features.end(), name) != features.end();
    };
    EXPECT(active("taa"));
    // NRD stays a choice under DLSS wherever the device ran it (here nrd declines: never).
    const bool nrd = app.IsNrdAvailable();
    EXPECT(nrd == active("nrd"));
    app.SetDenoiser(editor::EditorApp::Denoiser::Dlss);
    EXPECT(app.GetDenoiser() == editor::EditorApp::Denoiser::Dlss);
    EXPECT(app.GetParameter("raytracing", "accumulate") == "false");
    EXPECT(!active("taa") && !active("nrd")); // DLSS replaces them: they leave the chain
    EXPECT(app.IsNrdAvailable() == nrd);
    ui.Frame(app);
    app.SetDenoiser(editor::EditorApp::Denoiser::Accumulate);
    EXPECT(!app.IsDlssEnabled());
    EXPECT(active("taa")); // back where it was
    EXPECT(app.GetParameter("raytracing", "accumulate") == "true");
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// Scenes under the physical sky open with the default clouds over them (EditorOptions::defaultClouds), their base
// above the scene around its camera; scenes without the sky keep none, and so does every scene with the option off.
TEST(Editor_WeatherAndCloudLayers)
{
    using Weather = editor::EditorApp::WeatherPreset;
    using Layer = editor::EditorApp::CloudLayer;
    using Profile = renderer::CloudProfile;
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.LoadScene("cumulus_golden"));
    const auto& scene = app.GetScene()->Desc();
    const auto initialClouds = scene.clouds;
    const auto initialSky = scene.sky;
    EXPECT(app.CloudTimeScale() == 2.0f);
    app.SetWeather(Weather::Clear);
    EXPECT(!scene.clouds.enabled && scene.sky.physical);
    app.SetWeather(Weather::Coastal);
    EXPECT(scene.clouds.enabled && scene.clouds.profile == Profile::Maritime);
    const auto coastalSky = scene.sky;
    const float wind = scene.clouds.windSpeed;
    app.SetCloudLayer(Layer::Stratocumulus);
    EXPECT(scene.clouds.profile == Profile::Stratocumulus && scene.clouds.top > scene.clouds.bottom);
    EXPECT(scene.clouds.windSpeed == wind && scene.sky == coastalSky);
    app.SetCloudLayer(Layer::Cirrus);
    EXPECT(scene.clouds.enabled && scene.clouds.coverage == 0.0f && scene.clouds.cirrus > 0.0f);
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
    app.SetCloudLayer(Layer::Maritime);
    EXPECT(scene.clouds.coverage > 0.0f && scene.clouds.cirrus > 0.0f);
    app.SetWeather(Weather::Overcast);
    EXPECT(scene.clouds.profile == Profile::Stratocumulus && scene.clouds.coverage > 0.8f);
    app.SetWeather(Weather::Towers);
    EXPECT(scene.clouds.towering > 0.7f && scene.clouds.top < scene.clouds.cirrusAltitude);
    app.SetWeather(Weather::Fair);
    EXPECT(scene.clouds.profile == Profile::Cumulus);
    app.SetWeather(Weather::Sunset);
    EXPECT(scene.sky.sunElevation < initialSky.sunElevation);
    app.SetWeather(Weather::Scene);
    EXPECT(scene.clouds == initialClouds && scene.sky == initialSky);
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

TEST(Editor_DefaultClouds)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    {
        editor::EditorApp app(*device, tasks, SmallOptions());
        EXPECT(app.LoadScene("sunset"));
        const renderer::Clouds& clouds = app.GetScene()->Desc().clouds;
        EXPECT(clouds.enabled);
        EXPECT(clouds.bottom >
               renderer::HighestPointNear(app.GetScene()->Desc(), app.GetScene()->Desc().camera.position, 2000.0f));
        ui.Frame(app);
        EXPECT(app.GetLastResult().validationErrors.empty());
        EXPECT(app.LoadScene("furnace"));
        EXPECT(!app.GetScene()->Desc().clouds.enabled);
    }
    editor::EditorOptions options = SmallOptions();
    options.defaultClouds = false;
    editor::EditorApp app(*device, tasks, options);
    EXPECT(app.LoadScene("sunset"));
    EXPECT(!app.GetScene()->Desc().clouds.enabled);
}

// The Render panel's Hybrid switch (raytracing.hybrid, docs/architecture.md §8.34, §8.35), on from the start:
// accumulating the path tracer stays the reference and the editor says why; in real time the frame is the hybrid's
// own, its three parts on (the rasterized first surface, its direct light, its traced GI and reflections) and ReSTIR GI
// aside, through the panels' frames.
TEST(Editor_HybridSwitch)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.LoadScene("sunset"));
    EXPECT(app.IsHybrid() && app.GetHybridFallback().empty());
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
    EXPECT(app.GetHybridFallback().find("accumulating") != std::string::npos);
    app.SetDenoiser(editor::EditorApp::Denoiser::Dlss);
    for (int i = 0; i < 3; ++i)
    {
        ui.Frame(app);
        EXPECT(app.GetLastResult().validationErrors.empty());
    }
    EXPECT(app.IsHybrid() && app.GetHybridFallback().empty());
    const auto status = [&] { return app.GetRunner()->FindFeature("raytracing")->GetStatus(); };
    EXPECT(status()["hybrid"]["direct"].AsString() == "on" && status()["hybrid"]["ownFrame"].AsBool());
    EXPECT(status()["hybridIndirect"].AsBool() && !status()["restirGi"].AsBool());
    // The preset turns them on without changing them.
    EXPECT(app.GetParameter("raytracing", "raster") == "false");
    EXPECT(app.GetParameter("raytracing", "hybridDirect") == "false");
    EXPECT(app.GetParameter("raytracing", "hybridIndirect") == "0");
    app.SetHybrid(false);
    ui.Frame(app);
    EXPECT(!app.IsHybrid() && app.GetHybridFallback().empty());
    EXPECT(app.GetLastResult().validationErrors.empty());
    EXPECT(!status()["hybridIndirect"].AsBool() && status()["restirGi"].AsBool());
}

// The editor's start (docs/architecture.md §8.34): the hybrid frame where the device can run it, kept by later runners;
// the startup parameters still decide (aireditor --set raytracing.hybrid=false).
TEST(Editor_StartsWithTheHybridFrame)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    {
        editor::EditorApp app(*device, tasks, SmallOptions());
        EXPECT(app.GetRunner()->FindFeature("raytracing")->GetStatus()["hybridSupport"].AsString() == "yes");
        EXPECT(app.IsHybrid() && app.GetHybridFallback().empty());
        app.Resize(128, 72);
        EXPECT(app.IsHybrid());
        ui.Frame(app);
        EXPECT(app.GetLastResult().validationErrors.empty());
    }
    editor::EditorOptions options = SmallOptions();
    options.parameters = {{"raytracing.hybrid", "false"}};
    editor::EditorApp app(*device, tasks, options);
    EXPECT(!app.IsHybrid() && app.GetHybridFallback().empty());
}

// Where the device cannot run the hybrid frame (here without mesh shaders, which rasterize clustered meshes, terrain
// and the sea) the editor starts as before, with the paths, and says why by the switch. Turned on by hand, it runs
// where the scene allows (the Cornell box's plain meshes) and the fallback text says why where it does not.
TEST(Editor_StartsWithoutTheHybridFrameWhereTheDeviceCannotRunIt)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null, .meshShaders = false});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(!app.IsHybrid());
    EXPECT(app.GetHybridFallback().find("mesh shaders") != std::string::npos);
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
    app.SetDenoiser(editor::EditorApp::Denoiser::Dlss);
    app.SetHybrid(true);
    for (int i = 0; i < 2; ++i)
    {
        ui.Frame(app);
        EXPECT(app.GetLastResult().validationErrors.empty());
    }
    EXPECT(app.IsHybrid() && app.GetHybridFallback().empty());
}

TEST(Editor_TexturedSceneLoadsMaterialMaps)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorOptions options = SmallOptions();
    options.scene = "textured";
    options.shaderRoot.clear(); // This Null-device test needs no live shader compiler.
    editor::EditorApp app(*device, tasks, options);
    const auto& sets = app.GetScene()->Desc().textureSets;
    // The editor adds its own textures for the balls it can throw into the scene.
    for (const char* name : {"Tiles", "Bricks", "MetalPlates"})
    {
        const auto set = std::ranges::find(sets, name, &renderer::MaterialTextures::name);
        EXPECT(set != sets.end());
        if (set == sets.end())
            continue;
        const size_t texels = size_t(set->width) * set->height;
        EXPECT(texels > 0 && set->color.size() == texels && set->surface.size() == texels);
    }
    ui.Frame(app);
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// One slow frame (pipelines compiling) must not commit the viewport size of that frame: the render
// resolution only follows the viewport once it has been stable for a while and a few frames.
TEST(Editor_ResizeWaitsForAStableViewport)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    ui.Frame(app, 2.0f); // a 2 s frame: measures the viewport, which is not 96x64
    ui.Frame(app, 2.0f);
    EXPECT(app.GetRunner()->GetDesc().width == 96 && app.GetRunner()->GetDesc().height == 64);
    for (int i = 0; i < 30; ++i)
    {
        ui.Frame(app);
    }
    EXPECT(app.GetRunner()->GetDesc().width != 96); // followed the viewport after it settled
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// A feature by the name it once had (a shortcut's command line) is the same feature.
TEST(Editor_TakesTheNameAFeatureOnceHad)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorOptions options = SmallOptions();
    options.features = {"pathtracer", "taa", "tonemap"};
    options.parameters = {{"pathtracer.spp", "3"}};
    editor::EditorApp app(*device, tasks, options);
    EXPECT(app.GetParameter("raytracing", "spp") == "3");
    app.SetDlssEnabled(true);
    EXPECT(app.IsDlssEnabled() && app.GetParameter("raytracing", "accumulate") == "false");
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// DLSS modes set the runner's render scale; on the Null device dlss declines to initialize, so the
// frame goes through FrameRunner's bilinear upscale and must still be valid.
TEST(Editor_DlssModeSetsRenderScale)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    app.SetDlssEnabled(true);
    EXPECT(app.GetDlssMode() == editor::kDlssAuto); // Auto by default: Quality at 64 lines
    EXPECT(app.GetRunner()->GetRenderWidth() == 64 && app.GetRunner()->GetRenderHeight() == 43);
    EXPECT(editor::ResolveDlssMode(editor::kDlssAuto, 1080) == 1 &&
           editor::ResolveDlssMode(editor::kDlssAuto, 1440) == 2 &&
           editor::ResolveDlssMode(editor::kDlssAuto, 1683) == 3 && editor::ResolveDlssMode(2, 2160) == 2);
    app.SetDlssMode(3); // Performance
    EXPECT(app.GetRunner()->GetRenderWidth() == 48 && app.GetRunner()->GetRenderHeight() == 32);
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
    app.SetDlssEnabled(false);
    EXPECT(app.GetRunner()->GetRenderWidth() == 96 && app.GetRunner()->GetRenderHeight() == 64);
}

// The clustered meshes' level of detail errors: from the options into every scene loaded, changed by
// SetClusterLodError (the Scene panel's sliders, clamped) from the next frame.
TEST(Editor_ClusterLodErrorsReachTheScene)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorOptions options = SmallOptions();
    options.clusters.lodPixels = 2.0f;
    editor::EditorApp app(*device, tasks, options);
    EXPECT(app.GetScene()->GetClusterSettings().lodPixels == 2.0f);
    app.SetClusterLodError(3.0f, 1000.0f);
    EXPECT(app.GetClusterSettings().lodPixels == 3.0f && app.GetClusterSettings().shadowLodPixels == 64.0f);
    EXPECT(app.GetScene()->GetClusterSettings().lodPixels == 3.0f);
    EXPECT(app.LoadScene("furnace"));
    EXPECT(app.GetScene()->GetClusterSettings().lodPixels == 3.0f);
    ui.Frame(app);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// A scene loaded from a model file is loaded again once the file changes (tools/blender's live link writes
// it anew after every edit): a view moved here stays (this file has no camera: its view of the bounds moves). Its
// triangles are the file's and the balls' the editor adds to every scene (hidden until thrown).
TEST(Editor_ReloadsAChangedModelFile)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const std::filesystem::path file = std::filesystem::temp_directory_path() / "airender-tests" / "live.obj";
    std::filesystem::create_directories(file.parent_path());
    std::ofstream(file) << "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    HeadlessUi ui;
    editor::EditorApp app(*device, tasks, SmallOptions());
    EXPECT(app.LoadScene(file.string()));
    EXPECT(app.GetScene()->Desc().instances.size() == 1 + gpu::kMaxBalls);
    const u32 triangles = app.GetScene()->GetTriangleCount();
    app.MutableCamera().yaw += 0.5f;
    const float yaw = app.MutableCamera().yaw;
    ui.Frame(app, 1.0f); // unchanged: nothing happens
    EXPECT(app.MutableCamera().yaw == yaw);
    std::ofstream(file, std::ios::app) << "v 0 0 1\nf 1 2 4\n";
    std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(2));
    ui.Frame(app, 1.0f);
    EXPECT(app.GetScene()->GetTriangleCount() == triangles + 1);
    EXPECT(app.MutableCamera().yaw == yaw);
    EXPECT(app.GetLastResult().validationErrors.empty());
}

// --- A game made of scripts (EditorOptions::game) ------------------------------------------------------------------

namespace
{

using gameplay::Key;

// Tells what it hears of the devices. `boxes`: what its scene has room for. `look`: the control that turns it. It
// stands in a closed box, for which no sky has to be made.
std::string ListeningGame(const std::string& boxes = "1", const std::string& look = "mouse = 0.01")
{
    return R"(
        return {
            controls = {
                go = { keys = { "W" } },
                look = { )" +
           look + R"( },
                shoot = { keys = { "MouseLeft" } },
                menu = { keys = { "Escape" } },
            },
            scene = {
                level = "cornell_box",
                models = { box = { shape = "box", count = )" +
           boxes + R"( } },
                parameters = { ["raytracing.maxBounces"] = 3 },
            },
            start = function()
                air.scene.setCamera(vector.create(0, 2, 8), vector.zero)
                air.scene.show("box", vector.zero)
                return { steps = 0, gone = 0, turned = 0, shots = 0, menus = 0 }
            end,
            step = function(state)
                state.steps += 1
                state.gone += air.input.value("go")
                state.turned += air.input.vector("look").x
                state.shots += if air.input.wasPressed("shoot") then 1 else 0
                state.menus += if air.input.wasPressed("menu") then 1 else 0
                air.scene.write("steps", `{state.steps} steps`, 0.1, 0.1, 0.1)
            end,
            values = function(state) return state end,
        }
    )";
}

// The editor with a game in its viewport, and what a person does there.
struct GameEditor
{
    explicit GameEditor(const std::string& main, editor::EditorOptions options = SmallOptions(),
                        const rhi::DeviceDesc& gpu = {.backend = rhi::Backend::Null})
        : device(rhi::CreateDevice(gpu)),
          source(std::make_shared<script::MemorySource>(std::map<std::string, std::string>{{"main.luau", main}}))
    {
        options.game.emplace().session.scripts = source;
        app = std::make_unique<editor::EditorApp>(*device, tasks, options);
        Frames(4); // until the windows are there and the viewport has the focus
    }

    editor::GameView& Game() { return *app->GetGame(); }
    stage::Player& Player() { return Game().GetPlayer(); }
    double Value(const char* name)
    {
        const auto value = Player().GetValues().find(name);
        return value == Player().GetValues().end() ? std::nan("") : value->second;
    }

    void Frames(int count)
    {
        for (int i = 0; i < count; ++i)
        {
            Game().SetDevices(devices, focused);
            ui.Frame(*app, float(gameplay::Session::kStep));
            EXPECT(app->GetLastResult().validationErrors.empty());
        }
    }
    template <typename Done> bool Await(const Done& done)
    {
        return airtest::Await(done, [&] { Frames(1); });
    }

    void Hold(Key key, bool down) { devices.down[size_t(key)] = down; }
    void Click(const char* window = "Viewport")
    {
        const ImGuiWindow* found = ImGui::FindWindowByName(window);
        ImGui::GetIO().AddMousePosEvent(found->Pos.x + found->Size.x * 0.5f, found->Pos.y + found->Size.y * 0.5f);
        Frames(1);
        for (const bool down : {true, false})
        {
            ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, down);
            Hold(Key::MouseLeft, down);
            Frames(2);
        }
    }
    void Press(const char* button, const char* window = "Game")
    {
        ImGui::ActivateItemByID(ImGui::FindWindowByName(window)->GetID(button));
        Frames(3);
    }
    void Type(ImGuiKey key)
    {
        for (const bool down : {true, false})
        {
            ImGui::GetIO().AddKeyEvent(key, down);
            Frames(1);
        }
    }
    static bool IsShown(const char* window)
    {
        const ImGuiWindow* found = ImGui::FindWindowByName(window);
        return found && found->Active;
    }

    std::unique_ptr<rhi::Device> device;
    TaskSystem tasks{2};
    HeadlessUi ui;
    std::shared_ptr<script::MemorySource> source;
    std::unique_ptr<editor::EditorApp> app;
    gameplay::Devices devices;
    bool focused = true;
};

} // namespace

TEST(Editor_GivesAGameTheDevices)
{
    GameEditor editor(ListeningGame());
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    EXPECT(editor.Player().IsRunning() && editor.Game().IsPlayed() && !editor.Game().HoldsMouse());
    EXPECT(editor.Player().GetLabels().at("steps").text.ends_with(" steps"));
    // The keyboard is the game's at once, the mouse once it was clicked into the picture.
    editor.devices.mouse = {5.0f, 0.0f};
    editor.Hold(Key::W, true);
    editor.Frames(4);
    EXPECT(editor.Value("gone") > 0.0 && editor.Value("turned") == 0.0);
    editor.Type(ImGuiKey_P); // the profiler's pause, but for a game
    EXPECT(!editor.app->Diagnostics().IsPaused());
    editor.Click();
    EXPECT(editor.Game().HoldsMouse() && (io.ConfigFlags & ImGuiConfigFlags_NoMouse));
    editor.Frames(3);
    EXPECT(editor.Value("turned") > 0.0 && editor.Value("shots") == 0.0); // the click that took the mouse is none
    editor.Hold(Key::MouseLeft, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    editor.Frames(4);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    editor.Frames(2);
    EXPECT(editor.Value("shots") == 1.0 && editor.Game().IsPlayed() && editor.Game().HoldsMouse());
    // Escape gives the mouse back and says nothing to the game, which keeps the keyboard. Pressed again, it does.
    editor.Hold(Key::Escape, true);
    editor.Frames(4);
    EXPECT(!editor.Game().HoldsMouse() && editor.Game().IsPlayed() && editor.Value("menus") == 0.0);
    EXPECT(!(io.ConfigFlags & ImGuiConfigFlags_NoMouse));
    const double turned = editor.Value("turned");
    editor.Hold(Key::Escape, false);
    editor.Frames(2);
    editor.Hold(Key::Escape, true);
    editor.Frames(4);
    EXPECT(editor.Value("menus") == 1.0 && editor.Value("turned") == turned);
    editor.Hold(Key::Escape, false);
    // In another window of the editor nothing reaches the game, which goes on. A key that is still held then has to be
    // pressed anew.
    editor.app->FocusWindow("Scene");
    editor.Frames(3);
    EXPECT(!editor.Game().IsPlayed() && (io.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard));
    const double gone = editor.Value("gone"), steps = editor.Value("steps");
    editor.app->FocusWindow("Viewport");
    editor.Frames(5);
    EXPECT(editor.Game().IsPlayed() && !(io.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard));
    EXPECT(editor.Value("gone") == gone && editor.Value("steps") > steps);
    editor.Hold(Key::W, false);
    editor.Frames(1);
    editor.Hold(Key::W, true);
    editor.Frames(3);
    EXPECT(editor.Value("gone") > gone);
    // Another program has the keyboard: the mouse is given back as well.
    editor.Click();
    EXPECT(editor.Game().HoldsMouse());
    editor.focused = false;
    editor.Frames(1);
    EXPECT(!editor.Game().HoldsMouse() && !editor.Game().IsPlayed());
}

// A game that takes clicks, but does not follow the mouse, leaves the pointer to the editor, and hears of the clicks
// into its picture alone.
TEST(Editor_KeepsOtherClicksFromAGame)
{
    GameEditor editor(ListeningGame("1", "stick = 'right'"));
    editor.Click();
    EXPECT(editor.Value("shots") == 1.0 && editor.Game().IsPlayed() && !editor.Game().HoldsMouse());
    editor.Click("Game");
    editor.app->FocusWindow("Viewport");
    editor.Frames(4);
    EXPECT(editor.Value("shots") == 1.0 && editor.Game().IsPlayed());
    editor.Click();
    EXPECT(editor.Value("shots") == 2.0);
}

TEST(Editor_PausesAGameAndFliesThroughIt)
{
    GameEditor editor(ListeningGame());
    renderer::Camera& camera = editor.app->MutableCamera();
    EXPECT(camera.position.z == 8.0f);
    editor.Press("Pause");
    const double steps = editor.Value("steps");
    EXPECT(editor.Player().IsPaused());
    editor.Frames(5);
    EXPECT(editor.Value("steps") == steps);
    editor.Press("Step");
    EXPECT(editor.Value("steps") == steps + 1.0 && editor.Player().IsPaused());
    editor.Press("Play");
    editor.Frames(5);
    EXPECT(editor.Value("steps") > steps + 4.0);
    editor.Press("Restart");
    EXPECT(editor.Value("steps") < 4.0 && editor.Player().IsRunning());
    // The free camera stays where it is flown to, while the game goes on without the devices.
    editor.app->FocusWindow("Viewport");
    editor.Frames(3);
    EXPECT(editor.Game().IsPlayed());
    editor.Press("Game's camera");
    editor.app->FocusWindow("Viewport");
    camera.position.x = 3.0f;
    const u32 cuts = camera.cuts;
    const double before = editor.Value("steps");
    editor.Frames(4);
    EXPECT(editor.Game().IsCameraFree() && !editor.Game().IsPlayed());
    EXPECT(camera.position.x == 3.0f && camera.cuts == cuts && editor.Value("steps") > before);
    editor.Press("Game's camera");
    EXPECT(camera.position.x == 0.0f && camera.position.z == 8.0f && camera.cuts != cuts);
}

// A camera is exposed for the sky that the game has made meanwhile, when the game takes it back and when a reload has
// put another scene under it.
TEST(Editor_ExposesACameraForTheGamesSky)
{
    const auto main = [](const std::string& scene)
    {
        return R"(
            return {
                controls = { dawn = { keys = { "W" } } },
                scene = { )" +
               scene + R"( },
                start = function() return {} end,
                step = function()
                    if air.input.wasPressed("dawn") then air.scene.setSky({ sunElevation = 60 }) end
                end,
            }
        )";
    };
    const std::string box = "level = 'cornell_box', solidLevel = false";
    GameEditor editor(main(box));
    renderer::Camera& camera = editor.app->MutableCamera();
    const float room = camera.ev100;
    // Where somebody has flown to, another level is exposed as its own camera is.
    editor.Press("Game's camera");
    camera.position.x = 3.0f;
    editor.source->Set("main.luau", main("models = { box = { shape = 'box' } }"));
    EXPECT(editor.Await([&] { return editor.app->GetScene()->Desc().moverCount == 1; }));
    const float day = camera.ev100;
    EXPECT(day > room + 1.0f && camera.position.x == 3.0f);
    editor.source->Set("main.luau", main(box));
    EXPECT(editor.Await([&] { return editor.app->GetScene()->Desc().moverCount == 0; }));
    EXPECT(camera.ev100 == room && camera.position.x == 3.0f);
    // Day breaks in the game, and a camera that is put back has the exposure for it, whatever somebody has set.
    editor.Press("Game's camera");
    editor.app->FocusWindow("Viewport");
    editor.Frames(3);
    editor.Hold(Key::W, true);
    editor.Frames(3);
    EXPECT(camera.ev100 == day && camera.position.x == 0.0f);
    for (const auto& [back, window] : {std::pair("Reset camera", "Scene"), std::pair("Game's camera", "Game")})
    {
        editor.Game().SetCameraFree(true);
        editor.Frames(1);
        camera.position.x = 3.0f;
        camera.ev100 = 1.0f;
        editor.Press(back, window);
        EXPECT(camera.ev100 == day && camera.position.x == 0.0f);
    }
    // A game that can no longer be shown leaves what was seen of it last, and the exposure for that.
    editor.source->Set("main.luau", main(box + ", models = { box = { file = 'none.glb' } }"));
    EXPECT(editor.Await([&] { return !editor.Player().GetErrors().empty(); }) && !editor.Player().IsRunning());
    for (int i = 0; i < 2; ++i) // also when it was tried again
    {
        camera.position.x = 3.0f;
        camera.ev100 = 1.0f;
        editor.Press("Reset camera", "Scene");
        EXPECT(camera.ev100 == day && camera.position.x == 0.0f);
        editor.Press("Restart");
    }
    // In another scene's place it is that scene's.
    EXPECT(editor.app->LoadScene("cornell_box"));
    editor.Frames(2);
    editor.Press("Play");
    camera.ev100 = 1.0f;
    editor.Press("Reset camera", "Scene");
    EXPECT(camera.ev100 == room && !editor.Player().IsRunning());
}

TEST(Editor_TakesChangedScriptsOver)
{
    // Scripts that cannot be read from the start: there is a sky to be seen until they can.
    GameEditor editor("return {");
    const auto movers = [&] { return editor.app->GetScene()->Desc().moverCount; };
    const auto failed = [&] { return !editor.Player().GetErrors().empty(); };
    EXPECT(!editor.Player().IsRunning() && editor.Player().GetErrors().size() == 1);
    const float sky = std::exchange(editor.app->MutableCamera().ev100, 1.0f);
    editor.Press("Reset camera", "Scene");
    EXPECT(sky > 10.0f && editor.app->MutableCamera().ev100 == sky);
    editor.source->Set("main.luau", ListeningGame());
    EXPECT(editor.Await([&] { return editor.Player().IsRunning(); }) && !failed());
    EXPECT(movers() == 1 && editor.app->GetParameter("raytracing", "maxBounces") == "3");
    // Another scene, and the view that somebody has flown to stays.
    editor.Press("Game's camera");
    editor.app->MutableCamera().position.x = 3.0f;
    editor.source->Set("main.luau", ListeningGame("3"));
    EXPECT(editor.Await([&] { return movers() == 3; }));
    EXPECT(editor.Player().IsRunning() && editor.app->MutableCamera().position.x == 3.0f);
    // What cannot be shown is told, and the game comes back with the mended scripts.
    editor.source->Set("main.luau", ListeningGame("0"));
    EXPECT(editor.Await(failed) && !editor.Player().IsRunning());
    editor.source->Set("main.luau", ListeningGame("2"));
    EXPECT(editor.Await([&] { return movers() == 2; }) && editor.Player().IsRunning() && !failed());
    // Another scene in the viewport: the game ends, and leaves the renderer's parameters as they were.
    EXPECT(editor.app->LoadScene("furnace") && !editor.Player().IsRunning());
    EXPECT(movers() == 0 && editor.app->GetParameter("raytracing", "maxBounces") != "3");
    editor.Frames(2);
    editor.Press("Play");
    EXPECT(movers() == 2 && editor.Player().IsRunning() && editor.app->GetParameter("raytracing", "maxBounces") == "3");
}

// A scene that this device cannot draw is refused as one that cannot be read: the devices and the renderer are the
// editor's again, and other scripts bring the game back.
TEST(Editor_RefusesAGameItCannotDraw)
{
    GameEditor editor(ListeningGame(), SmallOptions(), {.backend = rhi::Backend::Null, .clusteredGeometry = false});
    const auto& errors = editor.Player().GetErrors();
    editor.Click();
    EXPECT(editor.Player().IsRunning() && editor.Game().HoldsMouse());
    std::string terrain = ListeningGame();
    const std::string_view room = "cornell_box";
    terrain.replace(terrain.find(room), room.size(), "terrain_patch");
    editor.source->Set("main.luau", terrain);
    EXPECT(editor.Await([&] { return !errors.empty(); }));
    EXPECT(errors.size() == 1 && errors[0].message.find("clustered geometry") != std::string::npos);
    editor.Frames(2);
    EXPECT(!editor.Player().IsRunning() && !editor.Game().HoldsMouse());
    EXPECT(editor.app->GetParameter("raytracing", "maxBounces") != "3");
    editor.source->Set("main.luau", ListeningGame("2"));
    EXPECT(editor.Await([&] { return editor.Player().IsRunning(); }) && errors.empty());
}

TEST(Editor_PlaysWithoutPanels)
{
    editor::EditorOptions options = SmallOptions();
    options.panels = false;
    GameEditor editor(ListeningGame(), options);
    const char* const kFull = "##Viewport without the panels";
    EXPECT(editor.Game().IsPlayed() && editor.IsShown(kFull) && !editor.IsShown("Viewport") && !editor.IsShown("Game"));
    editor.Frames(30);
    EXPECT(editor.app->GetRunner()->GetDesc().width == 1600 && editor.app->GetRunner()->GetDesc().height == 900);
    editor.Click(kFull);
    EXPECT(editor.Game().HoldsMouse());
    editor.Type(ImGuiKey_F1);
    editor.Frames(3);
    EXPECT(editor.IsShown("Viewport") && editor.IsShown("Game") && editor.IsShown("Scene") && !editor.IsShown(kFull));
    EXPECT(editor.Game().IsPlayed() && !editor.Game().HoldsMouse()); // the panels take the mouse
    const float width = ImGui::FindWindowByName("Viewport")->Size.x;
    EXPECT(width > 100.0f && width < 1200.0f);
    editor.Type(ImGuiKey_F1);
    editor.Type(ImGuiKey_F1);
    editor.Frames(3);
    EXPECT(ImGui::FindWindowByName("Viewport")->Size.x == width); // where it was
}
