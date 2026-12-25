// aireditor: Win32 window + DXGI swapchain + Dear ImGui (Win32 / DX12 backends) around EditorApp.
//
//   aireditor [--scene NAME] [--shaders DIR] [--features a,b,...] [--no-vsync] [--no-dlss]
//             [--dlss-mode auto|dlaa|quality|balanced|performance|ultra] [--gpu-validation] [--no-validation]
//             [--focus WINDOW] [--pix] [--crash-dumps off|on|full]
//             [--lod-error PIXELS[,SHADOW_PIXELS[,OFFSCREEN_SCALE[,MOTION]]]]   (clustered meshes, as aircli's)
//             [--camera EX,EY,EZ,TX,TY,TZ[,FOV]]   (eye, target, degrees: the view the scene opens with)
//             [--no-clouds]   (no default cloud layer over scenes under the physical sky)
//             [--prewarm-pipelines game|all|collected|compute|graphics|raytracing|nrd|feature/filename.dxil]
//             [--recipes FILE] [--no-pso-capture] [--play-only]
//   aireditor --scripts DIR [--assets DIR] [--alias NAME=DIR]... [...]   (a game made of scripts in place of --scene)
//
// --scripts plays a game (docs/architecture.md §12.4): a click into the viewport gives it the keyboard, the mouse and
// the gamepad, Escape gives the mouse back, and scripts that are saved are taken over while it runs. --assets names the
// folder of its models and sounds, --alias one that its scripts require files from (in place of the one in .luaurc).
// --camera opens with the free camera there, and --set goes before the parameters that the game sets.
// --play-only starts with the viewport alone, as a player would see the game; F1 brings the panels and hides them.
// --pix loads PIX's GPU capturer before the device is created, so PIX (Attach) can capture the running
// editor, and File > Capture GPU frame (PIX) writes the next frame's capture to out/captures; without
// it PIX can only capture an editor it launched itself.
// --crash-dumps: what a GPU crash leaves in out/crashes (DirectX dump files, docs/architecture.md §9.3);
// on by default, full adds the driver's costly tracking, DRED and PIX's events in the dump.
// --features replaces the feature chain (default raytracing,nrd,taa,particles,exposure,tonemap). DLSS Ray
// Reconstruction is the default denoiser: it is inserted after the path tracer in place of nrd and taa (--no-dlss keeps
// them; where it cannot run, not an RTX GPU, the editor falls back to them). --focus brings a window to front at
// startup (selects its dock tab), e.g. --focus "Profiler (HTML)".
//
// The HTML profiler panel is a WebView2 control (WebViewHost.cpp) in a child window over the
// panel; the main window clips its children so the swapchain does not paint over it.
//
// The UI is drawn by one render graph pass at the end of every frame, into the swapchain back
// buffer, reading the frame output as a shader resource. ImGui's textures (font atlas) and the
// viewport image live in the RHI's bindless descriptor heap, so ImGui and the renderer share one
// shader-visible heap.

#include "Dx12Ui.h"
#include "EditorApp.h"
#include "GameDevices.h"
#include "GameView.h"
#include "PipelineWarmup.h"
#if AIR_WITH_WEBVIEW2
#include "WebViewHost.h"
#endif

#include "air/audio/Mixer.h"
#include "air/audio/Output.h"
#include "air/core/CrashHandler.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/rhi/PipelineRecipes.h"
#include "air/rhi/RHIDevice.h"
#include "air/script/Source.h"

#include <imgui.h>
#include <imgui_impl_win32.h>

#include <windows.h>

#include <objbase.h>
#include <shellapi.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

// NOLINTNEXTLINE(readability-identifier-naming): the library's own name
extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace
{

using namespace air;

std::filesystem::path DefaultRecipeFile()
{
    const auto folder = [](const wchar_t* name)
    {
        const DWORD length = GetEnvironmentVariableW(name, nullptr, 0);
        if (!length)
        {
            return std::filesystem::path{};
        }
        std::wstring buffer(length, L'\0');
        const DWORD count = GetEnvironmentVariableW(name, buffer.data(), length);
        return count && count < length ? std::filesystem::path(buffer.c_str()) : std::filesystem::path{};
    };
    auto directory = folder(L"AIR_PSO_CACHE_DIR");
    if (directory.empty())
    {
        directory = folder(L"LOCALAPPDATA");
        if (directory.empty())
        {
            return {};
        }
        directory /= L"Airender/PSO";
    }
    return directory / L"observed.airrecipes";
}

struct WindowState
{
    u32 width = 1600;
    u32 height = 900;
    bool resized = false;
    bool minimized = false;
    bool loading = false;
};
WindowState gWindow;
editor::GameDevices* gDevices = nullptr; // while there is a game to play

void PaintLoading(HWND hwnd)
{
    PAINTSTRUCT paint{};
    HDC dc = BeginPaint(hwnd, &paint);
    RECT area{};
    GetClientRect(hwnd, &area);
    SetDCBrushColor(dc, RGB(10, 25, 33));
    FillRect(dc, &area, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
    SetBkMode(dc, TRANSPARENT);
    const int cy = area.bottom / 2;
    const auto line = [&](int y, int height, int weight, COLORREF color, const wchar_t* text)
    {
        HFONT font = CreateFontW(-height, 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                                 CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
        auto old = SelectObject(dc, font);
        SetTextColor(dc, color);
        RECT rect{0, cy + y - height, area.right, cy + y + height};
        DrawTextW(dc, text, -1, &rect, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        SelectObject(dc, old);
        DeleteObject(font);
    };
    line(-32, 40, FW_SEMIBOLD, RGB(247, 247, 239), L"Airender Editor");
    line(28, 18, FW_NORMAL, RGB(176, 202, 205), L"Loading scene and preparing shaders...");
    line(78, 15, FW_NORMAL, RGB(139, 169, 178), L"First launch may take a few minutes");
    EndPaint(hwnd, &paint);
}

bool PumpMessages()
{
    MSG msg{};
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
    {
        if (msg.message == WM_QUIT)
        {
            return false;
        }
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return true;
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    if (gDevices)
    {
        gDevices->HandleMessage(msg, wParam, lParam);
    }
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wParam, lParam))
    {
        return 1;
    }
    switch (msg)
    {
    case WM_PAINT:
        if (gWindow.loading)
        {
            PaintLoading(hwnd);
            return 0;
        }
        break;
    case WM_SIZE:
        gWindow.minimized = wParam == SIZE_MINIMIZED;
        if (!gWindow.minimized)
        {
            gWindow.width = LOWORD(lParam);
            gWindow.height = HIWORD(lParam);
            gWindow.resized = true;
        }
        return 0;
    case WM_SYSCOMMAND:
        if ((wParam & 0xFFF0) == SC_KEYMENU)
        {
            return 0; // no ALT application menu
        }
        break;
    case WM_DPICHANGED:
    {
        const RECT* suggested = reinterpret_cast<const RECT*>(lParam);
        SetWindowPos(hwnd, nullptr, suggested->left, suggested->top, suggested->right - suggested->left,
                     suggested->bottom - suggested->top, SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    }
    case WM_LBUTTONDOWN:
    case WM_RBUTTONDOWN:
    case WM_MBUTTONDOWN:
        // Clicking the editor takes the keyboard back from the HTML profiler's web view.
        if (GetFocus() != hwnd)
        {
            SetFocus(hwnd);
        }
        break;
#if AIR_WITH_WEBVIEW2
    case WM_MOVE: editor::NotifyWebViewParentMoved(); break;
#endif
    case WM_DESTROY: PostQuitMessage(0); return 0;
    default: break;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

std::string Narrow(const wchar_t* text)
{
    const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    std::string out(size > 0 ? size - 1 : 0, '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), size, nullptr, nullptr);
    return out;
}

void ApplyStyle(float dpiScale)
{
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.GrabRounding = 3.0f;
    style.TabRounding = 3.0f;
    style.ScaleAllSizes(dpiScale);
    style.FontScaleDpi = dpiScale;
}

// For what a game writes over its picture: letters of any size, and of the languages that Windows brings. Null: the
// fonts are not there.
ImFont* AddGameFont()
{
    wchar_t windows[MAX_PATH] = {};
    GetWindowsDirectoryW(windows, MAX_PATH);
    const std::string fonts = Narrow(windows) + "\\Fonts\\";
    ImFontAtlas& atlas = *ImGui::GetIO().Fonts;
    atlas.AddFontDefault(); // the panels' stays the first
    ImFontConfig config;
    config.Flags |= ImFontFlags_NoLoadError;
    ImFont* font = atlas.AddFontFromFileTTF((fonts + "segoeui.ttf").c_str(), 0.0f, &config);
    config.MergeMode = font != nullptr;
    ImFont* more = atlas.AddFontFromFileTTF((fonts + "msyh.ttc").c_str(), 0.0f, &config);
    return font ? font : more;
}

} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int showCommand)
{
    InstallCrashHandler("out/crashes"); // CPU crash dumps, next to the GPU's (docs/architecture.md §9.3)
    // WebView2 (the HTML profiler panel) needs a single-threaded apartment on the UI thread.
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    editor::EditorOptions options;
    rhi::DeviceDesc deviceDesc{.backend = rhi::Backend::D3D12, .crashDumpDirectory = "out/crashes"};
    std::string commandLine = "aireditor";
    bool dlss = true;
    std::string warmup;
    std::filesystem::path recipes = DefaultRecipeFile();
    bool captureRecipes = true;
    bool explicitRecipes = false;
    u32 warmupPart = 1, warmupParts = 1;
    bool explicitShaderRoot = false;
    std::vector<float> camera; // --camera: eye, target[, vertical field of view in degrees]
    std::filesystem::path scripts, assets;
    std::map<std::string, std::filesystem::path> aliases;
#ifdef NDEBUG
    deviceDesc.enableValidation = false;
#endif
    {
        int argc = 0;
        LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
        for (int i = 1; i < argc; ++i)
        {
            commandLine += " " + Narrow(argv[i]);
        }
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = Narrow(argv[i]);
            if (arg == "--scene" && i + 1 < argc)
            {
                options.scene = Narrow(argv[++i]);
            }
            else if (arg == "--scripts" && i + 1 < argc)
            {
                scripts = argv[++i];
            }
            else if (arg == "--assets" && i + 1 < argc)
            {
                assets = argv[++i];
            }
            else if (arg == "--alias" && i + 1 < argc)
            {
                const std::wstring alias = argv[++i];
                const size_t split = std::min(alias.find(L'='), alias.size());
                aliases[Narrow(alias.substr(0, split).c_str())] = alias.substr(std::min(split + 1, alias.size()));
            }
            else if (arg == "--play-only")
            {
                options.panels = false;
            }
            else if (arg == "--shaders" && i + 1 < argc)
            {
                explicitShaderRoot = true;
                options.shaderRoot = Narrow(argv[++i]);
            }
            else if (arg == "--recipes")
            {
                if (i + 1 == argc || !argv[i + 1][0] || std::wstring_view(argv[i + 1]).starts_with(L"--"))
                {
                    AIR_LOG(Error, "Warmup", "--recipes needs a file path");
                    LocalFree(static_cast<HLOCAL>(argv));
                    CoUninitialize();
                    return 1;
                }
                recipes = argv[++i];
                explicitRecipes = true;
            }
            else if (arg == "--no-pso-capture")
            {
                captureRecipes = false;
            }
            else if (arg == "--prewarm-pipelines")
            {
                warmup = i + 1 < argc && !std::wstring_view(argv[i + 1]).starts_with(L"--") ? Narrow(argv[++i]) : "all";
            }
            else if (arg == "--warmup-batch")
            {
                const auto number = [&]() -> u32
                {
                    const auto text = i + 1 < argc ? Narrow(argv[++i]) : std::string{};
                    u32 value = 0;
                    const auto* end = text.data() + text.size();
                    const auto result = std::from_chars(text.data(), end, value);
                    return result.ec == std::errc{} && result.ptr == end ? value : 0;
                };
                warmupPart = number();
                warmupParts = number();
                if (!warmupPart || warmupPart > warmupParts || warmupParts > 64)
                {
                    AIR_LOG(Error, "Warmup", "--warmup-batch needs a part and total (1 <= part <= total <= 64)");
                    LocalFree(static_cast<HLOCAL>(argv));
                    CoUninitialize();
                    return 1;
                }
            }
            else if (arg == "--features" && i + 1 < argc)
            {
                options.features.clear();
                const std::string list = Narrow(argv[++i]);
                for (size_t begin = 0; begin <= list.size();)
                {
                    const size_t end = std::min(list.find(',', begin), list.size());
                    if (end > begin)
                    {
                        options.features.push_back(list.substr(begin, end - begin));
                    }
                    begin = end + 1;
                }
            }
            else if (arg == "--dlss")
            {
                dlss = true;
            }
            else if (arg == "--no-dlss")
            {
                dlss = false;
            }
            else if (arg == "--dlss-mode" && i + 1 < argc)
            {
                const std::string mode = Narrow(argv[++i]);
                for (u32 m = 0; m < std::size(editor::kDlssModes); ++m)
                {
                    std::string name = editor::kDlssModes[m].name;
                    std::erase(name, ' ');
                    if (_stricmp(name.c_str(), mode.c_str()) == 0 || (mode == "ultra" && name.starts_with("Ultra")))
                    {
                        options.dlssMode = m;
                    }
                }
            }
            else if (arg == "--no-clouds")
            {
                options.defaultClouds = false;
            }
            else if (arg == "--no-vsync")
            {
                options.vsync = false;
            }
            else if (arg == "--gpu-validation")
            {
                deviceDesc.enableValidation = true;
                deviceDesc.enableGpuValidation = true;
            }
            else if (arg == "--no-validation")
            {
                deviceDesc.enableValidation = false;
            }
            else if (arg == "--pix")
            {
                deviceDesc.loadPixCapturer = true;
            }
            else if (arg == "--crash-dumps" && i + 1 < argc)
            {
                const std::string mode = Narrow(argv[++i]);
                deviceDesc.crashDumps = mode == "off"    ? rhi::CrashDumps::Off
                                        : mode == "full" ? rhi::CrashDumps::Full
                                                         : rhi::CrashDumps::On;
            }
            else if (arg == "--focus" && i + 1 < argc)
            {
                options.focusWindow = Narrow(argv[++i]);
            }
            else if (arg == "--lod-error" && i + 1 < argc)
            {
                // PIXELS[,SHADOW_PIXELS[,OFFSCREEN_SCALE[,MOTION]]], as aircli's; a value that is not a positive
                // number keeps its default (MOTION may be 0: off).
                const std::string values = Narrow(argv[++i]);
                float* targets[] = {&options.clusters.lodPixels, &options.clusters.shadowLodPixels,
                                    &options.clusters.offscreenLodScale, &options.clusters.motionLod};
                size_t begin = 0;
                for (float* target : targets)
                {
                    if (begin > values.size())
                    {
                        break;
                    }
                    const size_t end = std::min(values.find(',', begin), values.size());
                    float value = 0.0f;
                    const std::from_chars_result parsed =
                        std::from_chars(values.data() + begin, values.data() + end, value);
                    if (parsed.ec == std::errc{} && (value > 0.0f || (value == 0.0f && target == targets[3])))
                    {
                        *target = value;
                    }
                    begin = end + 1;
                }
            }
            else if (arg == "--camera" && i + 1 < argc)
            {
                // EX,EY,EZ,TX,TY,TZ[,FOV], as aircli's (aircli reports a run's last camera so): replaces the
                // scene's view once it loaded.
                const std::string values = Narrow(argv[++i]);
                camera.clear();
                for (size_t begin = 0; begin <= values.size();)
                {
                    const size_t end = std::min(values.find(',', begin), values.size());
                    float value = 0.0f;
                    if (std::from_chars(values.data() + begin, values.data() + end, value).ec == std::errc{})
                    {
                        camera.push_back(value);
                    }
                    begin = end + 1;
                }
            }
            else if (arg == "--set" && i + 1 < argc)
            {
                const std::string assignment = Narrow(argv[++i]);
                const size_t equals = assignment.find('=');
                if (equals != std::string::npos)
                {
                    options.parameters.emplace_back(assignment.substr(0, equals), assignment.substr(equals + 1));
                }
            }
        }
        LocalFree(static_cast<HLOCAL>(argv));
    }
    std::optional<audio::Mixer> mixer; // goes after the game that is heard through it
    if (!scripts.empty())
    {
        stage::PlayerDesc& game = options.game.emplace();
        game.session.scripts = script::OpenFolder(scripts, aliases);
        game.session.assets = assets;
        game.session.mixer = &mixer.emplace();
        if (!game.session.scripts)
        {
            AIR_LOG(Error, "Editor", "--scripts {}: no such folder", Narrow(scripts.c_str()));
            CoUninitialize();
            return 1;
        }
    }
    // Profile reports open in the default browser.
    options.openFile = [](const std::filesystem::path& path)
    { ShellExecuteW(nullptr, L"open", path.c_str(), nullptr, nullptr, SW_SHOWNORMAL); };
    // Next to the executable first (installed layout), then the build tree.
    wchar_t exePath[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    const std::filesystem::path besideExe = std::filesystem::path(exePath).parent_path() / "shaders";
    if (!explicitShaderRoot && std::filesystem::exists(besideExe))
    {
        options.shaderRoot = besideExe;
    }

    if (!warmup.empty())
    {
        auto device = rhi::CreateDevice(deviceDesc);
        const bool success = device && editor::PrewarmPipelines(*device, options.shaderRoot, warmup, warmupPart,
                                                                warmupParts, recipes, explicitRecipes);
        device.reset();
        CoUninitialize();
        return success ? 0 : 1;
    }

    ImGui_ImplWin32_EnableDpiAwareness();
    const float dpiScale =
        ImGui_ImplWin32_GetDpiScaleForMonitor(MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY));

    WNDCLASSEXW windowClass = {sizeof(windowClass)};
    windowClass.style = CS_CLASSDC;
    windowClass.lpfnWndProc = WndProc;
    windowClass.hInstance = instance;
    windowClass.hCursor = LoadCursor(nullptr, IDC_ARROW);
    windowClass.lpszClassName = L"AirenderEditor";
    RegisterClassExW(&windowClass);
    gWindow.width = u32(1600 * dpiScale);
    gWindow.height = u32(900 * dpiScale);
    HWND hwnd = CreateWindowW(windowClass.lpszClassName, L"Airender Editor", WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, 100,
                              100, int(gWindow.width), int(gWindow.height), nullptr, nullptr, instance, nullptr);
#if AIR_WITH_WEBVIEW2
    // The HTML profiler panel's web view keeps its cache in the user's local application data.
    options.createHtmlView = [hwnd]
    {
        wchar_t localAppData[MAX_PATH] = {};
        const DWORD length = GetEnvironmentVariableW(L"LOCALAPPDATA", localAppData, MAX_PATH);
        const std::filesystem::path base = length > 0 && length < MAX_PATH ? std::filesystem::path(localAppData)
                                                                           : std::filesystem::temp_directory_path();
        return editor::CreateWebViewHost(hwnd, base / "Airender" / "WebView2");
    };
#endif

    auto device = rhi::CreateDevice(deviceDesc);
    if (!device)
    {
        MessageBoxW(hwnd, L"Could not create a D3D12 device with DXR 1.1 and shader model 6.6.", L"Airender", MB_OK);
        return 1;
    }
    // Offline preparation never records itself. Interactive sessions capture actual states,
    // including cache hits, so recording can start at any time without clearing the driver cache.
    std::optional<rhi::PipelineRecipes> recorder;
    if (captureRecipes && !recipes.empty())
    {
        recorder.emplace(recipes);
        AIR_LOG(Info, "Pipelines", "collecting pipeline recipes in {}", recipes.string());
    }
    device->SetCrashContext("commandLine", commandLine);
    // PIX's capturer (--pix, or PIX launched the editor) captures frames into files on request.
    if (device->CanCaptureGpuFrames())
    {
        rhi::Device* captureDevice = device.get();
        options.captureGpuFrame = [captureDevice](const std::filesystem::path& path)
        { return captureDevice->CaptureGpuFrames(path, 1); };
    }
    RECT client = {};
    GetClientRect(hwnd, &client);
    gWindow.width = u32(std::max<LONG>(client.right - client.left, 8));
    gWindow.height = u32(std::max<LONG>(client.bottom - client.top, 8));
    auto swapchain = device->CreateSwapchain(
        {.window = hwnd, .width = gWindow.width, .height = gWindow.height, .vsync = options.vsync});
    if (!swapchain)
    {
        return 1;
    }
    gWindow.loading = true;
    ShowWindow(hwnd, showCommand);
    UpdateWindow(hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.ConfigDpiScaleFonts = true;
    ApplyStyle(dpiScale);
    options.gameFont = options.game ? AddGameFont() : nullptr;
    TaskSystem& tasks = TaskSystem::Global(); // the one scheduler the renderer's own work runs on too
    TaskHandle checkpoint;
    auto nextCheckpoint = std::chrono::steady_clock::now();
    int exitCode = 0;
    {
        editor::Dx12Ui ui(*device, rhi::Format::BGRA8_UNORM);
        std::unique_ptr<editor::EditorApp> session;
        audio::Output sound; // goes before the game whose sounds it plays
        bool running = true;
        // Scene construction bakes the initial sky and cloud volumes. Keep the
        // window responsive while the worker owns the device.
        Profiler::Get().SetThreadName("Main");
        const auto load = tasks.Launch("Editor.Load",
                                       [&] { session = std::make_unique<editor::EditorApp>(*device, tasks, options); });
        while (!load.IsCompleted() && (running = PumpMessages()))
        {
            MsgWaitForMultipleObjectsEx(0, nullptr, 40, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
        }
        load.Wait(); // the device and session must outlive the in-flight work even if the window closed
        gWindow.loading = false;
        if (session && running)
        {
            // Start collecting keyboard input only when the first frame is ready.
            ImGui_ImplWin32_Init(hwnd);
            auto& app = *session;
            if (camera.size() >= 6)
            {
                renderer::Camera& view = app.MutableCamera();
                const hlsl::float3 eye(camera[0], camera[1], camera[2]);
                const hlsl::float3 d = hlsl::normalize(hlsl::float3(camera[3], camera[4], camera[5]) - eye);
                view.position = eye;
                view.yaw = std::atan2(-d.x, -d.z); // yaw 0, pitch 0 looks down -z
                view.pitch = std::asin(std::clamp(d.y, -1.0f, 1.0f));
                if (camera.size() >= 7)
                {
                    view.verticalFov = camera[6] * 3.14159265f / 180.0f;
                }
            }
            editor::GameView* game = app.GetGame();
            std::optional<editor::GameDevices> devices;
            if (game)
            {
                gDevices = &devices.emplace(hwnd);
                game->SetCameraFree(!camera.empty());
                if (!sound.Open(*mixer))
                {
                    AIR_LOG(Warning, "Editor", "there is no sound device: the game is silent");
                }
            }
            if (dlss)
            {
                app.SetDlssEnabled(true);
                const auto& active = app.GetActiveFeatures();
                if (std::find(active.begin(), active.end(), "dlss") == active.end())
                {
                    AIR_LOG(Warning, "Editor", "DLSS Ray Reconstruction is unavailable: denoising with NRD and TAA");
                    app.SetDlssEnabled(false);
                }
            }
            auto last = std::chrono::steady_clock::now();
            while (!app.WantsQuit() && PumpMessages())
            {
                // A game that stands still is silent.
                sound.SetPaused(game &&
                                (gWindow.minimized || !game->GetPlayer().IsRunning() || game->GetPlayer().IsPaused()));
                if (gWindow.minimized)
                {
                    if (devices)
                    {
                        devices->Lend(false, false);
                    }
                    Sleep(16);
                    continue;
                }
                if (swapchain->GetDesc().vsync != app.GetVsync())
                {
                    swapchain->SetVsync(app.GetVsync());
                }
                if (gWindow.resized)
                {
                    gWindow.resized = false;
                    swapchain->Resize(gWindow.width, gWindow.height);
                }
                const auto now = std::chrono::steady_clock::now();
                const float dt = std::chrono::duration<float>(now - last).count();
                last = now;

                ui.NewFrame();
                ImGui_ImplWin32_NewFrame();
                ImGui::NewFrame();
                if (game)
                {
                    game->SetDevices(devices->Read(), devices->IsFocused());
                }
                app.BuildUi(dt);
                if (game)
                {
                    devices->Lend(game->IsPlayed(), game->HoldsMouse());
                }
                const auto nowForRecipes = std::chrono::steady_clock::now();
                if (recorder && nowForRecipes >= nextCheckpoint)
                {
                    nextCheckpoint = nowForRecipes + std::chrono::seconds(10);
                    if ((!checkpoint.IsValid() || checkpoint.IsCompleted()) && recorder->HasPending())
                    {
                        checkpoint = tasks.Launch(
                            "Pipelines.Save", [&recorder] { recorder->Save(); }, {}, TaskPriority::Background);
                    }
                }
                ImGui::Render();

                const rhi::TextureHandle backBuffer = swapchain->GetCurrentTexture();
                app.RenderFrame([&](renderer::FrameContext& context)
                                { ui.Draw(context, backBuffer, rhi::Access::Present, rhi::Access::Present); });
                if (!swapchain->Present())
                {
                    AIR_LOG(Fatal, "Editor", "present failed (device removed?), see the log above");
                    exitCode = 1;
                    break;
                }
            }
            gDevices = nullptr;
            ImGui_ImplWin32_Shutdown();
        }
        device->WaitIdle();
    }
    checkpoint.Wait();
    recorder.reset();
    ImGui::DestroyContext();
    swapchain.reset();
    device->WaitIdle();
    if (IsWindow(hwnd))
    {
        DestroyWindow(hwnd);
    }
    UnregisterClassW(windowClass.lpszClassName, instance);
    CoUninitialize();
    return exitCode;
}
