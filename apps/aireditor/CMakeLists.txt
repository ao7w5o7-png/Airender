# The editor is split in two:
#   air_editor_ui  platform-independent UI and frame logic (Dear ImGui core only). Builds everywhere
#                  and is exercised headless by tests/EditorTests.cpp on the Null backend.
#   aireditor      the Windows executable: Win32 window, DXGI swapchain, ImGui Win32 + DX12 backends,
#                  and the WebView2 host of the HTML profiler panel.
add_library(air_editor_ui
    EditorApp.cpp
    DiagnosticsPanels.cpp
    GameView.cpp
    ParticlePanel.cpp
    Widgets.cpp
)
target_include_directories(air_editor_ui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(air_editor_ui PUBLIC air_builtin_features air_scenes air_stage air_imgui_core)
target_compile_definitions(air_editor_ui PUBLIC AIR_DEFAULT_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders")
air_target_defaults(air_editor_ui)

if(AIR_RHI_D3D12)
    add_executable(aireditor WIN32 MainWin32.cpp PipelineWarmup.cpp Dx12Ui.cpp GameDevices.cpp)
    target_link_libraries(aireditor PRIVATE air_editor_ui air_imgui xinput9_1_0 imm32)
    if(TARGET air_feature_raytracing)
        target_compile_definitions(aireditor PRIVATE AIR_WARMUP_RAYTRACING=1)
        target_link_libraries(aireditor PRIVATE air_feature_raytracing)
    endif()
    if(TARGET air_webview2)
        target_sources(aireditor PRIVATE WebViewHost.cpp)
        target_link_libraries(aireditor PRIVATE air_webview2)
        target_compile_definitions(aireditor PRIVATE AIR_WITH_WEBVIEW2=1)
    endif()
    if(MINGW)
        target_link_options(aireditor PRIVATE -municode) # entry point is wWinMain
    endif()
    air_target_defaults(aireditor)
    air_use_engine_allocator(aireditor)
    air_target_d3d12_runtime(aireditor)
    if(COMMAND air_target_dlss_runtime)
        air_target_dlss_runtime(aireditor)
    endif()
endif()
