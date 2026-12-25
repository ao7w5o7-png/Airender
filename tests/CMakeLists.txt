get_property(feature_tests GLOBAL PROPERTY AIR_FEATURE_TESTS)

add_executable(air_tests
    TestMain.cpp
    CoreTests.cpp
    CaptureTests.cpp
    MemoryTests.cpp
    CrashContextTests.cpp
    CrashHandlerTests.cpp
    TaskSystemTests.cpp
    GpuMemoryTests.cpp
    GpuParticleTests.cpp
    RenderGraphTests.cpp
    UploadTests.cpp
    RendererTests.cpp
    GoldenTests.cpp
    DiagnosticsTests.cpp
    ProfileReportTests.cpp
    ShaderHotReloadTests.cpp
    PipelineRecipesTests.cpp
    SceneTests.cpp
    AnimationTests.cpp
    SceneFilesTests.cpp
    ClusterTests.cpp
    WorldTests.cpp
    ClusterLodTests.cpp
    ClusterUvTests.cpp
    ClusterLeafCardTests.cpp
    RasterTests.cpp
    MaterialTexturesTests.cpp
    SkyTests.cpp
    CloudTests.cpp
    DynamicsTests.cpp
    MoverTests.cpp
    StageTests.cpp
    ${PROJECT_SOURCE_DIR}/apps/aircli/RenderedGame.cpp
    VegetationTests.cpp
    ForestTests.cpp
    OpacityMicromapTests.cpp
    VolumeTests.cpp
    VdbTests.cpp
    MomentTests.cpp
    VolumeBricksTests.cpp
    TerrainTests.cpp
    OceanTests.cpp
    CoastStrandTests.cpp
    CoastWhitecapTests.cpp
    RippleTests.cpp
    RiverTests.cpp
    ${feature_tests}
)
target_include_directories(air_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# A feature's tests find what its shaders include of each other as its sources do.
foreach(test IN LISTS feature_tests)
    get_filename_component(dir ${test} DIRECTORY)
    set_source_files_properties(${test} PROPERTIES INCLUDE_DIRECTORIES "${dir}/../shaders;${dir}/../src")
endforeach()
target_compile_definitions(air_tests PRIVATE AIR_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
                                             AIR_BUILD_SHADER_DIR="${AIR_SHADER_OUTPUT_DIR}")
target_link_libraries(air_tests PRIVATE air_builtin_features air_scenes air_stage)
air_target_defaults(air_tests)
air_optimize_debug(air_tests CloudTests.cpp ClusterLeafCardTests.cpp ClusterTests.cpp ForestTests.cpp VolumeTests.cpp
                   ${PROJECT_SOURCE_DIR}/src/features/raytracing/tests/SubsurfaceTests.cpp
                   ${PROJECT_SOURCE_DIR}/src/features/raytracing/tests/VolumeMarchTests.cpp)
air_use_engine_allocator(air_tests)
air_target_d3d12_runtime(air_tests)
add_test(NAME air_tests COMMAND air_tests)

if(AIR_RHI_D3D12)
    add_executable(air_coastcheck EXCLUDE_FROM_ALL CoastGpuCheck.cpp)
    target_link_libraries(air_coastcheck PRIVATE air_builtin_features air_scenes)
    air_target_defaults(air_coastcheck)
    air_use_engine_allocator(air_coastcheck)
    air_target_d3d12_runtime(air_coastcheck)

    add_executable(air_particlecheck EXCLUDE_FROM_ALL GpuParticleCheck.cpp)
    target_link_libraries(air_particlecheck PRIVATE air_renderer)
    air_target_defaults(air_particlecheck)
    air_use_engine_allocator(air_particlecheck)
    air_target_d3d12_runtime(air_particlecheck)
endif()

# A process that crashes on purpose, and a DLL that crashes in its loader notifications: CrashHandlerTests.cpp checks
# the dumps the crash handler writes for them (docs/architecture.md §9.3).
if(WIN32)
    add_executable(air_crash_probe CrashProbe.cpp)
    target_link_libraries(air_crash_probe PRIVATE air_core)
    air_target_defaults(air_crash_probe)
    air_use_engine_allocator(air_crash_probe)
    add_library(air_crash_probe_dll MODULE CrashProbeDll.cpp)
    air_target_defaults(air_crash_probe_dll)
    add_dependencies(air_tests air_crash_probe air_crash_probe_dll)
    target_compile_definitions(air_tests PRIVATE AIR_CRASH_PROBE="$<TARGET_FILE:air_crash_probe>"
                                                 AIR_CRASH_PROBE_DLL="$<TARGET_FILE:air_crash_probe_dll>")
endif()

# The editor UI runs headless on the Null device (no window, no ImGui backends).
if(TARGET air_editor_ui)
    target_sources(air_tests PRIVATE EditorTests.cpp)
    target_link_libraries(air_tests PRIVATE air_editor_ui)
    if(WIN32)
        target_sources(air_tests PRIVATE GameDevicesTests.cpp ${PROJECT_SOURCE_DIR}/apps/aireditor/GameDevices.cpp)
        target_link_libraries(air_tests PRIVATE xinput9_1_0 imm32)
    endif()
endif()

# The physics library's tests in an executable of their own: it links air_physics and air_core only, so the
# dynamics iterate without building the renderer. Run all: air_physics_tests; matching: air_physics_tests <substring>.
file(GLOB air_physics_test_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/physics/*.cpp
     ${CMAKE_CURRENT_SOURCE_DIR}/physics/*.h)
add_executable(air_physics_tests TestMain.cpp ${air_physics_test_sources})
target_include_directories(air_physics_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(air_physics_tests PRIVATE air_physics)
air_target_defaults(air_physics_tests)
air_use_engine_allocator(air_physics_tests)
add_test(NAME air_physics_tests COMMAND air_physics_tests)

file(GLOB air_audio_test_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/audio/Audio*.cpp
                                                 ${CMAKE_CURRENT_SOURCE_DIR}/audio/Mixer*.cpp)
add_executable(air_audio_tests TestMain.cpp ${air_audio_test_sources})
target_include_directories(air_audio_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(air_audio_tests PRIVATE air_audio)
air_target_defaults(air_audio_tests)
air_use_engine_allocator(air_audio_tests)
add_test(NAME air_audio_tests COMMAND air_audio_tests)

# The script machine and the framework written in it, without the renderer.
file(GLOB air_script_test_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/script/*.cpp
                                                  ${CMAKE_CURRENT_SOURCE_DIR}/script/*.h)
add_executable(air_script_tests TestMain.cpp ${air_script_test_sources})
target_include_directories(air_script_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(air_script_tests PRIVATE AIR_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(air_script_tests PRIVATE air_script_check)
air_target_defaults(air_script_tests)
air_use_engine_allocator(air_script_tests)
add_test(NAME air_script_tests COMMAND air_script_tests)

# Games made of scripts, without a renderer: sessions and what scripts call of the engine.
file(GLOB air_gameplay_test_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gameplay/*.cpp
                                                    ${CMAKE_CURRENT_SOURCE_DIR}/gameplay/*.h)
add_executable(air_gameplay_tests TestMain.cpp ${air_gameplay_test_sources})
target_include_directories(air_gameplay_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(air_gameplay_tests PRIVATE AIR_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(air_gameplay_tests PRIVATE air_gameplay_tool air_script_check)
air_target_defaults(air_gameplay_tests)
air_use_engine_allocator(air_gameplay_tests)
add_test(NAME air_gameplay_tests COMMAND air_gameplay_tests)
