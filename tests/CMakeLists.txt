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
    SceneTests.cpp
    SceneFilesTests.cpp
    ClusterTests.cpp
    WorldTests.cpp
    ClusterLodTests.cpp
    ClusterUvTests.cpp
    ClusterLeafCardTests.cpp
    RasterTests.cpp
    MaterialTexturesTests.cpp
    NeuralTexturesTests.cpp
    SkyTests.cpp
    CloudTests.cpp
    DynamicsTests.cpp
    VegetationTests.cpp
    OpacityMicromapTests.cpp
    VolumeTests.cpp
    VdbTests.cpp
    MomentTests.cpp
    VolumeBricksTests.cpp
    MlpTests.cpp
    TerrainTests.cpp
    MoverTests.cpp
    OceanTests.cpp
    CoastStrandTests.cpp
    CoastWhitecapTests.cpp
    RippleTests.cpp
    ${feature_tests}
)
target_include_directories(air_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(air_tests PRIVATE AIR_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
                                             AIR_BUILD_SHADER_DIR="${AIR_SHADER_OUTPUT_DIR}")
target_link_libraries(air_tests PRIVATE air_builtin_features)
air_target_defaults(air_tests)
air_use_engine_allocator(air_tests)
air_target_d3d12_runtime(air_tests)
air_target_ntc_runtime(air_tests)
add_test(NAME air_tests COMMAND air_tests)

if(AIR_RHI_D3D12)
    add_executable(air_coastcheck EXCLUDE_FROM_ALL CoastGpuCheck.cpp)
    target_link_libraries(air_coastcheck PRIVATE air_builtin_features)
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
endif()
