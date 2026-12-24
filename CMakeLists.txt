cmake_minimum_required(VERSION 3.24)
project(Airender VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# A static library waits only for what makes a file it compiles, not for the libraries its programs will link.
set(CMAKE_OPTIMIZE_DEPENDENCIES ON)

# The engine's source folder. A project built on the engine may add this folder to its own build tree
# (add_subdirectory): the helpers of cmake/*.cmake then run in that project's directories, where
# PROJECT_SOURCE_DIR is its own. They name the engine's files by this.
set(AIR_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
if(WIN32)
    set(AIR_D3D12_DEFAULT ON)
else()
    set(AIR_D3D12_DEFAULT OFF)
endif()

option(AIR_RHI_D3D12  "Build the Direct3D 12 RHI backend" ${AIR_D3D12_DEFAULT})
option(AIR_RHI_VULKAN "Build the Vulkan RHI backend (requires Vulkan SDK)" OFF)
option(AIR_BUILD_TESTS "Build unit tests" ON)
option(AIR_BUILD_APPS  "Build command line apps" ON)
option(AIR_BUILD_EDITOR "Build the ImGui editor (UI library + tests everywhere, executable on Windows/D3D12)" ON)
# The libraries the editor draws with (Dear ImGui, its Win32 and D3D12 backends, the WebView2 loader), for an
# application with a window of its own that is built without the editor.
option(AIR_WITH_UI "Build the UI libraries without the editor" OFF)
option(AIR_WITH_DLSS "Build the DLSS feature (Windows, D3D12, NVIDIA DLSS SDK)" ${AIR_D3D12_DEFAULT})
option(AIR_WITH_NRD "Build the NRD denoiser feature (D3D12, NVIDIA NRD built from source)" ${AIR_D3D12_DEFAULT})
# Preview Agility SDK: DXR clustered geometry (docs/architecture.md §8.22). Off: the retail SDK, without it.
option(AIR_D3D12_PREVIEW "Use the preview Agility SDK for DXR clustered geometry" ${AIR_D3D12_DEFAULT})
# Shader debug information for GPU debuggers (cmake/AirShaders.cmake): pdb (default) writes it, with the
# sources, to <build>/shaders/pdb/<hash>.pdb and keeps the DXIL as without; embed puts it in the DXIL.
set(AIR_SHADER_DEBUG pdb CACHE STRING "Shader debug information: off, pdb or embed")
set_property(CACHE AIR_SHADER_DEBUG PROPERTY STRINGS off pdb embed)
unset(AIR_SHADER_DEBUG_INFO CACHE) # the former on / off switch (embed)
option(AIR_SHADER_OPTIMIZE "Optimize shaders (off: -Od, every variable kept for stepping in a GPU debugger)" ON)
option(AIR_WITH_MODEL_FILES "Scenes made from downloaded model files (ufbx, cgltf, stb_image)" ON)
option(AIR_ENABLE_ASAN "Build with AddressSanitizer" OFF)
option(AIR_ENABLE_TSAN "Build with ThreadSanitizer" OFF)
# The engine's general allocator (src/core/include/air/core/Memory.h): mimalloc, or the C runtime's. The
# sanitizers watch the C runtime's allocations: off with them.
option(AIR_MIMALLOC "General-purpose allocator: mimalloc (off: the C runtime's)" ON)
if(AIR_ENABLE_ASAN OR AIR_ENABLE_TSAN)
    set(AIR_MIMALLOC OFF)
endif()

if(AIR_RHI_D3D12 AND NOT WIN32)
    message(FATAL_ERROR "AIR_RHI_D3D12 requires Windows")
endif()
if(NOT AIR_RHI_D3D12)
    set(AIR_WITH_DLSS OFF)
endif()

include(cmake/AirCompileOptions.cmake)
include(cmake/AirEmbed.cmake)
include(cmake/AirThirdParty.cmake)
include(cmake/AirShaders.cmake)
include(cmake/AirFeatures.cmake)

add_subdirectory(src/core)
add_subdirectory(src/rhi)
add_subdirectory(src/rdg)
add_subdirectory(src/renderer)
add_subdirectory(src/scenes EXCLUDE_FROM_ALL) # built for whoever links it
add_subdirectory(src/features)
add_subdirectory(src/physics)
add_subdirectory(src/audio)
add_subdirectory(src/script)
add_subdirectory(src/gameplay)
add_subdirectory(src/stage)

if(AIR_BUILD_APPS)
    add_subdirectory(apps/aircli)
endif()
if(AIR_BUILD_EDITOR AND EXISTS ${PROJECT_SOURCE_DIR}/apps/aireditor/CMakeLists.txt)
    add_subdirectory(apps/aireditor)
endif()

if(AIR_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

air_write_shader_manifest()

message(STATUS "Airender: D3D12=${AIR_RHI_D3D12} Vulkan=${AIR_RHI_VULKAN} Editor=${AIR_BUILD_EDITOR} "
               "DLSS=${AIR_WITH_DLSS} Tests=${AIR_BUILD_TESTS}")

# Built inside another project's tree, the helpers its targets call (air_use_engine_allocator,
# air_target_d3d12_runtime) read variables of this directory: hand them up. The cache holds the others.
if(NOT PROJECT_IS_TOP_LEVEL)
    foreach(name AIR_ENGINE_DIR AIR_AGILITY_EXPORTS AIR_SHADER_OUTPUT_DIR)
        set(${name} "${${name}}" PARENT_SCOPE)
    endforeach()
endif()
