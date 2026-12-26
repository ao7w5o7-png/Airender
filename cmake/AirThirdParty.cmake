# Third-party SDKs.
#
# Everything is downloaded at configure time into AIR_DEPS_DIR (default: <source>/.deps, shared by
# all build directories) from pinned versions, or taken from a local copy through the override
# variables below. Nothing is committed to the repository.
#
#   SDK                         Version         Override               Used by
#   DirectX 12 Agility SDK      1.620.1         AIR_AGILITY_SDK_DIR    D3D12 backend (headers + D3D12Core.dll)
#     preview (AIR_D3D12_PREVIEW) 1.722.0-preview                      the same, with DXR clustered geometry
#   DirectX Shader Compiler     1.9.2609.5      AIR_DXC_EXECUTABLE     HLSL -> DXIL / SPIR-V at build time
#   Dear ImGui (docking)        1.93.0          AIR_IMGUI_DIR          editor
#   NVIDIA DLSS SDK             310.9.1         AIR_DLSS_SDK_DIR       dlss feature (Ray Reconstruction)
#   NVIDIA NRD (+ ShaderMake, MathLib) 4.18.0   AIR_NRD_DIR            nrd feature (denoisers), built from source
#   Microsoft WebView2 SDK      1.0.4314.35     AIR_WEBVIEW2_SDK_DIR   editor's HTML profiler panel (Windows)
#   WinPixEventRuntime (pix3.h) 1.0.240308001   AIR_PIX_RUNTIME_DIR    D3D12 backend: PIX events, captures
#   Microsoft DirectStorage     1.4.0           AIR_DIRECTSTORAGE_DIR  D3D12 backend: files read into buffers, GDeflate
#     (headers MIT; dstorage.dll and dstoragecore.dll redistributable under the DirectStorage SDK license, both in
#     the package; loaded at run time: without them clustered geometry streams from mapped files)
#   ufbx, cgltf, stb_image      0.23.1, 1.15                           scenes made from model files (FBX, OBJ, glTF)
#   mimalloc                    3.5.3                                  the engine's general allocator (AIR_MIMALLOC)
#   meshoptimizer               1.3                                    clustered geometry (cluster LOD), glTF meshopt decoding
#   Jolt Physics                5.7.0           AIR_JOLT_DIR           air_physics: the rigid-body world, built from source
#   Luau                        0.751           AIR_LUAU_DIR           air_script: the language of game scripts, built from source
#
# Targets / functions defined here:
#   air_agility_sdk               INTERFACE: Agility SDK headers (must win over the Windows SDK ones)
#   air_imgui_core                STATIC: ImGui core (editor UI library, any platform)
#   air_imgui                     STATIC: Win32 + DX12 backends (editor executable, Windows)
#   air_dlss                      INTERFACE: NGX headers + import library
#   air_webview2                  INTERFACE: WebView2 headers + static loader (the runtime ships with Windows)
#   air_pix                       INTERFACE: pix3.h (USE_PIX) + WinPixEventRuntime import library
#   air_directstorage             INTERFACE: DirectStorage headers (AIR_WITH_DIRECTSTORAGE=1; no import library)
#   air_target_d3d12_runtime(t)   exports the Agility SDK version from executable t and copies the runtime DLLs
#                                 (Agility SDK into D3D12\, WinPixEventRuntime.dll and DirectStorage's next to it)
#   air_target_dlss_runtime(t)    copies the DLSS DLLs next to executable t
#   air_mimalloc                  STATIC: mimalloc (AIR_MIMALLOC), linked by air_core
#   air_meshoptimizer             STATIC: meshoptimizer and its cluster LOD builder (AIR_WITH_MESHOPTIMIZER=1)
#   Jolt                          STATIC: Jolt Physics as configured below (only air_physics links it)
#   Luau.VM, .Compiler, .CodeGen  STATIC: running scripts (only air_script links them)
#   Luau.Analysis                 STATIC: checking their types (only air_script_check links it)

set(AIR_DEPS_DIR "${PROJECT_SOURCE_DIR}/.deps" CACHE PATH "Download cache for third-party SDKs")

set(AIR_AGILITY_SDK_VERSION 1.620.1)
set(AIR_AGILITY_SDK_SHA256 a8a494c3e5f687d9be0a465ec8248da70781ab689d888db8806b600422722be6)
set(AIR_DXC_VERSION 1.9.2609.5)
set(AIR_DXC_SHA256 73cfa082245918c2cc1ec6740250eb7377e83a757b3b3a3e16e0d71535bfbfc3)
# DXR clustered geometry is preview only: the preview runtime and a feature that needs Windows Developer Mode.
set(AIR_AGILITY_SDK_PREVIEW_VERSION 1.722.0-preview)
set(AIR_AGILITY_SDK_PREVIEW_SHA256 bf9915dbb39f7c97018d42b36e65469f11c864b805e3bc9a773eba364208cdc3)
set(AIR_IMGUI_TAG v1.93.0-docking)
set(AIR_DLSS_TAG v310.9.1)
set(AIR_NRD_TAG v4.18.0)
set(AIR_SHADERMAKE_COMMIT 3f01623a76b092ac127d2debd79a672f55d77665) # NRD v4.18.0's
set(AIR_MATHLIB_TAG v11)                                             # NRD v4.18.0's
set(AIR_UFBX_TAG v0.23.1)
set(AIR_CGLTF_TAG v1.15)
set(AIR_STB_COMMIT a7d4c2175630e1ea5b6f8dd00ab96fed0b97b96d)
set(AIR_WEBVIEW2_VERSION 1.0.4314.35)
set(AIR_WEBVIEW2_SHA256 90778deb1b77e36292828b4b5833c9255c27533f40e0ddd55891ae718944edc4)
set(AIR_PIX_RUNTIME_VERSION 1.0.240308001)
set(AIR_PIX_RUNTIME_SHA256 726acc93d6968e2146261a1e415521747d50ad69894c2b42b5d0d4c29fd66ec4)
set(AIR_DIRECTSTORAGE_VERSION 1.4.0)
set(AIR_DIRECTSTORAGE_SHA256 0838e7f71b14acfbd1ac7ecc5e943f6c95e4f4e679e8a67f8ff6e7c102414321)
set(AIR_MIMALLOC_TAG v3.5.3)
set(AIR_MESHOPTIMIZER_TAG v1.3)
set(AIR_JOLT_TAG v5.7.0)
set(AIR_LUAU_TAG 0.751)

# Downloads url to dest unless it already exists. Sets <outVar> to TRUE on success.
function(air_download url dest outVar)
    set(${outVar} TRUE PARENT_SCOPE)
    if(EXISTS "${dest}")
        return()
    endif()
    set(hashArgs "")
    if(ARGC GREATER 3)
        set(hashArgs EXPECTED_HASH SHA256=${ARGV3})
    endif()
    file(DOWNLOAD "${url}" "${dest}.part" STATUS status TLS_VERIFY ON ${hashArgs})
    list(GET status 0 code)
    if(NOT code EQUAL 0)
        list(GET status 1 message)
        file(REMOVE "${dest}.part")
        message(WARNING "Airender: download failed: ${url} (${message})")
        set(${outVar} FALSE PARENT_SCOPE)
        return()
    endif()
    file(RENAME "${dest}.part" "${dest}")
endfunction()

# Downloads and unpacks a NuGet package. Sets <outVar> to its directory, or "" on failure.
function(air_fetch_nuget id version sha256 outVar)
    string(TOLOWER "${id}" lower)
    set(dir "${AIR_DEPS_DIR}/${id}.${version}")
    if(NOT EXISTS "${dir}/.complete")
        file(MAKE_DIRECTORY "${AIR_DEPS_DIR}")
        air_download("https://api.nuget.org/v3-flatcontainer/${lower}/${version}/${lower}.${version}.nupkg"
                     "${dir}.nupkg" ok ${sha256})
        if(NOT ok)
            set(${outVar} "" PARENT_SCOPE)
            return()
        endif()
        file(ARCHIVE_EXTRACT INPUT "${dir}.nupkg" DESTINATION "${dir}")
        file(TOUCH "${dir}/.complete")
    endif()
    set(${outVar} "${dir}" PARENT_SCOPE)
endfunction()

# Downloads individual files of a GitHub repository at a tag. Sets <outVar> to the local root or "".
function(air_fetch_github_files repo tag name outVar)
    set(dir "${AIR_DEPS_DIR}/${name}-${tag}")
    if(NOT EXISTS "${dir}/.complete")
        foreach(file IN LISTS ARGN)
            air_download("https://raw.githubusercontent.com/${repo}/${tag}/${file}" "${dir}/${file}" ok)
            if(NOT ok)
                set(${outVar} "" PARENT_SCOPE)
                return()
            endif()
        endforeach()
        file(TOUCH "${dir}/.complete")
    endif()
    set(${outVar} "${dir}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# DirectX 12 Agility SDK
# ---------------------------------------------------------------------------
if(AIR_RHI_D3D12)
    set(AIR_AGILITY_SDK_DIR "" CACHE PATH "Local Agility SDK (unpacked Microsoft.Direct3D.D3D12 package)")
    # Only a directory outside the download cache overrides the download (earlier configures cached the
    # downloaded one here, which must follow AIR_D3D12_PREVIEW).
    set(agilityDir "${AIR_AGILITY_SDK_DIR}")
    string(FIND "${agilityDir}" "${AIR_DEPS_DIR}/" inDeps)
    if(NOT agilityDir OR inDeps EQUAL 0)
        if(AIR_D3D12_PREVIEW)
            air_fetch_nuget(Microsoft.Direct3D.D3D12 ${AIR_AGILITY_SDK_PREVIEW_VERSION}
                            ${AIR_AGILITY_SDK_PREVIEW_SHA256} agilityDir)
        else()
            air_fetch_nuget(Microsoft.Direct3D.D3D12 ${AIR_AGILITY_SDK_VERSION} ${AIR_AGILITY_SDK_SHA256} agilityDir)
        endif()
        if(NOT agilityDir)
            message(FATAL_ERROR "Airender: could not download the Agility SDK; set AIR_AGILITY_SDK_DIR")
        endif()
        set(AIR_AGILITY_SDK_DIR "${agilityDir}" CACHE PATH "" FORCE)
    endif()
    message(STATUS "Airender: Agility SDK ${AIR_AGILITY_SDK_DIR}")
    add_library(air_agility_sdk INTERFACE)
    target_include_directories(air_agility_sdk BEFORE INTERFACE "${AIR_AGILITY_SDK_DIR}/build/native/include")
    # Which runtime the headers belong to. Not D3D12_PREVIEW_SDK_VERSION: the retail headers define it too
    # (the preview of the next release), while their runtime only takes D3D12_SDK_VERSION.
    if(AIR_D3D12_PREVIEW)
        target_compile_definitions(air_agility_sdk INTERFACE AIR_D3D12_PREVIEW_SDK=1)
    else()
        target_compile_definitions(air_agility_sdk INTERFACE AIR_D3D12_PREVIEW_SDK=0)
    endif()

    # The Agility SDK is found through two symbols exported from the executable (not a DLL).
    set(AIR_AGILITY_EXPORTS "${CMAKE_BINARY_DIR}/generated/D3D12AgilityExports.cpp")
    file(WRITE "${AIR_AGILITY_EXPORTS}.in" [[
// Generated by cmake/AirThirdParty.cmake. Selects the DirectX 12 Agility SDK runtime in .\D3D12\.
#include <windows.h>
#include <d3d12.h>
extern "C"
{
#if AIR_D3D12_PREVIEW_SDK // a preview runtime announces its own version
__declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_PREVIEW_SDK_VERSION;
#else
__declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_SDK_VERSION;
#endif
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
]])
    configure_file("${AIR_AGILITY_EXPORTS}.in" "${AIR_AGILITY_EXPORTS}" COPYONLY)

    # WinPixEventRuntime (pix3.h): the D3D12 backend's events in PIX's format (GPU and CPU timing),
    # loading PIX's GPU capturer and capturing frames from the application. Optional: without it the
    # events are plain strings and there is no capture.
    set(AIR_PIX_RUNTIME_DIR "" CACHE PATH "Local WinPixEventRuntime (unpacked WinPixEventRuntime package)")
    if(NOT AIR_PIX_RUNTIME_DIR)
        air_fetch_nuget(WinPixEventRuntime ${AIR_PIX_RUNTIME_VERSION} ${AIR_PIX_RUNTIME_SHA256} pixDir)
        if(pixDir)
            set(AIR_PIX_RUNTIME_DIR "${pixDir}" CACHE PATH "" FORCE)
        endif()
    endif()
    if(AIR_PIX_RUNTIME_DIR AND EXISTS "${AIR_PIX_RUNTIME_DIR}/Include/WinPixEventRuntime/pix3.h")
        add_library(air_pix INTERFACE)
        target_include_directories(air_pix SYSTEM INTERFACE "${AIR_PIX_RUNTIME_DIR}/Include")
        target_link_libraries(air_pix INTERFACE "${AIR_PIX_RUNTIME_DIR}/bin/x64/WinPixEventRuntime.lib")
        target_compile_definitions(air_pix INTERFACE USE_PIX AIR_WITH_PIX=1)
        message(STATUS "Airender: WinPixEventRuntime ${AIR_PIX_RUNTIME_DIR}")
    else()
        message(WARNING "Airender: WinPixEventRuntime not available; D3D12 events without PIX's format, no captures")
    endif()

    # DirectStorage: clustered geometry's groups read from their cache straight into the geometry pool, GDeflate
    # decompressed on the GPU (docs/architecture.md §8.33). Its runtime is loaded when first used: without the
    # package or its DLLs the groups stream from the mapped cache as before.
    set(AIR_DIRECTSTORAGE_DIR "" CACHE PATH "Local DirectStorage (unpacked Microsoft.Direct3D.DirectStorage package)")
    if(NOT AIR_DIRECTSTORAGE_DIR)
        air_fetch_nuget(Microsoft.Direct3D.DirectStorage ${AIR_DIRECTSTORAGE_VERSION} ${AIR_DIRECTSTORAGE_SHA256}
                        directStorageDir)
        if(directStorageDir)
            set(AIR_DIRECTSTORAGE_DIR "${directStorageDir}" CACHE PATH "" FORCE)
        endif()
    endif()
    if(AIR_DIRECTSTORAGE_DIR AND EXISTS "${AIR_DIRECTSTORAGE_DIR}/native/include/dstorage.h")
        add_library(air_directstorage INTERFACE)
        target_include_directories(air_directstorage SYSTEM INTERFACE "${AIR_DIRECTSTORAGE_DIR}/native/include")
        target_compile_definitions(air_directstorage INTERFACE AIR_WITH_DIRECTSTORAGE=1)
        message(STATUS "Airender: DirectStorage ${AIR_DIRECTSTORAGE_DIR}")
    else()
        message(WARNING "Airender: DirectStorage not available; clustered geometry streams from mapped files")
    endif()

    function(air_target_d3d12_runtime target)
        target_sources(${target} PRIVATE "${AIR_AGILITY_EXPORTS}")
        target_link_libraries(${target} PRIVATE air_agility_sdk)
        set(bin "${AIR_AGILITY_SDK_DIR}/build/native/bin/x64")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${target}>/D3D12"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${bin}/D3D12Core.dll" "${bin}/d3d12SDKLayers.dll"
                    "$<TARGET_FILE_DIR:${target}>/D3D12/"
            VERBATIM)
        if(TARGET air_pix)
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${AIR_PIX_RUNTIME_DIR}/bin/x64/WinPixEventRuntime.dll" "$<TARGET_FILE_DIR:${target}>/"
                VERBATIM)
        endif()
        if(TARGET air_directstorage)
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AIR_DIRECTSTORAGE_DIR}/native/bin/x64/dstorage.dll"
                        "${AIR_DIRECTSTORAGE_DIR}/native/bin/x64/dstoragecore.dll" "$<TARGET_FILE_DIR:${target}>/"
                VERBATIM)
        endif()
    endfunction()
else()
    function(air_target_d3d12_runtime target)
    endfunction()
endif()

# ---------------------------------------------------------------------------
# DirectX Shader Compiler
# ---------------------------------------------------------------------------
set(AIR_DXC_EXECUTABLE "" CACHE FILEPATH "dxc used to compile HLSL (empty: download on Windows, PATH elsewhere)")
if(NOT AIR_DXC_EXECUTABLE)
    if(CMAKE_HOST_WIN32)
        air_fetch_nuget(Microsoft.Direct3D.DXC ${AIR_DXC_VERSION} ${AIR_DXC_SHA256} dxcDir)
        if(dxcDir)
            set(AIR_DXC_EXECUTABLE "${dxcDir}/build/native/bin/x64/dxc.exe" CACHE FILEPATH "" FORCE)
        endif()
    else()
        find_program(dxcPath NAMES dxc dxc-3.7 HINTS "$ENV{VULKAN_SDK}/bin")
        if(dxcPath)
            set(AIR_DXC_EXECUTABLE "${dxcPath}" CACHE FILEPATH "" FORCE)
        endif()
    endif()
endif()
if(AIR_DXC_EXECUTABLE)
    message(STATUS "Airender: shaders compiled with ${AIR_DXC_EXECUTABLE}")
else()
    message(STATUS "Airender: dxc not found, shaders are not compiled (the Null backend does not need them)")
endif()

# ---------------------------------------------------------------------------
# Dear ImGui (docking branch): for the editor, or by itself for another application's window (AIR_WITH_UI)
# ---------------------------------------------------------------------------
if(AIR_BUILD_EDITOR OR AIR_WITH_UI)
    set(AIR_IMGUI_DIR "" CACHE PATH "Local Dear ImGui checkout (docking branch)")
    if(NOT AIR_IMGUI_DIR)
        air_fetch_github_files(ocornut/imgui ${AIR_IMGUI_TAG} imgui imguiDir
            imgui.h imgui.cpp imgui_internal.h imgui_draw.cpp imgui_tables.cpp imgui_widgets.cpp imgui_demo.cpp
            imconfig.h imstb_rectpack.h imstb_textedit.h imstb_truetype.h LICENSE.txt
            backends/imgui_impl_dx12.h backends/imgui_impl_dx12.cpp
            backends/imgui_impl_win32.h backends/imgui_impl_win32.cpp)
        if(imguiDir)
            set(AIR_IMGUI_DIR "${imguiDir}" CACHE PATH "" FORCE)
        endif()
    endif()
    if(NOT AIR_IMGUI_DIR)
        message(WARNING "Airender: could not download Dear ImGui (set AIR_IMGUI_DIR); building without the editor")
        set(AIR_BUILD_EDITOR OFF)
        set(AIR_WITH_UI OFF)
    endif()
endif()
if(AIR_BUILD_EDITOR OR AIR_WITH_UI)
    # Core only: the editor UI library and its headless tests build on every platform.
    add_library(air_imgui_core STATIC
        ${AIR_IMGUI_DIR}/imgui.cpp
        ${AIR_IMGUI_DIR}/imgui_draw.cpp
        ${AIR_IMGUI_DIR}/imgui_tables.cpp
        ${AIR_IMGUI_DIR}/imgui_widgets.cpp
        ${AIR_IMGUI_DIR}/imgui_demo.cpp)
    target_include_directories(air_imgui_core SYSTEM PUBLIC ${AIR_IMGUI_DIR} ${AIR_IMGUI_DIR}/backends)
    target_compile_definitions(air_imgui_core PUBLIC IMGUI_DISABLE_OBSOLETE_FUNCTIONS)
    if(AIR_RHI_D3D12)
        add_library(air_imgui STATIC
            ${AIR_IMGUI_DIR}/backends/imgui_impl_dx12.cpp
            ${AIR_IMGUI_DIR}/backends/imgui_impl_win32.cpp)
        target_link_libraries(air_imgui PUBLIC air_imgui_core air_agility_sdk d3d12 dxgi d3dcompiler dwmapi)
    endif()
endif()

# ---------------------------------------------------------------------------
# Microsoft WebView2 SDK: the editor shows the HTML profile report in a panel. Only the static
# loader is linked; the browser runtime itself is part of Windows 11.
# ---------------------------------------------------------------------------
if((AIR_BUILD_EDITOR OR AIR_WITH_UI) AND AIR_RHI_D3D12)
    set(AIR_WEBVIEW2_SDK_DIR "" CACHE PATH "Local WebView2 SDK (unpacked Microsoft.Web.WebView2 package)")
    if(NOT AIR_WEBVIEW2_SDK_DIR)
        air_fetch_nuget(Microsoft.Web.WebView2 ${AIR_WEBVIEW2_VERSION} ${AIR_WEBVIEW2_SHA256} webviewDir)
        if(webviewDir)
            set(AIR_WEBVIEW2_SDK_DIR "${webviewDir}" CACHE PATH "" FORCE)
        endif()
    endif()
    if(AIR_WEBVIEW2_SDK_DIR AND EXISTS "${AIR_WEBVIEW2_SDK_DIR}/build/native/include/WebView2.h")
        add_library(air_webview2 INTERFACE)
        target_include_directories(air_webview2 SYSTEM INTERFACE "${AIR_WEBVIEW2_SDK_DIR}/build/native/include")
        target_link_libraries(air_webview2 INTERFACE "${AIR_WEBVIEW2_SDK_DIR}/build/native/x64/WebView2LoaderStatic.lib"
                                                     version)
    else()
        message(WARNING "Airender: WebView2 SDK not available; the editor opens profile reports in the browser")
    endif()
endif()

# ---------------------------------------------------------------------------
# NVIDIA DLSS SDK (Ray Reconstruction)
# ---------------------------------------------------------------------------
if(AIR_WITH_DLSS)
    set(AIR_DLSS_SDK_DIR "" CACHE PATH "Local NVIDIA DLSS SDK (github.com/NVIDIA/DLSS)")
    if(NOT AIR_DLSS_SDK_DIR)
        set(headers nvsdk_ngx.h nvsdk_ngx_defs.h nvsdk_ngx_params.h nvsdk_ngx_helpers.h
                    nvsdk_ngx_helpers_d3d.h nvsdk_ngx_helpers_cuda.h nvsdk_ngx_loader.h
                    nvsdk_ngx_defs_dlssd.h nvsdk_ngx_params_dlssd.h nvsdk_ngx_helpers_dlssd.h
                    nvsdk_ngx_helpers_dlssd_d3d.h)
        list(TRANSFORM headers PREPEND include/)
        air_fetch_github_files(NVIDIA/DLSS ${AIR_DLSS_TAG} dlss dlssDir
            ${headers} LICENSE.txt
            lib/Windows_x86_64/x64/nvsdk_ngx_d.lib
            lib/Windows_x86_64/x64/nvsdk_ngx_d_dbg.lib
            lib/Windows_x86_64/rel/nvngx_dlss.dll
            lib/Windows_x86_64/rel/nvngx_dlssd.dll)
        if(dlssDir)
            set(AIR_DLSS_SDK_DIR "${dlssDir}" CACHE PATH "" FORCE)
        endif()
    endif()
    if(AIR_DLSS_SDK_DIR AND EXISTS "${AIR_DLSS_SDK_DIR}/include/nvsdk_ngx_helpers_dlssd_d3d.h")
        add_library(air_dlss INTERFACE)
        target_include_directories(air_dlss SYSTEM INTERFACE "${AIR_DLSS_SDK_DIR}/include")
        set(ngxLib "${AIR_DLSS_SDK_DIR}/lib/Windows_x86_64/x64")
        target_link_libraries(air_dlss INTERFACE
            $<IF:$<CONFIG:Debug>,${ngxLib}/nvsdk_ngx_d_dbg.lib,${ngxLib}/nvsdk_ngx_d.lib>)
        message(STATUS "Airender: DLSS SDK ${AIR_DLSS_SDK_DIR}")
    else()
        message(WARNING "Airender: DLSS SDK not available, building without DLSS")
        set(AIR_WITH_DLSS OFF CACHE BOOL "" FORCE)
    endif()
endif()

# ---------------------------------------------------------------------------
# NVIDIA Real-time Denoisers (NRD), built from source with its shaders compiled to DXIL by ShaderMake
# with our dxc. Its own dependencies (ShaderMake, MathLib) are downloaded here too, at the commits its
# CMakeLists.txt names, and handed to its FetchContent declarations.
# ---------------------------------------------------------------------------
# Downloads a GitHub archive (a zip of one top-level folder) and extracts it. Sets <outVar> to that
# folder or "".
function(air_fetch_github_archive url name outVar)
    set(dir "${AIR_DEPS_DIR}/${name}")
    if(NOT EXISTS "${dir}/.complete")
        file(MAKE_DIRECTORY "${AIR_DEPS_DIR}")
        air_download("${url}" "${dir}.zip" ok)
        if(NOT ok)
            set(${outVar} "" PARENT_SCOPE)
            return()
        endif()
        file(REMOVE_RECURSE "${dir}")
        file(ARCHIVE_EXTRACT INPUT "${dir}.zip" DESTINATION "${dir}")
        file(TOUCH "${dir}/.complete")
    endif()
    file(GLOB top LIST_DIRECTORIES true "${dir}/*")
    list(FILTER top EXCLUDE REGEX "\\.complete$")
    list(GET top 0 root)
    set(${outVar} "${root}" PARENT_SCOPE)
endfunction()

function(air_patch_nrd_config nrdDir)
    # NRD writes this generated header into its source tree on every configure. That tree is
    # shared: stage the content in each build tree and preserve the source header's timestamp
    # when it is unchanged. Patch already-fetched copies too, but never rewrite a patched file.
    set(cmakeFile "${nrdDir}/CMakeLists.txt")
    file(READ "${cmakeFile}" contents)
    string(REGEX MATCH "file\\(WRITE \"Shaders/NRDConfig.hlsli\"[^)]*\\)" writeConfig "${contents}")
    if(writeConfig)
        string(REPLACE [["Shaders/NRDConfig.hlsli"]]
                       [["${CMAKE_CURRENT_BINARY_DIR}/NRDConfig.hlsli"]] stagedConfig "${writeConfig}")
        string(APPEND stagedConfig [[

file(COPY_FILE "${CMAKE_CURRENT_BINARY_DIR}/NRDConfig.hlsli" "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/NRDConfig.hlsli"
     ONLY_IF_DIFFERENT)
]])
        string(REPLACE "${writeConfig}" "${stagedConfig}" contents "${contents}")
        file(WRITE "${cmakeFile}" "${contents}")
    endif()
endfunction()

if(AIR_WITH_NRD)
    set(AIR_NRD_DIR "" CACHE PATH "Local NRD source (github.com/NVIDIA-RTX/NRD)")
    set(nrdDir "${AIR_NRD_DIR}")
    if(NOT nrdDir)
        air_fetch_github_archive("https://github.com/NVIDIA-RTX/NRD/archive/refs/tags/${AIR_NRD_TAG}.zip"
                                 nrd-${AIR_NRD_TAG} nrdDir)
    endif()
    air_fetch_github_archive(
        "https://github.com/NVIDIA-RTX/ShaderMake/archive/${AIR_SHADERMAKE_COMMIT}.zip"
        shadermake-${AIR_SHADERMAKE_COMMIT} shaderMakeDir)
    air_fetch_github_archive("https://github.com/NVIDIA-RTX/MathLib/archive/refs/tags/${AIR_MATHLIB_TAG}.zip"
                             mathlib-${AIR_MATHLIB_TAG} mathLibDir)
    if(nrdDir AND shaderMakeDir AND mathLibDir AND AIR_DXC_EXECUTABLE AND EXISTS "${nrdDir}/Include/NRD.h")
        air_patch_nrd_config("${nrdDir}")
        set(FETCHCONTENT_SOURCE_DIR_SHADERMAKE "${shaderMakeDir}" CACHE PATH "" FORCE)
        set(FETCHCONTENT_SOURCE_DIR_MATHLIB "${mathLibDir}" CACHE PATH "" FORCE)
        set(SHADERMAKE_FIND_COMPILERS OFF CACHE BOOL "" FORCE)
        set(SHADERMAKE_DXC_PATH "${AIR_DXC_EXECUTABLE}" CACHE INTERNAL "")
        set(NRD_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
        set(NRD_EMBEDS_DXIL_SHADERS ON CACHE BOOL "" FORCE)
        set(NRD_EMBEDS_SPIRV_SHADERS OFF CACHE BOOL "" FORCE)
        set(NRD_EMBEDS_DXBC_SHADERS OFF CACHE BOOL "" FORCE)
        # NRD's recommended encoding (octahedral R10G10B10A2, linear roughness): the nrd feature packs the
        # path tracer's guide into it (the RGBA16 encodings do not compile with this dxc).
        set(NRD_NORMAL_ENCODING 2 CACHE STRING "" FORCE)
        set(NRD_ROUGHNESS_ENCODING 1 CACHE STRING "" FORCE)
        set(NRD_SHADERS_PATH "${CMAKE_BINARY_DIR}/nrd/Shaders" CACHE STRING "" FORCE)
        add_subdirectory("${nrdDir}" "${CMAKE_BINARY_DIR}/nrd" EXCLUDE_FROM_ALL SYSTEM)
        set(AIR_NRD_SHADER_INCLUDE "${nrdDir}/Shaders" CACHE INTERNAL "") # NRD.hlsli, for our own passes
        message(STATUS "Airender: NRD ${nrdDir}")
    else()
        message(WARNING "Airender: NRD not available, building without the nrd feature")
        set(AIR_WITH_NRD OFF CACHE BOOL "" FORCE)
    endif()
endif()

# ---------------------------------------------------------------------------
# Model files (renderer/SceneFiles.cpp: the scenes made from downloaded assets, docs/architecture.md
# §8.18): ufbx reads FBX and OBJ, cgltf glTF, stb_image the PNG, JPEG and TGA textures. Single-file
# libraries compiled into one static library without our warnings.
# ---------------------------------------------------------------------------
if(AIR_WITH_MODEL_FILES)
    air_fetch_github_files(ufbx/ufbx ${AIR_UFBX_TAG} ufbx ufbxDir ufbx.c ufbx.h)
    air_fetch_github_files(jkuhlmann/cgltf ${AIR_CGLTF_TAG} cgltf cgltfDir cgltf.h)
    air_fetch_github_files(nothings/stb ${AIR_STB_COMMIT} stb stbDir stb_image.h)
    if(ufbxDir AND cgltfDir AND stbDir)
        set(implementation "${CMAKE_BINARY_DIR}/generated/ModelLibraries.c")
        file(WRITE "${implementation}.in" [[
// Generated by cmake/AirThirdParty.cmake: the implementations of the single-file model libraries.
#define CGLTF_IMPLEMENTATION
#include "cgltf.h"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_TGA
#include "stb_image.h"
]])
        configure_file("${implementation}.in" "${implementation}" COPYONLY)
        enable_language(C) # ufbx.c; C is otherwise enabled only by mimalloc, which the sanitizers turn off
        add_library(air_model_files STATIC "${ufbxDir}/ufbx.c" "${implementation}")
        target_include_directories(air_model_files SYSTEM PUBLIC "${ufbxDir}" "${cgltfDir}" "${stbDir}")
        target_compile_definitions(air_model_files PUBLIC AIR_WITH_MODEL_FILES=1)
        if(MSVC)
            target_compile_options(air_model_files PRIVATE /W0)
        else()
            target_compile_options(air_model_files PRIVATE -w)
        endif()
        set_target_properties(air_model_files PROPERTIES POSITION_INDEPENDENT_CODE ON)
        message(STATUS "Airender: model files with ufbx ${AIR_UFBX_TAG}, cgltf ${AIR_CGLTF_TAG}, stb_image")
    else()
        message(WARNING "Airender: could not download the model file libraries; building without file scenes")
        set(AIR_WITH_MODEL_FILES OFF CACHE BOOL "" FORCE)
    endif()
endif()

# ---------------------------------------------------------------------------
# meshoptimizer (Arseny Kapoulkine, MIT): its library and the cluster LOD builder of its demo
# (clusterlod.h) make the clustered meshes (renderer/ClusterGeometry.cpp, docs/architecture.md §8.22),
# and its decoders read glTF files compressed with EXT_meshopt_compression.
# ---------------------------------------------------------------------------
air_fetch_github_archive("https://github.com/zeux/meshoptimizer/archive/refs/tags/${AIR_MESHOPTIMIZER_TAG}.zip"
                         meshoptimizer-${AIR_MESHOPTIMIZER_TAG} meshoptDir)
if(meshoptDir AND EXISTS "${meshoptDir}/src/meshoptimizer.h" AND EXISTS "${meshoptDir}/demo/clusterlod.h")
    file(GLOB meshoptSources "${meshoptDir}/src/*.cpp")
    set(clodImplementation "${CMAKE_BINARY_DIR}/generated/ClusterLod.cpp")
    file(WRITE "${clodImplementation}.in" [[
// Generated by cmake/AirThirdParty.cmake: the implementation of meshoptimizer's cluster LOD builder.
#include "meshoptimizer.h"
#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"
]])
    configure_file("${clodImplementation}.in" "${clodImplementation}" COPYONLY)
    add_library(air_meshoptimizer STATIC ${meshoptSources} "${clodImplementation}")
    target_include_directories(air_meshoptimizer SYSTEM PUBLIC "${meshoptDir}/src" "${meshoptDir}/demo")
    target_compile_definitions(air_meshoptimizer PUBLIC AIR_WITH_MESHOPTIMIZER=1)
    if(MSVC)
        target_compile_options(air_meshoptimizer PRIVATE /W0)
    else()
        target_compile_options(air_meshoptimizer PRIVATE -w)
    endif()
    set_target_properties(air_meshoptimizer PROPERTIES POSITION_INDEPENDENT_CODE ON)
    message(STATUS "Airender: meshoptimizer ${AIR_MESHOPTIMIZER_TAG}")
else()
    message(WARNING "Airender: could not download meshoptimizer; building without clustered geometry")
endif()

# ---------------------------------------------------------------------------
# mimalloc (Microsoft, MIT): the backend of the engine's general allocator (src/core/src/Memory.cpp).
# Built as one translation unit (its src/static.c), without overriding malloc: only the engine's
# operator new / delete and memory::Allocate() use it.
# ---------------------------------------------------------------------------
if(AIR_MIMALLOC)
    air_fetch_github_archive("https://github.com/microsoft/mimalloc/archive/refs/tags/${AIR_MIMALLOC_TAG}.zip"
                             mimalloc-${AIR_MIMALLOC_TAG} mimallocDir)
    if(mimallocDir AND EXISTS "${mimallocDir}/src/static.c")
        enable_language(C)
        add_library(air_mimalloc STATIC "${mimallocDir}/src/static.c")
        target_include_directories(air_mimalloc SYSTEM PUBLIC "${mimallocDir}/include")
        target_compile_definitions(air_mimalloc PRIVATE MI_STATIC_LIB MI_SECURE=0)
        if(MSVC)
            target_compile_options(air_mimalloc PRIVATE /W0)
            target_link_libraries(air_mimalloc PUBLIC psapi shell32 user32 advapi32 bcrypt)
        else()
            target_compile_options(air_mimalloc PRIVATE -w)
            find_package(Threads REQUIRED)
            target_link_libraries(air_mimalloc PUBLIC Threads::Threads)
            if(NOT WIN32)
                target_link_libraries(air_mimalloc PUBLIC ${CMAKE_DL_LIBS})
            endif()
        endif()
        set_target_properties(air_mimalloc PROPERTIES POSITION_INDEPENDENT_CODE ON)
        message(STATUS "Airender: mimalloc ${AIR_MIMALLOC_TAG}")
    else()
        message(WARNING "Airender: could not download mimalloc; the C runtime's allocator instead")
        set(AIR_MIMALLOC OFF)
    endif()
endif()

# ---------------------------------------------------------------------------
# Jolt Physics (Jorrit Rouwe, MIT): the rigid-body world behind air_physics (src/physics), which alone sees its
# headers. Built from source by its own target definition (Jolt/Jolt.cmake) under the engine's compiler flags;
# its Build/CMakeLists.txt is not used: it also chooses a runtime library, link-time code generation, RTTI and
# exceptions off, and a newer instruction set. The configuration, on purpose:
#   * Single precision. Positions are floats: at the far corner of a world 8 km across (4096 m from its centre,
#     8192 m from a corner taken as zero) neighbouring values lie 0.5 mm (1 mm) apart.
#   * Cross-platform determinism (JPH_CROSS_PLATFORM_DETERMINISTIC): no fused multiply-adds, its own
#     trigonometry, so the same inputs give the same bits with every compiler and instruction set.
#   * The instruction set the engine assumes: the baseline of x86-64 (SSE2), since no target of ours raises it.
#     AIR_PHYSICS_SIMD raises it for an experiment (sse4.2, avx2); determinism keeps the results the same.
#   * No debug renderer, no profiler, no object stream (its reflection-based serialization; binary shape
#     states stay), no GPU compute back ends, floating-point exceptions left alone. Asserts in Debug only.
#   * The engine's runtime library, RTTI and exceptions: classes of ours derive from its interfaces.
#   * Its warnings are off, and its headers are system headers for air_physics.
# The solver uses the owner thread and optionally the engine's TaskSystem. No library thread pool is created.
# ---------------------------------------------------------------------------
set(AIR_JOLT_DIR "" CACHE PATH "Local Jolt Physics source (github.com/jrouwe/JoltPhysics)")
set(AIR_PHYSICS_SIMD "sse2" CACHE STRING "Instruction set of the physics library: sse2 (the engine's baseline), sse4.2 or avx2")
set_property(CACHE AIR_PHYSICS_SIMD PROPERTY STRINGS sse2 sse4.2 avx2)
# A function: Jolt.cmake sets CMAKE_CXX_STANDARD and reads plain variables, which must not leak into our targets.
function(air_add_jolt joltDir)
    set(PHYSICS_REPO_ROOT "${joltDir}")
    set(DOUBLE_PRECISION OFF)
    set(CROSS_PLATFORM_DETERMINISTIC ON)
    set(JPH_BUILD_SHARED_LIBS OFF)
    set(USE_ASSERTS OFF) # Debug has them through JPH_DEBUG
    set(FLOATING_POINT_EXCEPTIONS_ENABLED OFF)
    set(DISABLE_CUSTOM_ALLOCATOR OFF) # it allocates through the engine's allocator
    set(OBJECT_LAYER_BITS 16)
    set(ENABLE_OBJECT_STREAM OFF)
    foreach(off DEBUG_RENDERER_IN_DEBUG_AND_RELEASE DEBUG_RENDERER_IN_DISTRIBUTION PROFILER_IN_DEBUG_AND_RELEASE
                PROFILER_IN_DISTRIBUTION JPH_USE_EXTERNAL_PROFILE TRACK_BROADPHASE_STATS TRACK_NARROWPHASE_STATS
                JPH_TRACK_SIMULATION_STATS JPH_USE_DX12 JPH_USE_VK JPH_USE_MTL JPH_USE_CPU_COMPUTE USE_WASM_SIMD
                JPH_USE_WASM64 CROSS_COMPILE_ARM USE_AVX512 USE_FMADD)
        set(${off} OFF)
    endforeach()
    set(sse4 OFF)
    set(avx2 OFF)
    if(AIR_PHYSICS_SIMD STREQUAL "sse4.2")
        set(sse4 ON)
    elseif(AIR_PHYSICS_SIMD STREQUAL "avx2")
        set(sse4 ON)
        set(avx2 ON)
    elseif(NOT AIR_PHYSICS_SIMD STREQUAL "sse2")
        message(FATAL_ERROR "Airender: AIR_PHYSICS_SIMD is sse2, sse4.2 or avx2, not '${AIR_PHYSICS_SIMD}'")
    endif()
    set(USE_SSE4_1 ${sse4})
    set(USE_SSE4_2 ${sse4})
    foreach(feature USE_AVX USE_AVX2 USE_LZCNT USE_TZCNT USE_F16C)
        set(${feature} ${avx2})
    endforeach()
    include("${joltDir}/Jolt/Jolt.cmake")
    # Consumers take its headers as system headers: none of our warnings in them.
    set_target_properties(Jolt PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${joltDir}"
                                          POSITION_INDEPENDENT_CODE ON FOLDER "ThirdParty")
    if(MSVC)
        target_compile_options(Jolt PRIVATE /W0 /MP /fp:precise /Zc:__cplusplus)
    else()
        target_compile_options(Jolt PRIVATE -w -ffp-contract=off)
        if(AIR_ENABLE_ASAN)
            target_compile_options(Jolt PRIVATE -fsanitize=address -fno-omit-frame-pointer)
        endif()
        if(AIR_ENABLE_TSAN)
            target_compile_options(Jolt PRIVATE -fsanitize=thread)
            # With it, its reference counts do without fences, which ThreadSanitizer does not see. Its headers find out by
            # themselves, but not after GCC 13's <memory>, which then defines __has_feature as 0.
            target_compile_definitions(Jolt PUBLIC JPH_TSAN_ENABLED=)
        endif()
    endif()
endfunction()
set(joltDir "${AIR_JOLT_DIR}")
if(NOT joltDir)
    air_fetch_github_archive("https://github.com/jrouwe/JoltPhysics/archive/refs/tags/${AIR_JOLT_TAG}.zip"
                             jolt-${AIR_JOLT_TAG} joltDir)
endif()
if(joltDir AND EXISTS "${joltDir}/Jolt/Jolt.cmake")
    air_add_jolt("${joltDir}")
    message(STATUS "Airender: Jolt Physics ${AIR_JOLT_TAG} (${AIR_PHYSICS_SIMD})")
else()
    message(FATAL_ERROR "Airender: could not download Jolt Physics; set AIR_JOLT_DIR")
endif()

# ---------------------------------------------------------------------------
# Luau (MIT): the language of game scripts. air_script (src/script) alone sees its virtual machine, compiler and native
# code generator, air_script_check its type checker. Built from source by its own CMake file, without its command line
# tools and tests; what no program links is not built. The configuration, on purpose:
#   * Errors are C++ exceptions, which run the destructors of the engine functions they pass. None leaves script::Vm.
#   * Vectors are three floats, a value type of the language: the engine's own.
#   * No fused multiply-adds, as in the engine: scripts compute the same bits on every platform's build.
#   * Its warnings are off, and its headers are system headers for the engine.
# ---------------------------------------------------------------------------
set(AIR_LUAU_DIR "" CACHE PATH "Local Luau source (github.com/luau-lang/luau)")
# A function: the options are plain variables, which must not leak into our targets.
function(air_add_luau luauDir)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW) # its option() calls take the variables below
    foreach(off LUAU_BUILD_CLI LUAU_BUILD_TESTS LUAU_BUILD_WEB LUAU_WERROR LUAU_STATIC_CRT LUAU_EXTERN_C
                LUAU_BUILD_SHARED LUAU_VECTOR_DOUBLE LUAU_VECTOR_FOUR_WIDE)
        set(${off} OFF)
    endforeach()
    add_subdirectory("${luauDir}" "${CMAKE_BINARY_DIR}/luau" EXCLUDE_FROM_ALL)
    foreach(target Luau.Common Luau.Ast Luau.Bytecode Luau.Inliner Luau.Compiler Luau.Config Luau.Analysis Luau.CodeGen
                   Luau.VM)
        get_target_property(includes ${target} INTERFACE_INCLUDE_DIRECTORIES)
        set_target_properties(${target} PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${includes}"
                                                   POSITION_INDEPENDENT_CODE ON FOLDER "ThirdParty")
        if(MSVC)
            target_compile_options(${target} PRIVATE /W0 /MP /Zc:__cplusplus)
        else()
            target_compile_options(${target} PRIVATE -w -ffp-contract=off)
            if(AIR_ENABLE_ASAN)
                target_compile_options(${target} PRIVATE -fsanitize=address -fno-omit-frame-pointer)
            endif()
            if(AIR_ENABLE_TSAN)
                target_compile_options(${target} PRIVATE -fsanitize=thread)
            endif()
        endif()
    endforeach()
endfunction()
set(luauDir "${AIR_LUAU_DIR}")
if(NOT luauDir)
    air_fetch_github_archive("https://github.com/luau-lang/luau/archive/refs/tags/${AIR_LUAU_TAG}.zip"
                             luau-${AIR_LUAU_TAG} luauDir)
endif()
if(luauDir AND EXISTS "${luauDir}/VM/include/lua.h")
    air_add_luau("${luauDir}")
    message(STATUS "Airender: Luau ${AIR_LUAU_TAG}")
else()
    message(FATAL_ERROR "Airender: could not download Luau; set AIR_LUAU_DIR")
endif()

function(air_target_dlss_runtime target)
    if(TARGET air_dlss)
        set(dlls "${AIR_DLSS_SDK_DIR}/lib/Windows_x86_64/rel")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dlls}/nvngx_dlss.dll" "${dlls}/nvngx_dlssd.dll"
                    "$<TARGET_FILE_DIR:${target}>/"
            VERBATIM)
    endif()
endfunction()
