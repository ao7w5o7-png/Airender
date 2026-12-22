# HLSL compilation with DXC at build time.
#
#   air_compile_shaders(TARGET <target> NAME <feature> DIRECTORY <shader-root> INCLUDE_DIRS <dir> ...)
#
# Each .hlsl file holds one entry point (docs/coding-standards.md §8). Its kind is detected from the
# source: files with [shader("...")] attributes are ray tracing libraries (lib_6_6), files with
# [outputtopology(...)] mesh shaders (ms_6_6), files with [numthreads(...)] compute shaders (cs_6_6); every
# kind but libraries has the entry point Main. A line `// air-shader-target: lib_6_9` (or cs_6_x, and
# for the raster stages vs_6_x / ps_6_x / ms_6_x / as_6_x, which vertex and pixel shaders must name) sets
# the kind and profile explicitly, for variants that include a shared kernel or need a newer shader
# model; `// air-shader-dxil-only` skips SPIR-V (the raster stages are DXIL only).
# Shader Model 6.10 targets (cs_6_10: dx/linalg.h) are compiled by the preview dxc
# (AIR_DXC_PREVIEW_EXECUTABLE, with 16-bit types) to DXIL only, and skipped without it.
# Outputs:
#   <build>/shaders/<feature>/<Stem>.lib.dxil | <Stem>.cs.dxil      (always)
#   <build>/shaders/<feature>/<Stem>.lib.spv  | <Stem>.cs.spv       (AIR_RHI_VULKAN only)
#   <build>/shaders/pdb/<hash>.pdb   debug information and sources (AIR_SHADER_DEBUG=pdb, the default)
# With Python available, each feature validates its shader content cache on every build.
# This also catches a restored file with an older timestamp. Without a dxc
# (AIR_DXC_EXECUTABLE) this is a no-op.
#
# air_write_shader_manifest() (called once at the end of the top-level CMakeLists.txt) writes
# <build>/shaders/manifest.json: per output, its compiler, arguments and the files it
# depends on. renderer::ShaderHotReload and `tools/air.py shaders` compile from it, with exactly the
# build's command lines.

set(AIR_SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")
set(AIR_SHADER_COMMON_INCLUDE "${PROJECT_SOURCE_DIR}/src/renderer/include")

set(AIR_SHADER_CACHE_TOOL "${PROJECT_SOURCE_DIR}/tools/shader_cache.py")
set(AIR_SHADER_CACHE_JOBS 2 CACHE STRING "Concurrent DXC jobs per feature (1 to 8)")
if(AIR_DXC_EXECUTABLE)
    find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        file(TO_CMAKE_PATH "${Python3_EXECUTABLE}" AIR_SHADER_PYTHON)
        message(STATUS "Airender: shader content cache with ${AIR_SHADER_PYTHON}")
    else()
        message(STATUS "Airender: Python 3.9+ unavailable, using direct DXC rules")
    endif()
endif()

# These options drive both the live registry and the direct DXC fallback.
set(AIR_SHADER_COMMON_ARGS -HV 2021 -WX -Wno-ignored-attributes -Zpr)
set(AIR_SHADER_PREVIEW_ARGS -enable-16bit-types -I "${AIR_DXC_PREVIEW_INCLUDE}")
set(AIR_SHADER_SPIRV_ARGS "")
if(AIR_RHI_VULKAN)
    set(AIR_SHADER_SPIRV_ARGS -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout)
endif()
set(AIR_SHADER_DXIL_ARGS "")
if(AIR_D3D12_PREVIEW)
    list(APPEND AIR_SHADER_DXIL_ARGS -D AIR_CLUSTERED_GEOMETRY=1)
endif()
set(AIR_SHADER_DEBUG_ARGS "")
if(AIR_SHADER_DEBUG STREQUAL "pdb")
    # Use hash-named PDBs so a recompile never overwrites a different binary's symbols.
    set(AIR_SHADER_DEBUG_ARGS -Zi -Qstrip_debug -Fd "${AIR_SHADER_OUTPUT_DIR}/pdb/")
elseif(AIR_SHADER_DEBUG STREQUAL "embed")
    set(AIR_SHADER_DEBUG_ARGS -Zi -Qembed_debug)
endif()
if(NOT AIR_SHADER_OPTIMIZE)
    list(APPEND AIR_SHADER_DEBUG_ARGS -Od)
endif()
set(AIR_SHADER_PREVIEW_DEBUG_ARGS ${AIR_SHADER_DEBUG_ARGS})
if(AIR_SHADER_DEBUG STREQUAL "embed")
    set(AIR_SHADER_PREVIEW_DEBUG_ARGS "") # misplaced loop scopes in the preview verifier
endif()

# JSON array of strings from the remaining arguments.
function(air_json_strings outVar)
    set(items "")
    foreach(item IN LISTS ARGN)
        string(REPLACE "\\" "/" item "${item}")
        string(REPLACE "\"" "\\\"" item "${item}")
        list(APPEND items "\"${item}\"")
    endforeach()
    list(JOIN items ", " joined)
    set(${outVar} "[${joined}]" PARENT_SCOPE)
endfunction()

# Records one compiled output for the hot reload manifest. ARGS: compiler arguments without the
# source and -Fo; WATCH: files whose change recompiles it.
function(air_add_shader_manifest_entry)
    cmake_parse_arguments(ARG "" "NAME;SOURCE;OUTPUT;FORMAT;COMPILER" "ARGS;WATCH" ${ARGN})
    air_json_strings(args ${ARG_ARGS})
    air_json_strings(watch ${ARG_WATCH})
    string(REPLACE "\\" "/" compiler "${ARG_COMPILER}")
    set_property(GLOBAL APPEND PROPERTY AIR_SHADER_MANIFEST
        "{\"name\": \"${ARG_NAME}\", \"format\": \"${ARG_FORMAT}\", \"source\": \"${ARG_SOURCE}\", \"output\": \"${ARG_OUTPUT}\", \"compiler\": \"${compiler}\", \"args\": ${args}, \"watch\": ${watch}}")
endfunction()

function(air_write_shader_manifest)
    if(NOT AIR_DXC_EXECUTABLE)
        return()
    endif()
    set(manifest "${AIR_SHADER_OUTPUT_DIR}/manifest.json")
    if(AIR_SHADER_PYTHON)
        get_property(groups GLOBAL PROPERTY AIR_SHADER_REGISTRY)
        list(JOIN groups ",\n    " registry)
        air_json_strings(common ${AIR_SHADER_COMMON_ARGS})
        air_json_strings(dxil ${AIR_SHADER_DXIL_ARGS} ${AIR_SHADER_DEBUG_ARGS})
        air_json_strings(spirv ${AIR_SHADER_SPIRV_ARGS})
        air_json_strings(preview ${AIR_SHADER_PREVIEW_ARGS})
        air_json_strings(previewDxil ${AIR_SHADER_DXIL_ARGS} ${AIR_SHADER_PREVIEW_DEBUG_ARGS})
        set(previewCompiler "")
        if(AIR_DXC_PREVIEW_EXECUTABLE)
            set(previewCompiler "${AIR_DXC_PREVIEW_EXECUTABLE}")
        endif()
        file(WRITE "${manifest}.in" "{\n"
            "  \"compiler\": \"${AIR_DXC_EXECUTABLE}\",\n"
            "  \"python\": \"${AIR_SHADER_PYTHON}\", \"cacheTool\": \"${AIR_SHADER_CACHE_TOOL}\",\n"
            "  \"profiles\": {\"common\": ${common}, \"dxil\": ${dxil}, \"spirv\": ${spirv},\n"
            "    \"previewCompiler\": \"${previewCompiler}\", \"previewInclude\": \"${AIR_DXC_PREVIEW_INCLUDE}\",\n"
            "    \"preview\": ${preview}, \"previewDxil\": ${previewDxil}},\n"
            "  \"registry\": [\n    ${registry}\n  ], \"shaders\": []\n}\n")
        # A fresh build needs its full entry list before the first compile. In
        # an existing build, hot reload may be using the last working entries.
        execute_process(
            COMMAND "${AIR_SHADER_PYTHON}" -I "${AIR_SHADER_CACHE_TOOL}"
                    --manifest "${manifest}" --configure "${manifest}.in"
            RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE diagnostics)
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "Shader registration failed: ${diagnostics}")
        endif()
        return()
    endif()
    get_property(entries GLOBAL PROPERTY AIR_SHADER_MANIFEST)
    list(JOIN entries ",\n    " body)
    file(WRITE "${manifest}.in" "{\n  \"compiler\": \"${AIR_DXC_EXECUTABLE}\",\n  \"shaders\": [\n    ${body}\n  ]\n}\n")
    configure_file("${manifest}.in" "${manifest}" COPYONLY)
endfunction()

function(air_compile_shaders)
    cmake_parse_arguments(ARG "" "TARGET;NAME;DIRECTORY" "INCLUDE_DIRS" ${ARGN})
    if(NOT AIR_DXC_EXECUTABLE)
        return()
    endif()
    set(outDir "${AIR_SHADER_OUTPUT_DIR}/${ARG_NAME}")
    set(includeDirs "${ARG_DIRECTORY}" ${ARG_INCLUDE_DIRS} "${AIR_SHADER_COMMON_INCLUDE}")
    set(watchDirs "${ARG_DIRECTORY}" ${ARG_INCLUDE_DIRS} "${AIR_SHADER_COMMON_INCLUDE}/air/renderer/shader")
    if(AIR_SHADER_PYTHON)
        air_json_strings(includeJson ${includeDirs})
        air_json_strings(watchJson ${watchDirs})
        set_property(GLOBAL APPEND PROPERTY AIR_SHADER_REGISTRY
            "{\"name\": \"${ARG_NAME}\", \"directory\": \"${ARG_DIRECTORY}\", \"includeDirs\": ${includeJson}, \"watchDirs\": ${watchJson}}")
        # Validate the directory every time, including a previously empty group.
        # No static output list or source timestamps are required by the generator.
        add_custom_target(${ARG_TARGET}_shaders
            COMMAND "${AIR_SHADER_PYTHON}" -I "${AIR_SHADER_CACHE_TOOL}"
                    --manifest "${AIR_SHADER_OUTPUT_DIR}/manifest.json"
                    --feature "${ARG_NAME}" --jobs "${AIR_SHADER_CACHE_JOBS}"
            COMMENT "Checking cached shaders for ${ARG_NAME}"
            VERBATIM)
        add_dependencies(${ARG_TARGET} ${ARG_TARGET}_shaders)
        return()
    endif()

    # Without Python, rerun configuration on additions, removals and stage changes.
    file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${ARG_DIRECTORY}/*.hlsl")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${sources})
    # The editor needs a superset so it can discover a newly introduced include.
    # The content cache uses DXC's actual include list for each variant.
    set(depends "")
    foreach(dir IN LISTS watchDirs)
        file(GLOB_RECURSE headers CONFIGURE_DEPENDS "${dir}/*.h" "${dir}/*.hlsli" "${dir}/*.hpp" "${dir}/*.inc")
        list(APPEND depends ${headers})
    endforeach()
    if(AIR_DXC_PREVIEW_INCLUDE)
        file(GLOB_RECURSE previewHeaders CONFIGURE_DEPENDS
            "${AIR_DXC_PREVIEW_INCLUDE}/*.h" "${AIR_DXC_PREVIEW_INCLUDE}/*.hlsli")
    endif()
    set(includeArgs "")
    foreach(dir IN LISTS includeDirs)
        list(APPEND includeArgs -I "${dir}")
    endforeach()

    set(outputs "")
    foreach(source IN LISTS sources)
        get_filename_component(stem "${source}" NAME_WLE)
        get_filename_component(dir "${source}" DIRECTORY)
        file(READ "${source}" text)
        if(text MATCHES "// air-shader-target: (lib|cs|vs|ps|ms|as)_([0-9]+_[0-9]+)")
            set(kind ${CMAKE_MATCH_1})
            set(profile ${CMAKE_MATCH_1}_${CMAKE_MATCH_2})
        elseif(text MATCHES "\\[shader\\(\"")
            set(kind lib)
            set(profile lib_6_6)
        elseif(text MATCHES "\\[outputtopology\\(")
            set(kind ms)
            set(profile ms_6_6)
        elseif(text MATCHES "\\[numthreads\\(")
            set(kind cs)
            set(profile cs_6_6)
        else()
            message(FATAL_ERROR "${source}: no [shader(...)], [outputtopology(...)] or [numthreads(...)] entry point "
                                "found (vertex and pixel shaders name theirs: // air-shader-target: ps_6_6)")
        endif()
        set(compiler "${AIR_DXC_EXECUTABLE}")
        set(previewArgs "")
        set(debugArgs ${AIR_SHADER_DEBUG_ARGS})
        if(profile MATCHES "_6_1[0-9]$")
            if(NOT AIR_DXC_PREVIEW_EXECUTABLE)
                continue() # no preview compiler: the feature falls back to its portable kernels
            endif()
            set(compiler "${AIR_DXC_PREVIEW_EXECUTABLE}")
            set(previewArgs ${AIR_SHADER_PREVIEW_ARGS})
            set(debugArgs ${AIR_SHADER_PREVIEW_DEBUG_ARGS})
        endif()
        set(profileArgs -T ${profile})
        if(NOT kind STREQUAL "lib")
            list(APPEND profileArgs -E Main)
        elseif(profile STREQUAL "lib_6_6")
            # Payload access qualifiers are always on from 6.7; on for 6.6 libraries too, so a payload
            # struct compiles the same way for every target.
            list(APPEND profileArgs -enable-payload-qualifiers)
        endif()
        file(GLOB localHeaders CONFIGURE_DEPENDS "${dir}/*.h" "${dir}/*.hlsli" "${dir}/*.hpp" "${dir}/*.inc")
        set(watch "${source}" ${localHeaders} ${depends})
        if(previewArgs)
            list(APPEND watch ${previewHeaders})
        endif()
        list(REMOVE_DUPLICATES watch)

        set(common ${profileArgs} ${AIR_SHADER_COMMON_ARGS} ${previewArgs} ${includeArgs} -I "${dir}")
        set(dxil "${outDir}/${stem}.${kind}.dxil")
        if(dxil IN_LIST outputs)
            message(FATAL_ERROR "${source}: duplicate shader output ${dxil}")
        endif()
        add_custom_command(
            OUTPUT "${dxil}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${outDir}" "${AIR_SHADER_OUTPUT_DIR}/pdb"
            COMMAND "${compiler}" ${common} ${AIR_SHADER_DXIL_ARGS} ${debugArgs} "${source}" -Fo "${dxil}"
            DEPENDS ${watch}
            COMMENT "dxc ${ARG_NAME}/${stem}.${kind}.dxil"
            VERBATIM)
        list(APPEND outputs "${dxil}")
        air_add_shader_manifest_entry(NAME ${ARG_NAME} SOURCE "${source}" OUTPUT "${dxil}" FORMAT dxil
                                      COMPILER "${compiler}" ARGS ${common} ${AIR_SHADER_DXIL_ARGS} ${debugArgs} WATCH ${watch})

        if(AIR_RHI_VULKAN AND NOT text MATCHES "// air-shader-dxil-only" AND NOT previewArgs
           AND NOT kind MATCHES "^(vs|ps|ms|as)$")
            set(spv "${outDir}/${stem}.${kind}.spv")
            add_custom_command(
                OUTPUT "${spv}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${outDir}"
                COMMAND "${AIR_DXC_EXECUTABLE}" ${common} ${AIR_SHADER_SPIRV_ARGS} "${source}" -Fo "${spv}"
                DEPENDS ${watch}
                COMMENT "dxc ${ARG_NAME}/${stem}.${kind}.spv"
                VERBATIM)
            list(APPEND outputs "${spv}")
            air_add_shader_manifest_entry(NAME ${ARG_NAME} SOURCE "${source}" OUTPUT "${spv}" FORMAT spirv
                                          COMPILER "${AIR_DXC_EXECUTABLE}"
                                          ARGS ${common} ${AIR_SHADER_SPIRV_ARGS} WATCH ${watch})
        endif()
    endforeach()
    add_custom_target(${ARG_TARGET}_shaders DEPENDS ${outputs})
    add_dependencies(${ARG_TARGET} ${ARG_TARGET}_shaders)
endfunction()
