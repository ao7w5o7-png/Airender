# Shared warning / sanitizer settings applied through air_target_defaults().

# Release builds keep their optimizations and also write a PDB next to each executable, so that a crash dump of a
# release run (docs/architecture.md §9.3) shows functions, source lines and locals. /OPT:REF and /OPT:ICF are what
# the linker does without /DEBUG. (C, enabled later for mimalloc and ufbx, keeps public symbols only.)
if(MSVC)
    string(APPEND CMAKE_CXX_FLAGS_RELEASE " /Zi")
    foreach(kind EXE SHARED MODULE)
        string(APPEND CMAKE_${kind}_LINKER_FLAGS_RELEASE " /DEBUG /OPT:REF /OPT:ICF")
    endforeach()
    # Ninja starts a compiler per file: debug information goes into each object, or they would queue for the one PDB of
    # their target. The linker writes the program's PDB either way.
    if(CMAKE_GENERATOR MATCHES "Ninja")
        foreach(config DEBUG RELWITHDEBINFO RELEASE)
            string(REPLACE "/Zi" "/Z7" CMAKE_CXX_FLAGS_${config} "${CMAKE_CXX_FLAGS_${config}}")
        endforeach()
        # air_debug_options() below gives /RTC1 to each source of the engine; what others wrote does without.
        string(REGEX REPLACE "/(Od|Ob0|RTC1)" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
    endif()
endif()

# air_optimize_debug(<target> <source>...): optimizes these in Debug builds too, with all of the engine's and the
# library's checks on. For the arithmetic that the tests wait for: one table of Bsdf.cpp, made at the start of every
# process that renders, took ten seconds of each and half the time of all tests. A debugger shows little of such a
# source: configure with -DAIR_OPTIMIZE_DEBUG=OFF to step through one.
option(AIR_OPTIMIZE_DEBUG "Optimize the arithmetic that the tests wait for in Debug builds" ON)
function(air_optimize_debug target)
    if(AIR_OPTIMIZE_DEBUG)
        set_property(TARGET ${target} APPEND PROPERTY AIR_OPTIMIZED ${ARGN})
    endif()
endfunction()

# The compiler looks for overrun stacks and unset variables at run time (/RTC1) in what it does not optimize, and
# refuses the two together: each source has one of them. Called once the target's directory has named all its sources.
function(air_debug_options target)
    get_target_property(sources ${target} SOURCES)
    get_target_property(optimized ${target} AIR_OPTIMIZED)
    foreach(source IN LISTS sources)
        if(source IN_LIST optimized)
            set(options "$<IF:$<CXX_COMPILER_ID:MSVC>,/O2;/Ob2,-O2>")
            # Nothing out of a precompiled header is inlined that was made without optimization: 22 s instead of 1.3 s.
            set_property(SOURCE ${source} PROPERTY SKIP_PRECOMPILE_HEADERS ON)
            set_property(SOURCE ${source} PROPERTY VS_SETTINGS "BasicRuntimeChecks=Default") # Visual Studio's /RTC1
        elseif(MSVC AND CMAKE_GENERATOR MATCHES "Ninja" AND source MATCHES "[.]cpp$")
            set(options /RTC1)
        else()
            continue()
        endif()
        set_property(SOURCE ${source} APPEND PROPERTY COMPILE_OPTIONS "$<$<CONFIG:Debug>:${options}>")
    endforeach()
endfunction()

function(air_target_defaults target)
    cmake_language(EVAL CODE "cmake_language(DEFER CALL air_debug_options ${target})")
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8 /MP)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
        # A project built on the engine has compiler flags of its own, which another one's header would not fit.
        if(TARGET air_std AND NOT target STREQUAL "air_std" AND PROJECT_SOURCE_DIR STREQUAL AIR_ENGINE_DIR)
            target_precompile_headers(${target} REUSE_FROM air_std)
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-parameter -Wno-missing-field-initializers)
        # No fused multiply-adds the source does not write (GCC fuses across statements by default, Clang within one,
        # wherever the target has them; MSVC does not without /fp:contract): the procedural terrain must come out to
        # the same bits on every platform (docs/architecture.md §8.30).
        target_compile_options(${target} PRIVATE -ffp-contract=off)
    endif()

    if(AIR_ENABLE_ASAN AND NOT MSVC)
        target_compile_options(${target} PRIVATE -fsanitize=address -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address)
    endif()
    if(AIR_ENABLE_TSAN AND NOT MSVC)
        target_compile_options(${target} PRIVATE -fsanitize=thread)
        target_link_options(${target} PRIVATE -fsanitize=thread)
    endif()
endfunction()

# Gives executable `target` the engine's global operator new / delete (air/core/Memory.h: the engine's
# allocator and its statistics). Every executable of the project takes it.
function(air_use_engine_allocator target)
    target_sources(${target} PRIVATE "${AIR_ENGINE_DIR}/src/core/src/OperatorNew.cpp")
endfunction()

# The standard library's headers, precompiled once for all our own targets: reading them again for each source took
# most of a Debug compile and four tenths of a Release one. They never change, so nothing compiles again for them; a
# header of ours has no place here. A source still names what it uses: the Linux build and a tree made for Visual
# Studio, as the CI's are, compile without this.
if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    option(AIR_PRECOMPILE_STD "Precompile the standard library's headers" ON)
    if(AIR_PRECOMPILE_STD)
        file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/generated/Std.cpp" CONTENT "" @ONLY) # the header is all of it
        add_library(air_std OBJECT "${CMAKE_BINARY_DIR}/generated/Std.cpp")
        air_target_defaults(air_std)
        target_precompile_headers(air_std PRIVATE
            <algorithm> <array> <atomic> <bit> <chrono> <cmath> <condition_variable> <cstddef> <cstdint> <cstdio>
            <cstring> <deque> <filesystem> <format> <fstream> <functional> <limits> <map> <memory> <mutex> <numeric>
            <optional> <set> <span> <sstream> <string> <string_view> <thread> <tuple> <type_traits> <unordered_map>
            <utility> <variant> <vector>)
    endif()
endif()
