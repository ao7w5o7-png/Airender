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
    endif()
endif()

function(air_target_defaults target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8 /MP)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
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
