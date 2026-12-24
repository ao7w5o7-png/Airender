# air_script: game logic in scripts. The virtual machine, the binding of engine functions, modules with hot reload, and
# the library scripts build on. Depends on air_core only: what scripts may call is registered by the layers above.
#
#   include/air/script/   the public interface (no third-party types in it)
#   src/                  the machine
#   library/              the framework, in Luau: scripts require it as "@air/<name>". Layers above add to it
#   check/                air_script_check: the type checker, for tools
set(air_script_sources
    src/Api.cpp
    src/Compile.cpp
    src/CoreModules.cpp
    src/Jobs.cpp
    src/Message.cpp
    src/Modules.cpp
    src/Profile.cpp
    src/Program.cpp
    src/Source.cpp
    src/Tests.cpp
    src/Type.cpp
    src/Vm.cpp
)
add_library(air_script ${air_script_sources})
target_include_directories(air_script PUBLIC include PRIVATE src)
# The language stays behind the interface: nothing that links air_script sees its headers.
target_link_libraries(air_script PUBLIC air_core PRIVATE Luau.VM Luau.Compiler Luau.CodeGen)
air_target_defaults(air_script)

# Compiles the Luau files of a folder into a target, for Api::AddLibrary: `function`(index, name) in air::embedded gives
# the text and the name of each, and an empty name after the last.
function(air_embed_scripts target folder function)
    file(GLOB files CONFIGURE_DEPENDS RELATIVE ${folder} ${folder}/*.luau)
    set(index 0)
    foreach(file IN LISTS files)
        string(MAKE_C_IDENTIFIER "${function}_${file}" text)
        air_embed_text(TARGET ${target} SOURCE "${folder}/${file}" NAME ${text})
        string(APPEND declarations "std::string_view ${text}();\n")
        string(APPEND cases "    case ${index}: name = \"${file}\"; return ${text}();\n")
        math(EXPR index "${index} + 1")
    endforeach()
    string(CONCAT list
        "// Written by air_embed_scripts (src/script/CMakeLists.txt).\n#include <cstddef>\n#include <string_view>\n\n"
        "namespace air::embedded\n{\n${declarations}"
        "std::string_view ${function}(size_t index, std::string_view& name)\n{\n    switch (index)\n    {\n"
        "${cases}    default: name = {}; return {};\n    }\n}\n}\n")
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${function}.cpp" CONTENT "${list}" @ONLY)
    target_sources(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/${function}.cpp")
endfunction()
air_embed_scripts(air_script ${CMAKE_CURRENT_SOURCE_DIR}/library ScriptLibrary)

add_subdirectory(check)
