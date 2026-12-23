cmake_minimum_required(VERSION 3.24)
project({{name}} VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The engine this project is built on is the kit engine.lock.json names. `crew configure` passes where that
# is on this machine: the kit's SDK (headers and libraries: nothing of the engine compiles here) or, for a
# kit without one, the engine's source at the kit's commit, which this build tree then builds once.
set(AIR_ENGINE_SDK "" CACHE PATH "The engine kit's SDK folder")
set(AIR_ENGINE_SOURCE "" CACHE PATH "The engine's source at the commit of the kit in use")
if(AIR_ENGINE_SDK AND EXISTS "${AIR_ENGINE_SDK}")
    find_package(Airender CONFIG REQUIRED PATHS "${AIR_ENGINE_SDK}" NO_DEFAULT_PATH)
elseif(AIR_ENGINE_SOURCE AND EXISTS "${AIR_ENGINE_SOURCE}/CMakeLists.txt")
    foreach(part AIR_BUILD_TESTS AIR_BUILD_APPS AIR_BUILD_EDITOR)
        set(${part} OFF CACHE BOOL "The engine's own tests and applications are not built here" FORCE)
    endforeach()
    add_subdirectory("${AIR_ENGINE_SOURCE}" "${CMAKE_BINARY_DIR}/engine" EXCLUDE_FROM_ALL)
else()
    message(FATAL_ERROR "No engine: configure with `crew configure` (it passes AIR_ENGINE_SDK or "
                        "AIR_ENGINE_SOURCE for the kit engine.lock.json names) or set one of them.")
endif()

add_subdirectory(game)
add_subdirectory(tests)
