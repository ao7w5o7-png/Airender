add_library(air_core
    src/Compression.cpp
    src/CrashHandler.cpp
    src/Image.cpp
    src/Json.cpp
    src/LinearAllocator.cpp
    src/Log.cpp
    src/MappedFile.cpp
    src/Memory.cpp
    src/Process.cpp
    src/Profiler.cpp
    src/TaskSystem.cpp
)
target_include_directories(air_core PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(air_core PUBLIC Threads::Threads)
if(WIN32)
    target_link_libraries(air_core PRIVATE psapi dbghelp) # dbghelp: allocation call sites, crash dumps
endif()
# The engine's allocator (src/Memory.cpp): mimalloc when it was fetched (cmake/AirThirdParty.cmake).
if(TARGET air_mimalloc)
    target_link_libraries(air_core PRIVATE air_mimalloc)
    target_compile_definitions(air_core PRIVATE AIR_MIMALLOC=1)
endif()
air_target_defaults(air_core)
air_optimize_debug(air_core src/Json.cpp src/Memory.cpp)
