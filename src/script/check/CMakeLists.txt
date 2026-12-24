# air_script_check: the static type checker of scripts, for tools and tests. A game that runs scripts does not link it.
add_library(air_script_check src/Check.cpp)
target_include_directories(air_script_check PUBLIC include)
target_link_libraries(air_script_check PUBLIC air_script PRIVATE Luau.Analysis)
air_target_defaults(air_script_check)
