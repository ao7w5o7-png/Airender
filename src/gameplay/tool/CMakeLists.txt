# air_gameplay_tool: the command line around game scripts (check, test, play, bench, ...). aircli has it as
# `aircli script`; a game whose scripts call functions of its own links it into a program that knows them.
add_library(air_gameplay_tool src/Bench.cpp src/Tool.cpp)
target_include_directories(air_gameplay_tool PUBLIC include PRIVATE src)
target_link_libraries(air_gameplay_tool PUBLIC air_gameplay PRIVATE air_script_check)
air_target_defaults(air_gameplay_tool)
