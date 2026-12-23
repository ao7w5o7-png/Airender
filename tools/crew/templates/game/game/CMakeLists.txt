# The rules without a window: the game, its tests and its tools all run this library.
add_library(game_simulation STATIC src/Simulation.cpp src/Play.cpp)
target_include_directories(game_simulation PUBLIC src)
target_link_libraries(game_simulation PUBLIC air_core)

add_executable(game src/Main.cpp)
target_link_libraries(game PRIVATE game_simulation)

foreach(target game_simulation game)
    if(COMMAND air_target_defaults)
        air_target_defaults(${target})
    endif()
endforeach()
