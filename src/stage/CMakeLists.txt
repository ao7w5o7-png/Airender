# air_stage: a game's stage in the renderer. The scene made of what the scripts show, and the player that runs a game
# beside the rendering. What a window, a sound device and a gamepad are is the program's that links it.
add_library(air_stage src/LevelBodies.cpp src/Player.cpp src/Shapes.cpp src/StageScene.cpp)
target_include_directories(air_stage PUBLIC include PRIVATE src)
target_link_libraries(air_stage PUBLIC air_core air_gameplay air_renderer)
air_target_defaults(air_stage)
