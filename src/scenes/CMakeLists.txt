# The scenes the engine is shown and tested with (include/air/scenes/Scenes.h). The tools and the tests link it; a game
# does not, so nothing of it is built there.
add_library(air_scenes
    src/BuiltinScenes.cpp
    src/FileScenes.cpp
    src/FogScenes.cpp
    src/ForestScenes.cpp
    src/GrasslandScene.cpp
    src/LandscapeScene.cpp
    src/LilyPads.cpp
    src/OceanScenes.cpp
    src/ParticleScenes.cpp
    src/PropWorld.cpp
    src/TerrainScenes.cpp
    src/TestScenes.cpp
    src/VegetationScene.cpp
    src/WaterScenes.cpp
)
target_include_directories(air_scenes PUBLIC include)
target_link_libraries(air_scenes PUBLIC air_renderer)
air_target_defaults(air_scenes)
air_optimize_debug(air_scenes src/PropWorld.cpp)
