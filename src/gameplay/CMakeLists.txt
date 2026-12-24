# air_gameplay: a game made of scripts, without a renderer. The session that moves its scripts, physics, sounds and input
# on in fixed steps, and the engine functions its scripts call. What shows it lies above, in src/stage.
#
#   include/air/gameplay/   the public interface
#   src/                    the session; Bind*.cpp: air.physics, air.scene, ... for scripts
#   library/                the part of "@air" that knows the engine: scripts require "@air/game"
#   tool/                   air_gameplay_tool: the command line that checks, tests and plays scripts
set(air_gameplay_sources
    src/BindPhysics.cpp
    src/BindStage.cpp
    src/BindTesting.cpp
    src/Bodies.cpp
    src/Controls.cpp
    src/Play.cpp
    src/Services.cpp
    src/Session.cpp
    src/Sounds.cpp
    src/Stage.cpp
)
add_library(air_gameplay ${air_gameplay_sources})
target_include_directories(air_gameplay PUBLIC include PRIVATE src)
target_link_libraries(air_gameplay PUBLIC air_core air_script air_physics air_audio)
air_target_defaults(air_gameplay)
air_embed_scripts(air_gameplay ${CMAKE_CURRENT_SOURCE_DIR}/library GameplayLibrary)
add_subdirectory(tool)
