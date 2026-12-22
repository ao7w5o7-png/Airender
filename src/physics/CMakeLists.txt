# air_physics: the rigid-body world and the vehicle, hull and flight dynamics built on it.
# Depends on air_core only; nothing here knows the renderer.
#
#   include/air/physics/   the public interface (no third-party types in it)
#   src/                   the world: bodies, shapes, queries, the character
#   vehicles/              tyres, drivetrain, suspension, hulls, wings: forces on bodies
#
# Sources are globbed while several working copies add files side by side; list them once that settles.
file(GLOB_RECURSE air_physics_sources CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/*.h
     ${CMAKE_CURRENT_SOURCE_DIR}/vehicles/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/vehicles/*.h
     ${CMAKE_CURRENT_SOURCE_DIR}/include/air/physics/*.h)
add_library(air_physics ${air_physics_sources})
target_include_directories(air_physics PUBLIC include PRIVATE src vehicles)
# The rigid-body library stays behind the interface: nothing that links air_physics sees its headers.
target_link_libraries(air_physics PUBLIC air_core PRIVATE Jolt)
air_target_defaults(air_physics)
