#pragma once

// The part of a level that bodies stand on and bump into: its meshes as they are drawn, and its terrain. Movers,
// leaves, balls, water and foliage are left out.

#include "air/physics/World.h"
#include "air/renderer/SceneDesc.h"

#include <vector>

namespace air::stage
{

class LevelBodies
{
public:
    LevelBodies() = default;
    // Makes the shapes, which every world the game is started in shares.
    explicit LevelBodies(const renderer::SceneDesc& level);

    void AddTo(physics::World& world) const;

private:
    struct Body
    {
        physics::ShapeRef shape;
        physics::Pose pose;
    };
    void AddMeshes(const renderer::SceneDesc& level);
    void AddTerrain(const renderer::Terrain& terrain);

    std::vector<Body> mBodies;
};

} // namespace air::stage
