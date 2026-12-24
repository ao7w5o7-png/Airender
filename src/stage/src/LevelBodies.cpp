#include "LevelBodies.h"

#include "air/core/Log.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/Glass.h"
#include "air/renderer/Terrain.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

namespace air::stage
{

namespace
{

using physics::ShapeRef;
using physics::Vec3;

// Above so many quads a side the terrain's bodies take every second sample, or fewer: they lie in memory whole.
constexpr u32 kTerrainQuads = 4096;
constexpr u32 kTileQuads = 256;

// The physics library takes a scale below a tenth of this for none. Parts modelled in micrometres have such.
constexpr float kSmallestScale = 1e-5f;

Vec3 ToPhysics(hlsl::float3 v)
{
    return {v.x, v.y, v.z};
}

hlsl::float3 Column(const renderer::Instance& instance, int column)
{
    return {instance.transform[0][column], instance.transform[1][column], instance.transform[2][column]};
}

// Of the mesh as it is, or as `baked` turns and stretches it.
ShapeRef MakeMeshShape(const renderer::Mesh& mesh, bool twoSided, const renderer::Instance* baked)
{
    std::vector<Vec3> vertices;
    vertices.reserve(mesh.vertices.size());
    for (const gpu::Vertex& vertex : mesh.vertices)
    {
        const hlsl::float3 p = vertex.position;
        vertices.push_back(
            ToPhysics(baked ? Column(*baked, 0) * p.x + Column(*baked, 1) * p.y + Column(*baked, 2) * p.z : p));
    }
    std::vector<u32> indices(mesh.indices);
    if (baked && hlsl::dot(hlsl::cross(Column(*baked, 0), Column(*baked, 1)), Column(*baked, 2)) < 0.0f)
    {
        for (size_t i = 0; i + 2 < indices.size(); i += 3)
        {
            std::swap(indices[i], indices[i + 1]); // mirrored: its triangles faced inwards
        }
    }
    return physics::MakeMesh({.vertices = vertices, .indices = indices, .twoSided = twoSided});
}

} // namespace

LevelBodies::LevelBodies(const renderer::SceneDesc& level)
{
    AddMeshes(level);
    if (level.terrain)
    {
        AddTerrain(*level.terrain);
    }
    if (!level.clusterInstances.empty() || level.world)
    {
        AIR_LOG(Warning, "Stage", "level '{}': its clustered meshes are not solid", level.name);
    }
}

void LevelBodies::AddMeshes(const renderer::SceneDesc& level)
{
    // Instances share the shape of their mesh, one for each way its sides are solid. One that is no scaled body of it
    // has its own.
    struct Mesh
    {
        u32 mesh = 0;
        bool twoSided = false;
        const renderer::Instance* baked = nullptr;
        ShapeRef shape;
    };
    struct Placed
    {
        size_t mesh = 0;
        renderer::JointPose pose;
    };
    std::vector<Mesh> meshes;
    std::vector<Placed> placed;
    std::map<std::pair<u32, bool>, size_t> shared;
    for (size_t i = 0; i < level.instances.size(); ++i)
    {
        const renderer::Instance& instance = level.instances[i];
        const renderer::Material& material = level.materials[instance.material];
        if (level.IsDynamic(i) || material.water || material.IsFoliage() ||
            level.meshes[instance.mesh].indices.size() < 3)
        {
            continue;
        }
        const bool twoSided = renderer::IsThinGlass(material);
        const gpu::JointMatrix place = renderer::ToMatrix(instance.transform);
        const renderer::JointPose pose = renderer::ToPose(place);
        const float smallest = std::min({std::abs(pose.scale.x), pose.scale.y, pose.scale.z});
        if (renderer::HasShear(place) || smallest < kSmallestScale)
        {
            placed.push_back({meshes.size(), {.translation = pose.translation}});
            meshes.push_back({instance.mesh, twoSided, &instance, {}});
            continue;
        }
        const auto [known, added] = shared.try_emplace({instance.mesh, twoSided}, meshes.size());
        if (added)
        {
            meshes.push_back({instance.mesh, twoSided, nullptr, {}});
        }
        placed.push_back({known->second, pose});
    }
    TaskSystem::Current().ParallelFor(
        u32(meshes.size()), [&](u32 i)
        { meshes[i].shape = MakeMeshShape(level.meshes[meshes[i].mesh], meshes[i].twoSided, meshes[i].baked); });
    for (const Placed& p : placed)
    {
        const Vec3 scale = ToPhysics(p.pose.scale);
        const bool scaled = Length(scale - Vec3{1.0f, 1.0f, 1.0f}) > 1e-5f;
        const ShapeRef& shape = meshes[p.mesh].shape;
        const renderer::Quaternion& q = p.pose.rotation;
        mBodies.push_back({scaled ? physics::MakeScaled(shape, scale) : shape,
                           {ToPhysics(p.pose.translation), {q.x, q.y, q.z, q.w}}});
    }
}

void LevelBodies::AddTerrain(const renderer::Terrain& terrain)
{
    const renderer::Terrain::Desc& desc = terrain.GetDesc();
    u32 stride = 1;
    while (terrain.Quads() / stride > kTerrainQuads)
    {
        stride *= 2;
    }
    if (stride > 1)
    {
        AIR_LOG(Info, "Stage", "bodies stand on one in {} of the terrain's samples a side", stride);
    }
    const u32 quads = terrain.Quads() / stride;
    const u32 tile = std::min(quads, kTileQuads);
    const u32 tiles = quads / tile;
    const u32 samples = tile + 2; // an even number, as the library wants it: a row more than the tile's, left a hole
    const float spacing = desc.spacing * float(stride);
    const size_t first = mBodies.size();
    mBodies.resize(first + size_t(tiles) * tiles);
    TaskSystem::Current().ParallelFor(
        tiles * tiles,
        [&](u32 index)
        {
            const u32 x0 = index % tiles * tile, z0 = index / tiles * tile;
            std::vector<float> heights(size_t(samples) * samples, physics::kNoHeight);
            for (u32 z = 0; z <= tile; ++z)
            {
                for (u32 x = 0; x <= tile; ++x)
                {
                    heights[size_t(z) * samples + x] = terrain.SampleHeight((x0 + x) * stride, (z0 + z) * stride);
                }
            }
            mBodies[first + index] = {
                physics::MakeHeightField({.size = samples, .spacing = spacing, .heights = heights}),
                {{desc.originX + float(x0) * spacing, 0.0f, desc.originZ + float(z0) * spacing}, {}}};
        });
}

void LevelBodies::AddTo(physics::World& world) const
{
    size_t left = 0;
    for (const Body& body : mBodies)
    {
        if (body.shape) // else its triangles have no area
        {
            const physics::BodyId id = world.CreateBody({.shape = body.shape,
                                                         .pose = body.pose,
                                                         .motion = physics::Motion::Static,
                                                         .layer = physics::Layer::Static});
            left += id.IsValid() ? 0 : 1;
        }
    }
    if (left > 0)
    {
        AIR_LOG(Error, "Stage", "{} of the level's {} parts are not solid: the world has no room for more bodies", left,
                mBodies.size());
    }
}

} // namespace air::stage
