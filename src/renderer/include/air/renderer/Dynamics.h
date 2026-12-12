#pragma once

// What moves in a scene (docs/architecture.md §8.28): leaves the wind blows about and colliders push, balls thrown
// among them and the feet of a walker under the camera. Leaves and balls are instances of the scene whose transforms
// a simulation on the GPU moves every frame (renderer/shaders/DynamicsBodies.hlsl and DynamicsLeaves.hlsl over
// shader/DynamicsStep.hlsli, which the tests step on the CPU); the TLAS is built again in every frame they may move,
// and their InstanceData keep the frame before's transforms for motion vectors (gpu::kInstanceMoving).

#include "air/renderer/Wind.h"
#include "air/renderer/shader/DynamicsShared.h"

#include <span>
#include <string>
#include <vector>

namespace air::renderer
{

struct Mesh;
struct SceneDesc;

struct Dynamics
{
    Wind wind;
    // SceneDesc::instances [firstLeaf, firstLeaf + leafCount) are leaves: meshes lying flat in the x-z plane, their
    // upper side towards +y, centred on their middle (their shape comes from their vertices, LeafShapeOf), at any
    // place, rotation and uniform scale. They lie where they are until the air or a collider stirs them; a leaf in
    // `dropped` falls onto the first surface below it in the first frame instead (ScatterLeaves).
    u32 firstLeaf = 0;
    u32 leafCount = 0;
    std::vector<u32> dropped; // leaf indices (from firstLeaf), sorted
    // Per dropped leaf (as in `dropped`): how far below it looks for ground, metres (none within: lost); none: 200.
    std::vector<float> reach;
    float leafDensity = 0.08f; // kg per square metre of leaf (dry fallen leaves 0.05 - 0.1)
    // SceneDesc::instances [firstBall, firstBall + ballCount) are balls to throw (Scene::Throw): spheres of radius 1 in
    // object space, out of sight until thrown, then bouncing and rolling through the scene (AddBalls).
    u32 firstBall = 0;
    u32 ballCount = 0;      // at most gpu::kMaxBalls
    float ballMass = 0.45f; // kg
    // Feet that walk on the ground under the camera (when it is within 2.5 m of it), kick the leaves and press prints
    // into a terrain's snow and soil.
    bool walker = false;
    bool operator==(const Dynamics&) const = default;
    bool Any() const { return leafCount > 0 || ballCount > 0 || walker; }
};

// A leaf mesh's shape (gpu::LeafShape) from its vertices: half its extent along x and z, how far its rim rises above
// its middle (the mean height of its outermost vertices) and its area (one side: a mesh of two layers, an upper side
// and an underside facing down, counts one).
gpu::LeafShape LeafShapeOf(const Mesh& mesh);

// A leaf's state where `transform` (a rotation, a uniform scale and a translation) places it: asleep on the ground,
// or to be dropped in the first frame onto ground within `reach` metres below; `shape` the index of its mesh's shape.
gpu::LeafState MakeLeafState(const float transform[3][4], u32 shape, bool dropped, float reach = 200.0f);

// The detail grid of a clustered scene's bodies (gpu::ClusterTraversalConstants::detailGrid, ClusterShared.h's layout):
// over the box of `points` grown by `margin` metres, level 0 cells `cellSize` wide (wider where it would take more than
// 2^26 of them), set around every point. The cluster traversal keeps the geometry in its set cells fine whatever the
// camera sees (DynamicScene: where the leaves lie).
std::vector<u32> BuildDetailGrid(std::span<const hlsl::float3> points, float cellSize, hlsl::float3 margin);
// Sets the cells around `p` in such a grid, its level 0 cell and the 26 next to it at every level (DynamicsLeaves.hlsl
// does the same on the GPU). Returns how many bits it set that were clear: 0 outside the grid.
u32 MarkDetailGrid(std::span<u32> grid, hlsl::float3 p);

// What the simulation counted in the last frame it read back (a few frames late).
struct DynamicsStats
{
    bool simulated = false; // the GPU steps them (it traces rays); else they lie where the description put them
    u64 frame = 0;          // the frame the counts are from (0: none yet)
    u32 leaves = 0;
    u32 awakeLeaves = 0;
    u32 airborneLeaves = 0;
    u32 movedLeaves = 0;
    float fastestLeaf = 0.0f; // m/s
    float simulatedSeconds = 0.0f;
    // As that frame left them (radius 0: not thrown), their positions relative to the render origin now.
    std::vector<gpu::BallState> balls;
};

// Scene building: these append to a description's meshes, materials and instances.
//
// Leaf meshes and materials: from the templates built in Blender from photos (`python3 tools/air.py fetch-scenes
// leaves`, LoadLeafTemplates) when they are there, else made here (MakeLeafKinds). Returns the kinds' mesh and
// material indices, side by side.
struct LeafKinds
{
    std::vector<u32> meshes;
    std::vector<u32> materials;
};
LeafKinds MakeLeafKinds(SceneDesc& desc);
// The Blender-built templates in `directory` (leaves.glb), or none when it holds none (`error` says why).
LeafKinds LoadLeafTemplates(SceneDesc& desc, const std::string& directory, std::string* error = nullptr);
LeafKinds AddLeafKinds(SceneDesc& desc); // the templates, else MakeLeafKinds

// Where leaves fall (ScatterLeaves): `count` of them over an ellipse about `centre` (x, z) with horizontal half axes
// `u` and `v` (metres along x and z), denser towards its middle, dropped from centre.y.
struct LeafPatch
{
    hlsl::float3 centre{0.0f};
    hlsl::float2 u{1.0f, 0.0f};
    hlsl::float2 v{0.0f, 1.0f};
    u32 count = 0;
    float reach = 200.0f; // how far below its leaves look for ground: one past an edge with none within is lost
};
// The patches' leaves, of `kinds` chosen at random (sorted by mesh over all patches, so that raster views draw each
// kind at once), each at a random yaw and scale between 0.8 and 1.25, a third of them upside down: dropped onto the
// first surface below in the first frame. Appends them to the description's leaves (which must be the last instances so
// far, or none).
void ScatterLeaves(SceneDesc& desc, const LeafKinds& kinds, std::span<const LeafPatch> patches, u32 seed);
// One patch: a disc of `radius` metres.
void ScatterLeaves(SceneDesc& desc, const LeafKinds& kinds, hlsl::float3 centre, float radius, u32 count, u32 seed);

// A leaf where a model had one (LeafPosesOf): its middle, the direction of its length over the ground (x, z), its
// length and width (metres).
struct LeafPose
{
    hlsl::float3 position{0.0f};
    hlsl::float2 axis{1.0f, 0.0f};
    float length = 0.1f;
    float width = 0.05f;
};
// The leaves of a mesh of many (a model's fallen leaves), placed by `transform`: each piece of it (triangles connected
// by their corners, those within half a millimetre welded) as long as `minLength` at least, one of a pair lying on
// top of each other (the two sides of a leaf) left out.
std::vector<LeafPose> LeafPosesOf(std::span<const hlsl::float3> positions, std::span<const u32> indices,
                                  const float transform[3][4], float minLength = 0.015f);
// Leaves of `kinds` at those poses, each of a kind about as wide for its length (chosen at random among those), scaled
// to its length and turned along its axis, a third of them upside down: dropped onto the first surface below within
// `reach` metres in the first frame. Appends them to the description's leaves (which must be the last instances so
// far, or none).
void PlaceLeaves(SceneDesc& desc, const LeafKinds& kinds, std::span<const LeafPose> poses, float reach, u32 seed);

// `count` balls (at most gpu::kMaxBalls) to throw: a sphere mesh and a rubber material, out of sight until thrown.
void AddBalls(SceneDesc& desc, u32 count);

} // namespace air::renderer
