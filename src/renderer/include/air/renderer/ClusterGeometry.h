#pragma once

// Clustered meshes (docs/architecture.md §8.22): a mesh made of clusters of at most
// gpu::kClusterMaxTriangles triangles at many levels of detail, in the form meshoptimizer's cluster LOD
// builder gives (a DAG: every level simplifies groups of the clusters of the level below and splits the
// result into new clusters), for meshes far larger than video memory.
//
//   * Groups are the unit of streaming. A group's clusters are drawn where its simplified version is too
//     coarse (its error, projected to the screen, over the threshold) while the cluster itself is fine
//     enough (the group it was simplified from, `refined`, is not too coarse, or not resident). The
//     coarsest groups (error kTerminalError) are always resident, so every part of every mesh can be drawn.
//   * A group may only be resident with its parents (the groups holding the clusters simplified from it):
//     then a missing finer group always has the coarser clusters it was simplified into.
//   * Per part (a glTF primitive with its material) and level, a tree over the groups (clodBuildHierarchy)
//     lets a traversal skip what is fine enough already.
//
// A ClusterGeometry holds the meshes' metadata in memory and reads the groups' geometry from where it
// lies: a cache file mapped into memory (WriteClusterCache / LoadClusterCache: building a large scene's
// clusters takes minutes) or memory of its own (BuildClusterGeometry for procedural meshes).

#include "air/core/MappedFile.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/shader/ClusterShared.h"
#include "air/renderer/shader/SceneShared.h"

#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace air::renderer
{

using float3 = hlsl::float3;

// clodGroup::simplified.error of the coarsest groups.
inline constexpr float kTerminalError = 3.402823466e38f;

struct ClusterLodBounds
{
    float3 center{};
    float radius = 0.0f;
    float error = 0.0f;
    bool operator==(const ClusterLodBounds&) const = default;
};

// One cluster of a group. Its vertices are gpu::ClusterVertex, its triangles three uint8 each, then a byte per
// triangle: the corners that take its face normal (gpu::ClusterSlotData's layout).
struct ClusterRecord
{
    u32 vertexOffset = 0; // bytes into its group's geometry
    u32 indexOffset = 0;  // bytes into its group's geometry (a multiple of 4)
    u16 triangleCount = 0;
    u16 vertexCount = 0;
    u32 refined = gpu::kInvalidIndex; // the mesh's group it was simplified from; kInvalidIndex: original triangles
    u32 part = 0;
    bool operator==(const ClusterRecord&) const = default;
};

struct ClusterGroup
{
    ClusterLodBounds simplified; // its simplified version (error kTerminalError for the coarsest groups)
    u32 depth = 0;               // level of the DAG it was made at (0: the original triangles)
    u32 firstCluster = 0;        // ClusteredMesh::clusters
    u32 clusterCount = 0;
    u32 firstParent = 0; // ClusteredMesh::parents
    u32 parentCount = 0;
    u32 triangleCount = 0;
    u32 geometryBytes = 0;  // its vertices and triangles (gpu::ClusterVertex, then 3 x uint8 per triangle)
    u64 geometryOffset = 0; // where they are in the ClusterGeometry's source
    bool IsCoarsest() const { return simplified.error == kTerminalError; }
    bool operator==(const ClusterGroup&) const = default;
};

struct ClusterNode
{
    ClusterLodBounds bounds;        // worst case over the groups below
    u32 group = gpu::kInvalidIndex; // a leaf's group (mesh-local); kInvalidIndex: internal
    u32 childOffset = 0;            // an internal node's children (mesh-local node indices)
    u32 childCount = 0;
    bool operator==(const ClusterNode&) const = default;
};

struct ClusteredMesh
{
    std::string name;
    std::vector<u32> partMaterials; // per part, the material index of its source (glTF: the file's)
    std::vector<ClusterGroup> groups;
    std::vector<ClusterRecord> clusters;
    std::vector<u32> parents; // ClusterGroup::firstParent .. + parentCount: mesh-local group indices
    std::vector<ClusterNode> nodes;
    std::vector<u32> roots; // the trees' roots (mesh-local nodes): one per part and level
    // Every group finer than the coarsest within these bounds, error the largest of theirs (0: none): an
    // instance for which that error is fine enough draws the coarsest groups alone.
    ClusterLodBounds fine;
    u64 originalTriangles = 0; // of its parts, before simplification
    float3 boundsMin{};        // object space
    float3 boundsMax{};
    // Of a build, not kept in the cache: the groups whose error the measured deviation of their simplification
    // raised above the simplifier's estimate, and the seconds the levels' normals and blocks (LevelNormals,
    // WriteCluster) and the measuring took.
    u32 errorsRaised = 0;
    float normalSeconds = 0.0f;
    float measureSeconds = 0.0f;
    bool operator==(const ClusteredMesh&) const = default;
};

// One part of a mesh to cluster: an indexed triangle list. Its normals shade the original triangles; every
// coarser level's (and the original triangles' without them) are made from that level's own faces, smooth
// within 45 degrees and creased past that.
struct ClusterMeshPart
{
    std::span<const float3> positions;
    std::span<const float3> normals; // empty: computed
    std::span<const u32> indices;
    u32 material = 0;
};

// Builds a mesh's clusters: appends its groups' geometry to `geometry`, the groups' geometryOffset being
// `geometryBase` + where in `geometry` theirs starts. Single threaded (build several meshes in parallel).
ClusteredMesh BuildClusteredMesh(std::string name, std::span<const ClusterMeshPart> parts, std::vector<u8>& geometry,
                                 u64 geometryBase = 0);

class ClusterGeometry
{
public:
    std::vector<ClusteredMesh> meshes;

    // A group's vertices and triangles (ClusterGroup::geometryBytes of them). Thread-safe.
    std::span<const u8> GroupGeometry(const ClusterGroup& group) const
    {
        return GeometrySource().subspan(group.geometryOffset, group.geometryBytes);
    }
    // Asks the OS to read a group's geometry in ahead of its use (a file's).
    void Prefetch(const ClusterGroup& group) const { mFile.Prefetch(group.geometryOffset, group.geometryBytes); }

    // The geometry in memory (BuildClusterGeometry) or in a mapped file (LoadClusterCache).
    void SetGeometry(std::vector<u8> geometry) { mMemory = std::move(geometry); }
    void SetGeometry(MappedFile file) { mFile = std::move(file); }
    std::span<const u8> GeometrySource() const { return mFile.IsOpen() ? mFile.Bytes() : std::span<const u8>(mMemory); }

    u64 GroupCount() const;
    u64 ClusterCount() const;
    u64 GeometryBytes() const;

private:
    std::vector<u8> mMemory;
    MappedFile mFile;
};

// Clusters several meshes in parallel (on `tasks`, or TaskSystem::Current()) into one in-memory geometry.
// make(i, parts) fills mesh i's parts (their spans must stay valid until the mesh is built) and returns
// its name.
std::shared_ptr<ClusterGeometry>
BuildClusterGeometry(u32 meshCount,
                     const std::function<std::string(u32 mesh, std::vector<ClusterMeshPart>& parts)>& make);

// The cache file of a scene's clustered meshes: the groups' geometry, then their metadata. `fingerprint`
// identifies what it was built from (sizes and times of the source files, the builder's version); a cache
// whose fingerprint differs is stale.
//
// Building writes the meshes as they finish (they come in any order); Finish() then writes the metadata.
class ClusterCacheWriter
{
public:
    ~ClusterCacheWriter();
    bool Open(const std::filesystem::path& path, u32 meshCount, std::string* error);
    // Appends mesh `index`'s geometry (its groups' geometryOffset relative to `geometry`): not thread-safe.
    bool Add(u32 index, ClusteredMesh mesh, std::span<const u8> geometry);
    bool Finish(u64 fingerprint, std::string* error);

private:
    std::filesystem::path mPath;
    std::FILE* mFile = nullptr;
    u64 mOffset = 0;
    std::vector<ClusteredMesh> mMeshes;
    std::vector<bool> mAdded;
};

// nullptr with `error` when the file is missing, unreadable or stale (its fingerprint differs).
std::shared_ptr<ClusterGeometry> LoadClusterCache(const std::filesystem::path& path, u64 fingerprint,
                                                  std::string* error);

// The builder's version: part of every fingerprint, raised whenever what it builds changes. 2: errors raised to
// the measured deviation of each simplification. 3: every level's normals made from its own faces. 4: a vertex per
// source vertex again, the corners across a crease from it flagged to take their face's normal.
inline constexpr u32 kClusterBuilderVersion = 4;

// Octahedral normal encoding of gpu::ClusterVertex::normal.
u32 EncodeClusterNormal(float3 normal);
float3 DecodeClusterNormal(u32 encoded);

} // namespace air::renderer
