#pragma once

// Opacity micromaps of cut out meshes (docs/architecture.md §8.31; DXR 1.2, rhi::OpacityMicromapArrayDesc): per
// triangle of a mesh whose instances all cut out by one texture's alpha (Material::alphaCutoff), the opacity of each of
// its 4^level micro-triangles, baked from the texels the alpha test can read there (bilinear at level 0, repeating:
// Cutout.hlsli): opaque where all of them reach the cutoff, transparent where none does, unknown elsewhere. Traversal
// then takes the opaque micro-triangles without a candidate and skips the transparent ones: only the unknown ones reach
// the alpha test, whose result they keep. A triangle wholly in one state takes a special index instead of a micromap,
// and identical micromaps are stored once.

#include "air/core/Types.h"
#include "air/renderer/Scene.h"
#include "air/rhi/RHIDevice.h"

#include <array>
#include <vector>

namespace air::renderer
{

class UploadQueue;

// The corners of micro-triangle `index` (of 4^level) in the order the API lays them along its space-filling curve:
// barycentrics of the triangle's vertices 1 and 2, as a hit's.
std::array<hlsl::float2, 3> OpacityMicroTriangle(u32 index, u32 level);

struct OpacityMicromapSettings
{
    float texelsPerMicroTriangle = 2.0f; // a triangle's level makes its micro-triangles about this many texels
    u32 maxLevel = 8;
    u64 maxBytes = 128ull << 20; // of all states; the levels are lowered until they fit
};

struct OpacityMicromaps
{
    // rhi::OpacityMicromapArrayDesc's inputs: every micromap's states (four-state), its description, the histogram.
    std::vector<u8> data;
    std::vector<rhi::OpacityMicromapDesc> descs;
    std::vector<rhi::OpacityMicromapUsage> usage;
    // Per mesh of the scene: nothing, or per triangle a micromap (an index into descs) or a kOpacityMicromapFully*.
    std::vector<std::vector<i32>> indices;
    // Per material: whether its cutout is baked in (its textures and their scale must stay).
    std::vector<bool> materials;
    // What was baked: triangles with micromaps, those wholly opaque or transparent (special indices), and the stored
    // micromaps' micro-triangles by state (rhi::kOpacityMicromap*).
    u64 triangles = 0;
    u64 opaqueTriangles = 0;
    u64 transparentTriangles = 0;
    std::array<u64, 4> microTriangles = {};
};

// The micromaps of the scene's meshes whose instances all share one cutout (texture set, alpha cutoff and texture
// scale) of plain textures (not neural ones: the alpha test reads their coarse copy).
OpacityMicromaps BakeOpacityMicromaps(const SceneDesc& desc, const OpacityMicromapSettings& settings = {});

// The micromaps of clustered meshes' cut out clusters (SceneDesc::clusterMicromaps, docs/architecture.md §8.31): per
// cluster of every level whose material (the mesh's material base and its part's) is such a cutout and that carries
// texture coordinates, an index per triangle, baked from the coordinates the GPU decodes (gpu::ClusterDecodeUv).
// Triangles whose texel coordinates agree within 1/16 texel (a card's copies, whose coordinates each cluster quantizes
// over its own range) share one bake, its micro-triangles widened by that much: conservative for all of them.
struct ClusterOpacityMicromaps
{
    OpacityMicromaps micromaps;            // its data, descs, usage and counts (its per mesh indices unused)
    std::vector<i32> indices;              // the linked clusters', one per triangle, cluster after cluster
    std::vector<std::vector<u32>> offsets; // per clustered mesh, per cluster: its first in `indices` (kInvalidIndex)
    std::vector<u32> materialBases;        // per clustered mesh: what it was baked for (kInvalidIndex: not baked)
    std::vector<bool> materials;           // per material: whether its cutout is baked in
};
ClusterOpacityMicromaps BakeClusterOpacityMicromaps(const SceneDesc& desc,
                                                    const OpacityMicromapSettings& settings = {});

// A scene's opacity micromaps on the GPU (Scene::Upload, where the device has them): the array and the buffers the BLAS
// builds read, written through the scene's upload queue.
class OpacityMicromapSet
{
public:
    OpacityMicromapSet(rhi::Device& device, UploadQueue& uploads, const SceneDesc& desc);
    ~OpacityMicromapSet();
    OpacityMicromapSet(const OpacityMicromapSet&) = delete;
    OpacityMicromapSet& operator=(const OpacityMicromapSet&) = delete;

    // Links mesh `mesh`'s geometry to its micromaps, if it has any: the geometry then leaves its opacity to them (not
    // opaque), and its instances must force none (rhi::TlasInstance::forceNonOpaque false). Whether it has any.
    bool Link(u32 mesh, rhi::RayTracingGeometryTriangles& geometry) const;
    bool Has(u32 mesh) const { return mesh < mOffsets.size() && mOffsets[mesh] != kNone; }
    // Whether material `material`'s cutout is baked in.
    bool Uses(u32 material) const { return material < mMaterials.size() && mMaterials[material]; }
    u64 ScratchSize() const;
    // Builds the array, before the BLAS builds, which may share `scratch`.
    void Build(rhi::CommandList& cmd, rhi::BufferHandle scratch) const;

private:
    static constexpr u64 kNone = ~0ull;
    rhi::Device& mDevice;
    rhi::AccelStructHandle mArray;
    rhi::BufferHandle mData;
    rhi::BufferHandle mDescs;
    rhi::BufferHandle mIndices;
    std::vector<u64> mOffsets; // per mesh: of its indices in mIndices, kNone: none
    std::vector<bool> mMaterials;
};

// The opacity micromaps of a scene's clustered meshes (BakeClusterOpacityMicromaps; Scene::Upload, where the device has
// them): the array, built before any frame's CLAS builds, and the index buffer their arguments link.
class ClusterOpacityMicromapSet
{
public:
    ClusterOpacityMicromapSet(rhi::Device& device, UploadQueue& uploads, const SceneDesc& desc);
    ~ClusterOpacityMicromapSet();
    ClusterOpacityMicromapSet(const ClusterOpacityMicromapSet&) = delete;
    ClusterOpacityMicromapSet& operator=(const ClusterOpacityMicromapSet&) = delete;

    bool Any() const { return mArray.IsValid(); }
    // The opacity micromap addresses of the CLAS arguments of cluster `cluster` of clustered mesh `mesh`, whose
    // instances draw it with material base `materialBase`: false where it has none (or they were baked for another
    // base).
    bool Link(u32 mesh, u32 cluster, u32 materialBase, u64& array, u64& indices) const;
    rhi::BufferHandle Indices() const { return mIndices; } // the CLAS builds read it (SRVCompute)
    // Whether material `material`'s cutout is baked in (its textures and their scale must stay).
    bool Uses(u32 material) const { return material < mMaterials.size() && mMaterials[material]; }
    u64 ScratchSize() const;
    // Builds the array, before the first frame (its CLAS builds), on the scene's build command list.
    void Build(rhi::CommandList& cmd, rhi::BufferHandle scratch) const;

private:
    rhi::Device& mDevice;
    rhi::AccelStructHandle mArray;
    rhi::BufferHandle mData;
    rhi::BufferHandle mDescs;
    rhi::BufferHandle mIndices;
    u64 mArrayAddress = 0;
    u64 mIndicesAddress = 0;
    std::vector<std::vector<u32>> mOffsets; // ClusterOpacityMicromaps::offsets
    std::vector<u32> mMaterialBases;
    std::vector<bool> mMaterials;
};

} // namespace air::renderer
