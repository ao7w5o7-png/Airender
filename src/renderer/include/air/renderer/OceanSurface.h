#pragma once

// The sea's surface (docs/architecture.md §8.36): a quadtree of clusters over the whole sea, centred on an anchor near
// the camera, cut as the terrain's is (QuadtreeCut: the coarsest nodes whose error the camera cannot see, restricted
// and stitched with the terrain's templates), its nodes' vertices made from the cascades (OceanVertices.hlsl; the CPU
// twin here, MakeVertices).
//
// The quadtree has kLevels levels above the finest: 2^24 nodes of 8 quads of `spacing0` metres a side, 8 389 km at
// 0.0625 m: the sea reaches every horizon and the cut never meets its edge. Its split nodes are kept as a set
// (QuadtreeCut), so that a cut costs what it holds, never what the sea covers; the levels past the waves' reach are
// flat (no cascade survives their filter) and the restriction alone grows the cut there, by a ring of nodes a level.
//
// Positions are relative to the anchor, a point of the scene on a kAnchorStep grid: node origins and vertex grid points
// are exact floats (multiples of their spacing, a power of two), so that the nodes sharing a vertex make it alike, and
// the anchor moves with the camera in steps that keep every node of up to kAnchorStep metres where it was. The
// cascades' phases come from the anchor in double precision, reduced per tile (SetAnchor): the sea is the same
// anywhere in a large world, and wherever the scene lies in it (the anchor is in the scene's coordinates).

#include "air/core/Types.h"
#include "air/renderer/OceanSettings.h"
#include "air/renderer/QuadtreeCut.h"
#include "air/renderer/shader/OceanShared.h"
#include "air/renderer/shader/TerrainShared.h"

#include <array>

namespace air::renderer
{

class Ocean;

class OceanSurface final : public QuadtreeField
{
public:
    static constexpr u32 kLevels = 24;
    static constexpr double kAnchorStep = 4096.0;

    // `spacing0`: the finest level's spacing (a power of two, metres); `seaLevel`: the mean surface's height.
    explicit OceanSurface(const Ocean& ocean, float spacing0 = OceanDesc::kDefaultSpacing, float seaLevel = 0.0f,
                          OceanBasin basin = {});

    // QuadtreeField, relative to the anchor: the node's sphere holds its square and the waves' typical displacement
    // (twice their RMS: how near its surface comes, for its level of detail), its error is what its vertices miss of
    // the waves (twice their RMS displacement: the waves shorter than 4 of its spacings, and every wave on the flat
    // levels).
    u32 Levels() const override { return kLevels; }
    void NodeSphere(u32 level, u32 x, u32 z, hlsl::float3& center, float& radius) const override;
    float NodeError(u32 level, u32 /*x*/, u32 /*z*/) const override { return mLevelError[level]; }
    // The sphere holding the node's surface displaced as far as the waves go (5 times their RMS displacement), for
    // culling: (centre, radius).
    hlsl::float4 CullSphere(u32 level, u32 x, u32 z) const;

    float Spacing(u32 level) const { return mSpacing0 * float(1u << level); }
    float NodeSide(u32 level) const { return Spacing(level) * float(gpu::kTerrainGrid); }
    // A node's vertex (0, 0) along x (or z), relative to the anchor.
    float NodeOrigin(u32 level, u32 index) const { return -mHalf + float(index) * NodeSide(level); }
    float SeaLevel() const { return mConstants.seaLevel; }
    // The levels from which the vertices read no cascade (the nodes there are flat, made once).
    u32 FlatLevel() const { return mConstants.flatLevel; }
    // Account for short hull waves even when the wind spectrum is flat.
    // Zero restores the spectrum-only cut and its geomorph distances.
    void SetWakeDetail(float weight);
    // How far the waves displace the surface at most (metres): the culling spheres' margin.
    float Reach() const { return mReach; }
    // Whether the waves run over a seabed (a depth map shapes them, OceanShallowFactors): the culling spheres then take
    // the most the shallow water's factors raise them at any depth (shoaling until they break, the horizontal motion
    // growing faster), which deep water's margin would cut down to 2 - 2.5 of its RMS displacement.
    void SetSeabed(bool seabed);

    // The anchor: the scene's x and z (multiples of kAnchorStep), the quadtree's centre and the vertices' origin. The
    // cascades' offsets in their tiles come from it in double precision.
    void SetAnchor(double x, double z);
    double AnchorX() const { return mAnchorX; }
    double AnchorZ() const { return mAnchorZ; }
    // The anchor for a camera at (x, z): the current one while the camera stays within kAnchorStep of it along both
    // axes, else the grid point nearest the camera.
    void AnchorFor(double x, double z, double& anchorX, double& anchorZ) const;

    const gpu::OceanSurfaceConstants& Constants() const { return mConstants; }
    // The shallow water's constants (OceanShared.h): the cascades' and the waves' (no depth map: deep water).
    const gpu::OceanShallowConstants& Shallow() const { return mShallow; }
    // A depth map for the CPU twin's vertices (tests): its constants (depthMap anything but kOceanNoDepth) and its two
    // levels' texels (kOceanDepthResolution^2 each, x fastest), which must outlive their use; none: deep water.
    void SetDepthMap(const gpu::OceanShallowConstants& shallow, const float* level0, const float* level1);

    // The filter levels of a cut's node's corners above its own (gpu::kOceanCornerBits each, OceanVertexLevel): the
    // coarsest node of the cut at each.
    static u32 Corners(const QuadtreeCut& cut, const QuadtreeNode& node);
    // Node `node` of the cut as OceanVertices.hlsl makes it, in vertex pool slot `slot`.
    gpu::OceanVertexJob Job(const QuadtreeNode& node, u32 slot, u32 corners) const;
    // The geomorph (gpu::OceanMorph) of a frame whose cut was made from `camera` (relative to the anchor) with the
    // view's errorScale (gpu::ClusterTraversalConstants).
    gpu::OceanMorph Morph(hlsl::float3 camera, float errorScale) const;
    // The CPU twin of OceanVertices.hlsl: the job's kTerrainNodeVertices positions and unit normals from the fields of
    // the ocean's last Evaluate (relative to the anchor), moved by `morph` (none: no geomorph).
    void MakeVertices(const Ocean& ocean, const gpu::OceanVertexJob& job, hlsl::float3* positions,
                      hlsl::float3* normals, const gpu::OceanMorph* morph = nullptr) const;

private:
    float mSpacing0;
    float mHalf = 0.0f;     // half the root's side
    double mRms = 0.0;      // the waves' RMS displacement (metres; deep water)
    float mReach = 0.0f;    // the culling spheres' margin
    float mCutReach = 0.0f; // the cut's spheres'
    double mAnchorX = 0.0;
    double mAnchorZ = 0.0;
    OceanBasin mBasin; // scene coordinates; mShallow.shelter is relative to the current anchor
    std::array<double, gpu::kOceanMaxCascades> mTiles{};
    u32 mSpectrumFlat = 0;
    std::array<float, kLevels + 1> mSpectrumError{};
    std::array<float, kLevels + 1> mLevelError{};
    gpu::OceanSurfaceConstants mConstants{};
    gpu::OceanShallowConstants mShallow{};
    const float* mDepthTexels[2] = {nullptr, nullptr};
};

} // namespace air::renderer
