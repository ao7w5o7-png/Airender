#pragma once

// Terrain from heightfields (docs/architecture.md §8.30): a square grid of heights, drawn and traced as clusters made
// at run time rather than meshes built offline.
//
// A quadtree over the grid gives the levels of detail. A node at level l (0: the finest) covers gpu::kTerrainGrid quads
// of 2^l sample spacings a side, its vertices every 2^l-th sample: one cluster of 81 vertices and 128 triangles. Its
// error is the largest vertical distance between the full-resolution heights and its triangles (any of its templates'),
// never smaller than its children's, and a frame's cut takes the coarsest nodes whose error the camera cannot see (the
// clustered meshes' test, ClusterLod.hlsli). The cut is restricted: neighbours differ by a level at most, and a node's
// sides next to a coarser neighbour take every second vertex, the neighbour's (16 cluster templates, one per set of
// such sides), so that the surface is closed without skirts: every edge of the cut is made of the same vertices on both
// of its sides, computed from the same samples.
//
// This file: the heightfield on the CPU and what can be asked of it (the ground under a point, for placing things), the
// quadtree's errors and bounds, the cut (TerrainCut; TerrainScene picks one on the frame thread every frame), the
// templates' triangles, the material layers and the procedural world of the `terrain` test scenes. The GPU side
// (pages, vertices, CLAS, the cluster BLAS, the virtual texture) is TerrainScene's.

#include "air/core/Types.h"
#include "air/renderer/QuadtreeCut.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/TerrainCoast.h"
#include "air/renderer/TerrainSettings.h"
#include "air/renderer/shader/ClusterShared.h"
#include "air/renderer/shader/TerrainShared.h"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace air::renderer
{

using hlsl::float3;

// A material layer: textures tiled over the ground every `tile` metres, `size` texels a side at mip 0 (a power of two),
// every mip down to 1 x 1: colour (RGBA8: sRGB albedo, roughness in alpha) and surface (RGBA8: tangent-space normal x
// and y * 0.5 + 0.5, height for blending, ambient occlusion).
struct TerrainLayer
{
    std::string name;
    float tile = 4.0f;
    u32 size = 0;
    std::vector<std::vector<u32>> color;
    std::vector<std::vector<u32>> surface;
};

// The layers in the order the bake blends them (TerrainBake.hlsl).
enum class TerrainLayerKind : u32
{
    Grass,
    Soil,
    Rock,
    Scree,
    Snow,
    Sand,
    Count,
};

// The layers' procedural textures (TerrainLayers.cpp): grass, soil, rock, scree, snow, sand, `size` texels a side,
// tiling seamlessly. Deterministic.
std::vector<TerrainLayer> MakeTerrainLayers(u32 size, u64 seed);

// A layer from its textures' first mips (`size` x `size` texels each, `size` a power of two; colour and surface as
// TerrainLayer's: a material's photographs, say), its mips made as the procedural layers' are: the colour averaged in
// linear values, the normals as their mean direction.
TerrainLayer MakeTerrainLayer(std::string name, float tile, u32 size, std::vector<u32> color, std::vector<u32> surface);

// What maps say lies on a terrain's ground (docs/architecture.md §8.30, "Cover"): per texel of a map over it, the
// shares (0 - 255) of four of its layers, r grass, g rock, b sand and a snow, whatever their textures hold (a forest's
// low vegetation, the trails between its plants, the floor under its trees). The rest of the ground is soil or scree by
// the look's rules; rock also where the ground is too steep to hold anything else. These shares take the place of the
// look's rules for the four layers; their borders are broken up as the rules' are. With `color`, the ground's colour
// over tens of metres follows that map: the layers' colours scaled by its colour over their mean colour under the
// shares there, so that their own variety stays.
struct TerrainCover
{
    u32 size = 0;         // texels a side (0: no cover)
    float originX = 0.0f; // the map's corner (texel (0, 0)'s), metres; beyond its sides, its mirror image
    float originZ = 0.0f;
    float extent = 0.0f;     // metres a side
    std::vector<u32> texels; // RGBA8 (r in the low byte), rows of increasing z
    std::vector<u32> color;  // empty, or as many texels: RGBA8, an sRGB albedo
};

// A node of the quadtree, and in a cut the sides it stitches to coarser neighbours (gpu::kTerrainStitch*).
using TerrainNode = QuadtreeNode;

// A node's place among its level's (Terrain's and TerrainDetailField's tables): x's bits interleaved with z's (Morton
// order), so that a node's four children follow one another, x fastest.
inline size_t TerrainNodeIndex(u32 x, u32 z)
{
    const auto spread = [](u64 v)
    {
        v = (v | (v << 16)) & 0x0000FFFF0000FFFFull;
        v = (v | (v << 8)) & 0x00FF00FF00FF00FFull;
        v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0Full;
        v = (v | (v << 2)) & 0x3333333333333333ull;
        v = (v | (v << 1)) & 0x5555555555555555ull;
        return v;
    };
    return size_t(spread(x) | (spread(z) << 1));
}

struct TerrainNodeBounds
{
    float3 center;
    float radius = 0.0f; // holds the node's surface at any level, and its children's spheres
    float minY = 0.0f;   // its samples' heights
    float maxY = 0.0f;
};

// How the terrain is shaded where the virtual texture does not apply.
struct TerrainLook
{
    float3 plainAlbedo = {0.22f, 0.21f, 0.17f};
    float plainRoughness = 0.9f;
    bool plainOnly = false;  // never the virtual texture: plainAlbedo and the vertices' normals (the validation scenes)
    float snowLine = 880.0f; // metres
    float treeLine = 860.0f;
    // A sea's coast (TerrainCoast, docs/architecture.md §8.36): sand on the beaches below the shore line, the ground
    // wet near the sea's level (metres; -1e9: no sea).
    float shoreLine = -1e9f;
    float seaLevel = -1e9f;
    // After rain (0 - 1): soil takes the grass's place on gentle ground, wet (darker and glossier), as mud.
    float mud = 0.0f;
    bool operator==(const TerrainLook&) const = default;
};

class Terrain final : public QuadtreeField
{
public:
    struct Desc
    {
        u32 levels = 10;      // the root's level: (kTerrainGrid << levels) quads a side
        float spacing = 1.0f; // metres between samples: a power of two
        float originX = 0.0f; // where sample (0, 0) is
        float originZ = 0.0f;
        float heightBase = 0.0f;         // the height of sample value 0 (a multiple of heightStep)
        float heightStep = 1.0f / 32.0f; // metres per base step: a power of two
        u32 heightFocus = 0;             // zero for linear samples, else first fine interval + 1 (TerrainShared.h)
    };

    // `heights`: Samples() rows of Samples() values, x fastest. Computes the quadtree's errors and bounds (in parallel,
    // on TaskSystem::Current()).
    Terrain(const Desc& desc, std::vector<u16> heights, std::vector<TerrainLayer> layers = {}, TerrainLook look = {},
            TerrainCover cover = {});

    const Desc& GetDesc() const { return mDesc; }
    const TerrainLook& Look() const { return mLook; }
    const std::vector<TerrainLayer>& Layers() const { return mLayers; }
    const TerrainCover& Cover() const { return mCover; }
    u32 Quads() const { return mQuads; } // a side
    u32 Samples() const { return mQuads + 1; }
    float Size() const { return float(mQuads) * mDesc.spacing; } // metres a side
    std::span<const u16> Heights() const { return mHeights; }
    u16 Sample(u32 x, u32 z) const { return mHeights[size_t(z) * Samples() + x]; }
    // Heights and Sample return storage codes. Decode before interpolation or differencing.
    float SampleValue(u32 x, u32 z) const { return gpu::TerrainHeightValue(Sample(x, z), mDesc.heightFocus); }
    float SampleHeight(u32 x, u32 z) const { return mDesc.heightBase + SampleValue(x, z) * mDesc.heightStep; }
    // Sample (x, z)'s position: the float bits the GPU makes its vertex from (TerrainVertices.hlsl), exact.
    float3 SamplePosition(u32 x, u32 z) const;
    float MinHeight() const { return mMinHeight; }
    float MaxHeight() const { return mMaxHeight; }

    // The ground under the world position (x, z), clamped to the heightfield; thread-safe. The height on the finest
    // level's triangles (the surface the clusters show where they are finest, and MakeTerrainMesh's), the normal
    // interpolated between the samples' (smooth: what to stand things upright on), and a point moved onto the ground,
    // `lift` metres above it.
    bool Contains(float x, float z) const;
    float HeightAt(float x, float z) const;
    float3 NormalAt(float x, float z) const;
    float3 Drop(float3 p, float lift = 0.0f) const;

    // The quadtree: levels 0 (the finest) to GetDesc().levels (the root), NodesPerSide(level) nodes a side.
    u32 Levels() const override { return mDesc.levels; }
    float NodeError(u32 level, u32 x, u32 z) const override { return mNodes[level][TerrainNodeIndex(x, z)].error; }
    void NodeSphere(u32 level, u32 x, u32 z, float3& center, float& radius) const override;
    void NodeLod(u32 level, u32 x, u32 z, float3& center, float& radius, float& error) const override
    {
        const NodeRecord& r = mNodes[level][TerrainNodeIndex(x, z)];
        const float side = float(gpu::kTerrainGrid << level) * mDesc.spacing;
        center = float3(mDesc.originX + (float(x) + 0.5f) * side, 0.5f * (r.minY + r.maxY),
                        mDesc.originZ + (float(z) + 0.5f) * side);
        radius = r.radius;
        error = r.error;
    }
    TerrainNodeBounds NodeBounds(u32 level, u32 x, u32 z) const;
    // A node's vertex (i, j) (each in [0, kTerrainGrid]): the sample it is.
    u32 NodeSampleX(const TerrainNode& n, u32 i) const { return (n.x * gpu::kTerrainGrid + i) << n.level; }
    u32 NodeSampleZ(const TerrainNode& n, u32 j) const { return (n.z * gpu::kTerrainGrid + j) << n.level; }

    // Height pages (gpu::kTerrainPage*): mip m holds every 2^m-th sample (copied, not filtered: a vertex shared by
    // nodes of two levels reads the same value from either's page), PagesPerSide(m) pages a side; nodes of level m
    // read mip m, node (x, z) page (x / 16, z / 16) from sample ((x % 16) * 8, (z % 16) * 8) on.
    u32 Mips() const { return mDesc.levels + 1; }
    u32 PagesPerSide(u32 mip) const { return gpu::TerrainPagesPerSide(mQuads, mip); }
    // Page (px, pz) of mip m: kTerrainPageSide rows of kTerrainPagePitch samples from out, its apron clamped to the
    // heightfield (and the samples past a mip smaller than a page).
    void FillPage(u32 mip, u32 px, u32 pz, u16* out) const;
    // The smooth normal at sample (x, z) of mip m: central differences of the samples 2^m apart, clamped to the
    // heightfield (what TerrainVertices.hlsl gives a vertex of level m).
    float3 SampleNormal(u32 mip, u32 x, u32 z) const;

private:
    void ComputeNodes();

    Desc mDesc;
    TerrainLook mLook;
    u32 mQuads = 0;
    std::vector<u16> mHeights;
    std::vector<TerrainLayer> mLayers;
    TerrainCover mCover;
    float mMinHeight = 0.0f;
    float mMaxHeight = 0.0f;
    // Per level, per node (TerrainNodeIndex: a node's four children one after the other, in a cache line): its error,
    // height range and sphere's radius (about the middle of its box), which a cut reads together.
    struct NodeRecord
    {
        float error;
        float minY;
        float maxY;
        float radius;
    };
    std::vector<std::vector<NodeRecord>> mNodes;
};

// The heightfield's quadtree with detail levels below its samples (docs/architecture.md §8.30): levels [0,
// detailLevels) cover kTerrainGrid quads 2^(level + kTerrainFineShift - detailLevels) fine units a side, their vertices
// on the finest level's triangles (TerrainFineValue), and level detailLevels + l is the heightfield's level l. The
// heights alone give the detail levels no error: they are split only where the ground is deformed, with an error of
// the deformation's depth there halved at each finer level, and over the heightfield's levels the deformation's depth
// joins their errors. Spheres hold the deformation's reach (kTerrainDeformMax down, a rim up) and nest: a detail
// level's within its level-0 node's heights, the heightfield's grown by what their detail levels need.
class TerrainDetailField final : public QuadtreeField
{
public:
    // The deformation's record: per cell (gpu::kTerrainDeformCellUnits fine units a side: a node of level 0) the
    // largest depth of its fine units, over a square window of `side` cells from cell (x0, z0), as a pyramid of maxima:
    // level 0 side x side cells in the window's order (cell (x0 + i, z0 + j) at j * side + i), then (side / 2)^2 of
    // their maxima, ..., 1 (side a power of two).
    struct Deformation
    {
        std::span<const float> pyramid; // empty: nothing is deformed
        i32 x0 = 0;
        i32 z0 = 0;
        u32 side = 0;
    };
    // The pyramid's levels from its level 0 (`pyramid`'s first side^2 values, filled): into the rest; or only those
    // over the cells x0 - x1, z0 - z1 of level 0 (inclusive), which changed.
    static void BuildPyramid(std::span<float> pyramid, u32 side);
    static void BuildPyramid(std::span<float> pyramid, u32 side, u32 x0, u32 z0, u32 x1, u32 z1);
    static size_t PyramidSize(u32 side);

    TerrainDetailField(const Terrain& terrain, u32 detailLevels);

    const Terrain& GetTerrain() const { return mTerrain; }
    u32 DetailLevels() const { return mDetail; }
    u32 Levels() const override { return mTerrain.Levels() + mDetail; }
    float NodeError(u32 level, u32 x, u32 z) const override;
    void NodeSphere(u32 level, u32 x, u32 z, float3& center, float& radius) const override;
    void NodeLod(u32 level, u32 x, u32 z, float3& center, float& radius, float& error) const override;
    TerrainNodeBounds NodeBounds(u32 level, u32 x, u32 z) const;
    void SetDeformation(const Deformation& deformation) { mDeformation = deformation; }
    // The largest depth recorded in the cells the node's vertices read (its edges' included).
    float DeformedDepth(u32 level, u32 x, u32 z) const;
    // A node's first vertex (fine units of the heightfield), the fine units between its vertices, and the mip of the
    // height page it reads (the heightfield's level, 0 for the detail levels).
    u32 NodeFineX(const TerrainNode& n) const
    {
        return (n.x * gpu::kTerrainGrid) << (n.level + gpu::kTerrainFineShift - mDetail);
    }
    u32 NodeFineZ(const TerrainNode& n) const
    {
        return (n.z * gpu::kTerrainGrid) << (n.level + gpu::kTerrainFineShift - mDetail);
    }
    u32 NodeStep(u32 level) const { return 1u << (level + gpu::kTerrainFineShift - mDetail); }
    u32 NodeMip(u32 level) const { return level > mDetail ? level - mDetail : 0u; }
    // The heightfield's node of level `heightLevel` (>= detailLevels) holding the node.
    TerrainNode Ancestor(const TerrainNode& n, u32 heightLevel) const
    {
        const u32 up = heightLevel - n.level;
        return {heightLevel - mDetail, n.x >> up, n.z >> up, 0};
    }

private:
    const Terrain& mTerrain;
    u32 mDetail = 0;
    // Per node of the heightfield's levels (TerrainNodeIndex), what its sphere grows by to hold its detail levels' (and
    // its children's).
    std::vector<std::vector<float>> mMargin;
    Deformation mDeformation;
};

// The undeformed vertex at fine unit (fx, fz) of the heightfield (TerrainVertices.hlsl's, without the deformation):
// for tests, which compare the vertices neighbouring nodes share.
float3 TerrainFinePosition(const Terrain& terrain, u32 fx, u32 fz);

// The triangles of template `mask` (gpu::kTerrainStitch* bits: the sides whose outer vertices are every second one):
// uint8 indices of a node's vertices (x + 9 z), three per triangle, counter-clockwise seen from above (cross(p1 - p0,
// p2 - p0) points up), 128 - 4 popcount(mask) triangles. Inside, the quads are split along x = z diagonals; the four
// border strips are triangulated from their outer edge to the inner one, the corners' quads split through the corner.
std::vector<u8> TerrainTemplateTriangles(u32 mask);

// A frame's cut of the quadtree (QuadtreeCut over the Terrain, docs/architecture.md §8.36).
using TerrainCut = QuadtreeCut;

// A plain mesh of the heightfield's samples [x0, x0 + quads] x [z0, z0 + quads] at full resolution, triangulated as the
// finest level is and with the samples' smooth normals: what the clusters must look like where they are finest (the
// validation scene terrain_patch_mesh), with texture coordinates of world x and z / `uvTile`.
Mesh MakeTerrainMesh(const Terrain& terrain, u32 x0, u32 z0, u32 quads, float uvTile = 1.0f);

// The procedural world of the `terrain` test scenes: ridges and valleys of eroded mountains, rolling hills and plains,
// made of layered noise (deterministic: no files, the same on every platform). `levels` 10 at 1 m spacing is 8 x 8 km;
// `window` cuts a smaller square out of that world (its first quad and quads a side; 0: all of it).
struct ProceduralTerrain
{
    u32 levels = 10;
    float spacing = 1.0f;
    u64 seed = 1;
    u32 windowX = 0; // the window's first quad of the whole world's (multiples of 64)
    u32 windowZ = 0;
    u32 windowQuads = 0;    // its size (8 << n; 0: the whole world)
    u32 textureSize = 1024; // of the layers (0: none)
    TerrainLook look;
    TerrainCoast coast; // a sea's coast (docs/architecture.md §8.36; off: the land everywhere)
    bool operator==(const ProceduralTerrain&) const = default;
};
std::shared_ptr<const Terrain> MakeProceduralTerrain(const ProceduralTerrain& desc);

} // namespace air::renderer
