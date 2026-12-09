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
#include "air/renderer/Scene.h"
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
    Count,
};

// The layers' procedural textures (TerrainLayers.cpp): grass, soil, rock, scree, snow, `size` texels a side, tiling
// seamlessly. Deterministic.
std::vector<TerrainLayer> MakeTerrainLayers(u32 size, u64 seed);

// A node of the quadtree, and in a cut the sides it stitches to coarser neighbours (gpu::kTerrainStitch*).
struct TerrainNode
{
    u32 level = 0;
    u32 x = 0;
    u32 z = 0;
    u32 mask = 0;
    u64 Key() const { return u64(level) | u64(x) << 8 | u64(z) << 36; }
};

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
    bool operator==(const TerrainLook&) const = default;
};

class Terrain
{
public:
    struct Desc
    {
        u32 levels = 10;      // the root's level: (kTerrainGrid << levels) quads a side
        float spacing = 1.0f; // metres between samples: a power of two
        float originX = 0.0f; // where sample (0, 0) is
        float originZ = 0.0f;
        float heightBase = 0.0f;         // the height of sample value 0 (a multiple of heightStep)
        float heightStep = 1.0f / 32.0f; // metres per sample value: a power of two
    };

    // `heights`: Samples() rows of Samples() values, x fastest. Computes the quadtree's errors and bounds (in parallel,
    // on TaskSystem::Current()).
    Terrain(const Desc& desc, std::vector<u16> heights, std::vector<TerrainLayer> layers = {}, TerrainLook look = {});

    const Desc& GetDesc() const { return mDesc; }
    const TerrainLook& Look() const { return mLook; }
    const std::vector<TerrainLayer>& Layers() const { return mLayers; }
    u32 Quads() const { return mQuads; } // a side
    u32 Samples() const { return mQuads + 1; }
    float Size() const { return float(mQuads) * mDesc.spacing; } // metres a side
    std::span<const u16> Heights() const { return mHeights; }
    u16 Sample(u32 x, u32 z) const { return mHeights[size_t(z) * Samples() + x]; }
    float SampleHeight(u32 x, u32 z) const { return mDesc.heightBase + float(Sample(x, z)) * mDesc.heightStep; }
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
    u32 Levels() const { return mDesc.levels; }
    u32 NodesPerSide(u32 level) const { return 1u << (mDesc.levels - level); }
    float NodeError(u32 level, u32 x, u32 z) const { return mErrors[level][size_t(z) * NodesPerSide(level) + x]; }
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
    float mMinHeight = 0.0f;
    float mMaxHeight = 0.0f;
    // Per level, per node (x fastest): error, height range, the sphere's centre height and radius.
    std::vector<std::vector<float>> mErrors;
    std::vector<std::vector<float>> mMinY;
    std::vector<std::vector<float>> mMaxY;
    std::vector<std::vector<float>> mRadius;
};

// The triangles of template `mask` (gpu::kTerrainStitch* bits: the sides whose outer vertices are every second one):
// uint8 indices of a node's vertices (x + 9 z), three per triangle, counter-clockwise seen from above (cross(p1 - p0,
// p2 - p0) points up), 128 - 4 popcount(mask) triangles. Inside, the quads are split along x = z diagonals; the four
// border strips are triangulated from their outer edge to the inner one, the corners' quads split through the corner.
std::vector<u8> TerrainTemplateTriangles(u32 mask);

// A frame's cut of the quadtree.
class TerrainCut
{
public:
    // Asked before a node is split: whether its four children may be in the cut (their heights resident, room for their
    // clusters this frame). `forced`: the restriction splits it whatever the answer (the caller makes room anyway).
    using RefineFn = std::function<bool(const TerrainNode& node, bool forced)>;

    // The coarsest nodes fine enough for `view` (ClusterFineEnough of their bounds and error) that `refine` let be
    // split down to, then split further until no two neighbours differ by more than a level, with their stitch masks.
    void Select(const Terrain& terrain, const gpu::ClusterTraversalConstants& view, const RefineFn& refine);
    const std::vector<TerrainNode>& Nodes() const { return mNodes; }
    u32 Visited() const { return mVisited; } // nodes tested
    u32 Forced() const { return mForced; }   // splits the restriction added
    // Whether the cut before this one split the node (its children, or their descendants, were in that cut): during
    // Select, which of a node's children without clusters of their own were split anyway, not new to the cut.
    bool WasSplit(u32 level, u32 x, u32 z) const;

private:
    bool IsSplit(u32 level, u32 x, u32 z) const;
    void Split(const Terrain& terrain, TerrainNode node, const RefineFn& refine);

    std::vector<std::vector<u64>> mSplit;    // per level, a bit per node
    std::vector<std::vector<u64>> mWasSplit; // the cut before's
    std::vector<TerrainNode> mNodes;
    std::vector<TerrainNode> mStack;
    std::vector<TerrainNode> mWork;
    u32 mVisited = 0;
    u32 mForced = 0;
};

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
    bool operator==(const ProceduralTerrain&) const = default;
};
std::shared_ptr<const Terrain> MakeProceduralTerrain(const ProceduralTerrain& desc);

} // namespace air::renderer
