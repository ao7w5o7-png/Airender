// Terrain from heightfields on the GPU (docs/architecture.md §8.30), shared by C++ and HLSL: the heightfield's pages,
// the clusters made from them every frame a node enters the cut, and the virtual texture its layers are baked into.
//
// A node of the quadtree (renderer::Terrain) at level l covers kTerrainGrid quads of 2^l samples a side: one cluster
// of kTerrainNodeVertices vertices and up to 128 triangles, a CLAS instantiated from one of kTerrainTemplates cluster
// templates (the sides stitched to a coarser neighbour) over the vertices TerrainVertices.hlsl makes from its height
// page. A hit on the terrain's instance (InstanceData::flags & kInstanceTerrain) is its slot << kClusterTriangleBits |
// its triangle (ClusterHitPrimitive): InstanceData::vertexBuffer is the vertex pool (ByteAddressBuffer of
// TerrainVertex, kTerrainNodeVertices per slot), InstanceData::indexBuffer the info buffer (ByteAddressBuffer:
// TerrainHeader, TerrainDeformHeader, the templates' triangles, a word per slot).
//
// Detail levels and deformation (docs/architecture.md §8.30): below the heightfield's samples the quadtree has
// detailLevels more levels (the finest kTerrainFineShift - detailLevels fine units apart, a fine unit a 32nd of a
// sample spacing), whose vertices lie on the finest level's triangles; every vertex, at any level, sinks by the
// deformation map's value at its place (bodies pressing into snow and mud, TerrainDeform.hlsl), which a window of
// fine units around the camera holds (zero outside it).
#ifndef AIR_RENDERER_TERRAIN_SHARED_H
#define AIR_RENDERER_TERRAIN_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
#include <cstddef>

namespace air::gpu
{
using namespace air::hlsl;
#endif

// InstanceData::flags of the terrain's instance (besides kInstanceClustered, kInstanceMoving, kInstanceHidden).
AIR_CONST uint kInstanceTerrain = 8u;

AIR_CONST uint kTerrainGrid = 8u;          // quads of a node's cluster a side
AIR_CONST uint kTerrainNodeVertices = 81u; // (kTerrainGrid + 1)^2, x + 9 z
AIR_CONST uint kTerrainTemplates = 16u;    // one per set of stitched sides
// The sides of a node whose outer vertices are every second one, to meet a coarser neighbour's (template bits).
AIR_CONST uint kTerrainStitchWest = 1u;  // -x
AIR_CONST uint kTerrainStitchEast = 2u;  // +x
AIR_CONST uint kTerrainStitchSouth = 4u; // -z
AIR_CONST uint kTerrainStitchNorth = 8u; // +z

// A height page: kTerrainPageQuads quads of one mip a side (16 nodes of that level: mip m holds every 2^m-th sample),
// with an apron of a sample around them for normals, as uint16 sample values in rows of kTerrainPagePitch (sample
// (x, z) of the page, x and z in [-1, kTerrainPageQuads + 1], at (z + 1) * kTerrainPagePitch + x + 1), clamped to the
// heightfield at its edges.
AIR_CONST uint kTerrainPageQuads = 128u;
AIR_CONST uint kTerrainPageSide = 131u;
AIR_CONST uint kTerrainPagePitch = 132u;
AIR_CONST uint kTerrainPageBytes = 34816u; // 131 rows of 132 samples, padded to 256
AIR_CONST uint kTerrainNoPage = 0xFFFFFFFFu;
AIR_CONST uint kTerrainMaxMips = 16u;
AIR_CONST uint kTerrainMaxVtLevels = 16u;

// A vertex of the pool: world position (the CLAS's) and normal (octahedral, two snorm16: x in the low half), from the
// heights of the node's level.
struct TerrainVertex
{
    float3 position;
    uint normal;
};

// The info buffer: this header, the deformation's (TerrainDeformHeader), the templates' triangles
// (kTerrainTemplateBytes each: three uint8 vertex indices per triangle, TerrainTemplateTriangles), then a word per slot
// (TerrainSlotWord).
AIR_CONST uint kTerrainDeformOffset = 256u;
AIR_CONST uint kTerrainTemplateOffset = 320u;
AIR_CONST uint kTerrainTemplateBytes = 384u;
AIR_CONST uint kTerrainSlotOffset = 6464u; // kTerrainTemplateOffset + kTerrainTemplates * kTerrainTemplateBytes

// Fine units: a sample spacing's 2^kTerrainFineShift-th part, the deformation map's texel and the detail levels' grid.
AIR_CONST uint kTerrainFineShift = 5u;
AIR_CONST uint kTerrainMaxDetailLevels = 5u;
// The deepest any ground gives way (metres): the virtual texture's fourth normal channel holds a texel's depth over
// this (TerrainBake.hlsl: snow, then soil, sand, grass; rock and scree none).
AIR_CONST float kTerrainDeformMax = 0.2f;

// The deformation map (TerrainDeform.hlsl writes it, the vertices and TerrainSample.hlsli read it): Texture2D<float>,
// metres the ground lies below the heightfield (negative: raised, a rim pushed up), resolution x resolution fine units
// wrapping (fine unit (u, v) of the heightfield, counted from its origin, at (u, v) mod resolution), the window
// [windowX, windowX + resolution) x [windowZ, ...) of them held, zero outside it.
AIR_CONST uint kTerrainDeformOn = 1u;
struct TerrainDeformHeader
{
    uint map; // Texture2D<float>
    int windowX;
    int windowZ;
    uint resolution;
    float texel; // metres: spacing / 2^kTerrainFineShift
    uint detailLevels;
    uint flags; // kTerrainDeformOn
    uint pad;
};

// The deformation at fine unit (u, v) of the heightfield: inside the window, else zero.
AIR_INLINE bool TerrainDeformHolds(TerrainDeformHeader d, int u, int v)
{
    return (d.flags & kTerrainDeformOn) != 0u && u >= d.windowX && v >= d.windowZ &&
           u < d.windowX + int(d.resolution) && v < d.windowZ + int(d.resolution);
}

// A point within quad (qx, qz): its height (in sample values) on the finest level's triangles, whose vertices are the
// quad's corners v00 (qx, qz), v10, v01 and v11 (Terrain::HeightAt's split: along x = z, but through the node's corner
// in its corner quads at (7, 0) and (0, 7)); exactly v00 at (0, 0), and along an edge only its two corners count, so
// that a point on an edge has one value from either quad.
AIR_INLINE float TerrainFineValue(float v00, float v10, float v01, float v11, float fx, float fz, uint qx, uint qz)
{
    uint lx = qx % kTerrainGrid;
    uint lz = qz % kTerrainGrid;
    if ((lx == kTerrainGrid - 1u && lz == 0u) || (lx == 0u && lz == kTerrainGrid - 1u))
    {
        return fx + fz <= 1.0f ? v00 + fx * (v10 - v00) + fz * (v01 - v00)
                               : v11 + (1.0f - fx) * (v01 - v11) + (1.0f - fz) * (v10 - v11);
    }
    return fx >= fz ? v00 + fx * (v10 - v00) + fz * (v11 - v10) : v00 + fx * (v11 - v01) + fz * (v01 - v00);
}

// Mip m's pages a side, of a heightfield of `quads` quads a side (mip m: every 2^m-th sample; the level of the nodes
// it serves).
AIR_INLINE uint TerrainPagesPerSide(uint quads, uint mip)
{
    uint q = quads >> mip;
    return q > kTerrainPageQuads ? q / kTerrainPageQuads : 1u;
}

// Sample (x, z) of a linear heightfield at sample value `value`: the vertex the CPU and the GPU make alike (spacing and
// heightStep are powers of two, origin and heightBase their multiples: every position is exact).
AIR_INLINE float3 TerrainSamplePosition(float originX, float originZ, float spacing, float heightBase, float heightStep,
                                        uint x, uint z, uint value)
{
    return float3(originX + float(x) * spacing, heightBase + float(value) * heightStep, originZ + float(z) * spacing);
}

// A finer vertical interval in a 16-bit heightfield. In units of heightStep, 64 intervals
// use 32 codes each. Recover the 1984 extra codes by doubling the step in the top 3968
// intervals. The endpoints, all other samples and the size of each page are unchanged.
AIR_CONST uint kTerrainFineRange = 64u;
AIR_CONST uint kTerrainFineScale = 32u;
AIR_CONST uint kTerrainExtraCodes = kTerrainFineRange * (kTerrainFineScale - 1u);
AIR_CONST uint kTerrainCoarseStart = 65535u - 2u * kTerrainExtraCodes;

AIR_INLINE float TerrainHeightValue(uint code, uint focus)
{
    if (focus == 0u || code < focus)
        return float(code);
    uint start = focus - 1u;
    if (code < start + kTerrainFineRange * kTerrainFineScale)
        return float(start) + float(code - start) / float(kTerrainFineScale);
    uint value = code - kTerrainExtraCodes;
    return float(value + (value > kTerrainCoarseStart ? value - kTerrainCoarseStart : 0u));
}

// The eight-argument TerrainSamplePosition above is for linear uint samples only.
// Pass the raw code and the field's focus here to retain fractional steps on a procedural coast.
AIR_INLINE float3 TerrainSamplePosition(float originX, float originZ, float spacing, float heightBase, float heightStep,
                                        uint x, uint z, uint code, uint focus)
{
    return float3(originX + float(x) * spacing, heightBase + TerrainHeightValue(code, focus) * heightStep,
                  originZ + float(z) * spacing);
}

#ifdef __cplusplus
inline float TerrainHeightCode(float value, uint focus)
{
    if (focus == 0u || value <= float(focus - 1u))
        return value;
    float start = float(focus - 1u);
    if (value < start + float(kTerrainFineRange))
        return start + (value - start) * float(kTerrainFineScale);
    return value + float(kTerrainExtraCodes) - 0.5f * max(0.0f, value - float(kTerrainCoarseStart));
}
#else
// The first row's padding halfword holds the focus for the entire page, including its apron.
float TerrainPageValue(ByteAddressBuffer pages, uint page, int x, int z)
{
    uint base = page * kTerrainPageBytes;
    uint focus = pages.Load(base + (kTerrainPagePitch - 2u) * 2u) >> 16u;
    uint at = base + uint((z + 1) * int(kTerrainPagePitch) + x + 1) * 2u;
    uint code = (pages.Load(at & ~3u) >> ((at & 2u) * 8u)) & 0xFFFFu;
    return TerrainHeightValue(code, focus);
}
#endif

// A slot's word: its template (stitch bits), its node's level and, as a half float, how far the surface may lie from
// where it was before the node entered the cut (its error and its parent's: a split, a merge or another template moves
// it no more; the virtual shadow maps' pages under it become dirty by that much).
AIR_INLINE uint TerrainSlotWord(uint mask, uint level, uint changeHalf)
{
    return mask | (level << 4u) | (changeHalf << 16u);
}
AIR_INLINE uint TerrainSlotMask(uint word)
{
    return word & 15u;
}
AIR_INLINE uint TerrainSlotLevel(uint word)
{
    return (word >> 4u) & 15u;
}

// The virtual texture (TerrainBake.hlsl bakes it, TerrainSample.hlsli reads it): a clipmap of vtLevels levels around
// the camera, level k's texels 2^k vtTexel metres wide, vtResolution a side, wrapping (texel (u, v) of the world,
// counted from the heightfield's origin, is at (u, v) mod vtResolution). A level's window is the vtResolution texels a
// side from its first texel (vtWindow[2k], vtWindow[2k + 1]; kTerrainNoWindow before its first bake): the camera moves
// it and the bake fills what it uncovers, so a level holds its whole window always.
AIR_CONST int kTerrainNoWindow = -2147483647 - 1;

struct TerrainHeader
{
    uint vtColor;  // Texture2DArray<float4> (RGBA8): sqrt(albedo), roughness
    uint vtNormal; // Texture2DArray<float4> (RGBA8): world normal x and z * 0.5 + 0.5, the grass layer's share, how
                   // deep the ground gives under a foot over kTerrainDeformMax
    uint vtLevels;
    uint vtResolution;
    float vtTexel;
    float originX; // the heightfield's sample (0, 0), also the texels' origin
    float originZ;
    float spacing;
    // The surfaces' material where the virtual texture is not read (TerrainSample.hlsli): albedo and roughness.
    float4 plainMaterial;
    // How the page table (StructuredBuffer<uint>, the slot of every page or kTerrainNoPage) is laid out: mip m's pages
    // from pageBase[m], pagesPerSide(m) a side (TerrainPagesPerSide); the heightfield's mips and quads a side.
    uint mips;
    uint quads;
    uint flags;        // kTerrainPlainMaterial
    uint boundsOffset; // in the info buffer: a float4 per slot, its node's sphere (centre, radius), for culling
    int vtWindow[2 * kTerrainMaxVtLevels];
    uint pageBase[kTerrainMaxMips];
};
AIR_CONST uint kTerrainPlainMaterial = 1u; // shade with plainMaterial and the vertices' normals: no virtual texture
AIR_CONST uint kTerrainBoundsField = 60u;  // TerrainHeader::boundsOffset's byte, for shaders that read it alone
AIR_CONST uint kTerrainOriginField = 20u;  // TerrainHeader::originX's (then originZ)

// A node whose vertices to make this frame (TerrainVertices.hlsl): one entering the cut, or one the deformation
// changed under.
struct TerrainVertexJob
{
    uint slot;
    uint page;  // its height page's slot in the pool (of mip `mip`)
    uint pageX; // the page's first sample in its mip
    uint pageZ;
    uint fineX; // its first vertex, in fine units of the heightfield
    uint fineZ;
    uint step; // fine units between its vertices
    uint mip;  // its page's: max(level - detailLevels, 0)
};

struct TerrainVertexConstants
{
    uint jobs; // ByteAddressBuffer (upload memory) of TerrainVertexJob from byte jobOffset
    uint jobOffset;
    uint jobCount;
    uint pages;    // ByteAddressBuffer: the page pool
    uint vertices; // RWByteAddressBuffer: the vertex pool
    uint quads;    // of the heightfield, a side
    float originX;
    float originZ;
    float spacing;
    float heightBase;
    float heightStep;
    uint pad;
    TerrainDeformHeader deform;
};

// The deformation's passes (TerrainDeform.hlsl): tiles of kTerrainBakeTile x kTerrainBakeTile fine units, a group each
// (a word: the tile's first fine unit / 8 in the window's wrapped map, x | z << 16), cleared where the window uncovers
// them, or pressed by the bodies within the regions the CPU named.
AIR_CONST uint kTerrainDeformClear = 0u;
AIR_CONST uint kTerrainDeformStamp = 1u;
AIR_CONST uint kTerrainDeformCellUnits = 8u; // fine units a side of a cell (a tile, a node of level 0): the CPU's
                                             // record of the depths

struct TerrainDeformConstants
{
    uint tiles; // ByteAddressBuffer (upload memory) of tile words from byte tileOffset
    uint tileOffset;
    uint tileCount;
    uint mode;      // kTerrainDeformClear, kTerrainDeformStamp
    uint map;       // RWTexture2D<float>
    uint cells;     // RWByteAddressBuffer: per cell (resolution / kTerrainDeformCellUnits a side, wrapping) the largest
                    // |depth| of its fine units, as uint (asuint of a non-negative float)
    uint info;      // ByteAddressBuffer: the info buffer (the virtual texture: how deep the ground gives)
    uint colliders; // StructuredBuffer<Collider> (DynamicsShared.h): the walker's feet first
    uint balls;     // StructuredBuffer<BallState>
    uint ballCount;
    int windowX;
    int windowZ;
    uint resolution;
    float texel;
    float originX; // the heightfield's (its fine unit (0, 0))
    float originZ;
    float3 shift; // the bodies' coordinates (relative to the render origin) to the terrain's: + shift
    uint walkerFeet;
    uint pages;     // ByteAddressBuffer: the page pool (the heights under the bodies: they press only the terrain)
    uint pageTable; // StructuredBuffer<uint>
    float heightBase;
    float heightStep;
};

// The virtual texture's bake (TerrainBake.hlsl): tiles of 8 x 8 texels, one group each, as two words: the tile, and
// the slot of the height page it reads | that page's mip << 24.
AIR_CONST uint kTerrainBakeTile = 8u;
// A tile: level | (its first texel's x in the level's wrapped texture / 8) << 4 | (z / 8) << 18.
AIR_INLINE uint TerrainBakeTile(uint level, uint x, uint z)
{
    return level | (x << 4u) | (z << 18u);
}

// The layers' blend: per layer of TerrainLayerKind (Terrain.h), how it tiles and how its colour varies.
AIR_CONST uint kTerrainLayers = 6u;

struct TerrainBakeConstants
{
    uint tiles; // ByteAddressBuffer (upload memory) of tile words from byte tileOffset
    uint tileOffset;
    uint tileCount;
    uint info;      // ByteAddressBuffer: the info buffer (TerrainHeader)
    uint pages;     // ByteAddressBuffer: the page pool
    uint pageTable; // StructuredBuffer<uint>
    uint vtColor;   // RWTexture2DArray<float4>
    uint vtNormal;
    uint layerColor;   // Texture2DArray<float4>: the layers' colour (sRGB), kTerrainLayers slices with mips
    uint layerSurface; // Texture2DArray<float4>: normal xy, height, occlusion
    float heightBase;
    float heightStep;
    float snowLine; // metres: where snow starts to lie
    float treeLine; // metres: where grass gives way to scree
    uint seed;
    uint layerSize; // the layers' texels a side at mip 0
    // A sea's coast (TerrainLook): sand below the shore line, wet near the sea's level (-1e9: none).
    float shoreLine;
    float seaLevel;
    float mud;            // TerrainLook::mud
    uint cover;           // Texture2D<float4> with mips: the cover's shares (TerrainCover; kTerrainNoCover: none)
    float4 layerTiles[2]; // metres per tile of each layer (kTerrainLayers used)
    float coverOriginX;   // the cover map's corner (metres) and 1 / its extent
    float coverOriginZ;
    float coverScale;
    uint coverColor; // Texture2D<float4> with mips: the cover's colour (kTerrainNoCover: none)
};
AIR_CONST uint kTerrainNoCover = 0xFFFFFFFFu;

// A normal in two snorm16 (x in the low half, then z): its octahedral projection about +y, where terrain normals
// gather.
AIR_INLINE uint TerrainEncodeNormal(float3 n)
{
    float3 a = abs(n);
    float s = a.x + a.y + a.z;
    float2 p = float2(n.x, n.z) / s;
    if (n.y < 0.0f)
    {
        float2 f = float2(1.0f - abs(p.y), 1.0f - abs(p.x));
        p = float2(p.x >= 0.0f ? f.x : -f.x, p.y >= 0.0f ? f.y : -f.y);
    }
    int x = int(floor(clamp(p.x, -1.0f, 1.0f) * 32767.0f + 0.5f));
    int y = int(floor(clamp(p.y, -1.0f, 1.0f) * 32767.0f + 0.5f));
    return (uint(x) & 0xFFFFu) | (uint(y) << 16u);
}

AIR_INLINE float3 TerrainDecodeNormal(uint encoded)
{
    float x = max(float(int(encoded << 16u) >> 16) / 32767.0f, -1.0f);
    float z = max(float(int(encoded) >> 16) / 32767.0f, -1.0f);
    float3 n = float3(x, 1.0f - abs(x) - abs(z), z);
    float t = max(-n.y, 0.0f);
    n.x += n.x >= 0.0f ? -t : t;
    n.z += n.z >= 0.0f ? -t : t;
    return normalize(n);
}

#ifdef __cplusplus
static_assert(sizeof(TerrainVertex) == 16);
static_assert(sizeof(TerrainHeader) == 256 && sizeof(TerrainHeader) <= kTerrainTemplateOffset);
static_assert(offsetof(TerrainHeader, boundsOffset) == kTerrainBoundsField);
static_assert(offsetof(TerrainHeader, originX) == kTerrainOriginField && offsetof(TerrainHeader, originZ) == 24);
static_assert(kTerrainSlotOffset == kTerrainTemplateOffset + kTerrainTemplates * kTerrainTemplateBytes);
static_assert(kTerrainTemplateBytes == 128 * 3);
static_assert(kTerrainPageBytes >= kTerrainPageSide * kTerrainPagePitch * 2 && kTerrainPageBytes % 256 == 0);
static_assert(sizeof(TerrainVertexJob) == 32);
static_assert(sizeof(TerrainDeformHeader) == 32);
static_assert(kTerrainDeformOffset + sizeof(TerrainDeformHeader) <= kTerrainTemplateOffset);
static_assert(sizeof(TerrainVertexConstants) == 80 && sizeof(TerrainVertexConstants) <= 128);
static_assert(sizeof(TerrainDeformConstants) == 96 && sizeof(TerrainDeformConstants) <= 128);
static_assert(kTerrainMaxDetailLevels <= kTerrainFineShift);
static_assert(sizeof(TerrainBakeConstants) == 128);
} // namespace air::gpu
#endif

#endif
