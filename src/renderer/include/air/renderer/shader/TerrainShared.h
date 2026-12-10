// Terrain from heightfields on the GPU (docs/architecture.md §8.30), shared by C++ and HLSL: the heightfield's pages,
// the clusters made from them every frame a node enters the cut, and the virtual texture its layers are baked into.
//
// A node of the quadtree (renderer::Terrain) at level l covers kTerrainGrid quads of 2^l samples a side: one cluster
// of kTerrainNodeVertices vertices and up to 128 triangles, a CLAS instantiated from one of kTerrainTemplates cluster
// templates (the sides stitched to a coarser neighbour) over the vertices TerrainVertices.hlsl makes from its height
// page. A hit on the terrain's instance (InstanceData::flags & kInstanceTerrain) is its slot << kClusterTriangleBits |
// its triangle (ClusterHitPrimitive): InstanceData::vertexBuffer is the vertex pool (ByteAddressBuffer of
// TerrainVertex, kTerrainNodeVertices per slot), InstanceData::indexBuffer the info buffer (ByteAddressBuffer:
// TerrainHeader, the templates' triangles, a word per slot).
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

// The info buffer: this header, the templates' triangles (kTerrainTemplateBytes each: three uint8 vertex indices per
// triangle, TerrainTemplateTriangles), then a word per slot (TerrainSlotWord).
AIR_CONST uint kTerrainTemplateOffset = 256u;
AIR_CONST uint kTerrainTemplateBytes = 384u;
AIR_CONST uint kTerrainSlotOffset = 6400u; // kTerrainTemplateOffset + kTerrainTemplates * kTerrainTemplateBytes

// Mip m's pages a side, of a heightfield of `quads` quads a side (mip m: every 2^m-th sample; the level of the nodes
// it serves).
AIR_INLINE uint TerrainPagesPerSide(uint quads, uint mip)
{
    uint q = quads >> mip;
    return q > kTerrainPageQuads ? q / kTerrainPageQuads : 1u;
}

// Sample (x, z) of the heightfield at sample value `value`: the vertex the CPU and the GPU make alike (spacing and
// heightStep are powers of two, origin and heightBase their multiples: every position is exact).
AIR_INLINE float3 TerrainSamplePosition(float originX, float originZ, float spacing, float heightBase, float heightStep,
                                        uint x, uint z, uint value)
{
    return float3(originX + float(x) * spacing, heightBase + float(value) * heightStep, originZ + float(z) * spacing);
}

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
    uint vtNormal; // Texture2DArray<float4> (RGBA8): world normal x and z * 0.5 + 0.5, occlusion, 1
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

// A node whose vertices to make this frame (TerrainVertices.hlsl).
struct TerrainVertexJob
{
    uint slot;
    uint page;   // its height page's slot in the pool
    uint localX; // its first sample in the page (a multiple of kTerrainGrid)
    uint localZ;
    uint sampleX; // its first sample of the heightfield
    uint sampleZ;
    uint step; // samples between its vertices: 2^level
    uint pad;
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
    uint pad0;
    uint pad1;
    float4 layerTiles[2]; // metres per tile of each layer (kTerrainLayers used)
};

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
static_assert(kTerrainSlotOffset == kTerrainTemplateOffset + kTerrainTemplates * kTerrainTemplateBytes);
static_assert(kTerrainTemplateBytes == 128 * 3);
static_assert(kTerrainPageBytes >= kTerrainPageSide * kTerrainPagePitch * 2 && kTerrainPageBytes % 256 == 0);
static_assert(sizeof(TerrainVertexJob) == 32);
static_assert(sizeof(TerrainVertexConstants) == 48);
static_assert(sizeof(TerrainBakeConstants) == 112 && sizeof(TerrainBakeConstants) <= 128);
} // namespace air::gpu
#endif

#endif
