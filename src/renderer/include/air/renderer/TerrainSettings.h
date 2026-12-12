#pragma once

// How the GPU side of a scene's terrain (Terrain.h, docs/architecture.md §8.30) streams and what it reports: apart from
// Terrain.h so that Scene.h can take them without the heightfield's declarations.

#include "air/core/Types.h"

namespace air::renderer
{

// What the GPU side does with a scene's terrain (TerrainScene).
struct TerrainSettings
{
    u32 maxNodes = 32768;        // clusters resident at once (slots: vertices and CLAS)
    u32 newNodesPerFrame = 4096; // clusters made per frame at most (more wait for the next frames)
    u32 pagesPerFrame = 1024;    // height pages uploaded per frame at most
    u64 pagePoolBytes = 256ull << 20;
    u32 vtResolution = 1024;       // the virtual texture's texels per level a side
    u32 vtLevels = 13;             // its levels (at most gpu::kTerrainMaxVtLevels)
    float vtTexel = 1.0f / 256.0f; // level 0's texel, metres
    u32 bakeTilesPerFrame = 24576; // 8 x 8 texel tiles baked per frame at most (all of them in the first)
    // Bodies press the ground (the dynamics' walker and balls: snow, soil, sand; docs/architecture.md §8.30): a map of
    // fine units (a 32nd of the sample spacing) deformationResolution a side around the camera, and detailLevels levels
    // of the quadtree below the samples where it is deformed (at most gpu::kTerrainMaxDetailLevels, and 15 levels in
    // all). Off, or without a virtual texture: neither.
    bool deformation = true;
    u32 deformationResolution = 2048; // 64 m at 1 m spacing
    u32 detailLevels = 5;
    bool operator==(const TerrainSettings&) const = default;
};

struct TerrainStats
{
    u32 nodes = 0;         // in the cut
    u32 levels[16] = {};   // of them per level
    u32 madeThisFrame = 0; // clusters whose vertices were made and CLAS instantiated (each in a slot of its own)
    u32 restitched = 0;    // of them, nodes that stayed but met other coarser neighbours (another template)
    u32 leftThisFrame = 0; // slots their nodes left (gone from the cut, or restitched): they rest
    u32 restingSlots = 0;  // slots resting before another node takes them (TerrainScene.h)
    u32 visited = 0;       // nodes tested
    u32 forced = 0;        // splits the restriction added
    bool built = false;    // the cluster BLAS was built this frame
    u32 residentPages = 0; // height pages in the pool
    u32 pageCapacity = 0;
    u32 pagesUploaded = 0; // this frame
    u32 pagesWanted = 0;   // needed and not resident (wait for the next frames)
    u32 pagesEvicted = 0;  // this frame, to make room
    u64 pagePoolBytes = 0;
    u64 vertexPoolBytes = 0;
    u64 clasPoolBytes = 0;
    u64 blasBytes = 0;
    u64 vtBytes = 0;
    u64 deformationBytes = 0; // the map and its cells
    u32 bakedTiles = 0;       // virtual texture tiles baked this frame
    u32 pendingTiles = 0;     // and still to bake
    float lodScale = 1.0f;    // the memory-driven scale this frame used (the clustered meshes', or the terrain's own)
    float slotFill = 0.0f;    // share of the slots the cut takes
    float neededFill = 0.0f;  // share of its fullest pool (slots, pages) the cut needed: what the scale follows
    u64 triangles = 0;        // in the cut
    // The deformation: its detail levels, the cut's nodes below the samples, the tiles pressed and cleared this frame,
    // the nodes made again in place over them, the cells (quads) of its window deformed as of the last readback.
    u32 detailLevels = 0;
    u32 detailNodes = 0;
    u32 deformTiles = 0;
    u32 clearedTiles = 0;
    u32 remade = 0;
    u32 deformedCells = 0;
    float deepest = 0.0f; // metres, as of the last readback
    double cpuMs = 0.0;   // the frame's selection and bookkeeping on the CPU
};

} // namespace air::renderer
