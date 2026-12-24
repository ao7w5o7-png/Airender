// The plants that stand in the raster grass (renderer::GroundPlant, docs/architecture.md §8.31): culms with their seed
// heads, flowers, herbs and small shrubs. A kind is a layer: cells around the camera, each with places a hash decides
// on. What stands there is one of the layer's templates (GrassPlants.cpp makes them), a list of quads: leaves, petals,
// lengths of stem. Their order makes any first part of the list a thinner picture of the whole plant, so the distance
// only cuts the list short and widens the leaves that stay. Shared by C++ and HLSL.
#ifndef AIR_PT_GRASS_PLANT_SHARED_H
#define AIR_PT_GRASS_PLANT_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kGrassMaxPlantLayers = 16u;
AIR_CONST uint kGrassMaxCellPlants = 32u;    // places in a cell
AIR_CONST uint kGrassGroupQuads = 63u;       // a mesh shader group's
AIR_CONST uint kGrassMaxPlantQuads = 65535u; // of a template
AIR_CONST uint kGrassLeastQuads = 14u;       // of a template drawn from afar, besides those that hold it up
AIR_CONST uint kGrassLeastShrubQuads = 48u;  // of a shrub's: it stands alone, and as far as it shows

struct GrassPlantLayer
{
    float cell;   // metres on a cell's side (a power of two)
    uint places;  // in a cell
    float share;  // of the places taken where the layer's patches are densest
    float radius; // metres from the camera: none beyond (GrassPlantRadius: how far on a flat look)
    uint firstTemplate;
    uint templates;
    uint firstCell;     // of all layers' windows, this one's first
    uint side;          // cells along a side of its window
    float fullDistance; // metres: every plant, with all its quads, within
    float thinning;     // beyond: the plants' share falls by this power of the distance (0: all stay)
    float simplifying;  // and their quads' by this one
    float leastQuads;   // of a template, at least
    float patchSize;    // metres its patches are across (a power of two)
    float patchShare;   // of the ground they cover
    float minScale;     // of a template
    float maxScale;
    float sway;       // metres its top gives per metre of height per m/s of wind
    float flutter;    // how far its leaves shake
    float tintSpread; // how far its plants differ in colour
    uint flags;       // kGrassPlant*
    float3 headColor; // the mean albedo of what of its plants stands above the sward; of shrubs, of all of them
    float headArea;   // its area, square metres a plant (one side of it)
};

// GrassPlantLayer::flags.
AIR_CONST uint kGrassPlantShades = 1u; // it keeps the sun's light from the ground and the sward behind it
AIR_CONST uint kGrassPlantLee = 2u;    // its template's +x hangs down the wind: heads nod to one side

struct GrassPlantTemplate
{
    uint firstQuad;
    uint quads;
    float height;      // metres at scale 1
    float reach;       // metres from its axis its leaves come
    float crownMiddle; // its crown as an ellipsoid about its axis: its middle's height, half its height, its radius
    float crownHalf;
    float crownRadius;
    float opacity; // per metre of crown the sun's light goes through
};

// Corners from its base point b: a stem's and a strip's b -+ side, b + axis -+ side * taper (a stem is round: its side
// turns to the camera); a leaf's b, b + axis * widest -+ side, b + axis (two triangles either side of its rib).
struct GrassPlantQuad
{
    uint base0;  // x, y: half floats, metres
    uint base1;  // z, the axis's x
    uint axis;   // y, z
    uint side0;  // the side's x, y
    uint side1;  // z; 8 bits: where a leaf is widest, or a stem's taper; 8 bits: kGrassQuad*
    uint color;  // albedo (square roots, 8 bits each), what light passes through
    uint normal; // what it stands on faces (octahedral, 8 + 8 bits), how open its place is to the sky, its phase
    uint leaf;   // a strip of a broad leaf (0: none): kGrassLeaf*
};

AIR_CONST uint kGrassQuadStem = 1u;
AIR_CONST uint kGrassQuadPetal = 2u; // its normal is its flower's, not its own
AIR_CONST uint kGrassQuadStrip = 4u;

// GrassPlantQuad::leaf: where on its leaf (0: the stalk, 255: the tip) the strip's base and its end lie, 8 bits each;
// how far the leaf bends over along the strip (8 bits, 128: not at all), in kGrassLeafBend radians; and what tells the
// leaf from others, 1 - 255.
AIR_CONST float kGrassLeafBend = 1.0f;

#ifdef __cplusplus
static_assert(sizeof(GrassPlantLayer) == 96);
static_assert(sizeof(GrassPlantTemplate) == 32);
static_assert(sizeof(GrassPlantQuad) == 32);
} // namespace air::pt::gpu
#endif

#endif
