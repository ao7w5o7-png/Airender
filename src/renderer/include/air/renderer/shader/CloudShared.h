// Clouds as the renderers see them, shared by C++ and HLSL (see HlslCompat.h): a horizontal layer of
// water droplets whose density repeats horizontally (renderer::BuildCloudVolume writes it,
// docs/architecture.md §8.10). CloudLookup.hlsli reads it.
//
// The density is two 8-bit 3D textures sampled with trilinear filtering and wrapping: the base
// (gridX x gridZ x gridY texels over the tile and the layer, plus an empty slice below and above so
// that wrapping in y reads nothing; its slices thicker high up) and a small detail texture repeating
// every detailPeriod metres along each axis. Texture x is world x, texture y is world z, texture z
// is height. The majorants are one float per cell, x fastest, then z, then height (cells of equal
// height). On the GPU a sparse base stores only nonempty bricks. Each has
// one extra texel on its positive faces for trilinear filtering. The page
// table follows the majorants in the same buffer, in x, z, height order.
#ifndef AIR_RENDERER_CLOUD_SHARED_H
#define AIR_RENDERER_CLOUD_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kCloudBrickSide = 8;
AIR_CONST uint kCloudBrickPitch = kCloudBrickSide + 1;
AIR_CONST uint kCloudAtlasSide = 64; // bricks per row and rows per plane

struct CloudData
{
    float bottom;     // y of the cloud base, metres
    float top;        // y of the highest tops
    float extinction; // per metre at density 1
    float albedo;     // single-scattering albedo of the droplets
    float tileSize;   // horizontal period of the base density, metres
    uint gridX;       // base density texels over the tile and the layer
    uint gridY;
    uint gridZ;
    uint cellsX; // majorant cells over the same; each covers whole texels
    uint cellsY;
    uint cellsZ;
    uint enabled;
    float detailPeriod;   // metres
    float detailStrength; // how deep the detail erodes the base density's fringe (0..1)
    uint baseTexture;     // bindless Texture3D<float> (GPU only)
    uint detailTexture;   // bindless Texture3D<float> (GPU only)
    // Phase function: Henyey-Greenstein blended with Draine's (Jendersie and d'Eon 2023).
    float gHg;
    float gDraine;
    float alphaDraine;
    float wDraine;
    uint majorants;  // bindless StructuredBuffer<float> (GPU only)
    float sharpness; // the eroded density times this, clamped to 1: crisp outlines, even interiors
    // The real-time clouds' maps (GPU only; raytracing's CloudMaps.hlsli): the optical depth along the
    // sun from the base up (Texture2D<float> over the tile, wrapping), and what the clouds add to and
    // leave of the sky seen from the camera (Texture2D<float4>, the upper hemisphere).
    uint shadowMap;
    uint skyMap;
    // The wind (Schneider): the clouds drift with it, their detail faster and rising, so that their fringes
    // billow. The velocity is the scene's, metres per second along x and z; the offsets (metres) are
    // how far the base density and the detail have moved, set per frame by the renderer (zero in a
    // still scene).
    float windX;
    float windZ;
    float baseOffsetX;
    float baseOffsetZ;
    float detailOffsetX;
    float detailOffsetY;
    float detailOffsetZ;
    // High cirrus (CloudLookup.hlsli): a sheet of ice crystals at an altitude above the layer, too thin
    // to march through, with a procedural optical depth (vertical: cirrusDepth where it is thickest; 0:
    // no sheet) where its noise exceeds the threshold (set from the fraction of the sky it covers). The
    // wind aloft carries it (offsets in metres).
    float cirrusAltitude;
    float cirrusDepth;
    float cirrusThreshold;
    float cirrusOffsetX;
    float cirrusOffsetZ;
    // The detail's flow (CloudLookup.hlsli CloudDetailFlow): how far it swirls (metres), over what
    // period (seconds), and where in it the clock is (time / period, set per frame by the renderer).
    float flowAmount;
    float flowPeriod;
    float flowPhase;
    // The base's slices in height (CloudLookup.hlsli CloudSlice): sliceHeight metres each up to sliceLinear metres
    // above the base, growing by sliceGrowth metres a metre above that (the towers of congestus are larger bubbles).
    float sliceHeight;
    float sliceLinear;
    float sliceGrowth;
    uint cumulus;        // cumulus and maritime towers use local sky and ground visibility in the march
    float atlasInvDepth; // reciprocal depth in texels, zero for a dense base
};

#ifdef __cplusplus
static_assert(sizeof(CloudData) == 176);
} // namespace air::gpu
#endif

#endif
