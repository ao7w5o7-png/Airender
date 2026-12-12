// Fog (docs/architecture.md §8.38), shared by C++ and HLSL (see HlslCompat.h): the media of a scene's fog
// (renderer/Fog.h) as the GPU and the CPU reference read them, one FogMedium each in GpuScene::fogTable, positions
// relative to the render origin. FogLookup.hlsli gives their density, free-flight sampling and transmittance.
#ifndef AIR_RENDERER_FOG_SHARED_H
#define AIR_RENDERER_FOG_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kMaxFogMedia = 24; // the layer, local volumes and fluids of a scene
// Where the fog's light is approximated (the froxels, docs/architecture.md §8.38): the sun's higher orders of
// scattering as octaves (the single scattering and 3 more).
AIR_CONST uint kFogOctaves = 4u;

AIR_CONST uint kFogLayer = 0u;     // density * min(1, exp(-(y - center.y) / edge)) everywhere
AIR_CONST uint kFogBox = 1u;       // inside a box, fading in over `edge` metres from its faces
AIR_CONST uint kFogEllipsoid = 2u; // inside an ellipsoid, likewise
AIR_CONST uint kFogGrid = 3u;      // a fluid's densities (0 - 1) over a box, times `density`

struct FogMedium
{
    float3 center;        // the box's centre (the layer: its height in y)
    uint type;            // kFog*
    float3 halfExtent;    // metres along the medium's own axes (the layer: unused)
    float density;        // extinction per metre where the medium is densest, before its noise
    float3 axisX;         // its own x axis in the scene (a turn about y: its y is the scene's)
    float edge;           // metres: the layer's falloff, a box's or an ellipsoid's fade
    float albedo;         // single scattering
    float anisotropy;     // Henyey-Greenstein g
    float noise;          // 0 - 1: the density varies between 1 - noise and 1 + noise times
    float noiseFrequency; // 1 / metres of the noise's patches
    uint texture;         // kFogGrid: bindless Texture3D<float> of its densities (GPU); the CPU's grid index
    uint gridX;           // kFogGrid: its cells
    uint gridY;
    uint gridZ;
    float majorant; // extinction per metre no point of the medium exceeds: density * (1 + noise)
    float pad0;
    float pad1;
    float pad2;
};

#ifdef __cplusplus
static_assert(sizeof(FogMedium) == 96);
} // namespace air::gpu
#endif

#endif
