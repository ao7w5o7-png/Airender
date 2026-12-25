// The raster grass (docs/architecture.md §8.31, raytracing.grass): blades, and the small plants that stand among them
// (GrassPlantShared.h), made every frame around the camera by mesh shaders into the rasterized first surface's
// visibility buffer, never stored and never in the TLAS (rays see the ground under them). Grass.Surfaces
// makes what each pixel shows of them again from its ids, once, into a record a pixel (GrassRecord.hlsli): the passes
// after it read that and know nothing of how a blade is made. This header is what those passes need of it; the grass's
// own structures are in GrassFrameShared.h, so that a change of the grass compiles its own shaders only. Shared by C++
// and HLSL.
#ifndef AIR_PT_GRASS_SHARED_H
#define AIR_PT_GRASS_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// A blade's ids in the visibility buffer (RG32_UINT): x = kGrassHitBit | its patch's x (16 bits, wrapping) | its
// segments << 24 | its patch's level << 27; y = its patch's z (16 bits) | the blade in the patch << 16 (9 bits) | the
// triangle in the blade << 25. A plant's: x = kGrassHitBit | kGrassPlantBit | the triangle | the quad of its template
// << 1 (16 bits) | the plant in its cell << 17 (5 bits) | its layer << 22 (4 bits); y = its cell's x and z (16 bits
// each). A scene instance's x (instance + 1) never reaches kGrassHitBit.
AIR_CONST uint kGrassHitBit = 0x80000000u;
AIR_CONST uint kGrassPlantBit = 0x40000000u;

// What the passes after the grass's own need of it (FrameData::grass).
struct GrassData
{
    uint enabled;  // 0: no grass this frame
    float height;  // metres: the mean blade's
    float width;   // metres: the mean blade's at its base
    float contact; // metres from the camera: how far the blades shade each other by a march through the frame
    // The PlantSwayFrame (ByteAddressBuffer) the scene's clustered plants sway by (PlantSway.hlsli); kInvalidIndex:
    // none do.
    uint sway;
    uint swayOffset;
    uint frame; // ByteAddressBuffer: the GrassFrame (GrassFrameShared.h) at frameOffset
    uint frameOffset;
    float3 sward; // the mean albedo of its leaves
    uint pad2;
};

#ifdef __cplusplus
static_assert(sizeof(GrassData) == 48);
} // namespace air::pt::gpu
#endif

#endif
