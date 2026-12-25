// The real-time volumes' shadows as the frame's data names them (docs/architecture.md §8.13), shared by C++ and HLSL.
#ifndef AIR_VOLUME_SHADOWS_SHARED_H
#define AIR_VOLUME_SHADOWS_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// How the trace kernel and the march read the volumes' shadows.
struct VolumeShadowsData
{
    uint maps;        // StructuredBuffer<MomentShadowMap>
    uint b0;          // Texture2DArray<float>, a slice per map
    uint moments;     // Texture2DArray<float4>
    uint sunMap;      // the sun's entry in maps; kInvalidIndex: none
    uint groupMaps;   // StructuredBuffer<uint>: per light group its map, kInvalidIndex: none (no shadow)
    uint lightGroups; // StructuredBuffer<LightGroup>
    uint mapCount;
    uint occluders; // Texture2DArray<float>: the depth of each texel ray's first opaque hit
};

#ifdef __cplusplus
} // namespace air::pt::gpu
#endif

#endif
