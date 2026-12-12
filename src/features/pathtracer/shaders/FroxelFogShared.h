// The fog in real time (FroxelFog, docs/architecture.md §8.38), shared by C++ and HLSL (see HlslCompat.h): the media of
// GpuScene::fogTable lit in froxels, cells of `tile` x `tile` pixels of the render size and of slices in depth that
// grow with it, from the camera to `farDepth` (beyond it the layer alone, in closed form). Their passes:
//   PathTracer.FogTileDepth  the farthest surface of each froxel column (froxels behind it are not lit)
//   PathTracer.FogInject     each froxel's density and the light it scatters towards the camera: the sun's through its
//                            traced visibility (god rays), the sky's through its traced openness, the light groups'
//                            through a shadow ray, kept over frames in a history reprojected as the camera moves
//   PathTracer.FogIntegrate  front to back along each column: the light in front of each slice's far boundary and the
//                            transmittance to it
// and PathTracer.Resolve lays them over the frame at each pixel's depth.
#ifndef AIR_PATHTRACER_FROXEL_FOG_SHARED_H
#define AIR_PATHTRACER_FROXEL_FOG_SHARED_H

#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/SceneShared.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
using air::gpu::LightGroup;
#endif

AIR_CONST uint kFroxelMaxLights = 16u; // light groups a froxel weighs (the brightest at the camera)

// FroxelFrame::flags
AIR_CONST uint kFroxelHistory = 1u; // the previous frame's history may be reprojected
AIR_CONST uint kFroxelLayer = 2u;   // the table's first medium is the layer (its closed forms: the sun, beyond)

// The frame's froxels, uploaded per frame (FroxelConstants::froxelData at froxelOffset), followed by `lightCount`
// LightGroup entries (SceneShared.h).
struct FroxelFrame
{
    uint gridX; // froxels
    uint gridY;
    uint gridZ;
    uint tile; // pixels of the render size on a froxel's side
    // Slice boundary s (0 .. gridZ) lies at view depth nearDepth * (depthRatio^(s / gridZ) - 1): 0 at s = 0, farDepth
    // at s = gridZ (depthRatio = farDepth / nearDepth + 1).
    float nearDepth;
    float depthRatio;
    float farDepth;
    uint mediaCount; // in mediaTable (StructuredBuffer<FogMedium>)
    uint mediaTable;
    uint lightCount;
    uint frame;
    uint rate;          // a froxel traces its rays every rate-th frame, in turn (and always where it has no history)
    uint maxFrames;     // its history spans at most this many traced frames
    uint flags;         // kFroxel*
    float groundAlbedo; // the ground's, for the light it sends up into the fog (from the sun and the sky)
    float multiple;     // the share of the single scattering's light added for the higher orders, times albedo
    float3 drift;       // the media's noise's drift (FrameData::fogDrift)
    float pad0;
};

struct FroxelConstants
{
    // The scene's, as SceneAccess.hlsli reads them.
    uint frameData;
    uint frameSlot;
    uint tlas;
    uint instances;
    uint materials;
    uint lights;
    uint instanceLights;
    uint lightTree;
    uint bsdfLut;
    uint skyTable;
    uint froxelData; // ByteAddressBuffer: FroxelFrame at froxelOffset
    uint froxelOffset;
    uint viewDepth;     // Texture2D<float>: the guides' view depth (65504: the sky)
    uint tileDepth;     // RWTexture2D<float> (FogTileDepth) / Texture2D<float>: each column's farthest view depth
    uint scatter;       // RWTexture3D<float4>: rgb the light scattered per metre (exposed), a extinction per metre;
                        // FogIntegrate turns it in place into rgb the light in front of the slice's far boundary, a
                        // the transmittance to it
    uint far;           // RWTexture2D<float4>: per column the light the farthest froxels scatter per unit of optical
                        // depth (exposed), for the layer beyond farDepth
    uint historyIn;     // Texture3D<float4>: the light groups' light (exposed), the traced frames it holds
    uint historyOut;    // RWTexture3D<float4>
    uint visibilityIn;  // Texture3D<float2>: the sun's visibility, the sky's openness
    uint visibilityOut; // RWTexture3D<float2>
    uint depthKeep;     // RWTexture2D<float> (FogTileDepth, accumulating): a copy of the view depth, which Resolve
                        // reads once the accumulation is complete and the frame traces nothing (kInvalidIndex: none)
    uint pad1;
};

#ifdef __cplusplus
static_assert(sizeof(FroxelFrame) == 80);
static_assert(sizeof(FroxelConstants) <= 128);
} // namespace air::pt::gpu
#endif

#endif
