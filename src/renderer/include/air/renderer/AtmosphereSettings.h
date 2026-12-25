#pragma once

// How the real-time clouds (CloudMarcher.h), the fog (FroxelFog.h) and the volumes (VolumeMarcher.h) are rendered;
// what they are is the scene's (Clouds.h, Fog.h, Volume.h).

#include "air/core/Types.h"

namespace air::pt
{

// The real-time clouds (docs/architecture.md §8.19, CloudMarcher.h): instead of every path's walk
// through them, a ray march of the clouds over the camera's rays at a sixteenth of the render's pixels
// per frame (reprojected for the rest, at the render's size), a map of the sky through them for the other rays that
// leave the scene and a shadow map of them for the sun.
struct CloudMarchSettings
{
    u32 mode = 1;         // 0 off, 1 with accumulate=false, 2 always
    u32 steps = 96;       // samples a camera ray may take in the clouds
    u32 lightSamples = 8; // jittered samples towards the sun, before the cached far shadow in cumulus
    u32 skySteps = 48;    // the same for the sky map
    u32 skyLightSamples = 4;
    // The clouds' clock: seconds of wind so far (they drift with it, Clouds::windSpeed). Real-time frames
    // advance it by windStep (0 stills them); accumulation holds it.
    float time = 0.0f;
    float windStep = 1.0f / 60.0f;
    bool neuralLight = true;     // learned in-scattering at the default cumulus budget
    bool neuralSegments = false; // integrate longer camera intervals with the learned light model
    float motionStride = 2.5f;   // pixels between moving cumulus rays, 4 keeps the stationary resolution

    bool operator==(const CloudMarchSettings&) const = default;
};

// The fog (docs/architecture.md §8.38, renderer/Fog.h): how the scene's fog media are rendered. Tracked, they are media
// the volume kernel's paths scatter in (the reference: every order, every light); in froxels
// (FroxelFog.h) their single scattering is lit per froxel (the sun through traced visibility: god rays;
// the sky through traced openness; the brightest light groups through shadow rays), kept over frames, and laid over the
// frame by Frame.Resolve.
inline constexpr u32 kFogOff = 0;
inline constexpr u32 kFogAuto = 1;    // tracked when accumulating, froxels in real time
inline constexpr u32 kFogFroxels = 2; // froxels always
inline constexpr u32 kFogTracked = 3; // tracked always (the volume kernel also in real time)
struct FogSettings
{
    u32 mode = kFogAuto;
    u32 tile = 8;            // pixels of the render size on a froxel's side
    u32 slices = 128;        // froxels along a column, growing with the depth
    float nearDepth = 1.0f;  // metres: the slices' scale near the camera (slice s ends at near (ratio^(s / n) - 1))
    float distance = 200.0f; // metres of view depth the froxels reach; beyond, the layer in closed form
    // A froxel traces its rays (the sun's visibility, the sky's openness, a light group's shadow) every rate-th frame,
    // in turn, and keeps them over at most `history` traced frames (accumulating: every frame, a running mean).
    u32 rate = 4;
    u32 history = 16;
    u32 lights = 8;            // light groups the froxels weigh (the brightest at the camera), at most 16
    float groundAlbedo = 0.2f; // the ground's albedo, for the light it sends up into the fog
    // The higher orders of scattering, as a share of the single scattering's light times the albedo and how dense the
    // fog is around a froxel (its optical depth over 10 m): measured against the tracked fog (docs/architecture.md
    // §8.38).
    float multiple = 0.5f;

    bool operator==(const FogSettings&) const = default;
};

// Real-time volumes (docs/architecture.md §8.13): the scene's volumes ray marched over the surfaces
// and lit through moment shadow maps, instead of tracked by every path. Light is scattered once on its
// way to the camera and the shadows are approximations: biased, but free of noise and a fraction of
// the cost of tracking.
inline constexpr u32 kVolumeMarchOff = 0;
inline constexpr u32 kVolumeMarchRealTime = 1; // only with accumulate=false
inline constexpr u32 kVolumeMarchAlways = 2;   // also when accumulating (e.g. to measure its bias)
inline constexpr u32 kMaxVolumeLights = 8;     // light groups with moment shadow maps (VolumeMarchShared.h)
inline constexpr u32 kMaxLightOrigins = 4;     // maps of one of them (VolumeMarchShared.h)

struct VolumeMarchSettings
{
    u32 mode = kVolumeMarchRealTime;
    float step = 1.0f;             // the march's step, in voxels of `level`
    u32 level = 0;                 // the level of detail of the bricks it reads (0 the finest, 2 the coarsest)
    u32 shadowSize = 256;          // texels per side of every moment shadow map
    u32 shadowLevel = 1;           // the level their marches read
    float shadowStep = 1.0f;       // their step, in voxels of that level
    u32 lights = kMaxVolumeLights; // light groups that light the volumes (those that matter most to them)
    // Shadow maps of a large emitter close to the volumes, from points spread over it (1: its centre).
    u32 lightOrigins = kMaxLightOrigins;
    bool air = true; // the aerial perspective dims the volumes at the depth their light comes from
    // Adaptive sampling groups: a wave of pixels whose transmittance is below shareBelow2 lights each
    // step once per 2 x 2 pixels, below shareBelow4 once per 4 x 4 (VolumeMarch.hlsl); so does one
    // whose steps lie where a voxel covers shareFootprint2 (shareFootprint4) pixels or more.
    bool adaptive = true;
    float shareBelow2 = 0.3f;
    float shareBelow4 = 0.1f;
    float shareFootprint2 = 2.0f;
    float shareFootprint4 = 4.0f;
    // Render the shadow maps every frame (to measure them) instead of when what they show changed.
    bool everyFrame = false;
    // In real time without a denoiser of the whole frame: filter the volumes' layer over frames
    // (VolumeTemporal.hlsl), this frame's weight temporalBlend.
    bool temporal = true;
    float temporalBlend = 0.1f;

    bool operator==(const VolumeMarchSettings&) const = default;
};

} // namespace air::pt
