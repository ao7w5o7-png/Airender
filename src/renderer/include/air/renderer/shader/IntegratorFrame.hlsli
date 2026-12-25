// The integrator's parameters from the frame's data (FrameData, RaytracerShared.h), as the GPU's passes that evaluate
// surfaces take them: the trace kernel, ReSTIR's passes, the volumes' probes and the hybrid's surfaces
// (docs/architecture.md §8.34). Each changes what is its own after it (the water the camera is in, the flags,
// the textures' footprint). Also sets the global the integrator reads (gTextureSets).
// Included after Integrator.hlsli.

#ifndef AIR_PATHTRACER_INTEGRATOR_FRAME_HLSLI
#define AIR_PATHTRACER_INTEGRATOR_FRAME_HLSLI

IntegratorParams FrameIntegratorParams(FrameData f)
{
    IntegratorParams params;
    params.sky = f.sky;
    params.clouds = f.clouds;
    params.volumeCount = f.volumeCount;
    params.volumeTable = f.volumeTable;
    params.fogCount = f.fogCount;
    params.fogTable = f.fogTable;
    params.fogSunLayer = f.fogSunLayer;
    params.fogDrift = f.fogDrift;
    params.textureSets = f.textureSets;
#if AIR_PT_PARTICLE_SHADE
    params.particleShade = f.particleShade;
#endif
    gTextureSets = f.textureSets;
    gSceneMask = SceneRayMask(f.flags);
    SetSea(f);
    params.coatFrameSeed = f.frameIndex;
    params.coatModel = f.coatModel;
    params.subsurfaceModel = f.subsurfaceModel;
    params.lightCount = f.lightCount;
    params.maxBounces = f.maxBounces;
    params.flags = f.flags;
    params.lightTreeBounces = f.lightTreeBounces;
    params.cloudEvents = f.cloudEvents;
    params.volumeEvents = f.volumeEvents;
    params.sunAlone = f.sunAlone != 0u;
    params.regularization = f.regularization;
    // The camera rays' angle per pixel, where the frame filters textures over their footprint.
    params.pixelSpread = (f.flags & kFlagTextureFilter) != 0u ? 2.0f * f.camera.position.w / float(f.height) : 0.0f;
    params.seaLobe = f.seaLobe;
    params.rippleHeading = f.rippleHeading;
    params.rippleTime = f.rippleTime;
    params.rippleWind = f.rippleWind;
    params.rippleDrift = f.rippleDrift;
    params.rippleGusts = f.rippleGusts;
    params.rippleScale = f.rippleScale;
    params.waterMirror = f.waterMirror;
    params.sunCentre = false;
#if AIR_PT_WATER
    params.waterCamera = kInvalidIndex;
#endif
    return params;
}

#endif
