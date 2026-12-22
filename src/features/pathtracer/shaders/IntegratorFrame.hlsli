// The integrator's parameters from the frame's data (FrameData, PathTracerShared.h), as the GPU's passes that evaluate
// surfaces take them: the trace kernel, ReSTIR's passes, the volumes' probes and the hybrid's surfaces
// (docs/architecture.md §8.34). Each changes what is its own after it (the radiance cache's, the water the camera is
// in, the flags, the textures' footprint). Also sets the globals the integrator reads (gTextureSets, gNeuralCoat).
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
    gTextureSets = f.textureSets;
    gSceneMask = SceneRayMask(f.flags);
    params.coatFrameSeed = f.frameIndex;
    params.coatModel = f.coatModel;
    params.subsurfaceModel = f.subsurfaceModel;
    gNeuralCoat = f.neuralCoat;
    params.lightCount = f.lightCount;
    params.maxBounces = f.maxBounces;
    params.flags = f.flags;
    params.lightTreeBounces = f.lightTreeBounces;
    params.cloudEvents = f.cloudEvents;
    params.volumeEvents = f.volumeEvents;
    params.sunAlone = f.sunAlone != 0u;
    params.nrcSpread = 0.0f; // paths end in the radiance cache only where the kernel says so
    params.nrcSlot = 0u;
    params.nrcRecords = 0u;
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
#if AIR_PT_WATER
    params.waterCamera = kInvalidIndex;
    params.waterMirror = f.waterMirror != 0u;
#endif
    return params;
}

#endif
