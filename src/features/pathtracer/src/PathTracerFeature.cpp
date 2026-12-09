// Registers the path tracer as a RenderFeature named "pathtracer".

#include "air/features/pathtracer/PathTracer.h"
#include "air/renderer/RenderFeature.h"

#include "PathTracerShared.h"
#include "ReSTIRShared.h"

#include <algorithm>
#include <cmath>

namespace air::pt
{
namespace
{

// The virtual shadow maps' pages of a frame (read back a few frames late: `frame` is the cache's frame).
json::Value DescribeVirtualShadows(const VirtualShadowStats& s)
{
    json::Value v = json::Value::MakeObject();
    v["frame"] = s.frame;
    v["idle"] = s.idle;
    v["needed"] = s.needed;
    v["cached"] = s.cached;
    v["rendered"] = s.rendered;
    v["deferred"] = s.deferred;
    v["invalidated"] = s.invalidated;
    v["changedClusters"] = s.changedClusters;
    v["allocated"] = s.allocated;
    v["evicted"] = s.evicted;
    v["released"] = s.released;
    v["overflow"] = s.overflow;
    v["poolUsed"] = s.poolUsed;
    v["poolPages"] = s.poolPages;
    v["pairs"] = s.pairs;
    v["pairOverflow"] = s.pairOverflow;
    v["wide"] = s.wide;
    v["budget"] = s.budget;
    v["renderedTotal"] = s.renderedTotal;
    v["resets"] = s.resets;
    v["memoryBytes"] = s.memoryBytes;
    return v;
}

class PathTracerFeature final : public renderer::RenderFeature
{
public:
    PathTracerFeature()
    {
        mParameters.Add("spp", &mSettings.samplesPerPixelPerFrame, "Samples per pixel traced each frame", 1, 4096);
        mParameters.Add("maxBounces", &mSettings.maxBounces,
                        "Maximum path length (0 = emitters only); Russian roulette ends most paths before it", 0, 64);
        mParameters.Add("accumulate", &mSettings.accumulate,
                        "Average samples across frames (off: per-frame noisy input for a denoiser)");
        mParameters.Add("targetSamples", &mSettings.targetSamples,
                        "Samples per pixel at which the image is final and tracing stops", 1, 1u << 20);
        mParameters.Group("Sampling");
        mParameters.Add("nee", &mSettings.nextEventEstimation,
                        "Next event estimation with MIS (off: BSDF sampling only, for comparison)");
        mParameters.Add("lightTreeBounces", &mSettings.lightTreeBounces,
                        "Path vertices whose NEE chooses lights with the light tree (power, distance, orientation); "
                        "deeper ones choose by power. 0: by power only",
                        0, 64);
        mParameters.Add(
            "ser", &mSettings.shaderExecutionReordering,
            "Shader execution reordering (DXR 1.2) where the GPU reorders; slower with today's cheap shading");
        mParameters.Group("Raster");
        mParameters.Add("raster", &mSettings.raster.enabled,
                        "Rasterize the first surface (a visibility buffer; clustered meshes by mesh shaders) and "
                        "light it by the sun through cascaded shadow maps; the rest of each path is traced");
        mParameters.Add("grass", &mSettings.grass.enabled,
                        "With raster: grass blades around the camera on the materials that grow it");
        mParameters.Add("grassDensity", &mSettings.grass.density, "Grass blades per square metre", 0.0f, 1020.0f);
        mParameters.Add("grassHeight", &mSettings.grass.height, "Metres: the mean grass blade's height", 0.02f, 2.0f);
        mParameters.Add("grassWidth", &mSettings.grass.width, "Metres: the mean grass blade's width", 0.001f, 0.05f);
        mParameters.Add("grassRadius", &mSettings.grass.radius, "Metres of grass around the camera", 1.0f, 49.0f);
        mParameters.Add("grassFullDistance", &mSettings.grass.fullDistance,
                        "Metres: all grass blades within, beyond fewer and wider ones", 0.5f, 49.0f);
        mParameters.Add("grassTranslucency", &mSettings.grass.translucency,
                        "The share of the sun's light through a grass blade", 0.0f, 1.0f);
        mParameters.Add("grassStiffness", &mSettings.grass.stiffness,
                        "Metres of a grass blade's tip per metre of blade per m/s of wind", 0.0f, 0.5f);
        mParameters.Add("rasterOcclusion", &mSettings.raster.occlusionCulling,
                        "With raster: skip the clusters behind the depth of those drawn first (same image)");
        mParameters.Add("rasterMeshlets", &mSettings.raster.meshlets,
                        "With raster: draw the mesh instances as meshlets culled on the GPU like the clusters (same "
                        "image); off: by vertex pulling, culled on the CPU");
        mParameters.Add("rasterShadows", &mSettings.raster.sunShadowMaps,
                        "With raster: the sun's shadows at the first surface from shadow maps (off: traced)");
        mParameters.Add("shadowCascades", &mSettings.raster.cascades, "Shadow map cascades over the view distance", 1,
                        gpu::kRasterMaxCascades);
        mParameters.Add("shadowResolution", &mSettings.raster.shadowResolution, "Texels along a shadow cascade's side",
                        256, 8192);
        mParameters.Add("shadowDistance", &mSettings.raster.shadowDistance,
                        "Metres of view distance the shadow maps cover (beyond, the sun's shadows are traced)", 1.0f,
                        10000.0f);
        mParameters.Add("shadowFilterRadius", &mSettings.raster.shadowFilterRadius,
                        "Metres: the farthest blocker whose penumbra the shadow filter searches for", 0.0f, 1000.0f);
        mParameters.Add("shadowEdges", &mSettings.raster.traceShadowEdges,
                        "With raster shadows: trace the points the maps' filter finds partly lit (a shadow's edges, "
                        "else steps of the maps' texels); off: the filter's value");
        mParameters.Add("virtualShadows", &mSettings.raster.virtualShadows,
                        "With raster shadows: virtual shadow maps (clipmap levels of pages around the camera, "
                        "rendered where the receivers need them and the casters changed, cached otherwise) instead "
                        "of the cascades");
        mParameters.Add("virtualShadowPages", &mSettings.raster.virtualShadowPages,
                        "Physical pages of the virtual shadow maps' pool (128 x 128 texels, 66 KB each)", 64, 8064);
        mParameters.Add("virtualShadowBudget", &mSettings.raster.virtualShadowBudget,
                        "Virtual shadow pages a frame renders at most (the others in the next frames)", 16, 8064);
        mParameters.Add("virtualShadowLodBias", &mSettings.raster.virtualShadowLodBias,
                        "Virtual shadow maps' resolution: log2 of the texels per pixel's footprint (positive is "
                        "coarser)",
                        -2.0f, 4.0f);
        mParameters.Add("virtualShadowCutTolerance", &mSettings.raster.virtualShadowCutTolerance,
                        "Texels of a level a cluster new in the shadow cut must move to make the level's pages under "
                        "it dirty (0: every change; large: cut changes never do, the bias covers them)",
                        0.0f, 1e6f);
        mParameters.Add("auxResolution", &mSettings.auxResolution,
                        "Texels on a side of the auxiliary views (a cube face a frame around the camera, for a GI "
                        "that builds its scene from what it sees: probe_gi.source=1)",
                        16, 1024);
        mParameters.Add("auxSunExtent", &mSettings.auxSunExtent,
                        "Metres around the camera the auxiliary view from the sun covers (half its side)", 1.0f,
                        1000.0f);
        mParameters.Group("Denoiser inputs");
        mParameters.Add("denoiseDirect", &mSettings.denoiseDirect,
                        "Real time: the first surface's direct light goes to the denoiser with the indirect light "
                        "(off: it passes the denoiser, TAA alone smooths its shadows)");
        mParameters.Add("fireflyClamp", &mSettings.fireflyClamp,
                        "Real time: a sample's indirect light is scaled down to this exposed luminance at most "
                        "(fireflies a denoiser without history cannot spread, e.g. where a moving camera uncovers "
                        "the scene); 0: no limit. Accumulating it is never limited",
                        0.0f, 1e4f);
        mParameters.Add("regularize", &mSettings.regularize,
                        "Path regularization: a vertex after the first is at least regularizeShare times as rough as "
                        "the roughest before it, so caustics (the sun mirrored by water onto walls) spread instead of "
                        "sparkling; biased (0 off, 1 when not accumulating, 2 always)",
                        0, kReSTIRAlways);
        mParameters.Add("regularizeShare", &mSettings.regularizeShare,
                        "Path regularization: the share of the roughest vertex so far that later ones keep at least",
                        0.0f, 1.0f);
        mParameters.Add("textureFilter", &mSettings.textureFilter,
                        "The camera's first surface reads its textures filtered over the pixel's footprint, the normal "
                        "map's spread within it as roughness (against shimmering normal maps: distant water); 0 off, "
                        "1 when not accumulating, 2 always",
                        0, kReSTIRAlways);
        mParameters.Add("guides", &mSettings.guides,
                        "Write denoiser guide textures (albedo, normals, depth, motion) when a feature reads them");
        mParameters.Group("ReSTIR");
        mParameters.Add("restirDi", &mSettings.restir.di,
                        "ReSTIR DI: resample the direct light at the first surface across pixels and frames "
                        "(0 off, 1 when not accumulating, 2 always)",
                        0, kReSTIRAlways);
        mParameters.Add("restirGi", &mSettings.restir.gi,
                        "ReSTIR GI: resample the indirect light at the first surface across pixels and frames "
                        "(0 off, 1 when not accumulating, 2 always)",
                        0, kReSTIRAlways);
        mParameters.Add("restirLights", &mSettings.restir.lightCandidates,
                        "ReSTIR initial candidates: light points chosen by power", 0, 64);
        mParameters.Add("restirBsdf", &mSettings.restir.bsdfCandidates,
                        "ReSTIR initial candidates: BSDF rays that may reach an emitter", 0, 8);
        mParameters.Add("restirSpatial", &mSettings.restir.spatialSamples, "ReSTIR neighbours reused per pixel", 0,
                        gpu::kReSTIRMaxSpatialSamples);
        mParameters.Add("restirDisocclusion", &mSettings.restir.disocclusionSamples,
                        "ReSTIR neighbours reused where a pixel has no temporal history", 0,
                        gpu::kReSTIRMaxSpatialSamples);
        mParameters.Add("restirRadius", &mSettings.restir.spatialRadius, "ReSTIR neighbour radius in pixels", 1.0f,
                        256.0f);
        mParameters.Add("restirHistory", &mSettings.restir.maxConfidence,
                        "ReSTIR DI temporal history cap, in frames' worth of candidates", 1, 254);
        mParameters.Add("restirGiHistory", &mSettings.restir.giMaxConfidence,
                        "ReSTIR GI temporal history cap, in frames' worth of candidates (shorter than DI's: a "
                        "denoiser keeps long-lived samples' correlated noise, which crawls while the camera moves)",
                        1, 254);
        mParameters.Add("restirUnbiased", &mSettings.restir.unbiased,
                        "ReSTIR MIS weights trace the visibility they need (off: fewer rays, darker penumbrae)");
        mParameters.Group("Neural radiance cache");
        mParameters.Add("nrc", &mSettings.nrc.mode,
                        "Neural radiance cache: paths end where their footprint has spread and take the reflected "
                        "light from a network trained every frame; replaces ReSTIR GI (0 off, 1 when not "
                        "accumulating, 2 always)",
                        0, kNrcAlways);
        mParameters.Add("nrcSpread", &mSettings.nrc.spread,
                        "Radiance cache: a path ends where its spread exceeds this times the primary vertex's", 1e-5f,
                        100.0f);
        mParameters.Add("nrcTrainingPaths", &mSettings.nrc.trainingPaths,
                        "Radiance cache: training paths per frame (one per tile of pixels)", 64, 1u << 20);
        mParameters.Add("nrcSteps", &mSettings.nrc.steps, "Radiance cache: optimizer steps per frame", 1, 16);
        mParameters.Add("nrcLearningRate", &mSettings.nrc.learningRate, "Radiance cache: Adam's learning rate", 1e-5f,
                        1.0f);
        mParameters.Add("nrcUnbiased", &mSettings.nrc.unbiasedPeriod,
                        "Radiance cache: 1 in this many training paths is never ended by the cache", 1, 1024);
        mParameters.Add("nrcTableLog2", &mSettings.nrc.tableLog2,
                        "Radiance cache: hash grid entries per level, log2 (a change starts a new network)", 10, 22);
        mParameters.Add("nrcLinearAlgebra", &mSettings.nrc.linearAlgebra,
                        "Radiance cache on the GPU's matrix units (Shader Model 6.10 linear algebra) where available; "
                        "off: float32 kernels");
        mParameters.Group("Materials");
        mParameters.Add("subsurfaceModel", &mSettings.subsurfaceModel,
                        "Subsurface scattering: where the light beneath leaves (0 the neural profile, 1 the "
                        "random walk, the reference, 2 Burley's profile)",
                        0, 2);
        mParameters.Add("coatModel", &mSettings.coatModel,
                        "Clear coats: 0 neural (an MLP trained for the scene's coated materials), 1 random walk "
                        "(the reference, noisy), 2 analytic approximation",
                        0, kCoatModelApproximate);
        mParameters.Group("Clouds");
        mParameters.Add("cloudEvents", &mSettings.cloudEvents,
                        "Scattering events a path may take in the clouds before its light is given up", 0, 1u << 16);
        mParameters.Add("cloudMarch", &mSettings.cloudMarch.mode,
                        "Real-time clouds: ray marched into maps the paths read instead of walking through them "
                        "(0 off, 1 when not accumulating, 2 always)",
                        0, 2);
        mParameters.Add("cloudSteps", &mSettings.cloudMarch.steps,
                        "Real-time clouds: samples a camera ray may take in them", 8, 512);
        mParameters.Add("cloudLightSamples", &mSettings.cloudMarch.lightSamples,
                        "Real-time clouds: samples towards the sun from each (steps growing by 1.6 from 20 m)", 1, 12);
        mParameters.Add("cloudTime", &mSettings.cloudMarch.time,
                        "Clouds: seconds of wind so far (real-time frames advance it; accumulation holds it)", 0.0f,
                        1e7f);
        mParameters.Add("cloudWindStep", &mSettings.cloudMarch.windStep,
                        "Clouds: seconds the wind blows each real-time frame (0: the clouds stand still)", 0.0f, 10.0f);
        mParameters.Group("Volumes");
        mParameters.Add("volumeEvents", &mSettings.volumeEvents,
                        "Scattering events a path may take in the scene's volume (besides its bounces) before its "
                        "light is given up",
                        0, 1u << 16);
        VolumeMarchSettings& march = mSettings.volumeMarch;
        mParameters.Add("volumeMarch", &march.mode,
                        "Real-time volumes: ray march the volumes over the surfaces, lit through moment shadow maps, "
                        "instead of tracking them along every path (0 off, 1 when not accumulating, 2 always)",
                        0, kVolumeMarchAlways);
        mParameters.Add("volumeStep", &march.step, "Real-time volumes: the march's step, in voxels", 0.05f, 16.0f);
        mParameters.Add("volumeLevel", &march.level,
                        "Real-time volumes: the level of detail the march reads (0 the voxels, 1 and 2 averaged over "
                        "2^3 and 4^3)",
                        0, 2);
        mParameters.Add("volumeShadowSize", &march.shadowSize,
                        "Real-time volumes: texels per side of every moment shadow map", 16, 2048);
        mParameters.Add("volumeShadowLevel", &march.shadowLevel,
                        "Real-time volumes: the level of detail the shadow maps' marches read", 0, 2);
        mParameters.Add("volumeShadowStep", &march.shadowStep,
                        "Real-time volumes: the shadow maps' step, in voxels of their level", 0.05f, 16.0f);
        mParameters.Add("volumeLights", &march.lights,
                        "Real-time volumes: light groups (emissive instances) that light the volumes besides the sun, "
                        "those that matter most to them",
                        0, kMaxVolumeLights);
        mParameters.Add("volumeLightOrigins", &march.lightOrigins,
                        "Real-time volumes: shadow maps of a large emitter close to them, from points spread over it "
                        "(1: its centre only)",
                        1, kMaxLightOrigins);
        mParameters.Add("volumeAdaptive", &march.adaptive,
                        "Real-time volumes: adaptive sampling groups, waves deep in smoke or close to the camera share "
                        "their lighting over 2 x 2 or 4 x 4 pixels");
        mParameters.Add("volumeShareBelow2", &march.shareBelow2,
                        "Real-time volumes: a wave's transmittance below which its 2 x 2 pixels share lighting", 0.0f,
                        1.0f);
        mParameters.Add("volumeShareBelow4", &march.shareBelow4,
                        "Real-time volumes: a wave's transmittance below which its 4 x 4 pixels share lighting", 0.0f,
                        1.0f);
        mParameters.Add("volumeShareFootprint2", &march.shareFootprint2,
                        "Real-time volumes: pixels a voxel covers from which 2 x 2 pixels share lighting", 0.5f,
                        1000.0f);
        mParameters.Add("volumeShareFootprint4", &march.shareFootprint4,
                        "Real-time volumes: pixels a voxel covers from which 4 x 4 pixels share lighting", 0.5f,
                        1000.0f);
        mParameters.Add("volumeAir", &march.air,
                        "Real-time volumes: the aerial perspective dims them at the depth their light comes from");
        mParameters.Add(
            "volumeShadowsEveryFrame", &march.everyFrame,
            "Real-time volumes: render the shadow maps every frame (to time them), not only when they change");
        mParameters.Add("volumeTemporal", &march.temporal,
                        "Real-time volumes: filter their light over frames when no denoiser of the whole frame does");
        mParameters.Add("volumeTemporalBlend", &march.temporalBlend,
                        "Real-time volumes: the weight of a frame in that filter", 0.01f, 1.0f);
        mParameters.Group("Debug");
        mParameters.Add("furnace", &mSettings.furnace,
                        "White furnace: white materials, lights off; energy conservation shows as a flat grey image");
        mParameters.Add("debugView", &mSettings.debugView,
                        "0 lit, 1 normals, 2 base color, 3 roughness, 4 metallic, 5 depth, 6 intersection heatmap, "
                        "7 bounce heatmap, 8 direct light, 9 indirect light (GI; noisy: nrd.view=1 shows it denoised), "
                        "10 radiance cache at the first hit, 11 volume march steps, 12 its lighting rate, "
                        "13 volumes per ray, 14 neural coat (blue: the network shades the clear coat; green / "
                        "red: it brightens / darkens the approximation), 15 the light an external GI adds (the "
                        "first surface's reflection of the sky and of other surfaces' light; probe_gi's reference), "
                        "16 / 17 that light's diffuse irradiance / pi and specular light, as if the surfaces were "
                        "white (probe_gi.view=2 / 3's references), 18 clustered meshes' clusters, 19 their level of "
                        "detail (blue the original triangles, to red 8 levels coarser), 20 triangles, 21 the sun's "
                        "virtual shadow pages (the level read, blue the finest; rendered this frame bright, missing "
                        "magenta), 22 alpha tests of the camera ray and its ray to the sun / debugScale (raw: opacity "
                        "micromaps' gain)",
                        0, gpu::kDebugViewCount - 1);
        mParameters.Add("debugScale", &mSettings.debugScale,
                        "Full scale of the depth (metres) and intersection heatmap views", 1e-3f, 1e6f);
    }

    bool Initialize(const renderer::FeatureInitContext& context) override
    {
        // The Scene stage renders at the render resolution; an upscaler reconstructs the output.
        mSettings.width = context.renderWidth;
        mSettings.height = context.renderHeight;
        // Jitter phases for temporal upscalers: 8 x (output / render)^2 (NVIDIA DLSS guide), and
        // never fewer than the 32 used at native resolution.
        const float ratio = float(context.width) / float(std::max(context.renderWidth, 1u));
        mSettings.jitterPhases = std::max(32u, u32(std::ceil(8.0f * ratio * ratio)));
        mTracer = std::make_unique<PathTracer>(context.device, mSettings);
        mTracer->SetTaskSystem(&context.tasks);
        return mTracer->Initialize(context.shaderDir);
    }

    void AddPasses(renderer::FrameContext& context) override
    {
        // Parameters write into mSettings; the tracer restarts accumulation when they change the image.
        PathTracerSettings& live = mTracer->MutableSettings();
        const u32 width = live.width;
        const u32 height = live.height;
        const u32 phases = live.jitterPhases;
        live = mSettings;
        live.width = width;
        live.height = height;
        live.jitterPhases = phases;
        // The guides cost about a tenth of the trace: only write them for a consumer (a denoiser, TAA).
        namespace slots = renderer::slots;
        live.guides =
            mSettings.guides && (context.Consumes(slots::kDiffuseAlbedo) || context.Consumes(slots::kSpecularAlbedo) ||
                                 context.Consumes(slots::kNormalRoughness) || context.Consumes(slots::kViewDepth) ||
                                 context.Consumes(slots::kMotionVectors) || context.Consumes(slots::kEmission));
        live.signals = live.guides && context.Consumes(slots::kDiffuseSignal);
        live.transparencyGuides = live.guides && context.Consumes(slots::kColorBeforeTransparency);
        live.emissionGuide = live.guides && context.Consumes(slots::kEmission);
        live.externalGi = context.Consumes(slots::kExternalGi);
        live.mirrorElsewhere = context.Consumes(slots::kMirrorSurfaces);
        live.auxView = context.Consumes(slots::kAuxView);
        mTracer->AddPasses(context.graph, context.scene, context.camera, context.blackboard, context.sceneColor);
        // Real-time frames advance the clouds' clock.
        mSettings.cloudMarch.time = live.cloudMarch.time;
    }

    renderer::FeatureStage GetStage() const override { return renderer::FeatureStage::Scene; }

    json::Value GetStatus() const override
    {
        json::Value status = json::Value::MakeObject();
        status["accumulatedSamples"] = mTracer ? mTracer->GetAccumulatedSamples() : 0u;
        status["converged"] = mTracer && mTracer->IsConverged();
        status["ser"] = mTracer && mTracer->UsesShaderExecutionReordering();
        status["restirDi"] = mTracer && mTracer->UsesReSTIRDI();
        status["restirGi"] = mTracer && mTracer->UsesReSTIRGI();
        status["neuralKernels"] = mTracer && mTracer->UsesNeuralKernels(); // AIR_PT_NEURAL
        status["neuralCoatLoss"] = mTracer ? mTracer->GetNeuralCoatLoss() : 0.0f;
        status["nrc"] = mTracer && mTracer->UsesRadianceCache();
        status["cloudMarch"] = mTracer && mTracer->UsesCloudMarch();
        status["nrcLinearAlgebra"] = mTracer && mTracer->RadianceCacheUsesLinearAlgebra();
        status["nrcSteps"] = mTracer ? mTracer->GetRadianceCacheSteps() : 0u;
        status["volumeMarch"] = mTracer && mTracer->UsesVolumeMarch();
        status["volumeMarchLights"] = mTracer ? mTracer->GetVolumeMarchLights() : 0u;
        if (mTracer && mTracer->GetVirtualShadowStats().active)
        {
            status["virtualShadows"] = DescribeVirtualShadows(mTracer->GetVirtualShadowStats());
        }
        return status;
    }

private:
    PathTracerSettings mSettings;
    std::unique_ptr<PathTracer> mTracer;
};

} // namespace
} // namespace air::pt

namespace air::features
{

void Register_pathtracer(renderer::FeatureRegistry& registry)
{
    registry.Register({"pathtracer", "Progressive DXR path tracer: GGX multi-scatter BSDF, NEE + MIS, physical units",
                       [] { return std::make_unique<pt::PathTracerFeature>(); }});
}

} // namespace air::features
