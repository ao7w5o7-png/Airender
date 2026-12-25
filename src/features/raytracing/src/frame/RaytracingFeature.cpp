// Registers the Raytracer as a RenderFeature named "raytracing".

#include "air/features/raytracing/Raytracer.h"
#include "air/renderer/CoastalState.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"

#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/VolumeMarchShared.h"
#include "lighting/ReSTIRShared.h"
#include "water/CoastShared.h"

#include <algorithm>
#include <cmath>
#include <cstring>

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
    v["meshCasters"] = s.meshCasters;
    v["renderedTotal"] = s.renderedTotal;
    v["resets"] = s.resets;
    v["memoryBytes"] = s.memoryBytes;
    return v;
}

// Insert this post feature before exposure and tone mapping. It runs after any
// temporal reconstruction, including the frame runner's fallback spatial upscale.
class MirrorSeaFeature final : public renderer::RenderFeature
{
public:
    ~MirrorSeaFeature() override
    {
        if (mDevice)
        {
            mPipeline.Destroy(*mDevice);
            mCoast.Destroy(*mDevice);
        }
    }

    bool Initialize(const renderer::FeatureInitContext& context) override
    {
        mDevice = &context.device;
        mPipeline.Load(context.device, context.shaderDir.parent_path() / "raytracing", "MirrorSea.cs",
                       "Water.MirrorSea", sizeof(gpu::MirrorSeaConstants));
        mCoast.Load(context.device, context.shaderDir.parent_path() / "raytracing", "CoastComposite.cs",
                    "Coast.Composite", sizeof(gpu::CoastPush));
        // Only advertise a consumer when the layer can actually be restored.
        return mPipeline.Get(*mDevice).IsValid();
    }

    std::vector<std::string_view> ConsumedSlots() const override
    {
        return {renderer::slots::kMirrorSea, renderer::slots::kDiffuseAlbedo, renderer::slots::kViewDepth};
    }

    void AddPasses(renderer::FrameContext& context) override
    {
        RestoreMirror(context);
        const auto coast = renderer::CoastalState::Read(context.blackboard);
        const auto depth = context.blackboard.FindTexture(renderer::slots::kViewDepth);
        if (coast.time < 0 || !depth || !context.scene.desc || context.scene.desc->coast.enabled <= 0.f)
            return;
        const auto pipeline = mCoast.Get(*mDevice);
        if (!pipeline.IsValid())
            return;
        auto layer = context.blackboard.FindTexture(renderer::slots::kMirrorSea);
        const bool mirror = layer.has_value();
        if (!layer)
            layer = context.blackboard.FindTexture(renderer::slots::kDiffuseAlbedo);
        const auto& camera = context.camera;
        // Keep the procedural weather frame fixed when the render origin moves.
        const auto& origin = context.scene.desc->origin;
        const auto eye = context.scene.origin + camera.position - origin;
        const auto f = camera.Forward(), r = camera.Right(), u = camera.Up();
        gpu::CoastFrame constants{};
        constants.model =
            air::coast::CoastParametersRelativeTo(context.scene.desc->coast, origin.x, origin.y, origin.z);
        const auto& model = constants.model;
        constants.width = context.width;
        constants.height = context.height;
        // A bright strand occupies most of the metering histogram and would
        // meter like grey pavement. Fade the bias out over open water and at dusk.
        const auto& sky = context.scene.sky;
        const float day = std::clamp(sky.sunDirection.y * 3.f, 0.f, 1.f);
        const float distance = float(std::hypot(eye.x - model.shoreX, eye.z - model.shoreZ, eye.y - model.meterY));
        const float beach =
            model.meterRadius > 0.f ? std::clamp((model.meterRadius - distance) / model.meterWidth, 0.f, 1.f) : 0.f;
        const float cloud = std::clamp((coast.air[0] - .33f) / .62f, 0.f, 1.f);
        const float bias = day * beach * beach * (3.f - 2.f * beach) * (.95f - .78f * cloud);
        context.blackboard.SetValue("scene.meterBias", bias);

        // Unit diffuse response in the same exposed linear units as the water.
        const auto luminance = [](const auto& rgb) { return .2126f * rgb.x + .7152f * rgb.y + .0722f * rgb.z; };
        const float exposure = float(context.blackboard.GetValue(renderer::slots::kExposure));
        constants.ambient = exposure * luminance(sky.meanRadiance);
        constants.direct = exposure * luminance(sky.sunRadiance) * (2.f * (1.f - sky.sunCosRadius)) *
                           std::max(0.f, sky.sunDirection.y);
        constants.eyeTime = {float(eye.x), float(eye.y), float(eye.z), coast.time};
        constants.forward = {f.x, f.y, f.z, std::tan(.5f * camera.verticalFov)};
        constants.right = {r.x, r.y, r.z, float(context.blackboard.GetValue(renderer::slots::kJitterX))};
        constants.up = {u.x, u.y, u.z, float(context.blackboard.GetValue(renderer::slots::kJitterY))};
        // Keep the mirror flag and the daytime sun direction in the same packed representation.
        const auto sunComponent = [](float n)
        { return u32(std::lround(std::clamp(n * .5f + .5f, 0.f, 1.f) * 32767.f)); };
        constants.mirror =
            mirror ? 1u | (sunComponent(sky.sunDirection.x) << 1u) | (sunComponent(sky.sunDirection.z) << 16u) : 0u;
        constants.air = {coast.air[0], coast.air[1], coast.air[2], coast.air[3]};
        constants.storm = {coast.storm[0], coast.storm[1], coast.storm[2], coast.storm[3]};
        const auto output = context.output;
        const auto upload = context.graph.AllocateUpload(sizeof(constants), 16);
        context.graph.AddPass(
            "Coast.Composite", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(*depth, rhi::Access::SRVCompute);
                if (layer)
                    b.Read(*layer, rhi::Access::SRVCompute);
                b.Write(output, rhi::Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                constants.depth = ctx.SRV(*depth);
                constants.layer = layer ? ctx.SRV(*layer) : ~0u;
                constants.output = ctx.UAV(output);
                ctx.cmd.SetPipeline(pipeline);
                std::memcpy(upload.cpu, &constants, sizeof(constants));
                const gpu::CoastPush push{upload.srv, u32(upload.offset)};
                ctx.cmd.PushConstants(&push, sizeof(push));
                ctx.cmd.Dispatch((constants.width + 7) / 8, (constants.height + 7) / 8, 1);
            });
    }

private:
    renderer::LazyComputePipeline mCoast;

    void RestoreMirror(renderer::FrameContext& context)
    {
        const auto layer = context.blackboard.FindTexture(renderer::slots::kMirrorSea);
        if (!layer)
        {
            return;
        }

        gpu::MirrorSeaConstants constants{};
        constants.width = context.width;
        constants.height = context.height;
        constants.renderWidth = context.renderWidth;
        constants.renderHeight = context.renderHeight;
        constants.jitterX = float(context.blackboard.GetValue(renderer::slots::kJitterX));
        constants.jitterY = float(context.blackboard.GetValue(renderer::slots::kJitterY));
        const auto output = context.output;
        const auto pipeline = mPipeline.Get(*mDevice);
        context.graph.AddPass(
            "Water.MirrorSea", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(*layer, rhi::Access::SRVCompute);
                b.Write(output, rhi::Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                constants.layer = ctx.SRV(*layer);
                constants.output = ctx.UAV(output);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&constants, sizeof(constants));
                ctx.cmd.Dispatch((constants.width + 7) / 8, (constants.height + 7) / 8, 1);
            });
    }

private:
    rhi::Device* mDevice = nullptr;
    renderer::LazyComputePipeline mPipeline;
};

class RaytracingFeature final : public renderer::RenderFeature
{
public:
    RaytracingFeature()
    {
        mParameters.Add("spp", &mSettings.samplesPerPixelPerFrame, "Samples per pixel traced each frame", 1, 4096);
        mParameters.Add("maxBounces", &mSettings.maxBounces,
                        "Maximum path length (0 = emitters only); Russian roulette ends most paths before it", 0, 64);
        mParameters.Add("accumulate", &mSettings.accumulate,
                        "Average samples across frames (off: per-frame noisy input for a denoiser)");
        mParameters.Add("targetSamples", &mSettings.targetSamples,
                        "Samples per pixel at which the image is final and tracing stops", 1, 1u << 20);
        mParameters.Group("Sampling");
        mParameters.Add("captureFrame", &mCaptureFrame,
                        "First sampling frame index used when captureReset is requested", 0, ~0u);
        mParameters.Add("captureReset", &mCaptureReset,
                        "Restart sampling and temporal histories at captureFrame on the next frame (one shot)");
        mParameters.Add("nee", &mSettings.nextEventEstimation,
                        "Next event estimation with MIS (off: BSDF sampling only, for comparison)");
        mParameters.Add("airShadows", &mSettings.airShadows,
                        "The air's light in front of the surfaces only where the air is lit: its sun's part where "
                        "the sun reaches a point drawn along the camera ray, its sky's part where the sky does (two "
                        "rays a pixel); off: the physical sky's tables everywhere, as if nothing shaded the air");
        mParameters.Add("sunAlone", &mSettings.sunAlone,
                        "With an external GI (hybridIndirect, probegi) and nothing emitting: the first surface's BSDF "
                        "sample is not traced where its lobes are broader than the sun's disc, whose next event "
                        "estimation takes it whole (off: traced, to find the disc by MIS; the same estimate)");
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
                        "With raster: grass around the camera on the materials that grow it");
        mParameters.Add("grassPlants", &mSettings.grass.plants,
                        "With grass: the seed heads, flowers, herbs and shrubs the scene grows in it");
        mParameters.Add("plantSway", &mSettings.grass.sway,
                        "With raster: the scene's clustered plants that can sway in the wind do (renderer::PlantSway)");
        mParameters.Add("grassDensity", &mSettings.grass.density, "Grass blades per square metre (0: the scene's)",
                        0.0f, 2040.0f);
        mParameters.Add("grassHeight", &mSettings.grass.height,
                        "Metres: the mean grass blade's height (0: the scene's)", 0.0f, 2.0f);
        mParameters.Add("grassWidth", &mSettings.grass.width, "Metres: the mean grass blade's width (0: the scene's)",
                        0.0f, 0.05f);
        mParameters.Add("grassRadius", &mSettings.grass.radius,
                        "Metres of grass blades around the camera; beyond, the ground is shaded as the sward", 1.0f,
                        800.0f);
        mParameters.Add("grassFullDistance", &mSettings.grass.fullDistance,
                        "Metres: all grass blades within, beyond fewer and wider ones", 0.5f, 50.0f);
        mParameters.Add("grassTranslucency", &mSettings.grass.translucency,
                        "The share of the sun's light through a grass blade", 0.0f, 1.0f);
        mParameters.Add("grassStiffness", &mSettings.grass.stiffness,
                        "Metres of a grass blade's tip per metre of blade per m/s of wind", 0.0f, 0.5f);
        mParameters.Add(
            "grassRasterLight", &mSettings.grass.rasterLight,
            "With hybrid: light the grass by the sun's shadow maps and the world radiance cache, without rays "
            "of its own or noise; off: by the frame's rays");
        mParameters.Add("rasterOcclusion", &mSettings.raster.occlusionCulling,
                        "With raster: skip the clusters behind the depth of those drawn first (same image)");
        mParameters.Add("rasterMeshlets", &mSettings.raster.meshlets,
                        "With raster: draw the mesh instances as meshlets culled on the GPU like the clusters (same "
                        "image); off: by vertex pulling, culled on the CPU");
        mParameters.Add(
            "rasterShadows", &mSettings.raster.sunShadowMaps,
            "With raster: the sun's shadows at the first surface from shadow maps (off: traced); in the hybrid "
            "frame from the virtual ones");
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
                        "else steps of the maps' texels); off, and in the hybrid frame: the filter's value");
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
                        "that builds its scene from what it sees: probegi.source=1)",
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
        mParameters.Group("Hybrid indirect light");
        HybridIndirectSettings& hybrid = mSettings.hybridIndirect;
        mParameters.Add("hybridIndirect", &hybrid.mode,
                        "Ray-traced GI and reflections from the first surfaces, their hits lit by their own direct "
                        "light and a world-space radiance cache, instead of the kernel's paths (0 off, 1 when not "
                        "accumulating, 2 always; the hybrid preset turns 1 on)",
                        0, kHybridIndirectAlways);
        mParameters.Add("indirectRate", &hybrid.rate,
                        "Hybrid GI rays: 1 every pixel, 2 every other, 4 one of each 2 x 2 (the others upsampled); 0 "
                        "automatic: 1 while the camera stands still, 2 while it moves (indirectReuse runs at 1 only)",
                        0, 4);
        mParameters.Add("indirectMotionPixels", &hybrid.motionPixels,
                        "Hybrid GI at indirectRate 0: the camera's motion in a frame (pixels of the render height: its "
                        "turn, its translation as seen 5 m away) above which it moves",
                        0.0f, 1000.0f);
        mParameters.Add("indirectMotionHold", &hybrid.motionHold,
                        "Hybrid GI at indirectRate 0: frames the camera's motion stays under half of "
                        "indirectMotionPixels before it stands still again (rate 1)",
                        0, 1000);
        mParameters.Add("indirectMaxRoughness", &hybrid.maxRoughness,
                        "Hybrid: rougher surfaces take their specular light from their GI ray (no reflection ray)",
                        0.0f, 1.01f);
        mParameters.Add("indirectScreenRoughness", &hybrid.screenRoughness,
                        "Hybrid reflections: below this roughness the screen is marched first (0: every one traced)",
                        0.0f, 1.0f);
        mParameters.Add("indirectRoughFromCache", &hybrid.roughFromCache,
                        "Hybrid: rough surfaces' specular light from the radiance cache at the surface (no GI ray)");
        mParameters.Add("indirectScreenSteps", &hybrid.screenSteps, "Hybrid reflections: depth samples a march takes",
                        4, 256);
        mParameters.Add("indirectCache", &hybrid.cache,
                        "Hybrid: the light beyond the rays' hits (0 none, 1 the radiance cache at the hit, 2 a "
                        "continuation from every hit and the cache where it lands)",
                        0, kIndirectCacheDeep);
        mParameters.Add("indirectCacheSize", &hybrid.cacheSizeLog2,
                        "Hybrid radiance cache: log2 of its slots (92 bytes each)", 12, 21);
        mParameters.Add("indirectCellPixels", &hybrid.cellPixels,
                        "Hybrid radiance cache: a cell's size in pixels at its distance from the camera", 1.0f, 256.0f);
        mParameters.Add("indirectTraining", &hybrid.training,
                        "Hybrid radiance cache: share of the hits in known cells that trace a continuation to train "
                        "them",
                        0.0f, 1.0f);
        mParameters.Add("indirectMaxAge", &hybrid.maxAge,
                        "Hybrid radiance cache: frames after which a cell not trained since is forgotten", 1, 100000);
        mParameters.Add("indirectCacheSamples", &hybrid.sampleCap,
                        "Hybrid radiance cache: samples the slow running mean a hit shows counts at most", 1.0f,
                        65535.0f);
        mParameters.Add("indirectCacheBlend", &hybrid.minBlend,
                        "Hybrid radiance cache: a frame's least weight in the slow running mean a hit shows (how fast "
                        "light that changes comes through)",
                        0.0f, 1.0f);
        mParameters.Add("indirectAsync", &hybrid.asyncCompute,
                        "Hybrid: the GI rays and the cache's update on the compute queue (off: nothing runs beside "
                        "them, and the queues' hand-overs left the GPU idle)");
        mParameters.Add("indirectOneBounce", &hybrid.oneBounce,
                        "Hybrid: the GI's and the reflections' rays end at their first hit, every bounce after it from "
                        "the cache, whose cells trace rays of their own (off: a share of the hits continues)");
        mParameters.Add("indirectDefer", &hybrid.deferContinuations,
                        "Hybrid GI: the hits' continuations queued and traced together after the GI (inline, a few "
                        "lanes continuing held up whole waves)");
        mParameters.Add("indirectFallback", &hybrid.coarseFallback,
                        "Hybrid GI: a hit that does not train, in a cell that does not know its light yet, takes a "
                        "coarser cell's light instead of continuing");
        mParameters.Add("indirectTwoState", &hybrid.twoState,
                        "Hybrid GI: the opacity micromaps' two states, no alpha tests (0 off, 1 the rays and the hits' "
                        "shadow rays, 2 not the shadow rays; the GI slightly darker in dense foliage)",
                        0, 2);
        mParameters.Add("indirectInterleave", &hybrid.interleave,
                        "Hybrid GI at rates 2 and 4: a pixel not traced this frame takes the previous frame's ray "
                        "nearest to it before its neighbours' mean (noise from pixel to pixel, as at rate 1)");
        mParameters.Add("indirectReuse", &hybrid.reuse,
                        "Hybrid GI: its samples resampled across frames and pixels (ReSTIR GI) in frames at "
                        "indirectRate 1: 0 off, 1 in real time unless DLSS Ray Reconstruction denoises the frame, 2 "
                        "always",
                        0, kIndirectReuseAlways);
        mParameters.Add("indirectReuseHistory", &hybrid.reuseHistory,
                        "Hybrid GI reuse: frames' worth of samples the previous frame's reservoirs count at most (0 "
                        "automatic: 2 where a denoiser takes the light by lobe, 8 elsewhere)",
                        0, 64);
        mParameters.Add("indirectReuseRounds", &hybrid.reuseRounds,
                        "Hybrid GI reuse: spatial rounds (pixels of 8 x 8 blocks trade samples in pairs; a visibility "
                        "ray per pixel each)",
                        0, 4);
        mParameters.Add("indirectReuseVisibility", &hybrid.reuseVisibility,
                        "Hybrid GI reuse: visibility tests (0 marched over the frame's depth, no ray; 1 a ray for the "
                        "spatial partner's sample; 2 a ray for every test, unbiased)",
                        0, kIndirectReuseVisibilityMax);
        mParameters.Add("indirectReuseHalf", &hybrid.reuseHalf,
                        "Hybrid GI reuse at half the resolution: one GI ray per 2 x 2 pixels, resampled at the traced "
                        "texels, resolved at every pixel's surface from four texels on a spiral around it");
        mParameters.Add("indirectReuseOutliers", &hybrid.reuseOutliers,
                        "Hybrid GI reuse: a reservoir with more light than this times its 8 x 8 block's mean is "
                        "emptied after the temporal step (0: off; never while accumulating)",
                        0.0f, 1000.0f);
        mParameters.Add("indirectCacheRays", &hybrid.cacheOwnRays,
                        "Hybrid GI cache: rays a young cell traces of its own a frame, for its light beyond (0: only "
                        "the hits' continuations, also with indirectOneBounce)",
                        0, 8);
        mParameters.Add("indirectCacheYoung", &hybrid.cacheOwnSamples,
                        "Hybrid GI cache: a cell with fewer samples than this in its slow mean traces its own rays",
                        0.0f, 512.0f);
        mParameters.Group("Materials");
        mParameters.Add("subsurfaceModel", &mSettings.subsurfaceModel,
                        "Subsurface scattering: where the light beneath leaves (1 the random walk, the "
                        "reference, 2 Burley's profile)",
                        1, 2);
        mParameters.Add("waterSplit", &mSettings.waterSplit,
                        "Water: the camera's water surface seen from the air leaves its reflection to a second path "
                        "and the first goes across, against the noise of choosing one by its Fresnel reflectance (0 "
                        "off, 1 when not accumulating, 2 always)",
                        0, kReSTIRAlways);
        mParameters.Add(
            "glassView", &mSettings.glassView,
            "Hybrid windows: 0 lit, 1 transmittance, 2 guide (red pane, green through), 3 depth behind in m", 0, 3);
        mParameters.Add("waterShadows", &mSettings.waterShadows,
                        "Water: points under water see the light above it in straight lines through the surface "
                        "(smooth, no caustics); off: only by the paths sampled through it (unbiased, noisy)");
        mParameters.Add("waterSunOnce", &mSettings.waterSunOnce,
                        "Water in real time: a walk in water takes the sun in straight lines at one of its scattering "
                        "events, chosen by what each would take unshadowed, not at every one (unbiased, cheaper; "
                        "accumulating: every one)");
        mParameters.Add("water", &mSettings.water,
                        "Water materials: 0 still water, a smooth surface over their colour (the plain kernels, to "
                        "compare looks and cost), 1 water (the water kernels; in real time only where the camera "
                        "sees water), 2 water by the water kernels everywhere",
                        0, 2);
        mParameters.Add("waterRoulette", &mSettings.waterRoulette,
                        "Water in real time: after a scattering event in water a path goes on with probability min(1, "
                        "this times its throughput's largest component): lower ends deep water's long walks sooner "
                        "(unbiased, noisier; accumulating and under water: 4)",
                        0.25f, 64.0f);
        mParameters.Add("waterBody", &mSettings.waterBody,
                        "Water in real time: where the camera's ray meets water farther than this (metres), the light "
                        "the water sends back up is the body's term (its reflectance over the bed, lit by the sun and "
                        "the sky above) instead of the paths through it: biased, cheap; 0 off; accumulating: off",
                        0.0f, 1e5f);
        mParameters.Add("waterMirror", &mSettings.waterMirror,
                        "Water in real time: the surface seen from the air as one mirror ray about the waves' normal "
                        "and one refracted ray under it, without a random choice: 0 off, 1 all water, 2 under NRD, "
                        "which leaves its pixels alone (but for the sea over a terrain, which has its own filter)",
                        kWaterMirrorOff, kWaterMirrorDenoised);
        mParameters.Add(
            "seaField", &mSettings.seaField,
            "The hybrid frame's rays find the sea in its waves' height field, its triangles stay out of the "
            "scene's acceleration structure (0: they meet its triangles, as the paths' rays always do)");
        mParameters.Add("seaLobe", &mSettings.seaLobe,
                        "The sea in real time: the share of the slope variance a pixel's footprint averages away that "
                        "the waves' GGX lobe takes as alpha^2 (less: a brighter far sea and a narrower glitter)",
                        0.0f, 2.0f);
        mParameters.Add("ripples", &mSettings.ripples,
                        "A scale of the materials' ripples, the small waves the wind raises on still water "
                        "(renderer::Material::ripples): 0 still water, 1 as the materials have them",
                        0.0f, 4.0f);
        mParameters.Add("waterBranchPass", &mSettings.waterBranchPass,
                        "Water: at one sample a pixel the reflection paths the water kernel splits off are traced by "
                        "a pass of their own (PathTracer.WaterBranch) instead of after the paths across");
        mParameters.Add("waterRefract", &mSettings.waterRefract,
                        "Water: in real time with hybridIndirect, the camera's paths end at their first vertex in "
                        "clear water, which Water.Refract shades with the world radiance cache (needs "
                        "waterBranchPass and waterShadows)");
        mParameters.Add("coatModel", &mSettings.coatModel,
                        "Clear coats: 1 random walk (the reference, noisy), 2 analytic approximation",
                        kCoatModelRandomWalk, kCoatModelApproximate);
        mParameters.Group("Clouds");
        mParameters.Add("cloudEvents", &mSettings.cloudEvents,
                        "Scattering events a path may take in the clouds before its light is given up", 0, 1u << 16);
        mParameters.Add("cloudMarch", &mSettings.cloudMarch.mode,
                        "Real-time clouds: ray marched into maps the paths read instead of walking through them "
                        "(0 off, 1 when not accumulating, 2 always)",
                        0, 2);
        mParameters.Add("cloudSteps", &mSettings.cloudMarch.steps,
                        "Real-time clouds: lighting samples per ray (only positive density counts)", 8, 512);
        mParameters.Add("cloudLightSamples", &mSettings.cloudMarch.lightSamples,
                        "Real-time clouds: samples towards the sun, before the cached far shadow in cumulus", 1, 12);
        mParameters.Add("cloudNeuralLight", &mSettings.cloudMarch.neuralLight,
                        "Use learned cumulus in-scattering when cloudLightSamples is 8");
        mParameters.Add("cloudNeuralSegments", &mSettings.cloudMarch.neuralSegments,
                        "Experimental longer camera steps with learned transmission and in-scattering "
                        "(requires cloudNeuralLight and cloudLightSamples=8)");
        mParameters.Add("cloudMotionStride", &mSettings.cloudMarch.motionStride,
                        "Pixels between moving cloud rays (2 for detail, 3 balanced, 4 for lower cost)", 2.0f, 4.0f);
        mParameters.Add("cloudTime", &mSettings.cloudMarch.time,
                        "Clouds: seconds of wind so far (real-time frames advance it; accumulation holds it)", 0.0f,
                        1e7f);
        mParameters.Add("cloudWindStep", &mSettings.cloudMarch.windStep,
                        "Clouds: seconds the wind blows each real-time frame (0: the clouds stand still)", 0.0f, 10.0f);
        mParameters.Group("Fog");
        FogSettings& fog = mSettings.fog;
        mParameters.Add("fog", &fog.mode,
                        "The scene's fog: 0 off, 1 tracked by the paths when accumulating and lit in froxels in real "
                        "time, 2 froxels always, 3 tracked always",
                        0, kFogTracked);
        mParameters.Add("fogTile", &fog.tile, "Fog: pixels of the render size on a froxel's side", 2, 32);
        mParameters.Add("fogSlices", &fog.slices, "Fog: froxels along a column, growing with the depth", 16, 256);
        mParameters.Add("fogNear", &fog.nearDepth,
                        "Fog: metres, the slices' scale near the camera (slice s ends at near (ratio^(s / n) - 1))",
                        0.05f, 100.0f);
        mParameters.Add("fogDistance", &fog.distance,
                        "Fog: metres of view depth the froxels reach; beyond, the height fog in closed form", 10.0f,
                        10000.0f);
        mParameters.Add("fogRate", &fog.rate,
                        "Fog: a froxel traces its rays (sun, sky, a light's shadow) every this many frames, in turn", 1,
                        16);
        mParameters.Add("fogHistory", &fog.history, "Fog: traced frames a froxel's light is kept over", 1, 256);
        mParameters.Add("fogLights", &fog.lights,
                        "Fog: light groups the froxels weigh (the brightest at the camera), one shadow ray each frame",
                        0, 16);
        mParameters.Add("fogGround", &fog.groundAlbedo,
                        "Fog: the ground's albedo for the light it sends up into the fog", 0.0f, 1.0f);
        mParameters.Add("fogMultiple", &fog.multiple,
                        "Fog: the higher orders of scattering, as a share of the single scattering's light (times the "
                        "albedo and how dense the fog is around)",
                        0.0f, 4.0f);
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
        mParameters.Group("Hybrid");
        mParameters.Add("hybrid", &mSettings.hybrid.preset,
                        "The hybrid frame (real time): the first surface rasterized, its direct light computed over "
                        "it with ray traced shadows, its GI and reflections ray traced (raster, hybridDirect and "
                        "hybridIndirect on, whatever they are set to; accumulating, the paths light every surface)");
        mParameters.Add("hybridDirect", &mSettings.hybrid.direct,
                        "Real time over the rasterized first surface: the sun's light there computed over the "
                        "sun's disc, times its visibility from rays across the disc denoised as visibility");
        mParameters.Add("hybridSunRays", &mSettings.hybrid.sunRays,
                        "Hybrid direct light: rays across the sun's disc per pixel and frame", 1, 16);
        mParameters.Add("hybridShadowRate", &mSettings.hybrid.rate,
                        "Hybrid direct light: 1 every pixel traces every frame, 2 one pixel of each 2 x 2 in turn", 1,
                        2);
        mParameters.Add("hybridShadowHistory", &mSettings.hybrid.history,
                        "Hybrid direct light: frames the sun's visibility is averaged over at most", 1, 255);
        mParameters.Add("hybridShadowFilter", &mSettings.hybrid.filter,
                        "Hybrid direct light: the visibility filter's radius as a share of the penumbra's width "
                        "(0: none)",
                        0.0f, 4.0f);
        mParameters.Add("hybridAirCell", &mSettings.hybrid.airCell,
                        "Hybrid direct light under airShadows: one pixel of each cell of this many pixels on a side "
                        "traces the air's rays a frame, in turn (1, 2 or 4), and the cells keep them over frames",
                        1, 4);
        mParameters.Add("hybridGrassShadows", &mSettings.hybrid.grassShadows,
                        "Hybrid direct light: the grass blades shade the ground and each other, marched through the "
                        "frame (they are in no TLAS: the sun's rays miss them)");
        mParameters.Group("Debug");
        mParameters.Add("furnace", &mSettings.furnace,
                        "White furnace: white materials, lights off; energy conservation shows as a flat grey image");
        mParameters.Add("debugView", &mSettings.debugView,
                        "0 lit, 1 normals, 2 base color, 3 roughness, 4 metallic, 5 depth, 6 intersection heatmap, "
                        "7 bounce heatmap, 8 direct light, 9 indirect light (GI; noisy: nrd.view=1 shows it denoised), "
                        "11 volume march steps, 12 its lighting rate, "
                        "13 volumes per ray, 15 the light an external GI adds (the "
                        "first surface's reflection of the sky and of other surfaces' light; probegi's reference), "
                        "16 / 17 that light's diffuse irradiance / pi and specular light, as if the surfaces were "
                        "white (probegi.view=2 / 3's references), 18 clustered meshes' clusters, 19 their level of "
                        "detail (blue the original triangles, to red 8 levels coarser), 20 triangles, 21 the sun's "
                        "virtual shadow pages (the level read, blue the finest; rendered this frame bright, missing "
                        "magenta), 22 alpha tests of the camera ray and its ray to the sun / debugScale (raw: opacity "
                        "micromaps' gain), 23 the hybrid's sun visibility (denoised), 24 this frame's before it, "
                        "25 the hybrid's direct light alone (with emission and the sky; without hybridDirect the "
                        "paths'), 26 / 27 the traced GI / specular light (raytracing.hybridIndirect; 16 / 17 show "
                        "their references), 28 where its specular light came from (green the screen, blue a traced "
                        "hit, red the sky, yellow the GI's ray, magenta the cache), 29 the water's transmittance from "
                        "the camera to the first surface behind its surface, 30 the layer the denoisers' guides "
                        "describe where the camera sees water (green the surface behind, blue the water's surface), "
                        "31 the sea's cascades' heights (red, green, blue: longest to shortest) and foam (white), 32 "
                        "its cut's levels (blue the finest, to red 12 coarser; dark grey: flat)",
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
        mTracer = std::make_unique<Raytracer>(context.device, mSettings);
        return mTracer->Initialize(context.shaderDir);
    }

    void AddPasses(renderer::FrameContext& context) override
    {
        if (mCaptureReset)
        {
            mTracer->ResetSampling(mCaptureFrame);
            mCaptureReset = false;
        }
        // Parameters write into mSettings; the tracer restarts accumulation when they change the image.
        RaytracerSettings& live = mTracer->MutableSettings();
        const u32 width = live.width;
        const u32 height = live.height;
        const u32 phases = live.jitterPhases;
        live = mSettings;
        live.width = width;
        live.height = height;
        live.jitterPhases = phases;
        // The hybrid preset turns its parts on without changing what they are set to: the rasterized first surface,
        // its direct light, and its GI and reflections ray traced, all in real time; accumulating, the path tracer
        // stays the reference (its camera rays traced, its paths the indirect light).
        const bool preset = mSettings.hybrid.preset;
        live.raster.enabled = mSettings.raster.enabled || (preset && !mSettings.accumulate);
        live.hybrid.direct = mSettings.hybrid.direct || preset;
        live.hybridIndirect.mode =
            preset ? std::max(mSettings.hybridIndirect.mode, kHybridIndirectRealTime) : mSettings.hybridIndirect.mode;
        // The guides cost about a tenth of the trace: only write them for a consumer (a denoiser, TAA).
        namespace slots = renderer::slots;
        // The hybrid's GI and reflections read them, and the emission guide.
        const u32 hybridMode = live.hybridIndirect.mode;
        const bool hybrid =
            hybridMode == kHybridIndirectAlways || (hybridMode == kHybridIndirectRealTime && !mSettings.accumulate);
        // The fog's froxels read the view depth.
        const u32 fogMode = mSettings.fog.mode;
        const bool fogFroxels =
            !context.scene.fog.empty() && (fogMode == kFogFroxels || (fogMode == kFogAuto && !mSettings.accumulate));
        // So does what draws the particles, in frames that have some; an accumulated image, which gives it until it is
        // complete, in scenes that may.
        const bool emitters = context.scene.desc && !context.scene.desc->particles.emitters.empty();
        live.particles = context.Consumes(slots::kParticleStates) &&
                         (context.scene.particles.runCount > 0 || (mSettings.accumulate && emitters));
        live.guides = mSettings.guides &&
                      (context.Consumes(slots::kDiffuseAlbedo) || context.Consumes(slots::kSpecularAlbedo) ||
                       context.Consumes(slots::kNormalRoughness) || context.Consumes(slots::kViewDepth) ||
                       context.Consumes(slots::kMotionVectors) || context.Consumes(slots::kEmission) ||
                       context.Consumes(slots::kSpecularHitDistance) || hybrid || fogFroxels || live.particles);
        live.specularHitDistance = live.guides && context.Consumes(slots::kSpecularHitDistance);
        live.signals = live.guides && (context.Consumes(slots::kDiffuseSignal) || live.specularHitDistance);
        live.lobeDenoiser = live.guides && context.Consumes(slots::kDiffuseSignal) &&
                            !context.Consumes(slots::kColorBeforeTransparency);
        live.transparencyGuides = live.guides && context.Consumes(slots::kColorBeforeTransparency);
        live.emissionGuide = live.guides && (context.Consumes(slots::kEmission) || hybrid);
        live.airLightGuide = live.guides && context.Consumes(slots::kAirLight);
        live.externalGi = context.Consumes(slots::kExternalGi);
        live.mirrorElsewhere = context.Consumes(slots::kMirrorSurfaces);
        live.separateMirrorSea = context.Consumes(slots::kMirrorSea);
        live.auxView = context.Consumes(slots::kAuxView);
        live.rayReconstruction = context.Consumes(slots::kRayReconstruction);
        live.motionDepth =
            live.guides && !live.accumulate && !live.rayReconstruction && context.Consumes(slots::kMotionDepth);
        mTracer->AddPasses(context.graph, context.scene, context.camera, context.blackboard, context.sceneColor);
        mSeaFieldUnfit = !mTracer->CouldUseSeaField();
        // Real-time frames advance the clouds' clock.
        mSettings.cloudMarch.time = live.cloudMarch.time;
    }

    renderer::FeatureStage GetStage() const override { return renderer::FeatureStage::Scene; }

    std::vector<std::string_view> ConsumedSlots() const override
    {
        // The sea's triangles, but for the hybrid's own frames. Asked before the frame is planned: a frame the hybrid
        // stands aside in unforeseen lacks the sea in its paths' rays, the next has its triangles.
        const bool hybrid = mSettings.hybrid.preset || (mSettings.raster.enabled && mSettings.hybrid.direct &&
                                                        mSettings.hybridIndirect.mode != kHybridIndirectOff);
        const bool field = mSettings.seaField && hybrid && !mSettings.accumulate && mSettings.water == 1 &&
                           mSettings.waterBranchPass && mSettings.waterSplit != kReSTIROff &&
                           mSettings.samplesPerPixelPerFrame == 1 && mSettings.debugView == gpu::kDebugNone &&
                           !mSeaFieldUnfit;
        return field ? std::vector<std::string_view>{} : std::vector<std::string_view>{renderer::slots::kSeaRays};
    }

    json::Value GetStatus() const override
    {
        json::Value status = json::Value::MakeObject();
        status["accumulatedSamples"] = mTracer ? mTracer->GetAccumulatedSamples() : 0u;
        status["nextSamplingFrameIndex"] = mTracer ? mTracer->GetNextSamplingFrameIndex() : 0u;
        status["converged"] = mTracer && mTracer->IsConverged();
        status["ser"] = mTracer && mTracer->UsesShaderExecutionReordering();
        status["restirDi"] = mTracer && mTracer->UsesReSTIRDI();
        status["restirGi"] = mTracer && mTracer->UsesReSTIRGI();
        status["layeredKernels"] = mTracer && mTracer->UsesLayeredKernels(); // AIR_PT_LAYERED
        status["waterKernels"] = mTracer && mTracer->UsesWaterKernels();     // AIR_PT_WATER
        status["waterRefract"] = mTracer && mTracer->UsesWaterRefract();
        status["waterMirror"] = mTracer && mTracer->UsesWaterMirror();
        status["seaField"] = mTracer && mTracer->UsesSeaField();
        status["sunAlone"] = mTracer && mTracer->UsesSunAlone();
        status["cloudMarch"] = mTracer && mTracer->UsesCloudMarch();
        status["cloudNeuralSegments"] = mTracer && mTracer->UsesCloudNeuralSegments();
        status["mirrorSea"] = mTracer && mTracer->UsesMirrorSea();
        status["hybridIndirect"] = mTracer && mTracer->UsesHybridIndirect();
        status["hybridIndirectReason"] = std::string(mTracer ? mTracer->GetHybridIndirectReason() : "");
        status["hybridIndirectRate"] = mTracer ? mTracer->GetHybridIndirectRate() : 0u; // the last frame's
        status["hybridIndirectReuse"] = mTracer && mTracer->UsesHybridIndirectReuse();  // the last frame's
        status["hybridIndirectReuseHistory"] = mTracer ? mTracer->GetHybridIndirectReuseHistory() : 0u;
        // Whether this device can run the hybrid frame (raytracing.hybrid): "yes", or "no: " and why (the editor
        // starts with it where it can).
        const char* unsupported = mTracer ? mTracer->GetHybridUnsupportedReason() : "no path tracer";
        status["hybridSupport"] = unsupported[0] == 0 ? std::string("yes") : std::string("no: ") + unsupported;
        status["volumeMarch"] = mTracer && mTracer->UsesVolumeMarch();
        status["volumeMarchLights"] = mTracer ? mTracer->GetVolumeMarchLights() : 0u;
        if (mTracer && mTracer->GetFogMode()[0] != 0)
        {
            json::Value fog = json::Value::MakeObject();
            fog["mode"] = std::string(mTracer->GetFogMode());
            json::Value froxels = json::Value::MakeArray();
            for (u32 axis = 0; axis < 3; ++axis)
            {
                froxels.Push(mTracer->GetFogFroxels(axis));
            }
            fog["froxels"] = std::move(froxels);
            fog["lights"] = mTracer->GetFogLights();
            status["fog"] = std::move(fog);
        }
        if (mTracer && (mSettings.hybrid.preset || mSettings.hybrid.direct))
        {
            // What ran of the hybrid frame, and why a part asked for did not.
            const HybridStatus& h = mTracer->GetHybridStatus();
            json::Value hybrid = json::Value::MakeObject();
            hybrid["direct"] = h.direct ? std::string("on") : std::string("off: ") + h.fallback;
            hybrid["ownFrame"] = h.ownFrame;
            hybrid["lightSample"] = h.lightSample;
            hybrid["historyResets"] = h.historyResets;
            status["hybrid"] = std::move(hybrid);
        }
        if (mTracer && mTracer->GetVirtualShadowStats().active)
        {
            status["virtualShadows"] = DescribeVirtualShadows(mTracer->GetVirtualShadowStats());
        }
        return status;
    }

private:
    RaytracerSettings mSettings;
    std::unique_ptr<Raytracer> mTracer;
    u32 mCaptureFrame = 0;
    bool mSeaFieldUnfit = false; // the last frame needed the sea's triangles (Raytracer::CouldUseSeaField)
    bool mCaptureReset = false;
};

} // namespace
} // namespace air::pt

namespace air::features
{

void Register_raytracing(renderer::FeatureRegistry& registry)
{
    registry.Register({"mirrorSea", "Restore the current mirror ocean after reconstruction",
                       [] { return std::make_unique<pt::MirrorSeaFeature>(); }});
    registry.Register(
        {"raytracing",
         "The frame: raster direct light with ray-traced GI and reflections, or path traced (the reference)",
         [] { return std::make_unique<pt::RaytracingFeature>(); }});
}

} // namespace air::features
