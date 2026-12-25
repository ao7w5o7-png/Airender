#pragma once

// The CPU renderers' scene (ReferenceRenderer.cpp, VolumeMarchReference.cpp): the GPU's tables in
// std::vectors, a median-split BVH over its triangles, and the hooks through which the shader code
// they share with the GPU (Integrator.hlsli and what it includes) reads them. Each renderer includes
// that code into a kernel struct of its own, derived from SceneHooks, where the shader functions
// become member functions; kernels of different AIR_PT_* configurations live in translation units of
// their own (the shader files have include guards).

#include "air/features/raytracing/Bsdf.h"
#include "air/features/raytracing/ReferenceRenderer.h"
#include "air/renderer/Fog.h"
#include "air/renderer/Sky.h"
#include "air/renderer/TextureSampling.h"
#include "air/renderer/Volume.h"
#include "air/renderer/shader/FlowShared.h"
#include "air/renderer/shader/FogShared.h"
#include "air/renderer/shader/ForestShared.h"
#include "air/renderer/shader/OceanShared.h"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/SkyShared.h"
#include "air/renderer/shader/TerrainShared.h"
#include "air/renderer/shader/VolumeShared.h"

#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/VolumeMarchShared.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <numbers>
#include <span>
#include <vector>

namespace air::pt::reference
{

using namespace air::hlsl;
using namespace air::gpu;
using namespace air::pt::gpu;

// --- BVH over world-space triangles --------------------------------------------------------------

struct Triangle
{
    float3 p0, e1, e2;
    u32 instance;
    u32 primitive;
    bool cutout; // its material is a cutout: hits go through the alpha test (Cutout.hlsli)
    u32 mask;    // its instance's TLAS mask (SceneShared.h): kInstanceMaskWater for water, else kInstanceMaskStatic
};

// The alpha test of a cutout's triangle: true where the ray passes (AlphaCutsOut).
using CutoutTest = std::function<bool(u32 instance, u32 primitive, float2 barycentrics)>;

struct Bounds
{
    float3 lo = float3(1e30f);
    float3 hi = float3(-1e30f);
    void Grow(float3 p)
    {
        lo = min(lo, p);
        hi = max(hi, p);
    }
};

struct BvhNode
{
    Bounds bounds;
    u32 first = 0; // leaf: first triangle; inner: index of the left child (right = first + 1)
    u32 count = 0; // > 0: leaf
};

class Bvh
{
public:
    explicit Bvh(std::vector<Triangle> triangles);

    // The closest hit with t in (tMin, tMax), past the triangles of instance `skip` and, with `cutout`,
    // past the holes of cutouts, among the triangles whose mask shares a bit with `mask`. anyHit: stop at the first
    // hit.
    bool Intersect(float3 origin, float3 direction, float tMax, bool anyHit, HitInfo& hit, float tMin = 0.0f,
                   u32 skip = kInvalidIndex, const CutoutTest* cutout = nullptr, u32 mask = 0xFFu) const;

private:
    void Build(u32 nodeIndex, u32 begin, u32 end);
    static bool HitsBox(const Bounds& b, float3 origin, float3 inv, float tMax);
    static bool IntersectTriangle(const Triangle& tri, float3 origin, float3 direction, float tMin, HitInfo& hit,
                                  const CutoutTest* cutout);

    std::vector<Triangle> mTriangles;
    std::vector<BvhNode> mNodes;
};

// --- Scene tables --------------------------------------------------------------------------------

struct SceneTables
{
    std::vector<InstanceData> instances; // vertexBuffer / indexBuffer = mesh index
    std::vector<u32> instanceLights;     // first light-list entry per instance
    std::vector<std::span<const Vertex>> vertices;
    std::vector<std::span<const u32>> indices;
    std::vector<MaterialData> materials;
    // The materials' textures; TextureSetData::color / surface of set i are 2 i and 2 i + 1.
    std::vector<const renderer::MaterialTextures*> textureSets;
    std::vector<LightTriangle> lights; // at least one entry, like the GPU list
    std::vector<LightTreeNode> lightTree;
    std::vector<LightGroup> lightGroups; // one per emissive instance
    double lightPower = 0.0;             // 0: no emitters (`lights` holds a placeholder)
    std::span<const float> lut;
    renderer::SkyTable sky;
    renderer::CloudVolume clouds;
    // The volumes that loaded; their VolumeData's density and majorants hold their index here.
    std::vector<renderer::VolumeResources> volumes;
    // The real-time volumes' moment shadow map of each light group (VolumeShadowLayout), for their
    // probes (VolumeExplicitGroup); empty: none.
    std::vector<u32> groupMaps;
    std::unique_ptr<Bvh> bvh;
    // The plant cards' tables (renderer::PlantCardTableWords); MaterialData::plantCards holds their index here.
    std::vector<std::vector<u32>> plantCards;
    // The currents of running water (renderer::FlowMapWords); MaterialData::flow holds their index here.
    std::vector<std::vector<u32>> flows;
    renderer::Wind wind;        // the scene's, for its ripples (Ripples.hlsli)
    std::vector<FogMedium> fog; // the fog's media but the gases (renderer::MakeFogMedia)
};

// The tables of a scene that passes renderer::Validate, its BVH included.
SceneTables BuildSceneTables(const renderer::SceneDesc& scene);

CameraData ToCameraData(const renderer::Camera& camera, float aspect);

// The sky the integrator sees and the scale from its radiance to the image: the camera's exposure, or
// in the furnace (as the GPU path tracer has it) a uniform sky and no sun, mapped to 0.18.
struct ReferenceLighting
{
    SkyData sky;
    float exposure = 1.0f;
};

ReferenceLighting LightingFor(const SceneTables& tables, const renderer::Camera& camera,
                              const ReferenceSettings& settings);

// A kernel's IntegratorParams for the settings, with `flags` besides the furnace and NEE's.
template <typename Params>
Params MakeParams(const SceneTables& tables, const ReferenceSettings& settings, const SkyData& sky, u32 flags)
{
    Params params{};
    params.sky = sky;
    params.clouds = tables.clouds.data;
    params.volumeCount = u32(tables.volumes.size());
    params.volumeTable = 0;
    params.fogCount = u32(tables.fog.size()); // tracked, as the GPU's accumulating volume kernel does
    params.fogTable = 0;
    params.fogSunLayer = 0;
    params.fogDrift = float3(0.0f, 0.0f, 0.0f);
    params.textureSets = 0;
    params.particleShade = kInvalidIndex;
    params.coatFrameSeed = 0;
    params.coatModel = settings.coatModel;
    params.subsurfaceModel = settings.subsurfaceModel;
    params.cloudEvents = settings.cloudEvents;
    params.volumeEvents = settings.volumeEvents;
    params.sunAlone = false; // (under an external GI alone)
    params.lightCount = tables.lightPower > 0.0 ? u32(tables.lights.size()) : 0u;
    params.maxBounces = settings.maxBounces;
    params.flags = flags | (settings.furnace ? kFlagFurnace : 0u) | (settings.nextEventEstimation ? 0u : kFlagNoNee) |
                   (settings.waterShadows ? 0u : kFlagWaterBlocked) | (settings.hybridDirect ? kFlagHybridDirect : 0u) |
                   (settings.airShadows ? kFlagAirShadows : 0u) | (settings.waterSunOnce ? kFlagWaterSunOnce : 0u) |
                   (settings.waterMirror ? kFlagWaterSplit : 0u);
    if (std::ranges::any_of(tables.materials, [](const auto& m) { return m.waterIor < 0.0f; }))
    {
        params.flags |= kFlagThinGlass;
    }
    params.lightTreeBounces = settings.lightTreeBounces;
    params.regularization = settings.regularization;
    params.pixelSpread = 0.0f; // the textures at level 0, as accumulating
    params.seaLobe = 0.0f;     // (no footprint: no lobe)
    params.sunCentre = settings.waterMirror;
    params.waterMirror = settings.waterMirror ? kWaterMirrorSea | kWaterMirrorBodies : 0u;
    if constexpr (requires { params.rippleWind; })
    {
        // The ripples as the GPU's when it accumulates from its first frame: their clock at its start, the gusts'
        // patches where they began.
        const double heading = double(tables.wind.heading) * (std::numbers::pi / 180.0);
        params.rippleHeading = float2(float(std::cos(heading)), float(std::sin(heading)));
        params.rippleTime = 0.0f;
        params.rippleWind = std::max(tables.wind.speed, 0.0f);
        params.rippleDrift = float2(0.0f, 0.0f);
        params.rippleGusts = std::clamp(tables.wind.gustiness, 0.0f, 1.0f);
        params.rippleScale = 1.0f;
    }
    if constexpr (requires { params.waterCamera; })
    {
        params.waterCamera = kInvalidIndex; // the air (water kernels: set from the camera by the caller)
        params.waterRoulette = settings.waterRoulette;
        params.waterBody = 0.0f; // (real time only)
    }
    return params;
}

// The integrator's hooks on the tables.
struct SceneHooks
{
    const SceneTables& tables;

    float BsdfLutLoad(uint index) const { return tables.lut[index]; }
    InstanceData LoadInstance(uint instance) const { return tables.instances[instance]; }
    uint LoadInstanceLight(uint instance) const { return tables.instanceLights[instance]; }
    uint LoadIndex(InstanceData instance, uint index) const { return tables.indices[instance.indexBuffer][index]; }
    Vertex LoadVertex(InstanceData instance, uint index) const { return tables.vertices[instance.vertexBuffer][index]; }
    // The CPU tables hold meshes only: clustered meshes are drawn by the GPU (ClusterScene).
    void LoadHitTriangle(InstanceData instance, HitInfo hit, float3 /*direction*/, Vertex& v0, Vertex& v1, Vertex& v2,
                         uint& material, float2& barycentrics) const
    {
        barycentrics = hit.barycentrics;
        LoadTriangle(instance, hit.primitive, v0, v1, v2, material);
    }
    void LoadTriangle(InstanceData instance, uint primitive, Vertex& v0, Vertex& v1, Vertex& v2, uint& material) const
    {
        v0 = LoadVertex(instance, LoadIndex(instance, primitive * 3u));
        v1 = LoadVertex(instance, LoadIndex(instance, primitive * 3u + 1u));
        v2 = LoadVertex(instance, LoadIndex(instance, primitive * 3u + 2u));
        material = instance.materialIndex;
    }
    // The terrain is drawn by the GPU alone (docs/architecture.md §8.30): the reference renders no terrain.
    bool TerrainMaterialSample(InstanceData /*instance*/, float3 /*position*/, float /*footprint*/, bool /*coarse*/,
                               float3& /*baseColor*/, float& /*roughness*/, float3& /*normal*/) const
    {
        return false;
    }
    // The sea likewise (docs/architecture.md §8.36): the reference renders no sea (aircli reference refuses one).
    void OceanMaterialSample(InstanceData /*instance*/, float2 /*rest*/, float3 /*displaced*/, float /*footprint*/,
                             float3& normal, float& slopeVariance, float& foam, float3 /*absorption*/,
                             float3& foamAlbedo) const
    {
        normal = float3(0.0f, 1.0f, 0.0f);
        slopeVariance = 0.0f;
        foam = 0.0f;
        foamAlbedo = float3(1.0f, 1.0f, 1.0f);
    }
    float OceanTriangleSlopeVariance(InstanceData /*instance*/, uint /*primitive*/, float2 /*rest*/) const
    {
        return 0.0f;
    }
    MaterialData LoadMaterial(uint material) const { return tables.materials[material]; }
    uint PlantCardLoad(uint table, uint byteOffset) const { return tables.plantCards[table][byteOffset / 4]; }
    uint FlowLoad(uint map, uint byteOffset) const { return tables.flows[map][byteOffset / 4]; }
    TextureSetData LoadTextureSet(uint /*table*/, uint set) const
    {
        // The reference samples level zero and needs no normal spread table.
        const uint unused = air::gpu::kInvalidIndex;
        return {set * 2, set * 2 + 1, unused, unused, unused};
    }
    float4 MaterialTextureSample(uint texture, float2 uv) const
    {
        const renderer::MaterialTextures& t = *tables.textureSets[texture / 2];
        const bool color = texture % 2 == 0;
        return renderer::SampleTexture2DWrapRGBA8(color ? t.color.data() : t.surface.data(), t.width, t.height, color,
                                                  uv.x, uv.y);
    }
    // Filtered texturing is the GPU's in real time (kFlagTextureFilter): here level 0, as when accumulating.
    float4 MaterialTextureSampleGrad(uint texture, float2 uv, float2 /*dx*/, float2 /*dy*/) const
    {
        return MaterialTextureSample(texture, uv);
    }
    float MaterialNormalSpread(uint /*texture*/, float2 /*uv*/, float2 /*dx*/, float2 /*dy*/) const { return 0.0f; }
    LightTriangle LoadLight(uint light) const { return tables.lights[light]; }
    LightTreeNode LoadLightNode(uint node) const { return tables.lightTree[node]; }
    float3 SkyTableLoad(uint texel) const
    {
        const std::vector<float>& t = tables.sky.radiance;
        return float3(t[texel * 3], t[texel * 3 + 1], t[texel * 3 + 2]);
    }
    float4 AerialInscatterSample(SkyData s, float3 uvw) const
    {
        return renderer::SampleTexture3DClamped(tables.sky.aerialInscatter.data(), tables.sky.aerialWidth,
                                                tables.sky.aerialHeight, s.aerialSlices, uvw.x, uvw.y, uvw.z);
    }
    float4 AerialTransmittanceSample(SkyData s, float3 uvw) const
    {
        return renderer::SampleTexture3DClamped(tables.sky.aerialTransmittance.data(), tables.sky.aerialWidth,
                                                tables.sky.aerialHeight, s.aerialSlices, uvw.x, uvw.y, uvw.z);
    }
#define AIR_SKY_AERIAL_PARTS 1 // NOLINT(cppcoreguidelines-macro-usage): the air's light by where it comes from
    float4 AerialMultipleSample(SkyData s, float3 uvw) const
    {
        return renderer::SampleTexture3DClamped(tables.sky.aerialMultiple.data(), tables.sky.aerialWidth,
                                                tables.sky.aerialHeight, s.aerialSlices, uvw.x, uvw.y, uvw.z);
    }
    float CloudBaseSample(CloudData c, float3 uvw) const
    {
        return renderer::SampleTexture3D(tables.clouds.base.data(), c.gridX, c.gridZ, c.gridY + 2, uvw.x, uvw.y, uvw.z);
    }
    float CloudDetailSample(CloudData /*c*/, float3 uvw) const
    {
        const u32 n = tables.clouds.detailSize;
        return renderer::SampleTexture3D(tables.clouds.detail.data(), n, n, n, uvw.x, uvw.y, uvw.z);
    }
    float CloudMajorantLoad(CloudData /*c*/, uint cell) const { return tables.clouds.majorants[cell]; }
    // The real-time clouds' maps (kFlagCloudMaps) are the GPU's: the reference walks through the clouds.
    float CloudShadowSample(CloudData /*c*/, float2 /*uv*/) const { return 0.0f; }
    float4 CloudSkySample(CloudData /*c*/, float2 /*uv*/) const { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    float ParticleSunTransmittance(uint /*shade*/, float3 /*p*/) const { return 1.0f; } // (the particles are the GPU's)
    VolumeData LoadVolume(uint /*table*/, uint index) const { return tables.volumes[index].data; }
    FogMedium LoadFogMedium(uint /*table*/, uint index) const { return tables.fog[index]; }
    float FogGridSample(FogMedium /*m*/, float3 /*uvw*/) const { return 0.0f; } // no gases on the CPU
    float VolumeDensitySample(VolumeData v, float3 uvw) const
    {
        return renderer::SampleTexture3DClampedR16(tables.volumes[v.density].density.data(), v.sizeX + 2, v.sizeY + 2,
                                                   v.sizeZ + 2, uvw.x, uvw.y, uvw.z);
    }
    float VolumeMajorantLoad(VolumeData v, uint cell) const { return tables.volumes[v.majorants].majorants[cell]; }
    // NOLINTBEGIN(readability-identifier-naming)
#include "air/renderer/shader/Cutout.hlsli"
    // NOLINTEND(readability-identifier-naming)
    HitInfo TraceClosest(float3 origin, float3 direction, uint /*bounce*/)
    {
        HitInfo hit{};
        const CutoutTest cutout = [this](u32 i, u32 p, float2 b) { return AlphaCutsOut(0, i, p, b); };
        tables.bvh->Intersect(origin, direction, 1e30f, false, hit, 0.0f, kInvalidIndex, &cutout);
        return hit;
    }
    bool TraceVisible(float3 origin, float3 direction, float tMax)
    {
        HitInfo hit{};
        const CutoutTest cutout = [this](u32 i, u32 p, float2 b) { return AlphaCutsOut(0, i, p, b); };
        return !tables.bvh->Intersect(origin, direction, tMax, true, hit, 0.0f, kInvalidIndex, &cutout);
    }
    bool TraceVisibleMasked(float3 origin, float3 direction, float tMax, uint mask)
    {
        HitInfo hit{};
        const CutoutTest cutout = [this](u32 i, u32 p, float2 b) { return AlphaCutsOut(0, i, p, b); };
        return !tables.bvh->Intersect(origin, direction, tMax, true, hit, 0.0f, kInvalidIndex, &cutout, mask);
    }
    HitInfo TraceClosestMasked(float3 origin, float3 direction, float tMax, uint mask)
    {
        HitInfo hit{};
        const CutoutTest cutout = [this](u32 i, u32 p, float2 b) { return AlphaCutsOut(0, i, p, b); };
        tables.bvh->Intersect(origin, direction, tMax, false, hit, 0.0f, kInvalidIndex, &cutout, mask);
        if (!hit.hit)
        {
            hit.t = -1.0f;
        }
        return hit;
    }
    // The shadow maps of the rasterized first surface are the GPU's: the reference traces the sun's shadow.
    float SunVisibility(float3 origin, float3 direction, float3 /*normal*/, uint /*bounce*/)
    {
        return TraceVisible(origin, direction, 1e30f) ? 1.0f : 0.0f;
    }
    // Its scene has no sea but as triangles, which the shadow rays meet.
    bool WavesHideSun(float3 /*origin*/, float3 /*direction*/) { return false; }
};

// --- The real-time volumes' probes (VolumeProbes.hlsl), traced by ReferenceRenderer.cpp's kernel ----

// The light a probe holds: L1 spherical harmonics of the radiance arriving there, per colour channel.
struct ProbeLight
{
    float4 red;
    float4 green;
    float4 blue;
};

// The mean over `frames` frames of the probes of `volumes` (kVolumeProbes each, in their order), as
// the GPU's running mean of them accumulates; `tables.groupMaps` tells which light groups the march
// lights the volumes with itself.
std::vector<ProbeLight> TraceVolumeProbes(const SceneTables& tables, const ReferenceSettings& settings,
                                          const SkyData& sky, std::span<const VolumeMarchData> volumes, u32 frames);

} // namespace air::pt::reference
