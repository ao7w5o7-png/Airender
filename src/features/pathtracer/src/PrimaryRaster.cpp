#include "PrimaryRaster.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace air::pt
{

namespace
{

using hlsl::float2;
using hlsl::float3;
using hlsl::float4;
using rhi::Access;

constexpr float kNearPlane = 0.005f; // metres: the camera's, of its reversed infinite depth
// How far beyond its cascade a caster towards the sun is placed in depth: farther ones are clamped onto the
// near plane (depth clamping), where they still cast.
constexpr float kCasterReach = 2000.0f;

float3 Xyz(float4 v)
{
    return float3(v.x, v.y, v.z);
}

float4 Plane(float3 n, float d)
{
    return float4(n.x, n.y, n.z, d);
}

// The camera: reversed infinite depth (the near plane over view depth), shifted by the trace's jitter so that
// pixel centres sample the rays the kernel traces (CameraRayDirection at pixel + 0.5 + jitter).
gpu::RasterView CameraView(const gpu::CameraData& c, float2 jitter, u32 width, u32 height)
{
    const float3 p = Xyz(c.position);
    const float tanHalf = c.position.w;
    const float aspect = c.forward.w;
    const float3 f = Xyz(c.forward);
    const float3 r = Xyz(c.right);
    const float3 u = Xyz(c.up);
    const float3 x = r / (tanHalf * aspect) - f * (2.0f * jitter.x / float(width));
    const float3 y = u / tanHalf + f * (2.0f * jitter.y / float(height));
    gpu::RasterView view{};
    view.clip[0] = float4(x, -hlsl::dot(x, p));
    view.clip[1] = float4(y, -hlsl::dot(y, p));
    view.clip[2] = float4(0.0f, 0.0f, 0.0f, kNearPlane);
    view.clip[3] = float4(f, -hlsl::dot(f, p));
    // The near plane and the four sides through the eye, a pixel wider for the jitter.
    const float sx = tanHalf * aspect * (1.0f + 2.0f / float(width));
    const float sy = tanHalf * (1.0f + 2.0f / float(height));
    auto side = [&](float3 n)
    {
        n = hlsl::normalize(n);
        return Plane(n, -hlsl::dot(n, p));
    };
    view.planes[0] = Plane(f, -hlsl::dot(f, p) - kNearPlane);
    view.planes[1] = side(f * sx - r);
    view.planes[2] = side(f * sx + r);
    view.planes[3] = side(f * sy - u);
    view.planes[4] = side(f * sy + u);
    view.planeCount = 5;
    return view;
}

// The sun's cascades: each a sphere around a slice of the camera's view distance (its size does not change as
// the camera turns), its centre on the map's texel grid (the shadows do not crawl as the camera moves), its
// depth from the sphere's far side to the scene's casters towards the sun.
void FitCascades(const gpu::CameraData& c, float3 sun, float3 boundsMin, float3 boundsMax, const RasterSettings& s,
                 gpu::RasterData& raster, std::vector<gpu::RasterView>& views)
{
    const u32 count = std::clamp(s.cascades, 1u, gpu::kRasterMaxCascades);
    const float resolution = float(std::max(s.shadowResolution, 64u));
    const float nearest = 0.05f;
    const float farthest = std::max(s.shadowDistance, 1.0f);
    const float3 eye = Xyz(c.position);
    const float3 forward = Xyz(c.forward);
    const float3 right = Xyz(c.right);
    const float3 up = Xyz(c.up);
    const float halfHeight = c.position.w; // per metre of depth
    const float halfWidth = c.position.w * c.forward.w;
    const float diagonal = c.position.w * std::sqrt(1.0f + c.forward.w * c.forward.w); // half diagonal per metre
    const float cosCorner = 1.0f / std::sqrt(1.0f + diagonal * diagonal); // of the frustum's corners off its axis
    const float3 ld = hlsl::normalize(sun);
    const float3 helper = std::abs(ld.y) < 0.99f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    const float3 lx = hlsl::normalize(hlsl::cross(helper, ld));
    const float3 ly = hlsl::cross(ld, lx);
    float sceneTop = -1e30f; // the scene's farthest point towards the sun
    for (u32 k = 0; k < 8; ++k)
    {
        const float3 corner((k & 1) ? boundsMax.x : boundsMin.x, (k & 2) ? boundsMax.y : boundsMin.y,
                            (k & 4) ? boundsMax.z : boundsMin.z);
        sceneTop = std::max(sceneTop, hlsl::dot(corner, ld));
    }
    raster.cascadeCount = count;
    float begin = nearest;
    for (u32 i = 0; i < count; ++i)
    {
        // Mostly logarithmic splits (practical split scheme, lambda 0.8).
        const float t = float(i + 1) / float(count);
        const float end =
            0.8f * nearest * std::pow(farthest / nearest, t) + 0.2f * (nearest + (farthest - nearest) * t);
        const float a = begin;
        const float b = end;
        const float ah = a * diagonal;
        const float bh = b * diagonal;
        // The sphere through the slice's near and far corners, its centre on the view axis.
        const float z = std::clamp((b * b - a * a + bh * bh - ah * ah) / (2.0f * (b - a)), a, b);
        float radius = std::max(std::sqrt((z - a) * (z - a) + ah * ah), std::sqrt((b - z) * (b - z) + bh * bh));
        radius = std::ceil(radius * 16.0f) / 16.0f;
        const float texel = 2.0f * radius / resolution;
        const float3 centre = eye + forward * z;
        const float cx = std::floor(hlsl::dot(centre, lx) / texel) * texel;
        const float cy = std::floor(hlsl::dot(centre, ly) / texel) * texel;
        const float cz = hlsl::dot(centre, ld);
        const float farSide = cz - radius;
        const float sunSide = std::clamp(sceneTop, cz + radius, cz + radius + kCasterReach);
        const float range = sunSide - farSide;
        raster.cascadeRows[i * 3] = float4(lx / (2.0f * radius), 0.5f - cx / (2.0f * radius));
        raster.cascadeRows[i * 3 + 1] = float4(-ly / (2.0f * radius), 0.5f + cy / (2.0f * radius));
        raster.cascadeRows[i * 3 + 2] = float4(ld / range, -farSide / range);
        raster.cascadeScale[i] = float4(texel, range, resolution, s.traceShadowEdges ? 1.0f : 0.0f);
        (&raster.cascadeEnd.x)[i] = b;
        gpu::RasterView view{};
        view.clip[0] = float4(lx / radius, -cx / radius);
        view.clip[1] = float4(ly / radius, -cy / radius);
        view.clip[2] = raster.cascadeRows[i * 3 + 2];
        view.clip[3] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        // The casters drawn: the box's, but only over the receivers the cascade shades. Those lie in the camera's
        // frustum at distances a .. b, so at depths a cos(corner angle) .. b; the sun casts along the map's
        // depth, so a caster elsewhere across the map shadows none of them. Their extent across the map,
        // widened by what the filter reaches (32 texels at most, the normal offset, a texel), bounds the
        // casters: the far cascades' boxes, square around the sphere, are mostly outside it.
        float2 footLo(1e30f);
        float2 footHi(-1e30f);
        for (const float depth : {a * cosCorner, b})
        {
            for (u32 k = 0; k < 4; ++k)
            {
                const float3 corner = eye + forward * depth + right * (((k & 1) ? 1.0f : -1.0f) * depth * halfWidth) +
                                      up * (((k & 2) ? 1.0f : -1.0f) * depth * halfHeight);
                const float x = hlsl::dot(corner, lx);
                const float y = hlsl::dot(corner, ly);
                footLo = float2(std::min(footLo.x, x), std::min(footLo.y, y));
                footHi = float2(std::max(footHi.x, x), std::max(footHi.y, y));
            }
        }
        const float reach = 35.0f * texel;
        const float2 lo(std::max(cx - radius, footLo.x - reach), std::max(cy - radius, footLo.y - reach));
        const float2 hi(std::min(cx + radius, footHi.x + reach), std::min(cy + radius, footHi.y + reach));
        // Its sides and far side; none towards the sun, whose casters are clamped onto the map.
        view.planes[0] = Plane(lx, -lo.x);
        view.planes[1] = Plane(-lx, hi.x);
        view.planes[2] = Plane(ly, -lo.y);
        view.planes[3] = Plane(-ly, hi.y);
        view.planes[4] = Plane(ld, -farSide);
        view.planeCount = 5;
        views.push_back(view);
        begin = end;
    }
}

bool SphereInView(const gpu::RasterView& view, float3 centre, float radius)
{
    for (u32 p = 0; p < view.planeCount; ++p)
    {
        if (hlsl::dot(Xyz(view.planes[p]), centre) + view.planes[p].w < -radius)
        {
            return false;
        }
    }
    return true;
}

} // namespace

PrimaryRaster::PrimaryRaster(rhi::Device& device) : mDevice(device) {}

PrimaryRaster::~PrimaryRaster()
{
    for (rhi::TextureHandle texture : {mShadowMaps, mHzb})
    {
        if (texture.IsValid())
        {
            mDevice.DestroyTexture(texture);
        }
    }
    mCull.Destroy(mDevice);
    mArgs.Destroy(mDevice);
    mHzbBuild.Destroy(mDevice);
    for (renderer::LazyGraphicsPipeline* p :
         {&mVisibilityInstances, &mVisibilityClusters, &mShadowInstances, &mShadowInstancesCutout, &mShadowClusters})
    {
        p->Destroy(mDevice);
    }
}

void PrimaryRaster::Initialize(const std::filesystem::path& shaderDir)
{
    mCull.Load(mDevice, shaderDir, "RasterCull.cs", "PathTracer.RasterCull", sizeof(gpu::RasterCullConstants));
    mArgs.Load(mDevice, shaderDir, "RasterArgs.cs", "PathTracer.RasterArgs", sizeof(gpu::RasterCullConstants));
    mHzbBuild.Load(mDevice, shaderDir, "RasterHzb.cs", "PathTracer.RasterHzb", sizeof(gpu::RasterHzbConstants));
    rhi::GraphicsPipelineDesc visibility;
    visibility.colorFormats = {rhi::Format::RG32_UINT};
    visibility.depthFormat = rhi::Format::D32_FLOAT;
    visibility.pushConstantBytes = sizeof(gpu::RasterDrawConstants);
    visibility.debugName = "PathTracer.VisibilityInstances";
    mVisibilityInstances.Load(mDevice, shaderDir, visibility, "RasterInstance.vs", "RasterInstanceIds.ps");
    visibility.debugName = "PathTracer.VisibilityClusters";
    mVisibilityClusters.Load(mDevice, shaderDir, visibility, "RasterClusters.ms", "RasterClusterIds.ps");
    rhi::GraphicsPipelineDesc shadow;
    shadow.depthFormat = rhi::Format::D32_FLOAT;
    shadow.depthClip = false; // casters beyond the near plane are clamped onto it and still cast
    shadow.pushConstantBytes = sizeof(gpu::RasterDrawConstants);
    shadow.debugName = "PathTracer.SunShadowsInstances";
    mShadowInstances.Load(mDevice, shaderDir, shadow, "RasterInstance.vs", "");
    shadow.debugName = "PathTracer.SunShadowsCutouts";
    mShadowInstancesCutout.Load(mDevice, shaderDir, shadow, "RasterInstance.vs", "RasterInstanceCutout.ps");
    shadow.debugName = "PathTracer.SunShadowsClusters";
    mShadowClusters.Load(mDevice, shaderDir, shadow, "RasterClusters.ms", "");
}

bool PrimaryRaster::IsAvailable(const renderer::GpuScene& scene) const
{
    const bool meshes =
        mVisibilityInstances.IsAvailable() && mShadowInstances.IsAvailable() && mShadowInstancesCutout.IsAvailable();
    const bool clusters = scene.framePasses == nullptr ||
                          (mDevice.GetCapabilities().meshShaders && mCull.IsAvailable() && mArgs.IsAvailable() &&
                           mVisibilityClusters.IsAvailable() && mShadowClusters.IsAvailable());
    return meshes && clusters;
}

void PrimaryRaster::UpdateInstances(const renderer::SceneDesc& desc, u64 version)
{
    if (version == mInstancesVersion && &desc == mInstancesDesc && mInstances.size() == desc.instances.size())
    {
        return;
    }
    mInstancesVersion = version;
    mInstancesDesc = &desc;
    std::vector<float3> meshLo(desc.meshes.size(), float3(1e30f));
    std::vector<float3> meshHi(desc.meshes.size(), float3(-1e30f));
    for (size_t m = 0; m < desc.meshes.size(); ++m)
    {
        for (const air::gpu::Vertex& v : desc.meshes[m].vertices)
        {
            meshLo[m] = hlsl::min(meshLo[m], v.position);
            meshHi[m] = hlsl::max(meshHi[m], v.position);
        }
    }
    mInstances.resize(desc.instances.size());
    for (size_t i = 0; i < desc.instances.size(); ++i)
    {
        const renderer::Instance& instance = desc.instances[i];
        InstanceInfo& info = mInstances[i];
        info.lo = float3(1e30f);
        info.hi = float3(-1e30f);
        for (u32 k = 0; k < 8; ++k)
        {
            const float3 p((k & 1) ? meshHi[instance.mesh].x : meshLo[instance.mesh].x,
                           (k & 2) ? meshHi[instance.mesh].y : meshLo[instance.mesh].y,
                           (k & 4) ? meshHi[instance.mesh].z : meshLo[instance.mesh].z);
            const float(&t)[3][4] = instance.transform;
            const float3 w(t[0][0] * p.x + t[0][1] * p.y + t[0][2] * p.z + t[0][3],
                           t[1][0] * p.x + t[1][1] * p.y + t[1][2] * p.z + t[1][3],
                           t[2][0] * p.x + t[2][1] * p.y + t[2][2] * p.z + t[2][3]);
            info.lo = hlsl::min(info.lo, w);
            info.hi = hlsl::max(info.hi, w);
        }
        info.indexCount = u32(desc.meshes[instance.mesh].indices.size() / 3 * 3);
        const renderer::Material& material = desc.materials[instance.material];
        info.cutout = material.alphaCutoff > 0.0f && material.textures != renderer::kNoTextures;
    }
}

void PrimaryRaster::CullInstances(const gpu::RasterView& view, std::vector<u32>& out) const
{
    out.clear();
    for (u32 i = 0; i < mInstances.size(); ++i)
    {
        const InstanceInfo& info = mInstances[i];
        if (info.indexCount > 0 &&
            SphereInView(view, (info.lo + info.hi) * 0.5f, hlsl::length(info.hi - info.lo) * 0.5f))
        {
            out.push_back(i);
        }
    }
}

PrimaryRaster::Output PrimaryRaster::AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene,
                                               const renderer::Blackboard& blackboard, const gpu::CameraData& camera,
                                               float2 jitter, u32 width, u32 height, const air::gpu::SkyData& sky,
                                               const RasterSettings& settings, gpu::RasterData& raster)
{
    namespace slots = renderer::slots;
    AIR_CHECK(scene.desc, "PrimaryRaster: the scene has no description");
    UpdateInstances(*scene.desc, scene.version);
    Output out;

    // The clusters: the scene's cuts, the camera's for its view and the coarser shadow cut for the cascades.
    const std::optional<rdg::BufferRef> drawList = blackboard.FindBuffer(slots::kClusterDrawList);
    const std::optional<rdg::BufferRef> drawCount = blackboard.FindBuffer(slots::kClusterDrawCount);
    const std::optional<rdg::BufferRef> shadowList = blackboard.FindBuffer(slots::kClusterShadowDrawList);
    const std::optional<rdg::BufferRef> shadowCount = blackboard.FindBuffer(slots::kClusterShadowDrawCount);
    const std::optional<rdg::BufferRef> clusterGroups = blackboard.FindBuffer(slots::kClusterGroups);
    const std::optional<rdg::BufferRef> clusterSlots = blackboard.FindBuffer(slots::kClusterSlots);
    const std::optional<rdg::BufferRef> clusterGeometry = blackboard.FindBuffer(slots::kClusterGeometry);
    const u32 capacity = u32(blackboard.GetValue(slots::kClusterDrawCapacity, 0.0));
    const bool clusters = drawList && drawCount && shadowList && shadowCount && clusterGroups && clusterSlots &&
                          clusterGeometry && capacity > 0 && mDevice.GetCapabilities().meshShaders;
    // Two-pass occlusion culling of the camera's clusters: the early pass draws those in front of last frame's
    // depth pyramid (as last frame's camera saw it) and defers the others; the pyramid of the early pass's
    // depth then picks the deferred ones it does not hide, which the late pass draws. A cluster is skipped
    // only when the depth of this frame's early pass hides it: what moved, turned up or was missed last frame
    // comes in the late pass, and the image is the same as without the culling.
    const bool occlusion = clusters && settings.occlusionCulling && mHzbBuild.IsAvailable();

    // The views: the camera, then the sun's cascades.
    std::vector<gpu::RasterView> views = {CameraView(camera, jitter, width, height)};
    raster = {};
    const bool sun = settings.sunShadowMaps && hlsl::dot(sky.sunRadiance, float3(1.0f)) > 0.0f;
    if (sun)
    {
        FitCascades(camera, sky.sunDirection, scene.boundsMin, scene.boundsMax, settings, raster, views);
        raster.sunTanRadius = std::tan(std::acos(std::clamp(sky.sunCosRadius, -1.0f, 1.0f)));
        raster.filterRadius = std::max(settings.shadowFilterRadius, 0.0f);
        raster.casterError = clusters ? float(blackboard.GetValue(slots::kClusterShadowError, 0.0)) : 0.0f;
    }
    const u32 viewCount = u32(views.size());

    // The sun's shadow maps persist and are rendered again only when what they show changed: the cascades
    // (placed by the camera, snapped to their texels), the camera's position (the clusters' cuts follow it)
    // and view (the casters drawn are those of the receivers it sees), the sun, the scene, the settings.
    bool renderShadows = false;
    if (sun)
    {
        const u32 cascades = raster.cascadeCount;
        const u32 resolution = u32(raster.cascadeScale[0].z);
        if (!mShadowMaps.IsValid() || mShadowSize != resolution || mShadowLayers != cascades)
        {
            if (mShadowMaps.IsValid())
            {
                mDevice.DestroyTexture(mShadowMaps);
            }
            mShadowMaps =
                mDevice.CreateTexture({.format = rhi::Format::D32_FLOAT,
                                       .width = resolution,
                                       .height = resolution,
                                       .depthOrArraySize = cascades,
                                       .usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::ShaderResource,
                                       .debugName = "PathTracer.SunShadowMaps"});
            AIR_CHECK(mShadowMaps.IsValid(), "PathTracer: out of video memory for the sun's shadow maps");
            mShadowAccess = Access::None;
            mShadowSize = resolution;
            mShadowLayers = cascades;
            mShadowKey.clear();
        }
        std::vector<float> key(reinterpret_cast<const float*>(&raster),
                               reinterpret_cast<const float*>(&raster) + sizeof(raster) / sizeof(float));
        const float3 eye = Xyz(camera.position);
        // The casters: the scene and its clustered meshes' levels of detail (GpuScene::geometryVersion).
        key.insert(key.end(), {eye.x, eye.y, eye.z, sky.sunDirection.x, sky.sunDirection.y, sky.sunDirection.z,
                               float(u32(scene.version)), float(u32(scene.version >> 32)), float(mInstances.size()),
                               float(u32(scene.geometryVersion)), float(u32(scene.geometryVersion >> 32))});
        key.insert(key.end(), {camera.forward.x, camera.forward.y, camera.forward.z, camera.forward.w, camera.up.x,
                               camera.up.y, camera.up.z, camera.position.w});
        renderShadows = key != mShadowKey;
        if (renderShadows)
        {
            mShadowKey = std::move(key);
            ++mShadowRenders;
        }
        out.shadowMaps = graph.ImportTexture(mShadowMaps, mShadowAccess, Access::SRVCompute);
        mShadowAccess = Access::SRVCompute;
    }
    // The views drawn this frame: the camera's, and the cascades' when the maps are rendered.
    const u32 drawnViews = renderShadows ? viewCount : 1;
    std::vector<std::vector<u32>> visible(drawnViews);
    for (u32 v = 0; v < drawnViews; ++v)
    {
        CullInstances(views[v], visible[v]);
    }

    // The depth pyramid persists: built from this frame's early depth, it culls next frame's early pass.
    rdg::TextureRef hzb;
    bool hzbValid = false;
    if (occlusion)
    {
        const u32 w0 = (width + 1) / 2;
        const u32 h0 = (height + 1) / 2;
        if (!mHzb.IsValid() || mHzbWidth != width || mHzbHeight != height)
        {
            if (mHzb.IsValid())
            {
                mDevice.DestroyTexture(mHzb);
            }
            mHzbMips = 1 + u32(std::floor(std::log2(float(std::max(w0, h0)))));
            mHzb =
                mDevice.CreateTexture({.format = rhi::Format::R32_FLOAT,
                                       .width = w0,
                                       .height = h0,
                                       .mipLevels = mHzbMips,
                                       .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                       .debugName = "PathTracer.RasterHzb"});
            AIR_CHECK(mHzb.IsValid(), "PathTracer: out of video memory for the visibility's depth pyramid");
            mHzbAccess = Access::None;
            mHzbWidth = width;
            mHzbHeight = height;
            mHzbValid = false;
        }
        hzbValid = mHzbValid;
        hzb = graph.ImportTexture(mHzb, mHzbAccess, Access::SRVCompute);
        mHzbAccess = Access::SRVCompute;
    }

    const u32 instancesSrv = mDevice.GetBindlessSRV(scene.instances);
    const u32 lateFirst = drawnViews * capacity; // the late pass's list in `culled`, after the views'
    rdg::BufferRef culled;
    rdg::BufferRef counts;
    rdg::BufferRef args;
    rdg::BufferRef deferred;
    gpu::RasterCullConstants cull{};
    rhi::PipelineHandle cullPipeline;
    rhi::PipelineHandle argsPipeline;
    if (clusters)
    {
        // The views, then (kRasterPreviousView) the camera's that saw the depth pyramid.
        constexpr u32 kTableViews = gpu::kRasterMaxViews + 1;
        const rdg::UploadAllocator::Allocation table = graph.AllocateUpload(sizeof(gpu::RasterView) * kTableViews, 16);
        gpu::RasterView* tableViews = static_cast<gpu::RasterView*>(table.cpu);
        std::memset(tableViews, 0, sizeof(gpu::RasterView) * kTableViews);
        std::memcpy(tableViews, views.data(), sizeof(gpu::RasterView) * viewCount);
        tableViews[gpu::kRasterPreviousView] = mHzbView;
        culled = graph.CreateBuffer({.size = u64(drawnViews + (occlusion ? 1 : 0)) * capacity * 8,
                                     .stride = 8,
                                     .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::UnorderedAccess,
                                     .debugName = "PathTracer.RasterClusters"});
        const u32 zeros[gpu::kRasterMaxViews + 3] = {};
        counts = graph.UploadBuffer({.size = sizeof(zeros),
                                     .stride = 4,
                                     .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::UnorderedAccess,
                                     .debugName = "PathTracer.RasterCounts"},
                                    zeros, sizeof(zeros));
        args = graph.CreateBuffer({.size = 16 * u64(gpu::kRasterMaxViews + 1),
                                   .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::Indirect,
                                   .debugName = "PathTracer.RasterArgs"});
        if (occlusion)
        {
            deferred =
                graph.CreateBuffer({.size = u64(capacity) * 8,
                                    .stride = 8,
                                    .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::UnorderedAccess,
                                    .debugName = "PathTracer.RasterDeferred"});
        }
        cull.capacity = capacity;
        cull.instances = instancesSrv;
        cull.views = table.srv;
        cull.viewsOffset = u32(table.offset);
        cull.viewCount = drawnViews;
        cull.viewCapacity = capacity;
        cull.hzb = air::gpu::kInvalidIndex;
        cull.hzbWidth = width;
        cull.hzbHeight = height;
        cull.hzbMips = mHzbMips;
        cull.deferred = air::gpu::kInvalidIndex;
        cull.lateFirst = lateFirst;
        cullPipeline = mCull.Get(mDevice);
        argsPipeline = mArgs.Get(mDevice);
        const rdg::BufferRef list = *drawList;
        const rdg::BufferRef listCount = *drawCount;
        const rdg::BufferRef casters = *shadowList;
        const rdg::BufferRef casterCount = *shadowCount;
        const rdg::BufferRef groups = *clusterGroups;
        const rdg::BufferRef slotTable = *clusterSlots;
        graph.AddPass(
            "PathTracer.RasterCull", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(list, Access::SRVCompute);
                b.Read(listCount, Access::SRVCompute);
                if (drawnViews > 1)
                {
                    b.Read(casters, Access::SRVCompute);
                    b.Read(casterCount, Access::SRVCompute);
                }
                b.Read(groups, Access::SRVCompute);
                b.Read(slotTable, Access::SRVCompute);
                if (hzbValid)
                {
                    b.Read(hzb, Access::SRVCompute);
                }
                b.Write(culled, Access::UAVCompute);
                b.Write(counts, Access::UAVCompute);
                if (occlusion)
                {
                    b.Write(deferred, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::RasterCullConstants c = cull;
                c.groups = ctx.SRV(groups);
                c.slots = ctx.SRV(slotTable);
                c.culled = ctx.UAV(culled);
                c.counts = ctx.UAV(counts);
                ctx.cmd.SetPipeline(cullPipeline);
                // The camera's cut into the camera's view (the early pass: those behind last frame's pyramid
                // deferred); the shadow cut into the cascades (each writes its own lists and counts: no
                // barrier between).
                c.list = ctx.SRV(list);
                c.listCount = ctx.SRV(listCount);
                c.firstView = 0;
                c.viewCount = 1;
                if (occlusion)
                {
                    c.mode = gpu::kRasterCullEarly;
                    c.hzb = hzbValid ? ctx.SRV(hzb) : air::gpu::kInvalidIndex;
                    c.deferred = ctx.UAV(deferred);
                }
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((capacity + 63) / 64, 1, 1);
                if (drawnViews > 1)
                {
                    c.mode = gpu::kRasterCullFrustum;
                    c.list = ctx.SRV(casters);
                    c.listCount = ctx.SRV(casterCount);
                    c.firstView = 1;
                    c.viewCount = drawnViews - 1;
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch((capacity + 63) / 64, 1, 1);
                }
            });
        AddArgs(graph, "PathTracer.RasterArgs", cull, argsPipeline, counts, args, 0, drawnViews);
    }

    // A view's draws: the mesh instances it sees, then its clusters.
    gpu::RasterDrawConstants base{};
    base.instances = instancesSrv;
    base.materials = mDevice.GetBindlessSRV(scene.materials);
    base.textureSets = mDevice.GetBindlessSRV(scene.textureSetTable);
    std::vector<u32> indexCounts(mInstances.size());
    std::vector<u8> cutouts(mInstances.size());
    for (size_t i = 0; i < mInstances.size(); ++i)
    {
        indexCounts[i] = mInstances[i].indexCount;
        cutouts[i] = mInstances[i].cutout ? 1 : 0;
    }
    auto declareClusters = [=](rdg::PassBuilder& b)
    {
        if (clusters)
        {
            b.Read(culled, Access::SRVCompute);
            b.Read(counts, Access::SRVCompute);
            b.Read(args, Access::IndirectArgs);
            b.Read(*clusterSlots, Access::SRVCompute);
            b.Read(*clusterGeometry, Access::SRVCompute);
        }
    };

    out.visibility = graph.CreateTexture({.format = rhi::Format::RG32_UINT,
                                          .width = width,
                                          .height = height,
                                          .usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::ShaderResource,
                                          .debugName = "PathTracer.Visibility"});
    const rdg::TextureRef depth =
        graph.CreateTexture({.format = rhi::Format::D32_FLOAT,
                             .width = width,
                             .height = height,
                             .usage = occlusion ? rhi::TextureUsage::DepthStencil | rhi::TextureUsage::ShaderResource
                                                : rhi::TextureUsage::DepthStencil,
                             .debugName = "PathTracer.VisibilityDepth"});
    const rhi::PipelineHandle visibilityClusters = clusters ? mVisibilityClusters.Get(mDevice) : rhi::PipelineHandle{};
    const gpu::RasterView cameraView = views[0];
    const rdg::TextureRef visibility = out.visibility;
    {
        const rhi::PipelineHandle instancesPipeline = mVisibilityInstances.Get(mDevice);
        graph.AddPass(
            "PathTracer.Visibility", rdg::PassFlags::Raster,
            [&](rdg::PassBuilder& b)
            {
                b.Write(visibility, Access::RenderTarget);
                b.Write(depth, Access::DepthWrite);
                declareClusters(b);
            },
            [=, list = visible[0]](rdg::PassContext& ctx)
            {
                rhi::RenderingDesc targets;
                targets.colors[0] = ctx.Get(visibility);
                targets.colorCount = 1;
                const float zero[4] = {};
                targets.clearColor = zero;
                targets.depth = ctx.Get(depth);
                targets.clearDepth = true;
                targets.depthClear = 0.0f;
                ctx.cmd.BeginRendering(targets);
                gpu::RasterDrawConstants c = base;
                std::memcpy(c.clip, cameraView.clip, sizeof(c.clip));
                if (!list.empty())
                {
                    ctx.cmd.SetPipeline(instancesPipeline);
                    for (u32 i : list)
                    {
                        c.instance = i;
                        ctx.cmd.PushConstants(&c, sizeof(c));
                        ctx.cmd.Draw(indexCounts[i], 1, 0, 0);
                    }
                }
                if (clusters)
                {
                    c.culled = ctx.SRV(culled);
                    c.counts = ctx.SRV(counts);
                    c.first = 0;
                    c.view = 0;
                    ctx.cmd.SetPipeline(visibilityClusters);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.DispatchMeshIndirect(ctx.Get(args), 0);
                }
                ctx.cmd.EndRendering();
            });
    }

    if (occlusion)
    {
        // The early depth's pyramid, a pass per mip (the graph orders their writes): mip m's texels the farthest
        // depth of 2^(m+1) x 2^(m+1) pixels.
        const rhi::PipelineHandle hzbPipeline = mHzbBuild.Get(mDevice);
        for (u32 mip = 0; mip < mHzbMips; ++mip)
        {
            gpu::RasterHzbConstants h{};
            h.fromDepth = mip == 0 ? 1 : 0;
            h.sourceWidth = ((width - 1) >> mip) + 1;
            h.sourceHeight = ((height - 1) >> mip) + 1;
            h.width = ((width - 1) >> (mip + 1)) + 1;
            h.height = ((height - 1) >> (mip + 1)) + 1;
            graph.AddPass(
                "PathTracer.RasterHzb", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    if (mip == 0)
                    {
                        b.Read(depth, Access::SRVCompute);
                    }
                    b.Write(hzb, Access::UAVCompute);
                },
                [=](rdg::PassContext& ctx)
                {
                    gpu::RasterHzbConstants c = h;
                    const rhi::TextureHandle pyramid = ctx.Get(hzb);
                    c.source = mip == 0 ? ctx.SRV(depth) : ctx.device.GetBindlessUAV(pyramid, mip - 1);
                    c.destination = ctx.device.GetBindlessUAV(pyramid, mip);
                    ctx.cmd.SetPipeline(hzbPipeline);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch((c.width + 7) / 8, (c.height + 7) / 8, 1);
                });
        }

        // The deferred clusters this frame's pyramid does not hide, into the late list, and their draws.
        const rdg::BufferRef groups = *clusterGroups;
        const rdg::BufferRef slotTable = *clusterSlots;
        graph.AddPass(
            "PathTracer.RasterCullLate", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(deferred, Access::SRVCompute);
                b.Read(hzb, Access::SRVCompute);
                b.Read(groups, Access::SRVCompute);
                b.Read(slotTable, Access::SRVCompute);
                b.Write(culled, Access::UAVCompute);
                b.Write(counts, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::RasterCullConstants c = cull;
                c.mode = gpu::kRasterCullLate;
                c.list = ctx.SRV(deferred);
                c.hzb = ctx.SRV(hzb);
                c.groups = ctx.SRV(groups);
                c.slots = ctx.SRV(slotTable);
                c.culled = ctx.UAV(culled);
                c.counts = ctx.UAV(counts);
                c.firstView = 0;
                c.viewCount = 1;
                ctx.cmd.SetPipeline(cullPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((capacity + 63) / 64, 1, 1);
            });
        AddArgs(graph, "PathTracer.RasterArgsLate", cull, argsPipeline, counts, args, gpu::kRasterLateList, 1);
        graph.AddPass(
            "PathTracer.VisibilityLate", rdg::PassFlags::Raster,
            [&](rdg::PassBuilder& b)
            {
                b.Write(visibility, Access::RenderTarget);
                b.Write(depth, Access::DepthWrite);
                declareClusters(b);
            },
            [=](rdg::PassContext& ctx)
            {
                rhi::RenderingDesc targets;
                targets.colors[0] = ctx.Get(visibility);
                targets.colorCount = 1;
                targets.depth = ctx.Get(depth);
                ctx.cmd.BeginRendering(targets);
                gpu::RasterDrawConstants c = base;
                std::memcpy(c.clip, cameraView.clip, sizeof(c.clip));
                c.culled = ctx.SRV(culled);
                c.counts = ctx.SRV(counts);
                c.first = lateFirst;
                c.view = gpu::kRasterLateList;
                ctx.cmd.SetPipeline(visibilityClusters);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchMeshIndirect(ctx.Get(args), u64(gpu::kRasterLateList) * 12);
                ctx.cmd.EndRendering();
            });
        mHzbView = cameraView;
        mHzbValid = true;
    }

    if (renderShadows)
    {
        const u32 cascades = raster.cascadeCount;
        const rhi::PipelineHandle instancesPipeline = mShadowInstances.Get(mDevice);
        const rhi::PipelineHandle cutoutPipeline = mShadowInstancesCutout.Get(mDevice);
        const rhi::PipelineHandle clustersPipeline = clusters ? mShadowClusters.Get(mDevice) : rhi::PipelineHandle{};
        const rdg::TextureRef maps = out.shadowMaps;
        graph.AddPass(
            "PathTracer.SunShadows", rdg::PassFlags::Raster,
            [&](rdg::PassBuilder& b)
            {
                b.Write(maps, Access::DepthWrite);
                declareClusters(b);
            },
            [=](rdg::PassContext& ctx)
            {
                for (u32 cascade = 0; cascade < cascades; ++cascade)
                {
                    const u32 v = cascade + 1;
                    rhi::RenderingDesc targets;
                    targets.depth = ctx.Get(maps);
                    targets.depthLayer = cascade;
                    targets.clearDepth = true;
                    targets.depthClear = 0.0f;
                    ctx.cmd.BeginRendering(targets);
                    gpu::RasterDrawConstants c = base;
                    std::memcpy(c.clip, views[v].clip, sizeof(c.clip));
                    for (int pass = 0; pass < 2; ++pass) // opaque instances, then cutouts
                    {
                        bool bound = false;
                        for (u32 i : visible[v])
                        {
                            if ((cutouts[i] != 0) != (pass == 1))
                            {
                                continue;
                            }
                            if (!bound)
                            {
                                ctx.cmd.SetPipeline(pass == 0 ? instancesPipeline : cutoutPipeline);
                                bound = true;
                            }
                            c.instance = i;
                            ctx.cmd.PushConstants(&c, sizeof(c));
                            ctx.cmd.Draw(indexCounts[i], 1, 0, 0);
                        }
                    }
                    if (clusters)
                    {
                        c.culled = ctx.SRV(culled);
                        c.counts = ctx.SRV(counts);
                        c.first = v * capacity;
                        c.view = v;
                        ctx.cmd.SetPipeline(clustersPipeline);
                        ctx.cmd.PushConstants(&c, sizeof(c));
                        ctx.cmd.DispatchMeshIndirect(ctx.Get(args), u64(v) * 12);
                    }
                    ctx.cmd.EndRendering();
                }
            });
    }
    return out;
}

void PrimaryRaster::AddArgs(rdg::RenderGraph& graph, std::string_view name, const gpu::RasterCullConstants& cull,
                            rhi::PipelineHandle pipeline, rdg::BufferRef counts, rdg::BufferRef args, u32 firstList,
                            u32 listCount)
{
    graph.AddPass(
        name, rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Write(counts, Access::UAVCompute);
            b.Write(args, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::RasterCullConstants c = cull;
            c.counts = ctx.UAV(counts);
            c.args = ctx.UAV(args);
            c.firstView = firstList;
            c.viewCount = listCount;
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(1, 1, 1);
        });
}

void PrimaryRaster::DeclareReads(rdg::PassBuilder& builder, const Output& output)
{
    builder.Read(output.visibility, Access::SRVCompute);
    if (output.shadowMaps.IsValid())
    {
        builder.Read(output.shadowMaps, Access::SRVCompute);
    }
}

} // namespace air::pt
