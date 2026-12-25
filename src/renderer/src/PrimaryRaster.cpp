#include "air/renderer/PrimaryRaster.h"
#include "air/renderer/Glass.h"

#include "air/core/Assert.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/UploadQueue.h"
#include "air/renderer/World.h"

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

// A view of positions relative to a render origin, of positions relative to another: `move` from the first origin to
// the second (a position p relative to the second lies at p + move relative to the first).
gpu::RasterView MoveRasterView(gpu::RasterView view, float3 move)
{
    for (float4& row : view.clip)
    {
        row.w += hlsl::dot(Xyz(row), move);
    }
    for (float4& plane : view.planes)
    {
        plane.w += hlsl::dot(Xyz(plane), move);
    }
    return view;
}

// The sun's cascades: each a sphere around a slice of the camera's view distance (its size does not change as
// the camera turns), its centre on the map's texel grid (the shadows do not crawl as the camera moves), its
// depth from the sphere's far side to the scene's casters towards the sun.
void FitCascades(const gpu::CameraData& c, float3 sun, float3 boundsMin, float3 boundsMax, const RasterSettings& s,
                 const renderer::WorldPosition& origin, gpu::RasterData& raster, std::vector<gpu::RasterView>& views)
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
    // The texel grid is the world's, not the GPU's coordinates' (the render origin, GpuScene::origin, moves by no
    // whole number of texels): where the origin lies across the map.
    const double ox = double(lx.x) * origin.x + double(lx.y) * origin.y + double(lx.z) * origin.z;
    const double oy = double(ly.x) * origin.x + double(ly.y) * origin.y + double(ly.z) * origin.z;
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
        const float cx = float(std::floor((double(hlsl::dot(centre, lx)) + ox) / texel) * texel - ox);
        const float cy = float(std::floor((double(hlsl::dot(centre, ly)) + oy) / texel) * texel - oy);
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

PrimaryRaster::PrimaryRaster(rhi::Device& device)
    : mDevice(device), mVirtualShadows(std::make_unique<VirtualShadowMaps>(device))
{
}

PrimaryRaster::~PrimaryRaster()
{
    for (rhi::TextureHandle texture : {mShadowMaps, mHzb})
    {
        if (texture.IsValid())
        {
            mDevice.DestroyTexture(texture);
        }
    }
    for (rhi::BufferHandle buffer :
         {mMeshlets.meshlets, mMeshlets.vertices, mMeshlets.triangles, mMeshlets.entries, mMeshlets.count})
    {
        if (buffer.IsValid())
        {
            mDevice.DestroyBuffer(buffer);
        }
    }
    mCull.Destroy(mDevice);
    mArgs.Destroy(mDevice);
    mHzbBuild.Destroy(mDevice);
    for (auto* p : VertexPipelines())
    {
        p->Destroy(mDevice);
    }
    for (auto* p : MeshPipelines())
    {
        p->Destroy(mDevice);
    }
}

void PrimaryRaster::Initialize(const std::filesystem::path& shaderDir)
{
    mCull.Load(mDevice, shaderDir, "RasterCull.cs", "Raster.Cull", sizeof(gpu::RasterCullConstants));
    mArgs.Load(mDevice, shaderDir, "RasterArgs.cs", "Raster.Args", sizeof(gpu::RasterCullConstants));
    mHzbBuild.Load(mDevice, shaderDir, "RasterHzb.cs", "Raster.Hzb", sizeof(gpu::RasterHzbConstants));
    rhi::GraphicsPipelineDesc visibility;
    visibility.colorFormats = {rhi::Format::RG32_UINT};
    visibility.depthFormat = rhi::Format::D32_FLOAT;
    visibility.pushConstantBytes = sizeof(gpu::RasterDrawConstants);
    visibility.debugName = "Raster.VisibilityInstances";
    mVisibilityInstances.Load(mDevice, shaderDir, visibility, "RasterInstance.vs", "RasterInstanceIds.ps");
    visibility.debugName = "Raster.VisibilityClusters";
    mVisibilityClusters.Load(mDevice, shaderDir, visibility, "RasterClusters.ms", "RasterClusterIds.ps");
    visibility.debugName = "Raster.VisibilityClustersCutout";
    mVisibilityClustersCutout.Load(mDevice, shaderDir, visibility, "RasterClusters.ms", "RasterClusterIdsCutout.ps");
    visibility.debugName = "Raster.VisibilityHalves";
    mVisibilityHalves.Load(mDevice, shaderDir, visibility, "RasterClusterHalves.ms", "RasterClusterIds.ps");
    visibility.debugName = "Raster.VisibilityHalvesCutout";
    mVisibilityHalvesCutout.Load(mDevice, shaderDir, visibility, "RasterClusterHalves.ms", "RasterClusterIdsCutout.ps");
    visibility.debugName = "Raster.VisibilityMeshlets";
    mVisibilityMeshlets.Load(mDevice, shaderDir, visibility, "RasterMeshlets.ms", "RasterClusterIds.ps");
    visibility.debugName = "Raster.VisibilityMeshletsCutout";
    mVisibilityMeshletsCutout.Load(mDevice, shaderDir, visibility, "RasterMeshlets.ms", "RasterClusterIdsCutout.ps");
    rhi::GraphicsPipelineDesc shadow;
    shadow.depthFormat = rhi::Format::D32_FLOAT;
    shadow.depthClip = false; // casters beyond the near plane are clamped onto it and still cast
    shadow.pushConstantBytes = sizeof(gpu::RasterDrawConstants);
    shadow.debugName = "ShadowCascades.Instances";
    mShadowInstances.Load(mDevice, shaderDir, shadow, "RasterInstance.vs", "");
    shadow.debugName = "ShadowCascades.Cutouts";
    mShadowInstancesCutout.Load(mDevice, shaderDir, shadow, "RasterInstance.vs", "RasterInstanceCutout.ps");
    shadow.debugName = "ShadowCascades.Clusters";
    mShadowClusters.Load(mDevice, shaderDir, shadow, "RasterClusters.ms", "");
    shadow.debugName = "ShadowCascades.ClustersCutout";
    mShadowClustersCutout.Load(mDevice, shaderDir, shadow, "RasterClusters.ms", "RasterClusterCutout.ps");
    mVirtualShadows->Initialize(shaderDir);
}

u32 PrimaryRaster::PrewarmGraphics()
{
    const auto prepare = [this](renderer::LazyGraphicsPipeline* p) { return p->Create(mDevice); };
    const auto vertex = VertexPipelines();
    if (!std::ranges::all_of(vertex, prepare))
    {
        return 0;
    }
    if (!mDevice.GetCapabilities().meshShaders)
    {
        return u32(vertex.size());
    }
    const auto mesh = MeshPipelines();
    if (!std::ranges::all_of(mesh, prepare))
    {
        return 0;
    }
    const u32 shadows = mVirtualShadows->PrewarmGraphics();
    return shadows ? u32(vertex.size() + mesh.size()) + shadows : 0;
}

namespace
{

// The scene's geometry is drawn by cluster, all of it or a part.
bool HasClusters(const renderer::GpuScene& scene)
{
    return scene.clustered || (scene.desc && (scene.desc->terrain || scene.desc->sea.enabled));
}

} // namespace

bool PrimaryRaster::IsAvailable(const renderer::GpuScene& scene) const
{
    if (scene.desc && scene.desc->forest)
    {
        return false; // a forest's plants are in the TLAS alone (docs/architecture.md §8.42): traced first surfaces
    }
    return MeshesAvailable() && (!HasClusters(scene) || ClustersAvailable());
}

bool PrimaryRaster::Create(const renderer::GpuScene& scene)
{
    return IsAvailable(scene) && (!HasClusters(scene) || renderer::CreatePipelines(mDevice, mCull, mArgs));
}

bool PrimaryRaster::IsAvailable() const
{
    return MeshesAvailable() && ClustersAvailable();
}

bool PrimaryRaster::MeshesAvailable() const
{
    return mVisibilityInstances.IsAvailable() && mShadowInstances.IsAvailable() && mShadowInstancesCutout.IsAvailable();
}

bool PrimaryRaster::ClustersAvailable() const
{
    return mDevice.GetCapabilities().meshShaders && mCull.IsAvailable() && mArgs.IsAvailable() &&
           mVisibilityClusters.IsAvailable() && mShadowClusters.IsAvailable() &&
           mVisibilityClustersCutout.IsAvailable() && mShadowClustersCutout.IsAvailable() &&
           mVisibilityHalves.IsAvailable() && mVisibilityHalvesCutout.IsAvailable();
}

void PrimaryRaster::UpdateInstances(const renderer::SceneDesc& desc, u64 version, bool omitPanes)
{
    if (omitPanes == mOmitPanes && version == mInstancesVersion && mInstances.size() == desc.instances.size())
    {
        return;
    }
    mOmitPanes = omitPanes;
    mInstancesVersion = version;
    ++mInstancesBuilt;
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
        if (omitPanes && renderer::IsLayerPane(material))
        {
            info.indexCount = 0;
        }
        // Cut out, or plant cards (their micromaps' holes, PlantCards.hlsli).
        info.cutout = material.IsCutout() || material.plantCards != renderer::kNoPlantCards;
        info.dynamic = desc.IsDynamic(i);
    }
    mClusterCutouts = false;
    for (size_t i = 0; desc.clusterGeometry && i < desc.clusterInstances.size(); ++i)
    {
        const renderer::ClusterInstance& in = desc.clusterInstances[i];
        for (const u32 m : desc.clusterGeometry->meshes[in.mesh].partMaterials)
        {
            mClusterCutouts = mClusterCutouts || desc.materials[in.materialBase + m].IsCutout();
        }
    }
    // A world's meshes (§8.29), whose instances stream in later.
    for (size_t mesh = 0; desc.clusterGeometry && desc.world && mesh < desc.world->materialBase.size(); ++mesh)
    {
        const u32 base = desc.world->materialBase[mesh];
        for (const u32 m : desc.clusterGeometry->meshes[mesh].partMaterials)
        {
            mClusterCutouts =
                mClusterCutouts || (base != air::gpu::kInvalidIndex && desc.materials[base + m].IsCutout());
        }
    }
    mDynamicRuns.clear();
    for (u32 i = 0; i < u32(desc.instances.size()); ++i)
    {
        if (!mInstances[i].dynamic || mInstances[i].indexCount == 0)
        {
            continue;
        }
        DynamicRun* run = mDynamicRuns.empty() ? nullptr : &mDynamicRuns.back();
        if (run && run->first + run->count == i && desc.instances[run->first].mesh == desc.instances[i].mesh)
        {
            ++run->count;
        }
        else
        {
            mDynamicRuns.push_back({.first = i, .count = 1, .indexCount = mInstances[i].indexCount});
        }
    }
}

void PrimaryRaster::CullInstances(const gpu::RasterView& view, std::vector<u32>& out) const
{
    out.clear();
    for (u32 i = 0; i < mInstances.size(); ++i)
    {
        const InstanceInfo& info = mInstances[i];
        if (info.indexCount > 0 && !info.dynamic &&
            SphereInView(view, (info.lo + info.hi) * 0.5f + mDescriptionToGpu, hlsl::length(info.hi - info.lo) * 0.5f))
        {
            out.push_back(i);
        }
    }
}

void PrimaryRaster::UpdateMeshlets(const renderer::SceneDesc& desc)
{
    if (mMeshletsBuilt == mInstancesBuilt)
    {
        return;
    }
    mMeshletsBuilt = mInstancesBuilt;
    for (rhi::BufferHandle buffer :
         {mMeshlets.meshlets, mMeshlets.vertices, mMeshlets.triangles, mMeshlets.entries, mMeshlets.count})
    {
        if (buffer.IsValid())
        {
            mDevice.DestroyBuffer(buffer);
        }
    }
    mMeshlets = {};
    // The meshes drawn, cut into meshlets once; every instance lists its mesh's (an instance of a cutout material
    // with kRasterMeshletCutout, for the draw with the alpha test).
    std::vector<u8> drawn(desc.meshes.size(), 0);
    for (size_t i = 0; i < desc.instances.size(); ++i)
    {
        drawn[desc.instances[i].mesh] = mInstances[i].indexCount > 0 ? 1 : drawn[desc.instances[i].mesh];
    }
    RasterMeshlets data;
    std::vector<u32> meshFirst(desc.meshes.size() + 1, 0);
    for (size_t m = 0; m < desc.meshes.size(); ++m)
    {
        meshFirst[m] = u32(data.meshlets.size());
        if (drawn[m] != 0)
        {
            AppendRasterMeshlets(desc.meshes[m].indices, desc.meshes[m].vertices, data);
        }
    }
    meshFirst.back() = u32(data.meshlets.size());
    std::vector<u32> entries;
    for (u32 i = 0; i < u32(desc.instances.size()); ++i)
    {
        const u32 mesh = desc.instances[i].mesh;
        const u32 cutout = mInstances[i].cutout ? gpu::kRasterMeshletCutout : 0u;
        for (u32 k = meshFirst[mesh]; k < meshFirst[mesh + 1] && mInstances[i].indexCount > 0; ++k)
        {
            entries.insert(entries.end(), {i, k | cutout});
        }
        mMeshlets.cutouts = mMeshlets.cutouts || (cutout != 0 && meshFirst[mesh + 1] > meshFirst[mesh]);
    }
    mMeshlets.entryCount = u32(entries.size() / 2);
    if (mMeshlets.entryCount == 0)
    {
        return;
    }
    renderer::UploadQueue uploads(mDevice);
    const auto upload = [&](const void* data, u64 bytes, u32 stride, std::string_view name)
    {
        const rhi::BufferHandle buffer =
            mDevice.CreateBuffer({.size = std::max<u64>(bytes, 16),
                                  .stride = stride,
                                  .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::CopyDst,
                                  .debugName = std::string(name)});
        AIR_CHECK(buffer.IsValid(), "PrimaryRaster: out of video memory for the mesh instances' meshlets");
        uploads.WriteBuffer(buffer, 0, {static_cast<const u8*>(data), size_t(bytes)});
        return buffer;
    };
    mMeshlets.meshlets = upload(data.meshlets.data(), data.meshlets.size() * sizeof(RasterMeshlet),
                                sizeof(RasterMeshlet), "Raster.Meshlets");
    mMeshlets.vertices = upload(data.vertices.data(), data.vertices.size() * 4, 4, "Raster.MeshletVertices");
    mMeshlets.triangles = upload(data.triangles.data(), data.triangles.size() * 4, 4, "Raster.MeshletTriangles");
    mMeshlets.entries = upload(entries.data(), entries.size() * 4, 8, "Raster.MeshletEntries");
    mMeshlets.count = upload(&mMeshlets.entryCount, 4, 4, "Raster.MeshletCount");
    uploads.MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
}

PrimaryRaster::Output PrimaryRaster::AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene,
                                               const renderer::Blackboard& blackboard, const gpu::CameraData& camera,
                                               float2 jitter, u32 width, u32 height, const air::gpu::SkyData& sky,
                                               const RasterSettings& settings, gpu::RasterData& raster, bool omitPanes,
                                               const Sway& sway, bool depthRead)
{
    namespace slots = renderer::slots;
    AIR_CHECK(scene.desc, "PrimaryRaster: the scene has no description");
    UpdateInstances(*scene.desc, scene.version, omitPanes);
    mDescriptionToGpu = scene.DescriptionToGpu();
    Output out;

    // The clusters: the scene's cuts, the camera's for its view and the coarser shadow cut for the cascades.
    const std::optional<rdg::BufferRef> drawList = blackboard.FindBuffer(slots::kClusterDrawList);
    const std::optional<rdg::BufferRef> drawCount = blackboard.FindBuffer(slots::kClusterDrawCount);
    const std::optional<rdg::BufferRef> shadowList = blackboard.FindBuffer(slots::kClusterShadowDrawList);
    const std::optional<rdg::BufferRef> shadowCount = blackboard.FindBuffer(slots::kClusterShadowDrawCount);
    const std::optional<rdg::BufferRef> clusterGroups = blackboard.FindBuffer(slots::kClusterGroups);
    const std::optional<rdg::BufferRef> clusterSlots = blackboard.FindBuffer(slots::kClusterSlots);
    const std::optional<rdg::BufferRef> clusterGeometry = blackboard.FindBuffer(slots::kClusterGeometry);
    // The clusters' own spheres (the culling's bounds; without them their groups').
    const std::optional<rdg::BufferRef> clusterSpheres = blackboard.FindBuffer(slots::kClusterSlotSpheres);
    const u32 cutCapacity = u32(blackboard.GetValue(slots::kClusterDrawCapacity, 0.0));
    const bool meshShaders = mDevice.GetCapabilities().meshShaders;
    // The mesh instances as meshlets, culled and drawn with the clusters (RasterMeshlets.h).
    const bool meshletPipelines = meshShaders && mCull.IsAvailable() && mArgs.IsAvailable() &&
                                  mVisibilityMeshlets.IsAvailable() && mVisibilityMeshletsCutout.IsAvailable();
    if (settings.meshlets && meshletPipelines)
    {
        UpdateMeshlets(*scene.desc);
    }
    const bool meshlets = settings.meshlets && meshletPipelines && mMeshlets.entryCount > 0 &&
                          renderer::CreatePipelines(mDevice, mCull, mArgs);
    rdg::BufferRef meshletEntryList;
    rdg::BufferRef meshletEntryCount;
    rdg::BufferRef meshletTable;
    rdg::BufferRef meshletVertexList;
    rdg::BufferRef meshletTriangleList;
    if (meshlets)
    {
        meshletEntryList = graph.ImportBuffer(mMeshlets.entries, Access::SRVCompute, Access::SRVCompute);
        meshletEntryCount = graph.ImportBuffer(mMeshlets.count, Access::SRVCompute, Access::SRVCompute);
        meshletTable = graph.ImportBuffer(mMeshlets.meshlets, Access::SRVCompute, Access::SRVCompute);
        meshletVertexList = graph.ImportBuffer(mMeshlets.vertices, Access::SRVCompute, Access::SRVCompute);
        meshletTriangleList = graph.ImportBuffer(mMeshlets.triangles, Access::SRVCompute, Access::SRVCompute);
    }
    const bool clusterCut = drawList && drawCount && shadowList && shadowCount && clusterGroups && clusterSlots &&
                            clusterGeometry && cutCapacity > 0 && meshShaders;
    // The terrain's cut (docs/architecture.md §8.30), drawn as clusters too, for the camera and the cascades alike: the
    // shaders read a terrain entry's sphere, vertices and triangles from its own buffers.
    const std::optional<rdg::BufferRef> terrainList = blackboard.FindBuffer(slots::kTerrainDrawList);
    const std::optional<rdg::BufferRef> terrainCount = blackboard.FindBuffer(slots::kTerrainDrawCount);
    const std::optional<rdg::BufferRef> terrainInfo = blackboard.FindBuffer(slots::kTerrainInfo);
    const std::optional<rdg::BufferRef> terrainVertices = blackboard.FindBuffer(slots::kTerrainVertices);
    const u32 terrainCapacity = u32(blackboard.GetValue(slots::kTerrainDrawCapacity, 0.0));
    const bool terrain =
        terrainList && terrainCount && terrainInfo && terrainVertices && terrainCapacity > 0 && meshShaders;
    // The sea's cut (docs/architecture.md §8.36), drawn as the terrain's but for the camera alone: a mover, it casts
    // into no shadow map (its shadows are traced, kFlagRasterMovers).
    const std::optional<rdg::BufferRef> seaList = blackboard.FindBuffer(slots::kOceanDrawList);
    const std::optional<rdg::BufferRef> seaCount = blackboard.FindBuffer(slots::kOceanDrawCount);
    const std::optional<rdg::BufferRef> seaInfo = blackboard.FindBuffer(slots::kOceanInfo);
    const std::optional<rdg::BufferRef> seaVertices = blackboard.FindBuffer(slots::kOceanVertices);
    const u32 seaCapacity = u32(blackboard.GetValue(slots::kOceanDrawCapacity, 0.0));
    const bool sea = seaList && seaCount && seaInfo && seaVertices && seaCapacity > 0 && meshShaders;
    const bool clusters = clusterCut || terrain || sea || meshlets;
    const u32 capacity = (clusterCut ? cutCapacity : 0) + (terrain ? terrainCapacity : 0) +
                         (sea ? seaCapacity : 0);                    // every view list's room
    const u32 meshletCapacity = meshlets ? mMeshlets.entryCount : 0; // the meshlet lists'
    // Two-pass occlusion culling of the camera's clusters: the early pass draws those in front of last frame's
    // depth pyramid (as last frame's camera saw it) and defers the others; the pyramid of the early pass's
    // depth then picks the deferred ones it does not hide, which the late pass draws. A cluster is skipped
    // only when the depth of this frame's early pass hides it: what moved, turned up or was missed last frame
    // comes in the late pass, and the image is the same as without the culling.
    const bool occlusion = clusters && settings.occlusionCulling && mHzbBuild.IsAvailable();

    // The views: the camera, then the sun's cascades.
    std::vector<gpu::RasterView> views = {CameraView(camera, jitter, width, height)};
    raster = {};
    const bool sunLight = settings.sunShadowMaps && hlsl::dot(sky.sunRadiance, float3(1.0f)) > 0.0f;
    const bool virtualShadows = sunLight && settings.virtualShadows && mVirtualShadows->Create();
    const bool sun = sunLight && !virtualShadows; // the cascades
    if (sun)
    {
        FitCascades(camera, sky.sunDirection, scene.boundsMin, scene.boundsMax, settings, scene.origin, raster, views);
        raster.sunTanRadius = std::tan(std::acos(std::clamp(sky.sunCosRadius, -1.0f, 1.0f)));
        raster.filterRadius = std::max(settings.shadowFilterRadius, 0.0f);
        raster.casterError = clusterCut ? float(blackboard.GetValue(slots::kClusterShadowError, 0.0)) : 0.0f;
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
                                       .debugName = "ShadowCascades.Maps"});
            AIR_CHECK(mShadowMaps.IsValid(), "PrimaryRaster: out of video memory for the sun's shadow maps");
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
    for (u32 v = meshlets ? 1 : 0; v < drawnViews; ++v) // (the camera's meshlets are culled on the GPU)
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
                                       .debugName = "Raster.Hzb"});
            AIR_CHECK(mHzb.IsValid(), "PrimaryRaster: out of video memory for the visibility's depth pyramid");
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
        // From this frame's render origin: after it moved, the pyramid's view seen through the move.
        tableViews[gpu::kRasterPreviousView] = MoveRasterView(mHzbView, (scene.origin - mHzbOrigin).ToFloat());
        culled = graph.CreateBuffer(
            {.size = (u64(drawnViews + (occlusion ? 1 : 0)) * capacity + u64(occlusion ? 2 : 1) * meshletCapacity) * 8,
             .stride = 8,
             .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::UnorderedAccess,
             .debugName = "Raster.Clusters"});
        const u32 zeros[2 * gpu::kRasterCounts] = {}; // the lists' entries from their start, then from their end
        counts = graph.UploadBuffer({.size = sizeof(zeros),
                                     .stride = 4,
                                     .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::UnorderedAccess,
                                     .debugName = "Raster.Counts"},
                                    zeros, sizeof(zeros));
        args = graph.CreateBuffer({.size = 12 * u64(gpu::kRasterArgsCount),
                                   .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::Indirect,
                                   .debugName = "Raster.Args"});
        if (occlusion)
        {
            deferred =
                graph.CreateBuffer({.size = u64(capacity + meshletCapacity) * 8,
                                    .stride = 8,
                                    .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::UnorderedAccess,
                                    .debugName = "Raster.Deferred"});
        }
        cull.capacity = capacity;
        cull.instances = instancesSrv;
        cull.views = table.srv;
        cull.viewsOffset = u32(table.offset);
        cull.viewCount = drawnViews;
        cull.viewCapacity = capacity;
        cull.hzb = air::gpu::kInvalidIndex;
        cull.sway = clusterCut ? sway.frame : air::gpu::kInvalidIndex;
        cull.swayOffset = sway.offset;
        cull.hzbWidth = width;
        cull.hzbHeight = height;
        cull.hzbMips = mHzbMips;
        cull.deferred = air::gpu::kInvalidIndex;
        cull.lateFirst = lateFirst;
        cull.meshlets = air::gpu::kInvalidIndex; // the passes with meshlets set it
        cull.meshletFirst = u32((drawnViews + (occlusion ? 1 : 0)) * capacity);
        cull.meshletCapacity = meshletCapacity;
        cull.spheres = air::gpu::kInvalidIndex; // the passes set it
        cullPipeline = mCull.Get(mDevice);
        argsPipeline = mArgs.Get(mDevice);
        const rdg::BufferRef list = clusterCut ? *drawList : rdg::BufferRef{};
        const rdg::BufferRef listCount = clusterCut ? *drawCount : rdg::BufferRef{};
        const rdg::BufferRef casters = clusterCut ? *shadowList : rdg::BufferRef{};
        const rdg::BufferRef casterCount = clusterCut ? *shadowCount : rdg::BufferRef{};
        const rdg::BufferRef groups = clusterCut ? *clusterGroups : rdg::BufferRef{};
        const rdg::BufferRef slotTable = clusterCut ? *clusterSlots : rdg::BufferRef{};
        const rdg::BufferRef spheres = clusterCut && clusterSpheres ? *clusterSpheres : rdg::BufferRef{};
        const rdg::BufferRef ground = terrain ? *terrainList : rdg::BufferRef{};
        const rdg::BufferRef groundCount = terrain ? *terrainCount : rdg::BufferRef{};
        const rdg::BufferRef groundInfo = terrain ? *terrainInfo : rdg::BufferRef{};
        const rdg::BufferRef water = sea ? *seaList : rdg::BufferRef{};
        const rdg::BufferRef waterCount = sea ? *seaCount : rdg::BufferRef{};
        const rdg::BufferRef waterInfo = sea ? *seaInfo : rdg::BufferRef{};
        // The culls' dispatches, a thread per entry each list holds (RasterArgs.hlsl, kRasterArgsCull).
        graph.AddPass(
            "Raster.CullArgs", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                if (clusterCut)
                {
                    b.Read(listCount, Access::SRVCompute);
                    if (drawnViews > 1)
                    {
                        b.Read(casterCount, Access::SRVCompute);
                    }
                }
                if (terrain)
                {
                    b.Read(groundCount, Access::SRVCompute);
                }
                if (sea)
                {
                    b.Read(waterCount, Access::SRVCompute);
                }
                if (meshlets)
                {
                    b.Read(meshletEntryCount, Access::SRVCompute);
                }
                b.Write(args, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::RasterCullConstants c = cull;
                c.mode = gpu::kRasterArgsCull;
                c.args = ctx.UAV(args);
                ctx.cmd.SetPipeline(argsPipeline);
                const auto dispatch = [&](rdg::BufferRef count, u32 listCapacity, u32 at)
                {
                    c.listCount = ctx.SRV(count);
                    c.capacity = listCapacity;
                    c.firstView = at;
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch(1, 1, 1);
                };
                if (clusterCut)
                {
                    dispatch(listCount, cutCapacity, gpu::kRasterCullClusters);
                    if (drawnViews > 1)
                    {
                        dispatch(casterCount, cutCapacity, gpu::kRasterCullCasters);
                    }
                }
                if (terrain)
                {
                    dispatch(groundCount, terrainCapacity, gpu::kRasterCullTerrain);
                }
                if (sea)
                {
                    dispatch(waterCount, seaCapacity, gpu::kRasterCullSea);
                }
                if (meshlets)
                {
                    dispatch(meshletEntryCount, meshletCapacity, gpu::kRasterCullMeshlets);
                }
            });
        graph.AddPass(
            "Raster.Cull", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(args, Access::IndirectArgs);
                if (clusterCut)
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
                    if (spheres.IsValid())
                    {
                        b.Read(spheres, Access::SRVCompute);
                    }
                }
                if (terrain)
                {
                    b.Read(ground, Access::SRVCompute);
                    b.Read(groundCount, Access::SRVCompute);
                    b.Read(groundInfo, Access::SRVCompute);
                }
                if (sea)
                {
                    b.Read(water, Access::SRVCompute);
                    b.Read(waterCount, Access::SRVCompute);
                    b.Read(waterInfo, Access::SRVCompute);
                }
                if (meshlets)
                {
                    b.Read(meshletEntryList, Access::SRVCompute);
                    b.Read(meshletEntryCount, Access::SRVCompute);
                    b.Read(meshletTable, Access::SRVCompute);
                }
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
                c.groups = clusterCut ? ctx.SRV(groups) : air::gpu::kInvalidIndex;
                c.slots = clusterCut ? ctx.SRV(slotTable) : air::gpu::kInvalidIndex;
                c.spheres = spheres.IsValid() ? ctx.SRV(spheres) : air::gpu::kInvalidIndex;
                c.culled = ctx.UAV(culled);
                c.counts = ctx.UAV(counts);
                c.meshlets = meshlets ? ctx.SRV(meshletTable) : air::gpu::kInvalidIndex;
                ctx.cmd.SetPipeline(cullPipeline);
                if (occlusion)
                {
                    c.hzb = hzbValid ? ctx.SRV(hzb) : air::gpu::kInvalidIndex;
                    c.deferred = ctx.UAV(deferred);
                }
                // A cut into the camera's view (the early pass: those behind last frame's pyramid deferred), then
                // into the cascades (each writes its own lists and counts: no barrier between): the clustered
                // meshes' camera and shadow cuts, the terrain's one cut.
                // (Each dispatch over the entries its list holds: RasterCullArgs.)
                const rhi::BufferHandle dispatches = ctx.Get(args);
                const auto cut = [&](rdg::BufferRef camera, rdg::BufferRef cameraCount, rdg::BufferRef shadow,
                                     rdg::BufferRef shadowCount, u32 listCapacity, u32 cameraArgs, u32 shadowArgs,
                                     bool cascades)
                {
                    c.capacity = listCapacity;
                    c.list = ctx.SRV(camera);
                    c.listCount = ctx.SRV(cameraCount);
                    c.firstView = 0;
                    c.viewCount = 1;
                    c.mode = occlusion ? gpu::kRasterCullEarly : gpu::kRasterCullFrustum;
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.DispatchIndirect(dispatches, u64(gpu::kRasterCullArgs + cameraArgs) * 12);
                    if (drawnViews > 1 && cascades)
                    {
                        c.mode = gpu::kRasterCullFrustum;
                        c.list = ctx.SRV(shadow);
                        c.listCount = ctx.SRV(shadowCount);
                        c.firstView = 1;
                        c.viewCount = drawnViews - 1;
                        ctx.cmd.PushConstants(&c, sizeof(c));
                        ctx.cmd.DispatchIndirect(dispatches, u64(gpu::kRasterCullArgs + shadowArgs) * 12);
                    }
                };
                if (clusterCut)
                {
                    cut(list, listCount, casters, casterCount, cutCapacity, gpu::kRasterCullClusters,
                        gpu::kRasterCullCasters, true);
                }
                if (terrain)
                {
                    cut(ground, groundCount, ground, groundCount, terrainCapacity, gpu::kRasterCullTerrain,
                        gpu::kRasterCullTerrain, true);
                }
                if (sea)
                {
                    cut(water, waterCount, water, waterCount, seaCapacity, gpu::kRasterCullSea, gpu::kRasterCullSea,
                        false);
                }
                if (meshlets) // the camera's only: the cascades draw the instances culled on the CPU
                {
                    cut(meshletEntryList, meshletEntryCount, meshletEntryList, meshletEntryCount, meshletCapacity,
                        gpu::kRasterCullMeshlets, gpu::kRasterCullMeshlets, false);
                }
            });
        AddArgs(graph, "Raster.Args", cull, argsPipeline, counts, args, 0, drawnViews);
    }

    // A view's draws: the mesh instances it sees, then its clusters.
    gpu::RasterDrawConstants base{};
    base.instances = instancesSrv;
    base.materials = mDevice.GetBindlessSRV(scene.materials);
    base.textureSets = mDevice.GetBindlessSRV(scene.textureSetTable);
    base.meshlets = meshlets ? mDevice.GetBindlessSRV(mMeshlets.meshlets) : air::gpu::kInvalidIndex;
    base.meshletVertices = meshlets ? mDevice.GetBindlessSRV(mMeshlets.vertices) : air::gpu::kInvalidIndex;
    base.meshletTriangles = meshlets ? mDevice.GetBindlessSRV(mMeshlets.triangles) : air::gpu::kInvalidIndex;
    base.slots = air::gpu::kInvalidIndex; // the draws of clusters set it
    base.sway = air::gpu::kInvalidIndex;  // the camera's do: the shadow maps show the plants at rest, as the rays do
    std::vector<u32> indexCounts(mInstances.size());
    std::vector<u8> cutouts(mInstances.size());
    for (size_t i = 0; i < mInstances.size(); ++i)
    {
        indexCounts[i] = mInstances[i].indexCount;
        cutouts[i] = mInstances[i].cutout ? 1 : 0;
    }
    // The clusters of cutout materials: the alpha test, at the texture coordinates and with the material their mesh
    // shader hands its pixel shader (a cascade's in a second dispatch, the camera's with the others). Only mesh shaders
    // read the slots and the geometry pool, so they stay in the compute state: a transition on this queue while
    // DirectStorage writes into the pool on its own races with its writes (the debug layer reported both queues'
    // writes; docs/architecture.md §8.33).
    const bool clusterCutouts = (clusterCut || terrain) && mClusterCutouts;
    out.clusterCutouts = clusterCutouts;
    const bool meshletCutouts = meshlets && mMeshlets.cutouts;
    auto declareClusters = [=](rdg::PassBuilder& b)
    {
        if (clusters)
        {
            b.Read(culled, Access::SRVCompute);
            b.Read(counts, Access::SRVCompute);
            b.Read(args, Access::IndirectArgs);
        }
        if (clusterCut)
        {
            b.Read(*clusterSlots, Access::SRVCompute);
            b.Read(*clusterGeometry, Access::SRVCompute);
        }
        if (terrain)
        {
            b.Read(*terrainInfo, Access::SRVCompute);
            b.Read(*terrainVertices, Access::SRVCompute);
        }
        if (sea)
        {
            b.Read(*seaInfo, Access::SRVCompute);
            b.Read(*seaVertices, Access::SRVCompute);
        }
        if (meshlets)
        {
            b.Read(meshletTable, Access::SRVCompute);
            b.Read(meshletVertexList, Access::SRVCompute);
            b.Read(meshletTriangleList, Access::SRVCompute);
        }
    };

    out.visibility = graph.CreateTexture({.format = rhi::Format::RG32_UINT,
                                          .width = width,
                                          .height = height,
                                          .usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::ShaderResource,
                                          .debugName = "Raster.Visibility"});
    const rdg::TextureRef depth =
        graph.CreateTexture({.format = rhi::Format::D32_FLOAT,
                             .width = width,
                             .height = height,
                             .usage = occlusion || virtualShadows || depthRead
                                          ? rhi::TextureUsage::DepthStencil | rhi::TextureUsage::ShaderResource
                                          : rhi::TextureUsage::DepthStencil,
                             .debugName = "Raster.VisibilityDepth"});
    // The camera's clusters, of every material: with the alpha test where the scene has cutouts. The camera's cluster
    // lists hold the sea's cut too (for the camera alone: shadow views draw no sea).
    const bool drawClusters = clusterCut || terrain || sea;
    const auto clusterPipeline = [&](renderer::LazyGraphicsPipeline& opaque, renderer::LazyGraphicsPipeline& cutout)
    { return drawClusters ? (clusterCutouts ? cutout : opaque).Get(mDevice) : rhi::PipelineHandle{}; };
    const rhi::PipelineHandle visibilityHalves = clusterPipeline(mVisibilityHalves, mVisibilityHalvesCutout);
    const rhi::PipelineHandle visibilityWhole = clusterPipeline(mVisibilityClusters, mVisibilityClustersCutout);
    const rhi::PipelineHandle visibilityMeshlets = meshlets ? mVisibilityMeshlets.Get(mDevice) : rhi::PipelineHandle{};
    const rhi::PipelineHandle visibilityMeshletsCutout =
        meshletCutouts ? mVisibilityMeshletsCutout.Get(mDevice) : rhi::PipelineHandle{};
    const bool sways = clusterCut && sway.IsValid();
    const auto declareSway = [=](rdg::PassBuilder& b)
    {
        if (sways)
        {
            b.Read(sway.windMap, Access::SRVGraphics);
            b.Read(sway.trampleMap, Access::SRVGraphics);
        }
    };
    // The camera's lists (the early pass's, or the late one's): the opaque meshlets, the clusters that split in halves
    // (two thread groups each) and the others, whose entries run backwards from their list's end (kRasterCounts), then
    // the cutout meshlets, backwards from theirs, behind the opaque ones' depth.
    const auto drawLists = [=](rdg::PassContext& ctx, gpu::RasterDrawConstants c, bool late)
    {
        c.culled = ctx.SRV(culled);
        c.counts = ctx.SRV(counts);
        c.slots = clusterCut ? ctx.SRV(*clusterSlots) : air::gpu::kInvalidIndex;
        c.sway = sways ? sway.frame : air::gpu::kInvalidIndex;
        c.swayOffset = sway.offset;
        const u32 clusterList = late ? gpu::kRasterLateList : 0;
        const u32 clusterFirst = late ? lateFirst : 0;
        const u32 meshletList = late ? gpu::kRasterMeshletLateList : gpu::kRasterMeshletList;
        const u32 meshletFirst = late ? cull.meshletFirst + meshletCapacity : cull.meshletFirst;
        const auto draw = [&](rhi::PipelineHandle pipeline, u32 list, u32 first, u32 room, u32 entries)
        {
            const bool fromEnd = entries != gpu::kRasterEntriesStart;
            c.view = list;
            c.first = fromEnd ? first + room - 1 : first;
            c.entries = entries;
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.DispatchMeshIndirect(ctx.Get(args), u64((fromEnd ? gpu::kRasterCounts : 0) + list) * 12);
        };
        if (meshlets)
        {
            draw(visibilityMeshlets, meshletList, meshletFirst, meshletCapacity, gpu::kRasterEntriesStart);
        }
        if (drawClusters)
        {
            draw(visibilityHalves, clusterList, clusterFirst, capacity, gpu::kRasterEntriesStart);
            draw(visibilityWhole, clusterList, clusterFirst, capacity, gpu::kRasterEntriesWhole);
        }
        if (meshletCutouts)
        {
            draw(visibilityMeshletsCutout, meshletList, meshletFirst, meshletCapacity, gpu::kRasterEntriesCutouts);
        }
    };
    const gpu::RasterView cameraView = views[0];
    out.depth = depth;
    std::memcpy(out.clip, cameraView.clip, sizeof(out.clip));
    out.nearPlane = kNearPlane;
    if (occlusion)
    {
        out.hzb = hzb;
        out.hzbSrv = mDevice.GetBindlessSRV(mHzb);
        out.hzbMips = mHzbMips;
    }
    const rdg::TextureRef visibility = out.visibility;
    {
        const rhi::PipelineHandle instancesPipeline = mVisibilityInstances.Get(mDevice);
        graph.AddPass(
            "Raster.Visibility", rdg::PassFlags::Raster,
            [&](rdg::PassBuilder& b)
            {
                b.Write(visibility, Access::RenderTarget);
                b.Write(depth, Access::DepthWrite);
                declareClusters(b);
                declareSway(b);
            },
            [=, list = visible[0], runs = meshlets ? std::vector<DynamicRun>{} : mDynamicRuns](rdg::PassContext& ctx)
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
                if (!list.empty() || !runs.empty())
                {
                    ctx.cmd.SetPipeline(instancesPipeline);
                    for (u32 i : list)
                    {
                        c.instance = i;
                        ctx.cmd.PushConstants(&c, sizeof(c));
                        ctx.cmd.Draw(indexCounts[i], 1, 0, 0);
                    }
                    for (const DynamicRun& run : runs)
                    {
                        c.instance = run.first;
                        ctx.cmd.PushConstants(&c, sizeof(c));
                        ctx.cmd.Draw(run.indexCount, run.count, 0, 0);
                    }
                }
                if (clusters)
                {
                    drawLists(ctx, c, false);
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
                "Raster.Hzb", rdg::PassFlags::Compute,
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
        const rdg::BufferRef groups = clusterCut ? *clusterGroups : rdg::BufferRef{};
        const rdg::BufferRef slotTable = clusterCut ? *clusterSlots : rdg::BufferRef{};
        const rdg::BufferRef spheres = clusterCut && clusterSpheres ? *clusterSpheres : rdg::BufferRef{};
        const rdg::BufferRef groundInfo = terrain ? *terrainInfo : rdg::BufferRef{};
        const rdg::BufferRef waterInfo = sea ? *seaInfo : rdg::BufferRef{};
        graph.AddPass(
            "Raster.CullLate", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(args, Access::IndirectArgs); // RasterArgs's from the early pass's counts
                b.Read(deferred, Access::SRVCompute);
                b.Read(hzb, Access::SRVCompute);
                if (clusterCut)
                {
                    b.Read(groups, Access::SRVCompute);
                    b.Read(slotTable, Access::SRVCompute);
                    if (spheres.IsValid())
                    {
                        b.Read(spheres, Access::SRVCompute);
                    }
                }
                if (terrain)
                {
                    b.Read(groundInfo, Access::SRVCompute);
                }
                if (sea)
                {
                    b.Read(waterInfo, Access::SRVCompute);
                }
                if (meshlets)
                {
                    b.Read(meshletTable, Access::SRVCompute);
                }
                b.Write(culled, Access::UAVCompute);
                b.Write(counts, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::RasterCullConstants c = cull;
                c.mode = gpu::kRasterCullLate;
                c.meshlets = meshlets ? ctx.SRV(meshletTable) : air::gpu::kInvalidIndex;
                c.list = ctx.SRV(deferred);
                c.hzb = ctx.SRV(hzb);
                c.groups = clusterCut ? ctx.SRV(groups) : air::gpu::kInvalidIndex;
                c.slots = clusterCut ? ctx.SRV(slotTable) : air::gpu::kInvalidIndex;
                c.spheres = spheres.IsValid() ? ctx.SRV(spheres) : air::gpu::kInvalidIndex;
                c.culled = ctx.UAV(culled);
                c.counts = ctx.UAV(counts);
                c.firstView = 0;
                c.viewCount = 1;
                c.capacity = capacity + meshletCapacity; // the deferred list's: clusters and meshlets
                ctx.cmd.SetPipeline(cullPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchIndirect(ctx.Get(args), u64(gpu::kRasterCullLateArgs) * 12);
            });
        AddArgs(graph, "Raster.ArgsLate", cull, argsPipeline, counts, args, gpu::kRasterLateList, 1);
        graph.AddPass(
            "Raster.VisibilityLate", rdg::PassFlags::Raster,
            [&](rdg::PassBuilder& b)
            {
                b.Write(visibility, Access::RenderTarget);
                b.Write(depth, Access::DepthWrite);
                declareClusters(b);
                declareSway(b);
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
                drawLists(ctx, c, true);
                ctx.cmd.EndRendering();
            });
        mHzbView = cameraView;
        mHzbOrigin = scene.origin;
        mHzbValid = true;
    }

    // The virtual shadow maps' pages for what the visibility buffer sees (VirtualShadowMaps).
    if (virtualShadows)
    {
        out.virtualShadows = mVirtualShadows->AddPasses(graph, scene, blackboard, camera, width, height, depth, sky,
                                                        settings.VirtualShadows(), clusterCutouts, {});
    }
    else
    {
        mVirtualShadows->SetInactive();
    }

    if (renderShadows)
    {
        const u32 cascades = raster.cascadeCount;
        const rhi::PipelineHandle instancesPipeline = mShadowInstances.Get(mDevice);
        const rhi::PipelineHandle cutoutPipeline = mShadowInstancesCutout.Get(mDevice);
        const rhi::PipelineHandle clustersPipeline =
            clusterCut || terrain ? mShadowClusters.Get(mDevice) : rhi::PipelineHandle{};
        const rhi::PipelineHandle clustersCutoutPipeline =
            clusterCutouts ? mShadowClustersCutout.Get(mDevice) : rhi::PipelineHandle{};
        const rdg::TextureRef maps = out.shadowMaps;
        graph.AddPass(
            "ShadowCascades.Render", rdg::PassFlags::Raster,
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
                    if (clusterCut || terrain)
                    {
                        c.culled = ctx.SRV(culled);
                        c.counts = ctx.SRV(counts);
                        c.slots = clusterCut ? ctx.SRV(*clusterSlots) : air::gpu::kInvalidIndex;
                        c.first = v * capacity;
                        c.view = v;
                        ctx.cmd.SetPipeline(clustersPipeline);
                        ctx.cmd.PushConstants(&c, sizeof(c));
                        ctx.cmd.DispatchMeshIndirect(ctx.Get(args), u64(v) * 12);
                        if (clusterCutouts)
                        {
                            c.entries = gpu::kRasterEntriesCutouts;
                            c.first = v * capacity + capacity - 1; // from the list's end
                            ctx.cmd.SetPipeline(clustersCutoutPipeline);
                            ctx.cmd.PushConstants(&c, sizeof(c));
                            ctx.cmd.DispatchMeshIndirect(ctx.Get(args), u64(gpu::kRasterCounts + v) * 12);
                        }
                    }
                    ctx.cmd.EndRendering();
                }
            });
    }
    return out;
}

// RasterArgs.hlsl's 8 threads: a thread per view's list, then the camera's meshlets' (the early pass's lists' also
// write the late cull's dispatch).
static_assert(gpu::kRasterMaxViews < 8);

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
            c.mode = gpu::kRasterArgsDraws;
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
    if (output.virtualShadows.IsValid())
    {
        VirtualShadowMaps::DeclareReads(builder, output.virtualShadows);
    }
}

} // namespace air::pt
