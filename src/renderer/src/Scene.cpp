#include "air/renderer/Scene.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/FlowMap.h"
#include "air/renderer/Glass.h"
#include "air/renderer/OpacityMicromaps.h"
#include "air/renderer/PlantCards.h"
#include "air/renderer/World.h"
#include "air/renderer/detail/ParallelFor.h"
#include "air/renderer/shader/ForestShared.h"

#include "BodyScene.h"
#include "ClusterScene.h"
#include "DynamicScene.h"
#include "FigureScene.h"
#include "ForestScene.h"
#include "OceanScene.h"
#include "ParticleScene.h"
#include "TerrainScene.h"
#include "WorldStreamer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <numbers>
#include <span>

namespace air::renderer
{

using rhi::Access;
using rhi::Barrier;
using rhi::BufferUsage;
using rhi::MemoryLocation;

namespace
{

constexpr u32 kBodiesPerPartition = 1024; // of a partitioned TLAS, those the particles are to wear

// Rows of the inverse transpose of the upper 3x3 (cofactor matrix / determinant). False: it leaves a thing no volume.
bool NormalMatrix(const float m[3][4], hlsl::float4 out[3])
{
    const float3 r0(m[0][0], m[0][1], m[0][2]);
    const float3 r1(m[1][0], m[1][1], m[1][2]);
    const float3 r2(m[2][0], m[2][1], m[2][2]);
    const float3 c0 = hlsl::cross(r1, r2);
    const float3 c1 = hlsl::cross(r2, r0);
    const float3 c2 = hlsl::cross(r0, r1);
    const float det = hlsl::dot(r0, c0);
    // Beside the box that its axes would span: a part may be modelled in units of a few micrometres.
    float box = 1.0f;
    for (int axis = 0; axis < 3; ++axis)
    {
        box *= hlsl::length(float3(m[0][axis], m[1][axis], m[2][axis]));
    }
    if (!std::isnormal(det) || !(std::abs(det) > 1e-6f * box))
    {
        return false;
    }
    const float inv = 1.0f / det;
    out[0] = {c0 * inv, 0.0f};
    out[1] = {c1 * inv, 0.0f};
    out[2] = {c2 * inv, 0.0f};
    return true;
}

hlsl::float4 Row(const float m[3][4], int r)
{
    return {m[r][0], m[r][1], m[r][2], m[r][3]};
}

void WriteBuffer(rhi::Device& device, rhi::BufferHandle buffer, const void* data, u64 size)
{
    void* mapped = device.GetMappedPointer(buffer);
    AIR_CHECK(mapped, "buffer is not host visible");
    std::memcpy(mapped, data, size);
}

} // namespace

void ForestPlantTransform(const ForestPlant& plant, float out[3][4])
{
    gpu::PlantPartData rest{};
    rest.rest0 = {1.0f, 0.0f, 0.0f, 0.0f};
    rest.rest1 = {0.0f, 1.0f, 0.0f, 0.0f};
    rest.rest2 = {0.0f, 0.0f, 1.0f, 0.0f};
    const gpu::PlantRows rows = gpu::PlantInstanceRows({plant.x, plant.y, plant.z, plant.model}, rest, float3(0.0f));
    const hlsl::float4 r[3] = {rows.object0, rows.object1, rows.object2};
    for (int i = 0; i < 3; ++i)
    {
        out[i][0] = r[i].x;
        out[i][1] = r[i].y;
        out[i][2] = r[i].z;
        out[i][3] = r[i].w;
    }
}

bool ValidInstanceTransform(const float m[3][4])
{
    hlsl::float4 n[3];
    if (!NormalMatrix(m, n))
    {
        return false;
    }
    for (size_t i = 0; i < 3; ++i)
    {
        if (!std::isfinite(m[i][3]) || !std::isfinite(n[i].x) || !std::isfinite(n[i].y) || !std::isfinite(n[i].z))
        {
            return false;
        }
    }
    return true;
}

float3 TransformPoint(const float m[3][4], float3 p)
{
    return {m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
            m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
            m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3]};
}

namespace
{

float EmittedLuminance(const SceneDesc& desc, const Instance& instance)
{
    return hlsl::dot(desc.materials[instance.material].ToGpu().emission, float3(0.2126f, 0.7152f, 0.0722f));
}

} // namespace

std::vector<u32> FirstLightIndices(const SceneDesc& desc)
{
    std::vector<u32> first;
    u32 next = 0;
    for (const Instance& instance : desc.instances)
    {
        if (EmittedLuminance(desc, instance) > 0.0f)
        {
            first.push_back(next);
            next += u32(desc.meshes[instance.mesh].indices.size() / 3);
        }
        else
        {
            first.push_back(gpu::kInvalidIndex);
        }
    }
    return first;
}

namespace
{

// A TLAS instance as the GPU builds TLAS from them (D3D12_RAYTRACING_INSTANCE_DESC's layout).
void PackTlasInstance(const rhi::TlasInstance& t, u64 address, u8* out)
{
    u32 words[16] = {};
    std::memcpy(words, t.transform, sizeof(t.transform));
    words[12] = (t.instanceId & 0xFFFFFF) | (t.mask & 0xFF) << 24;
    words[13] = (t.hitGroupOffset & 0xFFFFFF) |
                (rhi::kTlasInstanceFlagCullDisable | (t.opaque           ? rhi::kTlasInstanceFlagForceOpaque
                                                      : t.forceNonOpaque ? rhi::kTlasInstanceFlagForceNonOpaque
                                                                         : 0u))
                    << 24;
    words[14] = u32(address);
    words[15] = u32(address >> 32);
    std::memcpy(out, words, sizeof(words));
}

} // namespace

gpu::InstanceData MakeInstanceData(const Instance& in, u32 vertexBuffer, u32 indexBuffer)
{
    gpu::InstanceData data{};
    data.vertexBuffer = vertexBuffer;
    data.indexBuffer = indexBuffer;
    data.materialIndex = in.material;
    data.flags = 0;
    data.objectToWorld0 = Row(in.transform, 0);
    data.objectToWorld1 = Row(in.transform, 1);
    data.objectToWorld2 = Row(in.transform, 2);
    hlsl::float4 normal[3];
    AIR_CHECK(NormalMatrix(in.transform, normal), "instance transform is singular");
    data.normalToWorld0 = normal[0];
    data.normalToWorld1 = normal[1];
    data.normalToWorld2 = normal[2];
    data.previousToWorld0 = data.objectToWorld0;
    data.previousToWorld1 = data.objectToWorld1;
    data.previousToWorld2 = data.objectToWorld2;
    return data;
}

// Probability proportional to emitted power, so bright and large emitters get most light samples.
std::vector<gpu::LightTriangle> BuildLightTriangles(const SceneDesc& desc, double* totalPowerOut)
{
    std::vector<gpu::LightTriangle> lights;
    double totalPower = 0.0;
    u32 group = 0;
    for (size_t i = 0; i < desc.instances.size(); ++i)
    {
        const Instance& in = desc.instances[i];
        const Mesh& mesh = desc.meshes[in.mesh];
        const gpu::MaterialData material = desc.materials[in.material].ToGpu();
        const float luminance = EmittedLuminance(desc, in);
        if (luminance <= 0.0f)
        {
            continue; // not in the list (FirstLightIndices maps it to kInvalidIndex)
        }
        const u32 thisGroup = group++;
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3)
        {
            gpu::LightTriangle light{};
            const float3 p0 = TransformPoint(in.transform, mesh.vertices[mesh.indices[t]].position);
            const float3 p1 = TransformPoint(in.transform, mesh.vertices[mesh.indices[t + 1]].position);
            const float3 p2 = TransformPoint(in.transform, mesh.vertices[mesh.indices[t + 2]].position);
            light.p0 = p0;
            light.e1 = p1 - p0;
            light.e2 = p2 - p0;
            light.area = 0.5f * hlsl::length(hlsl::cross(light.e1, light.e2));
            light.radiance = material.emission;
            light.group = thisGroup;
            // Power of a one-sided Lambertian emitter, L * A * pi; normalized below.
            light.probability = luminance * light.area * std::numbers::pi_v<float>;
            totalPower += light.probability;
            lights.push_back(light);
        }
    }
    // Normalize, then build the alias table (Vose): every entry ends up with a threshold and an alias
    // such that drawing an entry uniformly and keeping it with probability `aliasThreshold` selects
    // light j with exactly probability[j]. Doubles keep the redistribution exact for large lists.
    const size_t count = lights.size();
    std::vector<double> scaled(count);
    std::vector<u32> small;
    std::vector<u32> large;
    for (size_t i = 0; i < count; ++i)
    {
        const double p = totalPower > 0.0 ? lights[i].probability / totalPower : 0.0;
        lights[i].probability = float(p);
        lights[i].aliasThreshold = 1.0f;
        lights[i].alias = u32(i);
        scaled[i] = p * double(count);
        (scaled[i] < 1.0 ? small : large).push_back(u32(i));
    }
    while (!small.empty() && !large.empty())
    {
        const u32 s = small.back();
        small.pop_back();
        const u32 l = large.back();
        lights[s].aliasThreshold = float(scaled[s]);
        lights[s].alias = l;
        scaled[l] -= 1.0 - scaled[s];
        if (scaled[l] < 1.0)
        {
            large.pop_back();
            small.push_back(l);
        }
    }
    // Whatever is left is 1 up to rounding: keep itself.
    for (u32 i : small)
    {
        lights[i].aliasThreshold = 1.0f;
    }
    for (u32 i : large)
    {
        lights[i].aliasThreshold = 1.0f;
    }
    if (totalPowerOut)
    {
        *totalPowerOut = totalPower;
    }
    return lights;
}

std::vector<gpu::LightGroup> BuildLightGroups(const std::vector<gpu::LightTriangle>& lights, const SceneDesc& desc)
{
    std::vector<u32> instances; // the emissive ones, one per group
    for (size_t i = 0; i < desc.instances.size(); ++i)
    {
        if (EmittedLuminance(desc, desc.instances[i]) > 0.0f)
        {
            instances.push_back(u32(i));
        }
    }
    std::vector<gpu::LightGroup> groups;
    for (size_t first = 0; first < lights.size();)
    {
        size_t end = first;
        double area = 0.0;
        double centre[3] = {};
        double radiance[3] = {};
        float3 normalArea(0.0f);
        while (end < lights.size() && lights[end].group == lights[first].group)
        {
            const gpu::LightTriangle& t = lights[end++];
            const float3 c = t.p0 + (t.e1 + t.e2) * (1.0f / 3.0f);
            area += t.area;
            centre[0] += double(c.x) * t.area;
            centre[1] += double(c.y) * t.area;
            centre[2] += double(c.z) * t.area;
            radiance[0] += double(t.radiance.x) * t.area;
            radiance[1] += double(t.radiance.y) * t.area;
            radiance[2] += double(t.radiance.z) * t.area;
            normalArea += hlsl::cross(t.e1, t.e2) * 0.5f;
        }
        gpu::LightGroup g{};
        if (area > 0.0)
        {
            g.centre = float3(float(centre[0] / area), float(centre[1] / area), float(centre[2] / area));
            g.radiance = float3(float(radiance[0] / area), float(radiance[1] / area), float(radiance[2] / area));
        }
        else
        {
            g.centre = lights[first].p0;
            g.radiance = lights[first].radiance;
        }
        g.area = float(area);
        g.normalArea = normalArea;
        g.firstLight = u32(first);
        g.lightCount = u32(end - first);
        for (size_t i = first; i < end; ++i)
        {
            const gpu::LightTriangle& t = lights[i];
            for (const float3 p : {t.p0, t.p0 + t.e1, t.p0 + t.e2})
            {
                g.radius = std::max(g.radius, hlsl::length(p - g.centre));
            }
        }
        g.power = hlsl::dot(g.radiance, float3(0.2126f, 0.7152f, 0.0722f)) * g.area * std::numbers::pi_v<float>;
        g.instance = lights[first].group < instances.size() ? instances[lights[first].group] : gpu::kInvalidIndex;
        groups.push_back(g);
        first = end;
    }
    return groups;
}

Scene::Scene(rhi::Device& device, SceneDesc desc, const ClusterSettings& clusters, const TerrainSettings& terrain)
    : mDevice(device), mUploads(std::make_unique<UploadQueue>(device)), mDesc(std::move(desc)),
      mClusterSettings(clusters), mTerrainSettings(terrain)
{
    static std::atomic<u64> sScenes{0};
    mGpu.serial = ++sScenes;
    mGpu.version = mGpu.serial << 32;
    const std::string problem = Validate(mDesc);
    AIR_CHECK(problem.empty(), "scene '{}': {}", mDesc.name, problem);
    // A multi-level figure currently uses its finest CPU snapshot.
    if (std::ranges::any_of(mDesc.figures, [](const Figure& f) { return f.levels.size() > 1; }))
    {
        PoseFigures(mDesc);
    }
    if (mDesc.world) // its cells' instances take slots after the clustered instances (World.h)
    {
        const std::string worldProblem = ValidateWorld(*mDesc.world, mDesc);
        AIR_CHECK(worldProblem.empty(), "scene '{}': {}", mDesc.name, worldProblem);
        mWorld = std::make_unique<WorldStreamer>(mDesc.world, *mDesc.clusterGeometry);
    }
    mBodyBlocks = AppendBodies(mDesc);
    SceneBounds(mDesc, mGpu.boundsMin, mGpu.boundsMax);
    if (mGpu.boundsMin.x > mGpu.boundsMax.x) // nothing but movers yet to be shown
    {
        mGpu.boundsMin = mGpu.boundsMax = float3(0.0f);
    }
    mBoundsMin = mGpu.boundsMin;
    mBoundsMax = mGpu.boundsMax;
    mGpu.desc = &mDesc;
    const auto uploadStart = std::chrono::steady_clock::now();
    UploadTextures();
    Upload(); // hands the textures over too, before building the acceleration structures
    const UploadQueue::Stats uploads = mUploads->GetStats();
    AIR_LOG(Info, "Scene",
            "'{}': {:.1f} MiB of geometry and textures staged in {:.0f} ms ({} copy queue batches, {:.0f} ms "
            "waiting for staging memory)",
            mDesc.name, double(mGeometryBytes) / double(1 << 20),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - uploadStart).count(),
            uploads.batches, uploads.waitMs);
    const u32 slots = mDevice.GetFramesInFlight() + 1;
    for (u32 i = 0; i < slots; ++i)
    {
        mMaterialRing.push_back(mDevice.CreateBuffer({.size = mDesc.materials.size() * sizeof(gpu::MaterialData),
                                                      .stride = sizeof(gpu::MaterialData),
                                                      .usage = BufferUsage::ShaderResource,
                                                      .memory = MemoryLocation::DeviceLocalHost,
                                                      .debugName = std::format("{}.Materials[{}]", mDesc.name, i)}));
    }
    mLightRing.assign(slots, {});
    mLightRingCapacity.assign(slots, 0);
    mLightGroupRing.assign(slots, {});
    mLightGroupRingCapacity.assign(slots, 0);
    mLightTreeRing.assign(slots, {});
    mLightTreeRingCapacity.assign(slots, 0);
    mSkyRing.assign(slots, {});
    mSkyRingCapacity.assign(slots, 0);
    mFogRing.assign(size_t(2) * slots, {}); // (a frame may write it twice)
    if (mDesc.particles.Any())
    {
        SetParticles(mDesc.particles); // after the other frame passes (they read the dynamics' colliders)
    }
    for (u32 i = 0; i < slots; ++i)
    {
        mInstanceLightRing.push_back(
            mDevice.CreateBuffer({.size = InstanceCount() * sizeof(u32),
                                  .stride = sizeof(u32),
                                  .usage = BufferUsage::ShaderResource,
                                  .memory = MemoryLocation::DeviceLocalHost,
                                  .debugName = std::format("{}.InstanceLights[{}]", mDesc.name, i)}));
    }
    Update();
}

Scene::~Scene()
{
    WaitForRebuilds();
    mParticles.reset();
    mWorld.reset(); // waits for the cells being made
    mDynamics.reset();
    mFigures.reset();
    mOcean.reset(); // reads the terrain's pages
    mTerrain.reset();
    mClusters.reset(); // waits for its reads
    mUploads.reset();  // waits for the copies into the resources released below
    if (mForest)
    {
        mForest.reset();
        mGpu.tlas = {}; // the forest's
    }
    for (GpuMesh& mesh : mMeshes)
    {
        mDevice.DestroyBuffer(mesh.vertices);
        mDevice.DestroyBuffer(mesh.indices);
        if (mesh.blas.IsValid())
        {
            mDevice.DestroyAccelStruct(mesh.blas);
        }
    }
    for (rhi::BufferHandle buffer : mMaterialRing)
    {
        mDevice.DestroyBuffer(buffer);
    }
    for (const auto* ring : {&mLightRing, &mLightTreeRing, &mLightGroupRing, &mSkyRing, &mFogRing})
    {
        for (rhi::BufferHandle buffer : *ring)
        {
            if (buffer.IsValid())
            {
                mDevice.DestroyBuffer(buffer);
            }
        }
    }
    for (rhi::BufferHandle buffer : mInstanceLightRing)
    {
        mDevice.DestroyBuffer(buffer);
    }
    DestroyClouds();
    for (LoadedVolume& volume : mVolumes)
    {
        DestroyVolume(volume);
    }
    for (rhi::BufferHandle table : {mGpu.volumeTable, mGpu.volumeMarchTable, mGpu.volumeLevelTable, mForestPlants,
                                    mForestParts, mForestSlots, mForestBones, mForestBoneParents, mForestWind})
    {
        if (table.IsValid())
        {
            mDevice.DestroyBuffer(table);
        }
    }
    DestroyAerial();
    for (rhi::TextureHandle texture : mTextures)
    {
        mDevice.DestroyTexture(texture);
    }
    for (rhi::BufferHandle buffer : mPlantCards)
    {
        mDevice.DestroyBuffer(buffer);
    }
    for (rhi::BufferHandle buffer : mFlows)
    {
        mDevice.DestroyBuffer(buffer);
    }
    mDevice.DestroyBuffer(mGpu.textureSetTable);
    mDevice.DestroyBuffer(mInstances);
    if (mGpu.tlas.IsValid())
    {
        mDevice.DestroyAccelStruct(mGpu.tlas);
    }
}

rhi::BufferHandle Scene::UploadBuffer(rhi::BufferDesc desc, const void* data, u64 size)
{
    desc.memory = MemoryLocation::DeviceLocal;
    // Written once on the copy queue, then only read: small ones may share a buffer (Immutable).
    desc.usage |= BufferUsage::CopyDst | BufferUsage::Immutable;
    desc.size = std::max(desc.size, size);
    const rhi::BufferHandle buffer = mDevice.CreateBuffer(desc);
    if (!buffer.IsValid())
    {
        AIR_LOG(Error, "Scene", "out of memory creating '{}'", desc.debugName);
        return buffer;
    }
    mUploads->WriteBuffer(buffer, 0, {static_cast<const u8*>(data), size});
    return buffer;
}

rhi::TextureHandle Scene::UploadTexture(rhi::TextureDesc desc, const void* texels)
{
    desc.usage |= rhi::TextureUsage::CopyDst | rhi::TextureUsage::ShaderResource;
    desc.mipLevels = 1;
    const rhi::TextureHandle texture = mDevice.CreateTexture(desc);
    if (!texture.IsValid())
    {
        AIR_LOG(Error, "Scene", "out of memory creating '{}'", desc.debugName);
        return texture;
    }
    const u64 slices = desc.dimension == rhi::TextureDimension::Tex3D ? desc.depthOrArraySize : 1u;
    const u64 bytes = u64(desc.width) * desc.height * slices * rhi::FormatBytesPerPixel(desc.format);
    mUploads->WriteTexture(texture, 0, 0, {static_cast<const u8*>(texels), bytes});
    return texture;
}

rhi::TextureHandle Scene::UploadTexture(rhi::TextureDesc desc, std::span<const std::span<const u8>> subresources)
{
    desc.usage |= rhi::TextureUsage::CopyDst | rhi::TextureUsage::ShaderResource;
    const u32 layers = desc.dimension == rhi::TextureDimension::Tex2D ? desc.depthOrArraySize : 1u;
    AIR_CHECK(subresources.size() == size_t(layers) * desc.mipLevels, "'{}': {} subresources for {} x {}",
              desc.debugName, subresources.size(), layers, desc.mipLevels);
    const rhi::TextureHandle texture = mDevice.CreateTexture(desc);
    if (!texture.IsValid())
    {
        AIR_LOG(Error, "Scene", "out of memory creating '{}'", desc.debugName);
        return texture;
    }
    for (u32 layer = 0; layer < layers; ++layer)
    {
        for (u32 mip = 0; mip < desc.mipLevels; ++mip)
        {
            mUploads->WriteTexture(texture, mip, layer, subresources[size_t(layer) * desc.mipLevels + mip]);
        }
    }
    return texture;
}

void Scene::UploadTextures()
{
    // Build each set's levels of detail in a task of its own.
    std::vector<MaterialTextureMips> mips(mDesc.textureSets.size());
    detail::ParallelFor(int(mips.size()),
                        [&](int i) { mips[size_t(i)] = BuildMaterialTextureMips(mDesc.textureSets[size_t(i)]); });
    const gpu::TextureSetData empty{gpu::kInvalidIndex, gpu::kInvalidIndex, gpu::kInvalidIndex, gpu::kInvalidIndex,
                                    gpu::kInvalidIndex};
    std::vector<gpu::TextureSetData> table(std::max<size_t>(1, mips.size()), empty);
    mTextures.reserve(3 * mips.size());
    for (size_t setIndex = 0; setIndex < mDesc.textureSets.size(); ++setIndex)
    {
        const MaterialTextures& t = mDesc.textureSets[setIndex];
        // A texture with all its levels: level 0 and the levels after it, of the set's size halved each. One that is
        // the same everywhere is a single texel: a material with nothing but a base colour would else spend more on
        // its flat normals and constant roughness (5 bytes a texel) than on the colour (4).
        auto bytes = [](const auto& v)
        { return std::span(reinterpret_cast<const u8*>(v.data()), v.size() * sizeof(v[0])); };
        auto makeMips = [&](const auto& first, const auto& rest, bool uniform, rhi::Format format, const char* kind)
        {
            std::vector<std::span<const u8>> levels{bytes(first)};
            if (uniform)
            {
                levels.front() = levels.front().first(sizeof(first[0]));
            }
            else
            {
                for (const auto& level : rest)
                {
                    levels.push_back(bytes(level));
                }
            }
            const rhi::TextureHandle texture = UploadTexture({.format = format,
                                                              .width = uniform ? 1u : t.width,
                                                              .height = uniform ? 1u : t.height,
                                                              .mipLevels = u32(levels.size()),
                                                              .usage = rhi::TextureUsage::ShaderResource,
                                                              .debugName = std::format("{}.{}", t.name, kind)},
                                                             levels);
            AIR_CHECK(texture.IsValid(), "out of device memory uploading the textures '{}'", t.name);
            mTextures.push_back(texture);
            for (const std::span<const u8>& level : levels)
            {
                mGeometryBytes += level.size();
            }
            return mDevice.GetBindlessSRV(texture);
        };
        const MaterialTextureMips& m = mips[setIndex];
        gpu::TextureSetData& data = table[setIndex];
        auto uniform = [](const std::vector<u32>& texels)
        { return std::ranges::all_of(texels, [&](u32 texel) { return texel == texels.front(); }); };
        const bool plain = uniform(t.surface); // its normals are all one, so they spread nowhere either
        data.color = makeMips(t.color, m.color, uniform(t.color), rhi::Format::RGBA8_SRGB, "Color");
        data.surface = makeMips(t.surface, m.surface, plain, rhi::Format::RGBA8_UNORM, "Surface");
        data.spread =
            makeMips(m.spread.front(), std::span(m.spread).subspan(1), plain, rhi::Format::R8_UNORM, "Spread");
    }
    mGpu.textureSetTable = UploadBuffer({.stride = sizeof(gpu::TextureSetData),
                                         .usage = BufferUsage::ShaderResource,
                                         .debugName = mDesc.name + ".TextureSets"},
                                        table.data(), table.size() * sizeof(gpu::TextureSetData));
}

void Scene::Upload()
{
    AIR_PROFILE_SCOPE("Scene.Upload");
    const BufferUsage geometryUsage =
        BufferUsage::ShaderResource | BufferUsage::AccelStructBuildInput | BufferUsage::CopyDst;
    auto uploadBuffer = [&](const void* data, u64 size, u32 stride, BufferUsage usage, std::string name)
    {
        const rhi::BufferHandle buffer =
            UploadBuffer({.stride = stride, .usage = usage, .debugName = std::move(name)}, data, size);
        AIR_CHECK(buffer.IsValid(), "out of device memory uploading scene '{}'", mDesc.name);
        mGeometryBytes += size;
        return buffer;
    };

    u64 scratchSize = 0;
    // Plant cards' tables (PlantCards.h): what their hits show.
    for (const std::shared_ptr<const PlantCards>& cards : mDesc.plantCards)
    {
        const std::vector<u32> words = PlantCardTableWords(*cards);
        mPlantCards.push_back(uploadBuffer(words.data(), words.size() * sizeof(u32), 0, // stride 0: a raw view
                                           BufferUsage::ShaderResource | BufferUsage::Immutable,
                                           mDesc.name + ".PlantCards"));
    }
    for (const std::shared_ptr<const FlowMap>& flow : mDesc.flows)
    {
        const std::vector<u32> words = FlowMapWords(*flow);
        mFlows.push_back(uploadBuffer(words.data(), words.size() * sizeof(u32), 0,
                                      BufferUsage::ShaderResource | BufferUsage::Immutable, mDesc.name + ".Flow"));
    }
    // The cut out meshes' opacity micromaps (OpacityMicromaps.h), where the device has them.
    if (mDevice.GetCapabilities().opacityMicromaps)
    {
        mMicromaps = std::make_unique<OpacityMicromapSet>(mDevice, *mUploads, mDesc);
        scratchSize = mMicromaps->ScratchSize();
    }
    for (const Mesh& mesh : mDesc.meshes)
    {
        GpuMesh gpu;
        gpu.vertices = uploadBuffer(mesh.vertices.data(), mesh.vertices.size() * sizeof(gpu::Vertex),
                                    sizeof(gpu::Vertex), geometryUsage, mesh.name + ".Vertices");
        gpu.indices = uploadBuffer(mesh.indices.data(), mesh.indices.size() * sizeof(u32), sizeof(u32), geometryUsage,
                                   mesh.name + ".Indices");
        if (mesh.skin != kNoSkin)
        {
            // Only the posed copies can be instanced (ValidateAnimation).
            mMeshes.push_back(gpu);
            mTriangleCount += u32(mesh.indices.size() / 3);
            continue;
        }
        rhi::BlasDesc blas;
        blas.geometries.push_back({.vertexBuffer = gpu.vertices,
                                   .vertexCount = u32(mesh.vertices.size()),
                                   .vertexStride = sizeof(gpu::Vertex),
                                   .indexBuffer = gpu.indices,
                                   .indexCount = u32(mesh.indices.size())});
        if (mMicromaps)
        {
            mMicromaps->Link(u32(mMeshes.size()), blas.geometries.back());
        }
        blas.debugName = mesh.name + ".BLAS";
        gpu.blas = mDevice.CreateBlas(blas);
        AIR_CHECK(gpu.blas.IsValid(), "failed to create BLAS for mesh '{}'", mesh.name);
        scratchSize = std::max(scratchSize, mDevice.GetAccelStructScratchSize(gpu.blas));
        mTriangleCount += u32(mesh.indices.size() / 3);
        mMeshes.push_back(gpu);
    }

    if (!mDesc.figures.empty())
    {
        mFigures = std::make_unique<FigureScene>(*this);
    }
    std::vector<gpu::InstanceData> instances(mDesc.instances.size());
    std::vector<rhi::TlasInstance> tlasInstances(mDesc.instances.size());
    const Dynamics& dynamics = mDesc.dynamics;
    const bool dynamic = dynamics.Any() || mDesc.HasBodies() || mDesc.moverCount > 0;
    mGpu.origin = mDesc.origin + mOrigin;
    for (size_t i = 0; i < mDesc.instances.size(); ++i)
    {
        MakeRegularInstance(i, instances[i], tlasInstances[i]);
    }
    // A forest (SceneDesc::forest): its plants' parts in slots, their InstanceData made on the GPU from its tables
    // (MakeForestTables, after every other InstanceData). Where the device has a partitioned TLAS the GPU chooses their
    // levels every frame (ForestScene, which keeps the TLAS); else they are the levels chosen for the description's
    // camera, TLAS instances after the regular ones (a terrain's comes after them, the last).
    const bool forestOnGpu = mDesc.forest && mDevice.GetCapabilities().clusteredGeometry;
    if (mDesc.forest)
    {
        if (!forestOnGpu)
        {
            mForestInstances = ChooseForestInstances(*mDesc.forest, mDesc.camera.position);
            AIR_CHECK(mForestInstances.size() < gpu::kInstancePlant,
                      "the forest of scene '{}' takes {} instances for its camera (at most {})", mDesc.name,
                      mForestInstances.size(), gpu::kInstancePlant - 1);
            const size_t first = tlasInstances.size();
            tlasInstances.resize(first + mForestInstances.size());
            TaskSystem::Current().ParallelFor(
                u32(mForestInstances.size()),
                [&](u32 i) { MakeForestInstance(mForestInstances[i], i, tlasInstances[first + i]); }, 4096);
        }
        MakeForestTables(forestOnGpu);
    }
    // A world's instances take slots after the clustered instances (WorldStreamer), empty until its cells come in; a
    // terrain (TerrainScene) one TLAS instance of its cluster BLAS, its ID after all others (its place in the TLAS
    // the last regular one's).
    const u32 worldSlots = mWorld ? mWorld->Capacity() : 0;
    const bool terrain = mDesc.terrain != nullptr;
    const bool sea = mDesc.sea.enabled; // (OceanScene: after the terrain)
    const u32 tlasCount =
        u32(tlasInstances.size() + mDesc.clusterInstances.size() + worldSlots) + (terrain ? 1u : 0u) + (sea ? 1u : 0u);
    const bool clustered = mDesc.clusterGeometry && (!mDesc.clusterInstances.empty() || worldSlots > 0);
    // Clustered meshes: a partitioned TLAS (ClusterSettings::partitionedTlas), which every frame changes in place where
    // instances changed, its partitions made from the instances' bounds (what moves anywhere, thrown balls, in the
    // global one; what particles are to wear in partitions of its own), and a partition per cell a world may hold at
    // once, which its instances take as they stream in (ClusterScene::AddPartition; the empty slots lie in the global
    // partition, disabled); else a TLAS built anew.
    std::vector<u32> partitions;
    u32 firstCellPartition = 0;
    u32 cellPartitions = 0;
    if (forestOnGpu)
    {
        // The forest's (below).
    }
    else if (clustered && mClusterSettings.partitionedTlas && mDevice.GetCapabilities().clusteredGeometry && !terrain &&
             !sea)
    {
        std::vector<InstanceBounds> meshBounds(mDesc.meshes.size());
        for (size_t m = 0; m < mDesc.meshes.size(); ++m)
        {
            meshBounds[m] = VertexBounds(mDesc.meshes[m].vertices);
        }
        std::vector<InstanceBounds> bounds;
        std::vector<u8> global;
        bounds.reserve(tlasCount);
        global.reserve(tlasCount);
        for (size_t i = 0; i < mDesc.instances.size(); ++i)
        {
            const Instance& in = mDesc.instances[i];
            bounds.push_back(TransformBounds(meshBounds[in.mesh], in.transform));
            const bool ball = i >= dynamics.firstBall && i - dynamics.firstBall < dynamics.ballCount;
            const bool born = i >= mDesc.firstBody && i - mDesc.firstBody < mDesc.bodyCount;
            global.push_back(ball || born || mDesc.IsMover(i) ? 1 : 0);
        }
        for (const ClusterInstance& in : mDesc.clusterInstances)
        {
            bounds.push_back(ClusterInstanceBounds(mDesc.clusterGeometry->meshes[in.mesh], in));
            global.push_back(0);
        }
        TlasPartitions split = PartitionInstances(bounds, global);
        partitions = std::move(split.partitionOf);
        u32 perPartition = std::max(split.maxPerPartition, 1u);
        for (u32 i = 0; i < mDesc.bodyCount; ++i)
        {
            partitions[mDesc.firstBody + i] = split.partitionCount + i / kBodiesPerPartition;
        }
        split.globalCount -= mDesc.bodyCount;
        split.partitionCount += (mDesc.bodyCount + kBodiesPerPartition - 1) / kBodiesPerPartition;
        perPartition = std::max(perPartition, std::min(mDesc.bodyCount, kBodiesPerPartition));
        if (mWorld)
        {
            firstCellPartition = split.partitionCount;
            cellPartitions = mWorld->Desc().CellCapacity();
            for (const WorldLevel& level : mWorld->Desc().levels)
            {
                perPartition = std::max(perPartition, level.maxInstancesPerCell + 1u); // and its HLOD's
            }
            partitions.resize(partitions.size() + worldSlots, rhi::kPtlasGlobalPartition);
        }
        mGpu.tlas = mDevice.CreatePartitionedTlas({.maxInstances = tlasCount,
                                                   .partitionCount = split.partitionCount + cellPartitions,
                                                   .maxInstancesPerPartition = perPartition,
                                                   .maxGlobalInstances = split.globalCount + worldSlots,
                                                   .debugName = mDesc.name + ".TLAS"});
    }
    else
    {
        // Refit between builds where the GPU builds it in frames things change (TlasRefits).
        const bool refits = mClusterSettings.tlasRefits > 0 && (clustered || dynamic || terrain || sea);
        mGpu.tlas = mDevice.CreateTlas(
            {.maxInstances = std::max(tlasCount, 1u), .allowUpdate = refits, .debugName = mDesc.name + ".TLAS"});
    }
    AIR_CHECK(forestOnGpu || mGpu.tlas.IsValid(), "failed to create the TLAS of scene '{}'", mDesc.name);
    // The regular instances as the GPU builds TLAS from them: every frame with clustered meshes (ClusterScene), in the
    // frames things move with dynamics (DynamicScene).
    std::vector<u8> regular;
    if (terrain)
    {
        mTerrain = std::make_unique<TerrainScene>(
            mDevice, mDesc, mTerrainSettings, mClusterSettings,
            u32(mDesc.instances.size() + mDesc.clusterInstances.size()) + worldSlots, &mGpu.geometryVersion);
    }
    if (sea)
    {
        mOcean = std::make_unique<OceanScene>(mDevice, mDesc, mOceanSettings, mClusterSettings,
                                              u32(mDesc.instances.size() + mDesc.clusterInstances.size()) + worldSlots +
                                                  (terrain ? 1u : 0u),
                                              &mGpu.geometryVersion, &mGpu.motionVersion);
    }
    if (clustered || dynamic || terrain || sea || forestOnGpu)
    {
        regular.resize(tlasInstances.size() * rhi::kTlasInstanceBytes);
        for (size_t i = 0; i < tlasInstances.size(); ++i)
        {
            PackTlasInstance(tlasInstances[i], mDevice.GetGpuAddress(tlasInstances[i].blas),
                             regular.data() + i * rhi::kTlasInstanceBytes);
        }
        if (forestOnGpu)
        {
            // The forest's TLAS: the regular instances first, then a terrain's (written by the frames that build its
            // BLAS), then the plants' slots.
            const Forest& forest = *mDesc.forest;
            std::vector<ForestScene::PartTlas> parts(forest.parts.size());
            for (size_t i = 0; i < forest.parts.size(); ++i)
            {
                rhi::TlasInstance t;
                MakeForestInstance({0, u32(i)}, 0, t);
                u8 packed[rhi::kTlasInstanceBytes];
                PackTlasInstance(t, 0, packed);
                u32 words[16];
                std::memcpy(words, packed, sizeof(words));
                parts[i] = {mDevice.GetGpuAddress(t.blas), words[12] >> 24, words[13] >> 24};
            }
            mForest = std::make_unique<ForestScene>(
                mDevice, *mUploads, mDesc, parts, regular,
                terrain ? u32(mDesc.instances.size() + mDesc.clusterInstances.size()) + worldSlots : ~0u,
                ForestScene::Tables{mForestParts, mForestBones, mForestBoneParents, mForestWind}, mOrigin,
                &mGpu.geometryVersion, &mGpu.motionVersion);
            mForest->SetTimeStep(mGpu.timeStep);
            mGpu.tlas = mForest->Tlas();
            mGeometryBytes += mForest->GeometryBytes();
        }
        if (mTerrain && !forestOnGpu) // last of the regular ones: the GPU builds every TLAS of a scene with a terrain
        {
            regular.resize(regular.size() + rhi::kTlasInstanceBytes);
            mTerrain->WriteTlasInstance(regular.data() + regular.size() - rhi::kTlasInstanceBytes);
        }
        if (mOcean) // after it: the last of the regular ones
        {
            regular.resize(regular.size() + rhi::kTlasInstanceBytes);
            mOcean->WriteTlasInstance(regular.data() + regular.size() - rhi::kTlasInstanceBytes);
        }
    }
    if (clustered)
    {
        // Clustered meshes: the TLAS is built anew every frame on the GPU (ClusterScene), the regular
        // instances first, as the CPU writes them here.
        ClusterStreaming streaming{.capacity = worldSlots,
                                   .materialBase = mWorld ? mWorld->Desc().materialBase : std::vector<u32>{},
                                   .firstPartition = firstCellPartition,
                                   .partitions = cellPartitions};
        if (mWorld) // a cell's HLOD has one instance at most
        {
            streaming.meshInstances.assign(mDesc.clusterGeometry->meshes.size(), 0);
            for (const WorldHlod& hlod : mWorld->Desc().hlods)
            {
                streaming.meshInstances[hlod.mesh] = 1;
            }
        }
        // The cut out clusters' opacity micromaps (built below, before the frames' CLAS builds link them).
        if (mDevice.GetCapabilities().opacityMicromaps && !mDesc.clusterMicromaps.empty())
        {
            mClusterMicromaps = std::make_unique<ClusterOpacityMicromapSet>(mDevice, *mUploads, mDesc);
            scratchSize = std::max(scratchSize, mClusterMicromaps->ScratchSize());
        }
        mClusters = std::make_unique<ClusterScene>(mDevice, mDesc, mClusterSettings, u32(mDesc.instances.size()),
                                                   regular, mGpu.tlas, partitions, &mGpu.geometryVersion, streaming,
                                                   mClusterMicromaps.get());
        mClusters->ReportSway(&mGpu.streamedPlantsSway);
        mGpu.clustered = true;
        for (u32 i = 0; i < mDesc.clusterInstances.size(); ++i)
        {
            instances.push_back(mClusters->MakeInstanceData(i));
        }
        for (u32 i = 0; i < worldSlots; ++i) // empty until a cell's instance takes them
        {
            instances.push_back(mClusters->MakeInstanceData(u32(mDesc.clusterInstances.size()) + i));
            instances.back().flags |= gpu::kInstanceHidden;
        }
        mGpu.framePasses = mClusters.get();
    }
    if (mTerrain) // after the world's slots
    {
        instances.push_back(mTerrain->MakeInstanceData());
    }
    if (mOcean)
    {
        instances.push_back(mOcean->MakeInstanceData());
    }
    if (mDesc.forest) // the last: the header of the forest's tables
    {
        instances.push_back(ForestHeader());
    }
    if (dynamic || mWorld || mTerrain || mOcean)
    {
        // The dynamics rewrite their instances' data every frame they move, a world's cells theirs as they come and go,
        // a moved render origin every instance's: no shared, immutable buffer.
        const u64 bytes = instances.size() * sizeof(gpu::InstanceData);
        mInstances = mDevice.CreateBuffer(
            {.size = bytes,
             .stride = sizeof(gpu::InstanceData),
             .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopyDst,
             .memory = MemoryLocation::DeviceLocal,
             .debugName = mDesc.name + ".Instances"});
        AIR_CHECK(mInstances.IsValid(), "out of device memory uploading scene '{}'", mDesc.name);
        mUploads->WriteBuffer(mInstances, 0, {reinterpret_cast<const u8*>(instances.data()), size_t(bytes)});
        mGeometryBytes += bytes;
    }
    else
    {
        mInstances =
            uploadBuffer(instances.data(), instances.size() * sizeof(gpu::InstanceData), sizeof(gpu::InstanceData),
                         BufferUsage::ShaderResource | BufferUsage::CopyDst, mDesc.name + ".Instances");
    }
    // The frames change a partitioned TLAS in place: it starts with no instances, by no operations.
    rhi::BufferHandle noTlasOps;
    if (!partitions.empty())
    {
        const u8 none[rhi::kPtlasOpBytes + sizeof(u32)] = {};
        noTlasOps = uploadBuffer(none, sizeof(none), 0, BufferUsage::ShaderResource | BufferUsage::CopyDst,
                                 mDesc.name + ".NoTlasOps");
    }
    // The graphics queue waits for the copies on the GPU, then takes everything into SRVCompute.
    mUploads->MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
    scratchSize = std::max(scratchSize, mDevice.GetAccelStructScratchSize(mGpu.tlas));
    const rhi::BufferHandle scratch = mDevice.CreateBuffer({.size = std::max<u64>(scratchSize, 256),
                                                            .usage = BufferUsage::UnorderedAccess,
                                                            .debugName = mDesc.name + ".BuildScratch"});
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->BeginEvent("Scene.BuildAccelStructs");
    cmd->Barriers(std::array{Barrier::Buf(scratch, Access::None, Access::UAVCompute)});
    // Builds that share the scratch buffer are serialized by the UAV barrier each build ends with.
    if (mMicromaps)
    {
        mMicromaps->Build(*cmd, scratch); // before the BLAS that link them
    }
    if (mClusterMicromaps)
    {
        mClusterMicromaps->Build(*cmd, scratch);
    }
    for (const GpuMesh& mesh : mMeshes)
    {
        if (mesh.blas.IsValid())
        {
            cmd->BuildBlas(mesh.blas, scratch);
        }
    }
    if (mFigures)
    {
        mFigures->BuildInitial(*cmd);
    }
    if (mForest)
    {
        mForest->RecordInitialBuild(*cmd); // after the BLAS whose bounds it reads
    }
    // The regular instances from the start, also where the frames build it anew with the clustered meshes, a terrain or
    // a sea: a scene whose frame passes the driver has no pipelines for (SceneFramePasses) is traced as it is here.
    else if (noTlasOps.IsValid())
    {
        cmd->BuildPartitionedTlas(mGpu.tlas, {noTlasOps, 0}, {noTlasOps, rhi::kPtlasOpBytes}, scratch, true);
        mDevice.DestroyBuffer(noTlasOps); // deferred, as the scratch buffer
    }
    else
    {
        cmd->BuildTlas(mGpu.tlas, tlasInstances, scratch);
    }
    cmd->EndEvent();
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    mDevice.DestroyBuffer(scratch); // deferred until the GPU is done with the builds
    mGpu.instances = mInstances;
    if (dynamic)
    {
        mDynamics = std::make_unique<DynamicScene>(mDevice, mDesc, regular, instances, mInstances, mGpu.tlas,
                                                   mClusters.get(), mGpu, mClusterSettings.tlasRefits);
        mDynamics->SetFigures(mFigures.get());
        mGpu.framePasses = mDynamics.get(); // it runs the clustered meshes' passes after its own
        mGpu.movers = mDesc.HasBodies() || mDesc.moverCount > 0;
    }
    if (mTerrain)
    {
        // Its passes come before the TLAS is built: the dynamics run them after their steps, else a sea runs them
        // before its own, else it runs the clustered meshes' passes after its own, or builds the TLAS itself. A move of
        // the render origin writes the scene's InstanceData (Scene::MoveOrigin).
        mTerrain->SetTlasBuilder(mDynamics != nullptr || mOcean != nullptr || mForest != nullptr, mClusters.get(),
                                 mGpu.tlas, regular);
        mTerrain->SetSceneInstances(mInstances);
        if (mClusters)
        {
            mClusters->SetSceneInstances(mInstances);
        }
        if (mDynamics)
        {
            mDynamics->SetTerrain(mTerrain.get());
        }
        else if (mForest)
        {
            mForest->SetTerrain(mTerrain.get());
        }
        else
        {
            mGpu.framePasses = mTerrain.get();
        }
    }
    if (mOcean)
    {
        // As the terrain's, after them: the dynamics run its passes after their steps (the bodies float on the sea the
        // last frame made), else it runs the terrain's and the clustered meshes' or builds the TLAS itself. It moves
        // every frame: a mover, which the raster's first surface traces the sun against (kInstanceMaskMovers).
        mOcean->SetTlasBuilder(mDynamics != nullptr, mTerrain.get(), mClusters.get(), mGpu.tlas, regular);
        mOcean->SetSceneInstances(mInstances);
        mOcean->SetSeabed(mTerrain.get());
        if (mClusters)
        {
            mClusters->SetSceneInstances(mInstances);
        }
        if (mDynamics)
        {
            mDynamics->SetOcean(mOcean.get());
        }
        else
        {
            mGpu.framePasses = mOcean.get();
        }
        mGpu.movers = true;
    }
    if (mWorld)
    {
        mClusters->SetSceneInstances(mInstances);
        mWorld->Attach(mClusters.get(), mGpu.framePasses);
        mGpu.framePasses = mWorld.get(); // it hands its cells' instances over before those passes
    }
    if (mForest) // (alone: SceneDesc's Validate keeps dynamics, seas, worlds and clustered meshes out of a forest)
    {
        mGpu.framePasses = mForest.get();
    }
}

void Scene::MakeRegularInstance(size_t i, gpu::InstanceData& data, rhi::TlasInstance& tlas) const
{
    // Relative to the render origin: the description's translation less the origin, in double precision.
    Instance in = mDesc.instances[i];
    in.transform[0][3] = float(double(in.transform[0][3]) - mOrigin.x);
    in.transform[1][3] = float(double(in.transform[1][3]) - mOrigin.y);
    in.transform[2][3] = float(double(in.transform[2][3]) - mOrigin.z);
    data = MakeInstanceData(in, mDevice.GetBindlessSRV(mMeshes[in.mesh].vertices),
                            mDevice.GetBindlessSRV(mMeshes[in.mesh].indices));
    tlas = {};
    std::memcpy(tlas.transform, in.transform, sizeof(tlas.transform));
    tlas.instanceId = u32(i);
    tlas.blas = mMeshes[in.mesh].blas;
    // Cutouts stop the rays that meet them for the alpha test (Cutout.hlsli); the rest never do.
    const Material& material = mDesc.materials[in.material];
    tlas.opaque = !material.IsCutout() && material.plantCards == kNoPlantCards; // cards: their micromaps decide
    tlas.forceNonOpaque = !mMicromaps || !mMicromaps->Has(in.mesh);             // else its micromaps decide
    tlas.mask = StillMask(material);
    // What moves carries its own TLAS masks, which the simulation's rays leave out: the bodies of particles, those that
    // a frame has yet to give a place out of sight until then, and the balls (Dynamics.h), until thrown.
    const Dynamics& dynamics = mDesc.dynamics;
    if (mDesc.IsBody(i))
    {
        const bool hidden = StartsHidden(mDesc, u32(i));
        data.flags |= gpu::kInstanceMoving | (hidden ? gpu::kInstanceHidden : 0u);
        tlas.mask = hidden ? 0u : MoverMask(material);
    }
    else if (i >= dynamics.firstBall && i - dynamics.firstBall < dynamics.ballCount)
    {
        data.flags |= gpu::kInstanceMoving | gpu::kInstanceHidden;
        tlas.mask = 0;
    }
    else if (mDesc.IsMover(i))
    {
        data.flags |= gpu::kInstanceMoving | (in.hidden ? gpu::kInstanceHidden : 0u);
        tlas.mask = in.hidden ? 0u : MoverMask(material);
        if (mFigures)
        {
            mFigures->Bind(u32(i), data, tlas);
        }
    }
}

void Scene::SetFigureTime(u32 figure, float seconds)
{
    if (mFigures)
    {
        mFigures->SetTime(figure, seconds);
    }
}

bool Scene::SetFigurePose(u32 figure, std::span<const gpu::JointMatrix> model)
{
    return mFigures && mFigures->SetPose(figure, model);
}

void Scene::SetFigureRebuildPolicy(float distance, u32 triangles)
{
    if (mFigures && std::isfinite(distance) && distance >= 0)
    {
        mFigures->SetRebuildPolicy(distance, triangles);
    }
}

const FigureStats& Scene::GetFigureStats() const
{
    static const FigureStats empty;
    return mFigures ? mFigures->Stats() : empty;
}

bool Scene::SetMoverTransform(u32 instance, const float (&transform)[3][4])
{
    return MoveMover(instance, transform, false);
}

bool Scene::PlaceMover(u32 instance, const float (&transform)[3][4])
{
    return MoveMover(instance, transform, true);
}

bool Scene::MoveMover(u32 instance, const float (&transform)[3][4], bool atOnce)
{
    if (!mDesc.IsMover(instance) || !ValidInstanceTransform(transform))
    {
        return false;
    }
    Instance& mover = mDesc.instances[instance];
    if (mover.hidden || atOnce || !SameBits(mover.transform, transform))
    {
        std::memcpy(mover.transform, transform, sizeof(mover.transform));
        ChangeMover(instance, false, atOnce);
    }
    return true;
}

// Tells the next frame of a mover whose description has its new transform, and of what goes with it.
void Scene::ChangeMover(u32 instance, bool hidden, bool atOnce)
{
    const bool turns = mDesc.instances[instance].hidden != hidden; // it comes into sight, or goes
    const auto change = [&](u32 changed)
    {
        Instance& mover = mDesc.instances[changed];
        mover.hidden = turns ? hidden : mover.hidden;
        mDynamics->ChangeMover(changed - mDesc.firstMover, atOnce || turns);
    };
    change(instance);
    if (const Figure* figure = mFigures ? mFigures->Move(instance, atOnce || turns) : nullptr)
    {
        for (u32 i = 1; i < figure->InstanceCount(); ++i)
        {
            change(instance + i);
        }
        for (const FigureAttachment& attachment : figure->attachments)
        {
            change(attachment.instance);
        }
    }
}

bool Scene::HideMover(u32 instance)
{
    if (!mDesc.IsMover(instance))
    {
        return false;
    }
    if (!mDesc.instances[instance].hidden)
    {
        ChangeMover(instance, true, true);
    }
    return true;
}

void Scene::MakeForestInstance(const ForestInstance& in, u32 slot, rhi::TlasInstance& tlas) const
{
    // As the GPU makes its InstanceData (PlantInstanceRows), its place relative to the render origin in double
    // precision.
    const Forest& forest = *mDesc.forest;
    const ForestPart& part = forest.parts[in.part];
    const ForestPlant& plant = forest.plants.empty() ? ForestPlant{} : forest.plants[in.plant];
    gpu::PlantPartData rest{};
    rest.rest0 = Row(part.rest, 0);
    rest.rest1 = Row(part.rest, 1);
    rest.rest2 = Row(part.rest, 2);
    gpu::PlantRows rows = gpu::PlantInstanceRows({plant.x, plant.y, plant.z, plant.model}, rest, float3(0.0f));
    const float3 place(plant.x, plant.y, plant.z);
    const float3 local(float(double(plant.x) - mOrigin.x), float(double(plant.y) - mOrigin.y),
                       float(double(plant.z) - mOrigin.z));
    rows.object0.w += local.x - place.x;
    rows.object1.w += local.y - place.y;
    rows.object2.w += local.z - place.z;
    tlas = {};
    const hlsl::float4 r[3] = {rows.object0, rows.object1, rows.object2};
    for (int row = 0; row < 3; ++row)
    {
        tlas.transform[row][0] = r[row].x;
        tlas.transform[row][1] = r[row].y;
        tlas.transform[row][2] = r[row].z;
        tlas.transform[row][3] = r[row].w;
    }
    tlas.instanceId = gpu::kInstancePlant | slot;
    tlas.blas = mMeshes[part.mesh].blas;
    const Material& material = mDesc.materials[part.material];
    tlas.opaque = !material.IsCutout() && material.plantCards == kNoPlantCards;
    tlas.forceNonOpaque = !mMicromaps || !mMicromaps->Has(part.mesh);
    tlas.mask = StillMask(material);
}

void Scene::MakeForestTables(bool onGpu)
{
    const Forest& forest = *mDesc.forest;
    std::vector<gpu::PlantPartData> parts(std::max<size_t>(forest.parts.size(), 1));
    for (size_t i = 0; i < forest.parts.size(); ++i)
    {
        const ForestPart& part = forest.parts[i];
        gpu::PlantPartData& d = parts[i];
        d.vertexBuffer = mDevice.GetBindlessSRV(mMeshes[part.mesh].vertices);
        d.indexBuffer = mDevice.GetBindlessSRV(mMeshes[part.mesh].indices);
        d.materialIndex = part.material;
        d.flags = 0;
        d.rest0 = Row(part.rest, 0);
        d.rest1 = Row(part.rest, 1);
        d.rest2 = Row(part.rest, 2);
        hlsl::float4 normal[3];
        NormalMatrix(part.rest, normal);
        d.normal0 = normal[0];
        d.normal1 = normal[1];
        d.normal2 = normal[2];
    }
    SetForestPartMotion(forest, parts);
    std::vector<gpu::PlantBoneData> bones;
    std::vector<u32> boneParents;
    MakeForestMotionTables(forest, bones, boneParents);
    auto upload = [&](const auto& data, const char* what)
    {
        using T = typename std::decay_t<decltype(data)>::value_type;
        const rhi::BufferHandle buffer = UploadBuffer(
            {.stride = u32(sizeof(T)), .usage = BufferUsage::ShaderResource, .debugName = mDesc.name + what},
            data.data(), data.size() * sizeof(T));
        AIR_CHECK(buffer.IsValid(), "out of device memory uploading the forest of scene '{}'", mDesc.name);
        mGeometryBytes += data.size() * sizeof(T);
        return buffer;
    };
    mForestParts = upload(parts, ".ForestParts");
    mForestBones = upload(bones, ".ForestBones");
    mForestBoneParents = upload(boneParents, ".ForestBoneParents");
    // The wind's frame, rewritten every frame by a ForestScene (never Immutable: it may not share a buffer): calm until
    // then, and without one.
    const gpu::PlantWindFrame calm = MakePlantWindFrame(Wind{}, WindClock{}, 0.0, nullptr);
    mForestWind = mDevice.CreateBuffer({.size = sizeof(calm),
                                        .stride = sizeof(calm),
                                        .usage = BufferUsage::ShaderResource | BufferUsage::CopyDst,
                                        .debugName = mDesc.name + ".ForestWind"});
    AIR_CHECK(mForestWind.IsValid(), "out of device memory for the forest of scene '{}'", mDesc.name);
    mUploads->WriteBuffer(mForestWind, 0, {reinterpret_cast<const u8*>(&calm), sizeof(calm)});
    if (!onGpu) // else ForestScene's plants (in its order) and slots
    {
        std::vector<gpu::PlantData> plants(std::max<size_t>(forest.plants.size(), 1));
        for (size_t i = 0; i < forest.plants.size(); ++i)
        {
            const ForestPlant& p = forest.plants[i];
            plants[i] = {p.x, p.y, p.z, p.model};
        }
        mForestPlants = upload(plants, ".ForestPlants");
        std::vector<gpu::PlantSlot> slots(std::max<size_t>(mForestInstances.size(), 1));
        for (size_t i = 0; i < mForestInstances.size(); ++i)
        {
            slots[i] = {mForestInstances[i].plant, mForestInstances[i].part};
        }
        mForestSlots = upload(slots, ".ForestSlots");
    }
}

gpu::InstanceData Scene::ForestHeader() const
{
    gpu::InstanceData header{};
    header.vertexBuffer = mDevice.GetBindlessSRV(mForest ? mForest->Plants() : mForestPlants);
    header.indexBuffer = mDevice.GetBindlessSRV(mForestParts);
    header.materialIndex = mDevice.GetBindlessSRV(mForest ? mForest->Slots() : mForestSlots);
    header.flags = gpu::kInstanceHidden;
    // (without a ForestScene the wind stays calm: the posed instances' tables are never read)
    const u32 posed = mForest ? mDevice.GetBindlessSRV(mForest->Posed()) : 0u;
    const u32 posedRows = mForest ? mDevice.GetBindlessSRV(mForest->PosedRows()) : 0u;
    header.normalToWorld0 = {hlsl::asfloat(mDevice.GetBindlessSRV(mForestBones)),
                             hlsl::asfloat(mDevice.GetBindlessSRV(mForestBoneParents)),
                             hlsl::asfloat(mDevice.GetBindlessSRV(mForestWind)), hlsl::asfloat(posed)};
    header.normalToWorld1 = {hlsl::asfloat(posedRows), 0.0f, 0.0f, 0.0f};
    header.objectToWorld0 = {0.0f, 0.0f, 0.0f, float(mOrigin.x)};
    header.objectToWorld1 = {0.0f, 0.0f, 0.0f, float(mOrigin.y)};
    header.objectToWorld2 = {0.0f, 0.0f, 0.0f, float(mOrigin.z)};
    return header;
}

bool Scene::FollowCamera(Camera& camera)
{
    // Where the render origin belongs in the world: a point of the world's grid of kOriginStep nearest the camera
    // (horizontally: its height is the world's zero), or the world's zero itself (reach 0).
    WorldPosition world = mDesc.origin + mOrigin;
    if (mOriginReach <= 0.0)
    {
        world = {};
    }
    else if (!mOriginPlaced || std::hypot(double(camera.position.x), double(camera.position.z)) > mOriginReach)
    {
        const WorldPosition eye = world + camera.position;
        world = {std::round(eye.x / kOriginStep) * kOriginStep, 0.0, std::round(eye.z / kOriginStep) * kOriginStep};
    }
    mOriginPlaced = true;
    const WorldPosition target = world - mDesc.origin;
    if (target == mOrigin)
    {
        return false;
    }
    if (!CanMoveOrigin()) // (a scene without a world or a terrain keeps it by design)
    {
        return false;
    }
    // The camera stays where it was in the world (the step is a whole number of metres: exact for a float near the
    // origin).
    camera.position = (mOrigin + camera.position - target).ToFloat();
    MoveOrigin(target);
    return true;
}

size_t Scene::InstanceCount() const
{
    return mDesc.instances.size() + mDesc.clusterInstances.size() + (mWorld ? mWorld->Capacity() : 0) +
           (mDesc.terrain ? 1 : 0) + (mDesc.sea.enabled ? 1 : 0);
}

bool Scene::CanMoveOrigin() const
{
    // A forest's TLAS instances are written once, relative to the origin they were made for.
    return !mDesc.forest && ((mClusters && mWorld) || mTerrain || mOcean);
}

void Scene::MoveOrigin(const WorldPosition& origin)
{
    AIR_PROFILE_SCOPE("Scene.MoveOrigin");
    const float3 shift = (origin - mOrigin).ToFloat(); // whole steps (and the description's offset at first)
    mOrigin = origin;
    mGpu.origin = mDesc.origin + mOrigin;
    if (mParticles)
    {
        mParticles->SetOrigin(mOrigin);
    }
    for (std::vector<gpu::Collider>* pressers : {&mGroundPressers, &mGpu.pressers})
    {
        for (gpu::Collider& c : *pressers) // they hold where they were set until set again
        {
            c.a = c.a - shift;
            c.b = c.b - shift;
        }
    }
    mGpu.boundsMin = (WorldPosition{} + mBoundsMin - mOrigin).ToFloat();
    mGpu.boundsMax = (WorldPosition{} + mBoundsMax - mOrigin).ToFloat();
    // The regular instances' data and TLAS instances, every clustered instance's transform and the world's cells, all
    // from their positions in double precision: the next frame writes them (no BLAS is built again). The bodies the
    // particles and the dynamics move are where the GPU put them: it moves them by the shift.
    std::vector<gpu::InstanceData> data(mDesc.instances.size());
    std::vector<u8> descs(mDesc.instances.size() * rhi::kTlasInstanceBytes);
    for (size_t i = 0; i < mDesc.instances.size(); ++i)
    {
        rhi::TlasInstance tlas;
        MakeRegularInstance(i, data[i], tlas);
        PackTlasInstance(tlas, mDevice.GetGpuAddress(tlas.blas), descs.data() + i * rhi::kTlasInstanceBytes);
    }
    std::vector<std::pair<u32, u32>> ranges{{0u, u32(mDesc.instances.size())}};
    if (mDynamics)
    {
        const Dynamics& d = mDesc.dynamics;
        // DynamicScene writes both poses of CPU movers relative to the new origin, even on devices without simulation.
        const bool simulated = mDynamics->IsSimulated();
        std::vector<std::pair<u32, u32>> moved{{d.firstBall, simulated ? d.ballCount : 0u},
                                               {mDesc.firstMover, mDesc.moverCount}};
        for (const BodyBlock& b : mBodyBlocks)
        {
            moved.emplace_back(b.first, simulated && mParticles && mParticles->MovesBodies() ? b.count : 0u);
        }
        for (const auto& [first, count] : moved)
        {
            if (count == 0)
            {
                continue;
            }
            std::vector<std::pair<u32, u32>> rest;
            for (const auto& [a, n] : ranges) // [a, a + n) without [first, first + count)
            {
                const u32 end = a + n;
                const u32 cutFrom = std::clamp(first, a, end);
                const u32 cutTo = std::clamp(first + count, a, end);
                if (cutFrom > a)
                {
                    rest.emplace_back(a, cutFrom - a);
                }
                if (end > cutTo)
                {
                    rest.emplace_back(cutTo, end - cutTo);
                }
            }
            ranges = std::move(rest);
        }
        mDynamics->MoveOrigin(shift);
    }
    if (mTerrain)
    {
        // The last regular TLAS instance; its InstanceData (after the clustered ones') it writes itself.
        mTerrain->MoveOrigin(mOrigin);
        descs.resize(descs.size() + rhi::kTlasInstanceBytes);
        mTerrain->WriteTlasInstance(descs.data() + descs.size() - rhi::kTlasInstanceBytes);
        ranges.emplace_back(u32(mDesc.instances.size()), 1u);
    }
    if (mOcean)
    {
        // After the terrain's: the last regular TLAS instance; its InstanceData it writes itself.
        mOcean->MoveOrigin(mOrigin);
        descs.resize(descs.size() + rhi::kTlasInstanceBytes);
        mOcean->WriteTlasInstance(descs.data() + descs.size() - rhi::kTlasInstanceBytes);
        ranges.emplace_back(u32(descs.size() / rhi::kTlasInstanceBytes) - 1u, 1u);
    }
    // Whoever builds the TLAS writes them.
    if (mClusters)
    {
        mClusters->MoveOrigin(mOrigin, std::move(data), std::move(descs), std::move(ranges));
    }
    else if (mDynamics)
    {
        mDynamics->MoveRegular(std::move(data), std::move(descs), std::move(ranges));
    }
    else if (mOcean)
    {
        mOcean->MoveRegular(std::move(data), std::move(descs), std::move(ranges));
    }
    else
    {
        mTerrain->MoveRegular(std::move(data), std::move(descs), std::move(ranges));
    }
    if (mWorld)
    {
        mWorld->MoveOrigin(mOrigin);
    }
    UploadVolumeTables(); // their places
    mOriginMoved = true;  // the lights' list, tree and groups: the next Update writes them
}

void Scene::SetWind(const Wind& wind)
{
    mDesc.dynamics.wind = wind;
    if (mDynamics)
    {
        mDynamics->SetWind(wind);
    }
    if (mParticles)
    {
        mParticles->SetWind(wind);
    }
    if (mDesc.fog.Any())
    {
        mDirty = true; // the fog's drift
    }
    if (mOcean)
    {
        mOcean->SetWind(wind);
    }
    if (mForest)
    {
        mForest->SetWind(wind);
    }
}

void Scene::SetWalker(bool on, std::optional<float3> eyes)
{
    mDesc.dynamics.walker = on;
    if (mDynamics)
    {
        mDynamics->SetWalker(on, eyes);
    }
}

void Scene::SetGroundPressers(std::span<const gpu::Collider> pressers)
{
    mGroundPressers.assign(pressers.begin(), pressers.end());
    mGpu.pressers = mGroundPressers; // (FigureScene adds its figures' limbs every frame)
}

void Scene::SetTimeStep(float seconds)
{
    mGpu.timeStep = seconds;
    mTimeStepGiven = true;
    if (mDynamics)
    {
        mDynamics->SetTimeStep(seconds);
    }
    if (mParticles)
    {
        mParticles->SetTimeStep(seconds);
    }
    if (mOcean)
    {
        mOcean->SetTimeStep(seconds);
    }
    if (mForest)
    {
        mForest->SetTimeStep(seconds);
    }
}

bool Scene::Throw(float3 position, float3 velocity, float radius)
{
    if (!mDynamics || !mDynamics->Throw(position, velocity, radius))
    {
        return false;
    }
    mGpu.movers = true;
    return true;
}

std::vector<gpu::BodyState> Scene::ReadBodies(u32 emitter)
{
    return mParticles ? mParticles->ReadBodies(emitter) : std::vector<gpu::BodyState>{};
}

DynamicsStats Scene::GetDynamicsStats() const
{
    return mDynamics ? mDynamics->GetStats() : DynamicsStats{};
}

std::optional<ForestStats> Scene::GetForestStats() const
{
    return mForest ? std::optional<ForestStats>(mForest->GetStats()) : std::nullopt;
}

void Scene::SetClusterSettings(const ClusterSettings& settings)
{
    mClusterSettings = settings;
    if (mClusters)
    {
        mClusters->SetSettings(settings);
    }
    if (mOcean)
    {
        mOcean->SetSettings(mOceanSettings, settings);
    }
    if (mTerrain)
    {
        mTerrain->SetSettings(mTerrainSettings, settings);
    }
}

TerrainStats Scene::GetTerrainStats() const
{
    return mTerrain ? mTerrain->GetStats() : TerrainStats{};
}

void Scene::SetCoast(const CoastalState& state)
{
    if (mOcean)
        mOcean->SetCoast(state);
}

void Scene::SetOceanSettings(const OceanSettings& settings)
{
    mOceanSettings = settings;
    if (mOcean)
    {
        mOcean->SetSettings(settings, mClusterSettings);
    }
}

OceanStats Scene::GetOceanStats() const
{
    return mOcean ? mOcean->GetStats() : OceanStats{};
}

bool Scene::IsStreamingTerrain() const
{
    return mTerrain && mTerrain->IsStreaming();
}

ClusterStats Scene::GetClusterStats() const
{
    return mClusters ? mClusters->GetStats() : ClusterStats{};
}

bool Scene::IsStreamingClusters() const
{
    return (mClusters && mClusters->IsStreaming()) || (mWorld && mWorld->IsStreaming());
}

WorldStats Scene::GetWorldStats() const
{
    return mWorld ? mWorld->GetStats() : WorldStats{};
}

void Scene::SetMaterial(u32 index, const Material& material)
{
    AIR_CHECK(index < mDesc.materials.size(), "SetMaterial: index {} out of range", index);
    Material changed = material;
    changed.alphaCutoff = mDesc.materials[index].alphaCutoff; // the acceleration structure holds it
    changed.foliage = mDesc.materials[index].foliage;         // as do its instances' masks
    if (changed.emissionNits > 0.0f || changed.water)
    {
        for (u32 i = 0; i < mDesc.moverCount; ++i)
        {
            if (mDesc.instances[mDesc.firstMover + i].material == index)
            {
                changed.emissionNits = 0.0f;
                changed.water = false;
                break;
            }
        }
    }
    if ((mMicromaps && mMicromaps->Uses(index)) || // and its opacity micromaps its cutout
        (mClusterMicromaps && mClusterMicromaps->Uses(index)))
    {
        changed.textures = mDesc.materials[index].textures;
        changed.uvScale = mDesc.materials[index].uvScale;
    }
    // Like an alpha test, the exclusive sheet mask is fixed when the TLAS is built.
    // Editing tint or IOR in place is safe. Changing geometry class needs a new scene.
    if (IsLayerPane(changed) != IsLayerPane(mDesc.materials[index]) ||
        (IsThinGlass(changed) && changed.emissionNits > 0.0f))
    {
        return;
    }
    if (!(mDesc.materials[index] == changed))
    {
        mDesc.materials[index] = changed;
        mDirty = true;
    }
}

void Scene::SetSky(const Sky& sky)
{
    if (!(mDesc.sky == sky))
    {
        mDesc.sky = sky;
        mDirty = true;
    }
}

void Scene::SetClouds(const Clouds& clouds)
{
    if (!(mDesc.clouds == clouds))
    {
        mDesc.clouds = clouds;
        mDirty = true;
    }
}

void Scene::SetVolumes(std::vector<Volume> volumes)
{
    AIR_CHECK(volumes.size() <= gpu::kMaxVolumes, "SetVolumes: {} volumes, at most {}", volumes.size(),
              gpu::kMaxVolumes);
    if (!(mDesc.volumes == volumes))
    {
        mDesc.volumes = std::move(volumes);
        mDirty = true;
    }
}

void Scene::SetFog(const Fog& fog)
{
    if (!(mDesc.fog == fog))
    {
        mDesc.fog = fog;
        mDirty = true;
    }
}

void Scene::SetParticles(const Particles& particles)
{
    const std::string problem = ValidateParticles(particles, u32(mDesc.meshes.size()), u32(mDesc.materials.size()));
    AIR_CHECK(problem.empty(), "SetParticles: {}", problem);
    AIR_CHECK(TakesParticles(particles),
              "SetParticles: scene '{}' was made with other bodies than these particles wear (make it anew)",
              mDesc.name);
    if (!mParticles)
    {
        // Outermost of the frame passes: it runs the others first.
        std::unique_ptr<BodyScene> bodies;
        if (!mBodyBlocks.empty())
        {
            bodies = std::make_unique<BodyScene>(mDevice, mDesc, mBodyBlocks, mClusters != nullptr);
        }
        mParticles = std::make_unique<ParticleScene>(mDevice, &mGpu.particles, std::move(bodies), mDesc.terrain,
                                                     &mGpu.gasVersion);
        mParticles->SetNext(mGpu.framePasses);
        mParticles->SetSea(mOcean.get());
        mParticles->SetWind(mDesc.dynamics.wind);
        mParticles->TellFilledGases(
            [this]
            {
                if (mParticles->FilledGases() != mGasesInFog)
                {
                    WriteFog(); // a gas woke, or the last of its smoke is gone
                }
            });
        if (mTimeStepGiven) // (until then a frame is 1/60 s to them, as to the dynamics)
        {
            mParticles->SetTimeStep(mGpu.timeStep);
        }
        mParticles->SetOrigin(mOrigin);
        mGpu.framePasses = mParticles.get();
        if (mDynamics)
        {
            mDynamics->SetParticles(mParticles.get()); // whose bodies step amid its passes
        }
    }
    if (&particles != &mDesc.particles)
    {
        mDirty = mDirty || !(mDesc.particles.gases == particles.gases); // the fog shows them
        mDesc.particles = particles;
    }
    mParticles->SetParticles(mDesc.particles);
}

bool Scene::TakesParticles(const Particles& particles) const
{
    if (!FitsBodies(particles, mDesc.particles, mBodyBlocks))
    {
        return false;
    }
    // Nor more bodies than there are instances for.
    const std::vector<u32> capacities = ParticleCapacities(particles);
    size_t block = 0;
    for (size_t i = 0; i < capacities.size(); ++i)
    {
        if (particles.emitters[i].look == ParticleLook::Mesh && capacities[i] > mBodyBlocks[block++].count)
        {
            return false;
        }
    }
    return true;
}

void Scene::EmitParticles(const ParticleShot& shot)
{
    if (mParticles)
    {
        mParticles->Emit(shot);
    }
}

void Scene::PlaceEmitter(u32 emitter, float3 position, float3 direction, float turn, bool jumps)
{
    if (mParticles && emitter < mDesc.particles.emitters.size())
    {
        ParticleEmitter& e = mDesc.particles.emitters[emitter];
        e.position = position;
        e.direction = direction;
        e.turn = turn;
        mParticles->Place(emitter, position, direction, turn, jumps);
    }
}

ParticleStats Scene::GetParticleStats() const
{
    return mParticles ? mParticles->GetStats() : ParticleStats{};
}

std::vector<gpu::ParticleState> Scene::ReadParticles()
{
    return mParticles ? mParticles->ReadStates() : std::vector<gpu::ParticleState>{};
}

void Scene::WriteFog()
{
    // The media relative to the render origin: the layer, the volumes, the gases with their densities' grids.
    const Fog& fog = mDesc.fog;
    mGasesInFog = mParticles ? mParticles->FilledGases() : 0u;
    mGpu.fog = MakeFogMedia(fog, mDesc.particles.gases, mOrigin.x, mOrigin.y, mOrigin.z);
    const std::vector<u32> gases = FogMediaGases(fog, mDesc.particles.gases);
    size_t next = 0;
    for (size_t i = 0; i < mGpu.fog.size();)
    {
        if (mGpu.fog[i].type != gpu::kFogGrid)
        {
            ++i;
            continue;
        }
        const rhi::TextureHandle density = mParticles ? mParticles->GetGasDensity(gases[next++]) : rhi::TextureHandle{};
        if (!density.IsValid())
        {
            mGpu.fog.erase(mGpu.fog.begin() + std::ptrdiff_t(i));
            continue;
        }
        mGpu.fog[i].texture = mDevice.GetBindlessSRV(density);
        ++i;
    }
    const Wind& wind = mDesc.dynamics.wind;
    const float heading = wind.heading * std::numbers::pi_v<float> / 180.0f;
    mGpu.fogWind = float3{std::cos(heading), 0.0f, std::sin(heading)} * (wind.speed * fog.drift);
    if (mGpu.fog.empty())
    {
        mGpu.fogTable = {};
        return;
    }
    mFogSlot = (mFogSlot + 1) % u32(mFogRing.size());
    rhi::BufferHandle& buffer = mFogRing[mFogSlot];
    if (!buffer.IsValid())
    {
        buffer = mDevice.CreateBuffer({.size = gpu::kMaxFogMedia * sizeof(gpu::FogMedium),
                                       .stride = sizeof(gpu::FogMedium),
                                       .usage = BufferUsage::ShaderResource,
                                       .memory = MemoryLocation::DeviceLocalHost,
                                       .debugName = std::format("{}.Fog[{}]", mDesc.name, mFogSlot)});
    }
    WriteBuffer(mDevice, buffer, mGpu.fog.data(), mGpu.fog.size() * sizeof(gpu::FogMedium));
    mGpu.fogTable = buffer;
}

void Scene::SetVolume(u32 index, const Volume& volume)
{
    AIR_CHECK(index < mDesc.volumes.size(), "SetVolume: index {} out of range", index);
    if (!(mDesc.volumes[index] == volume))
    {
        mDesc.volumes[index] = volume;
        mDirty = true;
    }
}

std::string_view Scene::VolumeError(size_t index) const
{
    return index < mVolumes.size() ? std::string_view(mVolumes[index].error) : std::string_view();
}

void Scene::SetEnvironment(float3 radiance)
{
    if (!(mDesc.environment == radiance))
    {
        mDesc.environment = radiance;
        mDirty = true;
    }
}

bool Scene::IsRebuilding() const
{
    return (mSkyRebuild.task.IsValid() && !mSkyRebuild.task.IsCompleted()) ||
           (mCloudRebuild.task.IsValid() && !mCloudRebuild.task.IsCompleted()) ||
           (mVolumeRebuild.task.IsValid() && !mVolumeRebuild.task.IsCompleted());
}

void Scene::WaitForRebuilds()
{
    mSkyRebuild.task.Wait();
    mCloudRebuild.task.Wait();
    mVolumeRebuild.task.Wait();
}

float3 GpuScene::DescriptionToGpu() const
{
    return desc ? (desc->origin - origin).ToFloat() : float3(0.0f, 0.0f, 0.0f);
}

void Scene::Update()
{
    // Staging memory goes once the streaming is over (a loaded scene keeps none).
    mUploads->Trim();
    // Rebuilds that finished off the frame thread: their task is done with the result, which is swapped
    // in now and reaches the GPU through this Update like an edit.
    // A paired lighting and density edit (a weather change) becomes visible in one frame. Do not
    // light yesterday's clouds with the new sun while the second half is still being baked.
    const bool skyReady = mSkyRebuild.IsDone();
    const bool cloudReady = mCloudRebuild.IsDone();
    if (skyReady && (!mCloudRebuild.task.IsValid() || cloudReady))
    {
        const std::unique_ptr<SkyBuild> build = std::move(mSkyRebuild.result);
        mSkyRebuild = {};
        if (build->sky == mDesc.sky)
        {
            ApplySky(std::move(build->table), build->sky);
        }
        mDirty = true;
    }
    if (cloudReady && (!mSkyRebuild.task.IsValid() || skyReady))
    {
        const std::unique_ptr<CloudBuild> build = std::move(mCloudRebuild.result);
        mCloudRebuild = {};
        if (build->clouds == mDesc.clouds && (!build->volume.detail.empty() || !build->clouds.enabled ||
                                              (mGpu.cloudDetail.IsValid() && mCloudsFor.seed == build->clouds.seed)))
        {
            ApplyClouds(build->volume, build->clouds);
        }
        mDirty = true;
    }
    if (mVolumeRebuild.IsDone())
    {
        const std::unique_ptr<VolumeBuild> build = std::move(mVolumeRebuild.result);
        mVolumeRebuild = {};
        ApplyVolumes(build->descs, build->jobs);
        mDirty = true;
    }
    if (!mDirty && !mOriginMoved)
    {
        return;
    }
    mRingSlot = (mRingSlot + 1) % u32(mMaterialRing.size());
    WriteDynamicData();
    // What it rebuilt (sky, clouds, volumes) streams on the copy queue; the next frame waits for it on the GPU.
    mUploads->MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
    mGpu.coatedMaterials =
        std::any_of(mDesc.materials.begin(), mDesc.materials.end(), [](const Material& m) { return m.coat; });
    mGpu.mirrorMaterials = std::any_of(mDesc.materials.begin(), mDesc.materials.end(),
                                       [](const Material& m) { return m.ToGpu().mirror != 0u; });
    mGpu.subsurfaceMaterials = std::any_of(mDesc.materials.begin(), mDesc.materials.end(), [](const Material& m)
                                           { return m.ToGpu().subsurfaceRadius != float3(0.0f); });
    mGpu.waterMaterials =
        std::any_of(mDesc.materials.begin(), mDesc.materials.end(), [](const Material& m) { return m.water; });
    mGpu.emissiveMaterials = std::any_of(mDesc.materials.begin(), mDesc.materials.end(),
                                         [](const Material& m) { return m.emissionNits > 0.0f; });
    mGpu.version += mDirty ? 1u : 0u; // (a render origin that moved the lights changes nothing in the image)
    mDirty = false;
    mOriginMoved = false;
}

void Scene::WriteDynamicData()
{
    AIR_PROFILE_SCOPE("Scene.WriteDynamicData");
    std::vector<gpu::MaterialData> materials;
    materials.reserve(mDesc.materials.size());
    for (const Material& m : mDesc.materials)
    {
        materials.push_back(m.ToGpu());
        if (m.plantCards < mPlantCards.size())
        {
            materials.back().plantCards = mDevice.GetBindlessSRV(mPlantCards[m.plantCards]);
        }
        if (m.flow < mFlows.size())
        {
            materials.back().flow = mDevice.GetBindlessSRV(mFlows[m.flow]);
        }
    }
    WriteBuffer(mDevice, mMaterialRing[mRingSlot], materials.data(), materials.size() * sizeof(gpu::MaterialData));
    mGpu.materials = mMaterialRing[mRingSlot];

    double totalPower = 0.0;
    std::vector<gpu::LightTriangle> lights = BuildLightTriangles(mDesc, &totalPower);
    for (gpu::LightTriangle& light : lights) // relative to the render origin (docs/architecture.md §8.29)
    {
        light.p0 = (WorldPosition{} + light.p0 - mOrigin).ToFloat();
    }
    const std::vector<gpu::LightTreeNode> tree = BuildLightTree(lights); // also sets the lights' trails
    mGpu.lightGroups = BuildLightGroups(lights, mDesc);
    mGpu.lightTriangles = lights;
    if (lights.empty())
    {
        lights.emplace_back(); // keep a valid buffer to bind
    }

    // Grows a ring slot to hold `count` elements; the old buffer goes once the GPU is done with it.
    auto ensure = [&](std::vector<rhi::BufferHandle>& ring, std::vector<u32>& capacity, size_t count, u32 stride,
                      const char* what)
    {
        if (capacity[mRingSlot] >= count)
        {
            return;
        }
        if (ring[mRingSlot].IsValid())
        {
            mDevice.DestroyBuffer(ring[mRingSlot]);
        }
        ring[mRingSlot] = mDevice.CreateBuffer({.size = count * stride,
                                                .stride = stride,
                                                .usage = BufferUsage::ShaderResource,
                                                .memory = MemoryLocation::DeviceLocalHost,
                                                .debugName = std::format("{}.{}[{}]", mDesc.name, what, mRingSlot)});
        capacity[mRingSlot] = u32(count);
    };
    ensure(mLightRing, mLightRingCapacity, lights.size(), sizeof(gpu::LightTriangle), "Lights");
    WriteBuffer(mDevice, mLightRing[mRingSlot], lights.data(), lights.size() * sizeof(gpu::LightTriangle));
    mGpu.lights = mLightRing[mRingSlot];
    ensure(mLightTreeRing, mLightTreeRingCapacity, tree.size(), sizeof(gpu::LightTreeNode), "LightTree");
    WriteBuffer(mDevice, mLightTreeRing[mRingSlot], tree.data(), tree.size() * sizeof(gpu::LightTreeNode));
    mGpu.lightTree = mLightTreeRing[mRingSlot];
    std::vector<u32> firstLights = FirstLightIndices(mDesc);
    firstLights.resize(InstanceCount(), gpu::kInvalidIndex); // clustered meshes and the terrain emit not
    WriteBuffer(mDevice, mInstanceLightRing[mRingSlot], firstLights.data(), firstLights.size() * sizeof(u32));
    mGpu.instanceLights = mInstanceLightRing[mRingSlot];
    const gpu::LightGroup noGroup{};
    const size_t groups = std::max<size_t>(mGpu.lightGroups.size(), 1);
    ensure(mLightGroupRing, mLightGroupRingCapacity, groups, sizeof(gpu::LightGroup), "LightGroups");
    WriteBuffer(mDevice, mLightGroupRing[mRingSlot], mGpu.lightGroups.empty() ? &noGroup : mGpu.lightGroups.data(),
                groups * sizeof(gpu::LightGroup));
    mGpu.lightGroupTable = mLightGroupRing[mRingSlot];
    mGpu.lightCount = totalPower > 0.0 ? u32(lights.size()) : 0u;
    mGpu.lightPower = float(totalPower);
    WriteFog();

    // The sky table is only rebuilt when the sky changes (off the frame thread with async rebuilds,
    // which keep the old table meanwhile); every slot gets a copy.
    if (!mSkyTableBuilt || !(mSkyTableFor == mDesc.sky))
    {
        if (!mAsyncRebuilds || !mSkyTableBuilt)
        {
            ApplySky(BuildSkyTable(mDesc.sky, mDesc.environment), mDesc.sky);
        }
        else if (!mSkyRebuild.task.IsValid())
        {
            mSkyRebuild.result = std::make_unique<SkyBuild>(SkyBuild{mDesc.sky, mDesc.environment, {}});
            mSkyRebuild.task = TaskSystem::Global().Launch(
                "Scene.BuildSky", [build = mSkyRebuild.result.get()]
                { build->table = BuildSkyTable(build->sky, build->environment); }, {}, TaskPriority::Background);
        }
    }
    mSkyTable.data.uniformRadiance = mDesc.environment;
    if (mSkyTable.data.width == 0)
    {
        mSkyTable.data.meanRadiance = mDesc.environment;
    }
    const std::vector<float> placeholder(3, 0.0f);
    const std::vector<float>& skyTable = mSkyTable.radiance.empty() ? placeholder : mSkyTable.radiance;
    ensure(mSkyRing, mSkyRingCapacity, skyTable.size(), sizeof(float), "SkyTable");
    WriteBuffer(mDevice, mSkyRing[mRingSlot], skyTable.data(), skyTable.size() * sizeof(float));
    mGpu.skyTable = mSkyRing[mRingSlot];
    mGpu.sky = mSkyTable.data;

    // The clouds are baked and uploaded only when they change (the old resources go once the GPU
    // is done with them).
    if (!mCloudsBuilt || !(mCloudsFor == mDesc.clouds))
    {
        const bool bakeDetail = !mGpu.cloudDetail.IsValid() || mCloudsFor.seed != mDesc.clouds.seed;
        // An atlas saves memory, but costs a dependent lookup per density tap.
        // Decide only at a bake, never in response to frame-to-frame fluctuations.
        bool sparse = !mDevice.GetVideoMemoryBudget().Pressure().IsRelaxed();
        // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing in the engine writes the environment
        if (const char* mode = std::getenv("AIR_CLOUD_STORAGE"))
        {
            if (std::strcmp(mode, "sparse") == 0 || std::strcmp(mode, "dense") == 0)
            {
                sparse = std::strcmp(mode, "sparse") == 0;
            }
        }
        if (!mAsyncRebuilds || !mCloudsBuilt)
        {
            ApplyClouds(BuildGpuCloudVolume(mDesc.clouds, bakeDetail, sparse), mDesc.clouds);
        }
        else if (!mCloudRebuild.task.IsValid())
        {
            mCloudRebuild.result = std::make_unique<CloudBuild>(CloudBuild{mDesc.clouds, {}});
            mCloudRebuild.task = TaskSystem::Global().Launch(
                "Scene.BuildClouds", [build = mCloudRebuild.result.get(), bakeDetail, sparse]
                { build->volume = BuildGpuCloudVolume(build->clouds, bakeDetail, sparse); }, {},
                TaskPriority::Background);
        }
    }

    // The volumes likewise, each on its own.
    const bool volumesChanged =
        !mVolumesBuilt || mVolumes.size() != mDesc.volumes.size() ||
        !std::equal(mVolumes.begin(), mVolumes.end(), mDesc.volumes.begin(),
                    [](const LoadedVolume& loaded, const Volume& desc) { return loaded.desc == desc; });
    if (volumesChanged)
    {
        if (!mAsyncRebuilds || !mVolumesBuilt)
        {
            UpdateVolumes();
        }
        else if (!mVolumeRebuild.task.IsValid())
        {
            mVolumeRebuild.result = std::make_unique<VolumeBuild>();
            mVolumeRebuild.result->descs = mDesc.volumes;
            mVolumeRebuild.result->jobs = PlanVolumes(mDesc.volumes);
            mVolumeRebuild.task = TaskSystem::Global().Launch(
                "Scene.BuildVolumes", [build = mVolumeRebuild.result.get()] { BuildVolumeJobs(build->jobs); }, {},
                TaskPriority::Background);
        }
    }
}

void Scene::ApplySky(SkyTable table, const Sky& sky)
{
    mSkyTable = std::move(table);
    mSkyTableFor = sky;
    mSkyTableBuilt = true;
    DestroyAerial();
    if (!mSkyTable.aerialInscatter.empty())
    {
        auto upload = [&](const std::vector<u16>& texels, const char* what)
        {
            return UploadTexture({.dimension = rhi::TextureDimension::Tex3D,
                                  .format = rhi::Format::RGBA16_FLOAT,
                                  .width = mSkyTable.aerialWidth,
                                  .height = mSkyTable.aerialHeight,
                                  .depthOrArraySize = mSkyTable.data.aerialSlices,
                                  .debugName = std::format("{}.{}", mDesc.name, what)},
                                 texels.data());
        };
        mGpu.aerialInscatter = upload(mSkyTable.aerialInscatter, "AerialInscatter");
        mGpu.aerialTransmittance = upload(mSkyTable.aerialTransmittance, "AerialTransmittance");
        mGpu.aerialMultiple = upload(mSkyTable.aerialMultiple, "AerialMultiple");
    }
}

void Scene::ApplyClouds(const CloudVolume& volume, const Clouds& clouds)
{
    // The old resources go once the GPU is done with them.
    const bool keepDetail = clouds.enabled && volume.detail.empty();
    DestroyClouds(keepDetail);
    mGpu.clouds = volume.data;
    if (volume.data.enabled != 0)
    {
        const gpu::CloudData& c = volume.data;
        const u32 width = c.atlasInvDepth > 0.0f ? gpu::kCloudAtlasSide * gpu::kCloudBrickPitch : c.gridX;
        const u32 rows = c.atlasInvDepth > 0.0f ? width : c.gridZ;
        mGpu.cloudBase = UploadTexture({.dimension = rhi::TextureDimension::Tex3D,
                                        .format = rhi::Format::R8_UNORM,
                                        .width = width,
                                        .height = rows,
                                        .depthOrArraySize = u32(volume.base.size() / (size_t(width) * rows)),
                                        .debugName = std::format("{}.CloudBase", mDesc.name)},
                                       volume.base.data());
        if (!keepDetail)
        {
            mGpu.cloudDetail = UploadTexture({.dimension = rhi::TextureDimension::Tex3D,
                                              .format = rhi::Format::R8_UNORM,
                                              .width = volume.detailSize,
                                              .height = volume.detailSize,
                                              .depthOrArraySize = volume.detailSize,
                                              .debugName = std::format("{}.CloudDetail", mDesc.name)},
                                             volume.detail.data());
        }
        mGpu.cloudMajorants = UploadBuffer({.stride = sizeof(float),
                                            .usage = BufferUsage::ShaderResource,
                                            .debugName = std::format("{}.CloudMajorants", mDesc.name)},
                                           volume.majorants.data(), volume.majorants.size() * sizeof(float));
    }
    mCloudsFor = clouds;
    mCloudsBuilt = true;
}

void Scene::UpdateVolumes()
{
    AIR_PROFILE_SCOPE("Scene.UpdateVolumes");
    VolumeBuild build{mDesc.volumes, PlanVolumes(mDesc.volumes)};
    BuildVolumeJobs(build.jobs);
    ApplyVolumes(build.descs, build.jobs);
}

namespace
{
bool SameVolumeSource(const Volume& a, const Volume& b)
{
    return a.file == b.file && a.grid == b.grid && a.maxResolution == b.maxResolution && a.seed == b.seed;
}
} // namespace

// The volumes of `descs` that need building: not one the scene has with exactly that description. A job
// takes the voxels of a kept volume with the same source, or of an earlier job with the same source.
std::vector<Scene::VolumeJob> Scene::PlanVolumes(const std::vector<Volume>& descs) const
{
    std::vector<bool> taken(mVolumes.size(), false);
    std::vector<VolumeJob> jobs;
    for (size_t i = 0; i < descs.size(); ++i)
    {
        bool kept = false;
        for (size_t j = 0; j < mVolumes.size() && !kept; ++j)
        {
            if (!taken[j] && mVolumes[j].desc == descs[i])
            {
                taken[j] = kept = true;
            }
        }
        if (kept)
        {
            continue;
        }
        VolumeJob job;
        job.index = i;
        job.desc = descs[i];
        if (job.desc.enabled)
        {
            for (const LoadedVolume& volume : mVolumes)
            {
                if (!job.grid && volume.grid && SameVolumeSource(volume.desc, job.desc))
                {
                    job.grid = volume.grid;
                }
            }
            for (size_t k = 0; k < jobs.size() && !job.grid && job.gridFrom == ~size_t(0); ++k)
            {
                if (jobs[k].desc.enabled && !jobs[k].grid && jobs[k].gridFrom == ~size_t(0) &&
                    SameVolumeSource(jobs[k].desc, job.desc))
                {
                    job.gridFrom = k;
                }
            }
        }
        jobs.push_back(std::move(job));
    }
    return jobs;
}

// CPU only, any thread: reads the volumes' sources (each once) and builds their voxels and bricks, the
// jobs in parallel.
void Scene::BuildVolumeJobs(std::vector<VolumeJob>& jobs)
{
    TaskSystem& tasks = TaskSystem::Current();
    tasks.ParallelFor(u32(jobs.size()),
                      [&](u32 i)
                      {
                          VolumeJob& job = jobs[i];
                          if (job.desc.enabled && !job.grid && job.gridFrom == ~size_t(0))
                          {
                              std::optional<VolumeGrid> loaded = LoadVolumeGrid(job.desc, &job.error);
                              if (loaded)
                              {
                                  job.grid = std::make_shared<const VolumeGrid>(std::move(*loaded));
                              }
                          }
                      });
    tasks.ParallelFor(u32(jobs.size()),
                      [&](u32 i)
                      {
                          VolumeJob& job = jobs[i];
                          if (!job.desc.enabled)
                          {
                              return;
                          }
                          if (job.gridFrom != ~size_t(0))
                          {
                              job.grid = jobs[job.gridFrom].grid; // read after the first loop: no race
                              job.error = job.grid ? std::string() : jobs[job.gridFrom].error;
                          }
                          if (job.grid)
                          {
                              job.built = BuildVolume(job.desc, *job.grid);
                          }
                      });
}

// The frame thread: keeps the volumes that did not change, uploads the built ones, releases the rest.
void Scene::ApplyVolumes(const std::vector<Volume>& descs, std::vector<VolumeJob>& jobs)
{
    // A volume that did not change keeps its resources (the plan left it out of the jobs).
    std::vector<LoadedVolume> previous = std::move(mVolumes);
    mVolumes.clear();
    mVolumes.resize(descs.size());
    std::vector<bool> taken(previous.size(), false);
    std::vector<bool> isJob(descs.size(), false);
    for (const VolumeJob& job : jobs)
    {
        isJob[job.index] = true;
    }
    for (size_t i = 0; i < descs.size(); ++i)
    {
        for (size_t j = 0; j < previous.size() && !isJob[i]; ++j)
        {
            if (!taken[j] && previous[j].desc == descs[i])
            {
                mVolumes[i] = std::move(previous[j]);
                previous[j] = {}; // its handles now belong to mVolumes[i]
                taken[j] = true;
                break;
            }
        }
    }
    auto keptBytes = [&]
    {
        std::vector<const VolumeGrid*> distinct;
        size_t bytes = 0;
        for (const LoadedVolume& volume : mVolumes)
        {
            if (volume.grid && std::find(distinct.begin(), distinct.end(), volume.grid.get()) == distinct.end())
            {
                distinct.push_back(volume.grid.get());
                bytes += volume.grid->density.size() * sizeof(float);
            }
        }
        return bytes;
    };
    auto keptGrid = [&](const VolumeGrid* grid) {
        return std::any_of(mVolumes.begin(), mVolumes.end(),
                           [&](const LoadedVolume& v) { return v.grid.get() == grid; });
    };
    for (VolumeJob& job : jobs)
    {
        const size_t i = job.index;
        const Volume& desc = job.desc;
        LoadedVolume& out = mVolumes[i];
        out.desc = desc;
        out.error = std::move(job.error);
        if (!desc.enabled)
        {
            continue;
        }
        if (!job.built)
        {
            AIR_LOG(Error, "Volume", "{}", out.error);
            continue;
        }
        const VolumeResources& built = *job.built;
        const gpu::VolumeData& v = built.data;
        out.density = UploadTexture({.dimension = rhi::TextureDimension::Tex3D,
                                     .format = rhi::Format::R16_FLOAT,
                                     .width = v.sizeX + 2,
                                     .height = v.sizeY + 2,
                                     .depthOrArraySize = v.sizeZ + 2,
                                     .debugName = std::format("{}.Volume{}.Density", mDesc.name, i)},
                                    built.density.data());
        out.majorants = UploadBuffer({.stride = sizeof(float),
                                      .usage = BufferUsage::ShaderResource,
                                      .debugName = std::format("{}.Volume{}.Majorants", mDesc.name, i)},
                                     built.majorants.data(), built.majorants.size() * sizeof(float));
        out.data = v;
        out.data.density = mDevice.GetBindlessSRV(out.density);
        out.data.majorants = mDevice.GetBindlessSRV(out.majorants);
        // The bricks; empty tables get one element so that every buffer can be bound.
        auto upload = [&](const std::vector<u32>& words, std::string name)
        {
            const u32 none = 0;
            const rhi::BufferHandle buffer = UploadBuffer(
                {.stride = sizeof(u32), .usage = BufferUsage::ShaderResource, .debugName = std::move(name)},
                words.empty() ? &none : words.data(), std::max<size_t>(words.size(), 1) * sizeof(u32));
            out.brickBuffers.push_back(buffer);
            return mDevice.GetBindlessSRV(buffer);
        };
        for (u32 level = 0; level < gpu::kVolumeLevels; ++level)
        {
            const VolumeBricks::Level& source = built.bricks.levels[level];
            gpu::VolumeBrickLevel& l = out.levels[level];
            l = source.data;
            const std::string name = std::format("{}.Volume{}.Level{}", mDesc.name, i, level);
            l.indirection = upload(source.indirection, name + ".Indirection");
            l.distance = upload(source.distance, name + ".Distance");
            l.bricks = upload(source.bricks, name + ".Bricks");
            l.ranges = upload(source.ranges, name + ".Ranges");
        }
        const VolumeBricks& bricks = built.bricks;
        out.ao = UploadTexture({.dimension = rhi::TextureDimension::Tex3D,
                                .format = rhi::Format::R8_UNORM,
                                .width = bricks.data.aoX,
                                .height = bricks.data.aoY,
                                .depthOrArraySize = bricks.data.aoZ,
                                .debugName = std::format("{}.Volume{}.Occlusion", mDesc.name, i)},
                               bricks.ao.data());
        out.march = bricks.data;
        out.march.ao = mDevice.GetBindlessSRV(out.ao);
        // The voxels are kept (up to 512 MiB over all volumes) for edits of the optics or the placement.
        if (keptGrid(job.grid.get()) || keptBytes() + job.grid->density.size() * sizeof(float) <= (size_t(512) << 20))
        {
            out.grid = job.grid;
        }
        job.built.reset(); // the texels are on their way to the GPU
    }
    for (LoadedVolume& old : previous)
    {
        DestroyVolume(old);
    }
    UploadVolumeTables();
    mVolumesBuilt = true;
}

void Scene::UploadVolumeTables()
{
    // The tables the GPU reads: the volumes that loaded, placed relative to the render origin (their grids and bricks
    // are relative to their corners).
    const auto place = [&](float3& p) { p = (WorldPosition{} + p - mOrigin).ToFloat(); };
    mGpu.volumes.clear();
    mGpu.volumeMarch.clear();
    mGpu.volumeLevels.clear();
    for (const LoadedVolume& volume : mVolumes)
    {
        if (volume.data.enabled != 0)
        {
            place(mGpu.volumes.emplace_back(volume.data).origin);
            gpu::VolumeMarchData march = volume.march;
            march.levels = u32(mGpu.volumeLevels.size());
            place(march.boundsMin);
            place(march.boundsMax);
            place(march.aoCorner);
            mGpu.volumeMarch.push_back(march);
            for (const gpu::VolumeBrickLevel& level : volume.levels)
            {
                place(mGpu.volumeLevels.emplace_back(level).corner);
            }
        }
    }
    for (rhi::BufferHandle* table : {&mGpu.volumeTable, &mGpu.volumeMarchTable, &mGpu.volumeLevelTable})
    {
        if (table->IsValid())
        {
            mDevice.DestroyBuffer(*table);
            *table = {};
        }
    }
    if (!mGpu.volumes.empty())
    {
        auto table = [&](const void* data, size_t count, u32 stride, const char* what)
        {
            return UploadBuffer({.stride = stride,
                                 .usage = BufferUsage::ShaderResource,
                                 .debugName = std::format("{}.{}", mDesc.name, what)},
                                data, count * stride);
        };
        mGpu.volumeTable = table(mGpu.volumes.data(), mGpu.volumes.size(), sizeof(gpu::VolumeData), "Volumes");
        mGpu.volumeMarchTable =
            table(mGpu.volumeMarch.data(), mGpu.volumeMarch.size(), sizeof(gpu::VolumeMarchData), "VolumeMarch");
        mGpu.volumeLevelTable =
            table(mGpu.volumeLevels.data(), mGpu.volumeLevels.size(), sizeof(gpu::VolumeBrickLevel), "VolumeLevels");
    }
}

void Scene::DestroyAerial()
{
    if (mGpu.aerialInscatter.IsValid())
    {
        mDevice.DestroyTexture(mGpu.aerialInscatter);
        mDevice.DestroyTexture(mGpu.aerialTransmittance);
        mDevice.DestroyTexture(mGpu.aerialMultiple);
    }
    mGpu.aerialInscatter = {};
    mGpu.aerialTransmittance = {};
    mGpu.aerialMultiple = {};
}

void Scene::DestroyVolume(LoadedVolume& volume)
{
    if (volume.density.IsValid())
    {
        mDevice.DestroyTexture(volume.density);
    }
    if (volume.majorants.IsValid())
    {
        mDevice.DestroyBuffer(volume.majorants);
    }
    for (rhi::BufferHandle buffer : volume.brickBuffers)
    {
        mDevice.DestroyBuffer(buffer);
    }
    if (volume.ao.IsValid())
    {
        mDevice.DestroyTexture(volume.ao);
    }
    volume.density = {};
    volume.majorants = {};
    volume.brickBuffers.clear();
    volume.ao = {};
}

void Scene::DestroyClouds(bool keepDetail)
{
    if (mGpu.cloudBase.IsValid())
    {
        mDevice.DestroyTexture(mGpu.cloudBase);
        mDevice.DestroyBuffer(mGpu.cloudMajorants);
    }
    if (!keepDetail && mGpu.cloudDetail.IsValid())
    {
        mDevice.DestroyTexture(mGpu.cloudDetail);
        mGpu.cloudDetail = {};
    }
    mGpu.cloudBase = {};
    mGpu.cloudMajorants = {};
}

} // namespace air::renderer
