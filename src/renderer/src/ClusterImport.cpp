// Clustered glTF import (SceneFiles.h, ImportClusteredModel): the file's JSON through cgltf, its buffers
// mapped into memory, its meshopt-compressed views decoded mesh by mesh, every mesh clustered
// (ClusterGeometry.h) on the workers within a budget of triangles in flight, the results written to the
// cache file as they finish. The parts of textured materials keep their texture coordinates.

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/SceneFiles.h"

#include "air/core/Assert.h"
#include "air/core/Json.h"
#include "air/core/Log.h"

#include "GltfMaterials.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string_view>
#include <thread>

#if AIR_WITH_MODEL_FILES
#include "cgltf.h"
#endif
#if AIR_WITH_MESHOPTIMIZER
#include "meshoptimizer.h"
#endif

namespace air::renderer
{

#if AIR_WITH_MODEL_FILES && AIR_WITH_MESHOPTIMIZER

namespace
{

u64 Mix(u64 h, u64 v)
{
    // FNV-1a over the bytes of v.
    for (int i = 0; i < 8; ++i)
    {
        h ^= (v >> (8 * i)) & 0xFF;
        h *= 0x100000001B3ull;
    }
    return h;
}

u64 FileStamp(u64 h, const std::filesystem::path& path)
{
    std::error_code ec;
    h = Mix(h, u64(std::filesystem::file_size(path, ec)));
    const auto time = std::filesystem::last_write_time(path, ec);
    return Mix(h, u64(time.time_since_epoch().count()));
}

// A buffer view's bytes: decoded from its EXT_meshopt_compression data (into `storage`), else in place.
std::span<const u8> ViewBytes(const cgltf_buffer_view* view, std::vector<u8>& storage, std::string* error)
{
    if (!view)
    {
        return {};
    }
    if (view->has_meshopt_compression)
    {
        const cgltf_meshopt_compression& mc = view->meshopt_compression;
        const u8* source = mc.buffer && mc.buffer->data ? static_cast<const u8*>(mc.buffer->data) + mc.offset : nullptr;
        if (!source)
        {
            *error = "a compressed buffer view without data";
            return {};
        }
        storage.resize(mc.count * mc.stride);
        int result = -1;
        switch (mc.mode)
        {
        case cgltf_meshopt_compression_mode_attributes:
            result = meshopt_decodeVertexBuffer(storage.data(), mc.count, mc.stride, source, mc.size);
            break;
        case cgltf_meshopt_compression_mode_triangles:
            result = meshopt_decodeIndexBuffer(storage.data(), mc.count, mc.stride, source, mc.size);
            break;
        case cgltf_meshopt_compression_mode_indices:
            result = meshopt_decodeIndexSequence(storage.data(), mc.count, mc.stride, source, mc.size);
            break;
        default: break;
        }
        if (result != 0)
        {
            *error = std::format("meshopt decoding failed ({})", result);
            return {};
        }
        switch (mc.filter)
        {
        case cgltf_meshopt_compression_filter_octahedral:
            meshopt_decodeFilterOct(storage.data(), mc.count, mc.stride);
            break;
        case cgltf_meshopt_compression_filter_quaternion:
            meshopt_decodeFilterQuat(storage.data(), mc.count, mc.stride);
            break;
        case cgltf_meshopt_compression_filter_exponential:
            meshopt_decodeFilterExp(storage.data(), mc.count, mc.stride);
            break;
        default: break;
        }
        return storage;
    }
    if (!view->buffer || !view->buffer->data)
    {
        *error = "a buffer view without data";
        return {};
    }
    return {static_cast<const u8*>(view->buffer->data) + view->offset, view->size};
}

float ComponentToFloat(const u8* p, cgltf_component_type type, bool normalized)
{
    switch (type)
    {
    case cgltf_component_type_r_32f:
    {
        float f;
        std::memcpy(&f, p, 4);
        return f;
    }
    case cgltf_component_type_r_16:
    {
        std::int16_t v;
        std::memcpy(&v, p, 2);
        return normalized ? std::max(float(v) / 32767.0f, -1.0f) : float(v);
    }
    case cgltf_component_type_r_16u:
    {
        u16 v;
        std::memcpy(&v, p, 2);
        return normalized ? float(v) / 65535.0f : float(v);
    }
    case cgltf_component_type_r_8:
    {
        const std::int8_t v = std::int8_t(*p);
        return normalized ? std::max(float(v) / 127.0f, -1.0f) : float(v);
    }
    case cgltf_component_type_r_8u: return normalized ? float(*p) / 255.0f : float(*p);
    default: return 0.0f;
    }
}

bool ReadPositions(const cgltf_accessor* accessor, std::vector<float3>& out, std::string* error)
{
    std::vector<u8> storage;
    const std::span<const u8> bytes = ViewBytes(accessor->buffer_view, storage, error);
    if (bytes.empty() || accessor->type != cgltf_type_vec3)
    {
        if (error->empty())
        {
            *error = "positions without data";
        }
        return false;
    }
    const size_t component = cgltf_component_size(accessor->component_type);
    const size_t stride = accessor->stride ? accessor->stride : component * 3;
    if (accessor->offset + (accessor->count - 1) * stride + component * 3 > bytes.size())
    {
        *error = "positions out of their buffer view";
        return false;
    }
    out.resize(accessor->count);
    for (size_t i = 0; i < accessor->count; ++i)
    {
        const u8* p = bytes.data() + accessor->offset + i * stride;
        out[i] = float3(ComponentToFloat(p, accessor->component_type, accessor->normalized),
                        ComponentToFloat(p + component, accessor->component_type, accessor->normalized),
                        ComponentToFloat(p + 2 * component, accessor->component_type, accessor->normalized));
    }
    return true;
}

// TEXCOORD_0 (float, or normalized 8 / 16 bits): coordinates the builder can quantize, a broken file's NaN or
// infinity as 0.
bool ReadTexcoords(const cgltf_accessor* accessor, std::vector<hlsl::float2>& out, std::string* error)
{
    std::vector<u8> storage;
    const std::span<const u8> bytes = ViewBytes(accessor->buffer_view, storage, error);
    if (bytes.empty() || accessor->type != cgltf_type_vec2)
    {
        if (error->empty())
        {
            *error = "texture coordinates without data";
        }
        return false;
    }
    const size_t component = cgltf_component_size(accessor->component_type);
    const size_t stride = accessor->stride ? accessor->stride : component * 2;
    if (accessor->offset + (accessor->count - 1) * stride + component * 2 > bytes.size())
    {
        *error = "texture coordinates out of their buffer view";
        return false;
    }
    out.resize(accessor->count);
    for (size_t i = 0; i < accessor->count; ++i)
    {
        const u8* p = bytes.data() + accessor->offset + i * stride;
        const float u = ComponentToFloat(p, accessor->component_type, accessor->normalized);
        const float v = ComponentToFloat(p + component, accessor->component_type, accessor->normalized);
        out[i] = hlsl::float2(std::isfinite(u) ? u : 0.0f, std::isfinite(v) ? v : 0.0f);
    }
    return true;
}

bool ReadIndices(const cgltf_accessor* accessor, size_t vertexCount, std::vector<u32>& out, std::string* error)
{
    std::vector<u8> storage;
    const std::span<const u8> bytes = ViewBytes(accessor->buffer_view, storage, error);
    if (bytes.empty())
    {
        if (error->empty())
        {
            *error = "indices without data";
        }
        return false;
    }
    const size_t component = cgltf_component_size(accessor->component_type);
    const size_t stride = accessor->stride ? accessor->stride : component;
    if (accessor->offset + (accessor->count - 1) * stride + component > bytes.size())
    {
        *error = "indices out of their buffer view";
        return false;
    }
    out.resize(accessor->count);
    for (size_t i = 0; i < accessor->count; ++i)
    {
        const u8* p = bytes.data() + accessor->offset + i * stride;
        u32 v = 0;
        if (component == 4)
        {
            std::memcpy(&v, p, 4);
        }
        else if (component == 2)
        {
            u16 s;
            std::memcpy(&s, p, 2);
            v = s;
        }
        else
        {
            v = *p;
        }
        out[i] = v < vertexCount ? v : 0;
    }
    return true;
}

// One mesh clustered: its parts decoded and handed to BuildClusteredMesh.
struct MeshJob
{
    u32 mesh = 0;
    u64 triangles = 0;
    ClusteredMesh result;
    std::vector<u8> geometry;
    std::string error;
    bool outOfMemory = false; // its allocations failed: built again alone
    bool alone = false;       // nothing else was in flight
};

// `textured`: per material of the file (one more for primitives without one), 1 for one that samples textures, whose
// parts keep their texture coordinates. `allLeafCards`: ClusterImportOptions::leafCards.
void BuildMeshJob(const cgltf_data& data, std::span<const u8> textured, bool allLeafCards, MeshJob& job)
{
    const cgltf_mesh& mesh = data.meshes[job.mesh];
    std::vector<std::vector<float3>> positions(mesh.primitives_count);
    std::vector<std::vector<hlsl::float2>> uvs(mesh.primitives_count);
    std::vector<std::vector<u32>> indices(mesh.primitives_count);
    std::vector<ClusterMeshPart> parts;
    const bool leafCards = allLeafCards || detail::GltfLeafCards(data, mesh);
    for (size_t p = 0; p < mesh.primitives_count; ++p)
    {
        const cgltf_primitive& prim = mesh.primitives[p];
        ClusterMeshPart part;
        part.material = prim.material ? u32(prim.material - data.materials) : u32(data.materials_count);
        part.leafCards = leafCards && prim.material && prim.material->alpha_mode == cgltf_alpha_mode_mask;
        const cgltf_accessor* position = nullptr;
        const cgltf_accessor* texcoord = nullptr;
        for (size_t a = 0; a < prim.attributes_count; ++a)
        {
            if (prim.attributes[a].type == cgltf_attribute_type_position)
            {
                position = prim.attributes[a].data;
            }
            else if (prim.attributes[a].type == cgltf_attribute_type_texcoord && prim.attributes[a].index == 0)
            {
                texcoord = prim.attributes[a].data;
            }
        }
        if (prim.type == cgltf_primitive_type_triangles && position && position->count > 0)
        {
            if (!ReadPositions(position, positions[p], &job.error))
            {
                job.error = std::format("mesh {} primitive {}: {}", job.mesh, p, job.error);
                return;
            }
            if (prim.indices)
            {
                if (!ReadIndices(prim.indices, positions[p].size(), indices[p], &job.error))
                {
                    job.error = std::format("mesh {} primitive {}: {}", job.mesh, p, job.error);
                    return;
                }
            }
            else
            {
                indices[p].resize(positions[p].size());
                for (u32 i = 0; i < indices[p].size(); ++i)
                {
                    indices[p][i] = i;
                }
            }
            part.positions = positions[p];
            part.indices = indices[p];
            if (texcoord && texcoord->count == position->count && part.material < textured.size() &&
                textured[part.material] != 0)
            {
                if (!ReadTexcoords(texcoord, uvs[p], &job.error))
                {
                    job.error = std::format("mesh {} primitive {}: {}", job.mesh, p, job.error);
                    return;
                }
                part.uvs = uvs[p];
            }
        }
        parts.push_back(part); // empty parts keep the part numbering of the primitives
    }
    job.result = BuildClusteredMesh(mesh.name ? mesh.name : std::format("Mesh{}", job.mesh), parts, job.geometry);
}

// BuildMeshJob, its failures in the job: out of memory (other meshes in flight hold it) to try again, anything
// else an error. A task's exception would only be logged, its mesh left empty in the cache.
void RunMeshJob(const cgltf_data& data, std::span<const u8> textured, bool allLeafCards, MeshJob& job)
{
    try
    {
        BuildMeshJob(data, textured, allLeafCards, job);
        StoreClusterGroups(job.result, job.geometry); // compressed on the build's tasks, not the writer's thread
    }
    catch (const std::bad_alloc&)
    {
        job.result = {};
        std::vector<u8>().swap(job.geometry);
        job.outOfMemory = true;
    }
    catch (const std::exception& e)
    {
        job.result = {};
        std::vector<u8>().swap(job.geometry);
        job.error = std::format("mesh {}: {}", job.mesh, e.what());
    }
}

// Clusters every mesh into the cache file at `cachePath`.
bool BuildCache(const cgltf_data& data, std::span<const u8> textured, bool allLeafCards,
                const std::filesystem::path& cachePath, u64 fingerprint, u64 budget, std::string* error)
{
    const u32 meshCount = u32(data.meshes_count);
    std::vector<MeshJob> jobs(meshCount);
    u64 totalTriangles = 0;
    for (u32 m = 0; m < meshCount; ++m)
    {
        jobs[m].mesh = m;
        for (size_t p = 0; p < data.meshes[m].primitives_count; ++p)
        {
            const cgltf_primitive& prim = data.meshes[m].primitives[p];
            jobs[m].triangles += prim.indices ? prim.indices->count / 3 : 0;
        }
        totalTriangles += jobs[m].triangles;
    }
    // The largest first, so that the last to finish are small.
    std::vector<u32> order(meshCount);
    for (u32 m = 0; m < meshCount; ++m)
    {
        order[m] = m;
    }
    std::sort(order.begin(), order.end(), [&](u32 a, u32 b) { return jobs[a].triangles > jobs[b].triangles; });

    ClusterCacheWriter writer;
    if (!writer.Open(cachePath, meshCount, error))
    {
        return false;
    }
    AIR_LOG(Info, "Clusters", "clustering {} meshes ({:.0f} M triangles) into {}", meshCount,
            double(totalTriangles) / 1e6, cachePath.string());
    const auto start = std::chrono::steady_clock::now();
    TaskSystem& tasks = TaskSystem::Current();
    std::vector<TaskHandle> handles(meshCount);
    u64 inFlight = 0;
    u32 running = 0;
    u32 next = 0;
    u32 done = 0;
    u64 doneTriangles = 0;
    u64 groupCount = 0;
    u64 errorsRaised = 0;
    u64 textureErrorsRaised = 0;
    float uvError = 0.0f;
    std::vector<u32> retries; // meshes that ran out of memory beside others: built again alone, at the end
    std::string failure;
    auto lastReport = start;
    while (done < meshCount)
    {
        while (failure.empty())
        {
            MeshJob* job = nullptr;
            if (next < meshCount && (inFlight == 0 || inFlight + jobs[order[next]].triangles <= budget))
            {
                job = &jobs[order[next++]];
            }
            else if (next == meshCount && inFlight == 0 && !retries.empty())
            {
                job = &jobs[retries.back()];
                retries.pop_back();
                job->outOfMemory = false;
            }
            if (job == nullptr)
            {
                break;
            }
            job->alone = inFlight == 0;
            inFlight += job->triangles;
            ++running;
            handles[job->mesh] = tasks.Launch(
                "Clusters.BuildMesh", [&data, textured, allLeafCards, job]
                { RunMeshJob(data, textured, allLeafCards, *job); }, {}, TaskPriority::Normal);
        }
        // Collect what finished (in any order) and write it.
        bool progressed = false;
        for (u32 i = 0; i < meshCount; ++i)
        {
            if (handles[i].IsValid() && handles[i].IsCompleted())
            {
                handles[i] = {};
                MeshJob& job = jobs[i];
                inFlight -= job.triangles;
                --running;
                progressed = true;
                if (job.outOfMemory && !job.alone)
                {
                    AIR_LOG(Warning, "Clusters",
                            "mesh {} ({:.1f} M triangles) ran out of memory beside others: it is built again alone", i,
                            double(job.triangles) / 1e6);
                    retries.push_back(i);
                    continue;
                }
                if (job.outOfMemory && failure.empty())
                {
                    failure = std::format("mesh {}: out of memory with nothing else in flight", i);
                }
                doneTriangles += job.triangles;
                ++done;
                if (!job.error.empty() && failure.empty())
                {
                    failure = job.error;
                }
                groupCount += job.result.groups.size();
                errorsRaised += job.result.errorsRaised;
                textureErrorsRaised += job.result.textureErrorsRaised;
                uvError = std::max(uvError, job.result.uvError);
                if (failure.empty() && !writer.Add(job.mesh, std::move(job.result), job.geometry))
                {
                    failure = std::format("{}: cannot write it", cachePath.string());
                }
                job.result = {};
                std::vector<u8>().swap(job.geometry);
            }
        }
        if (!failure.empty() && running == 0)
        {
            break; // nothing in flight any more
        }
        if (!progressed)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - lastReport > std::chrono::seconds(10))
        {
            lastReport = now;
            AIR_LOG(Info, "Clusters", "  {}/{} meshes, {:.0f}/{:.0f} M triangles, {:.0f} s", done, meshCount,
                    double(doneTriangles) / 1e6, double(totalTriangles) / 1e6,
                    std::chrono::duration<double>(now - start).count());
        }
    }
    if (!failure.empty())
    {
        *error = failure;
        return false;
    }
    if (!writer.Finish(fingerprint, error))
    {
        return false;
    }
    AIR_LOG(Info, "Clusters",
            "clustered {} meshes in {:.0f} s; the measured deviation raised the errors of {} of {} groups above the "
            "simplifier's estimate ({} by the texture's displacement); texture coordinates within {:.3g}",
            meshCount, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), errorsRaised,
            groupCount, textureErrorsRaised, uvError);
    return true;
}

} // namespace

std::optional<ImportedClusters> ImportClusteredModel(SceneDesc& scene, const std::filesystem::path& file,
                                                     const ClusterImportOptions& options, std::string* error)
{
    // A failure leaves the scene as it was (the materials and textures added taken away again).
    const size_t materialCount = scene.materials.size();
    const size_t textureSetCount = scene.textureSets.size();
    auto fail = [&](const std::string& problem) -> std::optional<ImportedClusters>
    {
        if (error)
        {
            *error = problem;
        }
        scene.materials.erase(scene.materials.begin() + std::ptrdiff_t(materialCount), scene.materials.end());
        scene.textureSets.erase(scene.textureSets.begin() + std::ptrdiff_t(textureSetCount), scene.textureSets.end());
        return std::nullopt;
    };
    if (scene.clusterGeometry)
    {
        return fail(
            std::format("{}: the scene has clustered meshes already (one clustered model per scene)", file.string()));
    }
    const std::string path = file.string();
    cgltf_options opts = {};
    cgltf_data* raw = nullptr;
    if (cgltf_parse_file(&opts, path.c_str(), &raw) != cgltf_result_success)
    {
        return fail(std::format("{}: cannot read it as glTF", path));
    }
    std::unique_ptr<cgltf_data, void (*)(cgltf_data*)> data(raw, cgltf_free);
    // The buffers: mapped, not read (they may be larger than 4 GiB); views compressed with
    // EXT_meshopt_compression point into them, their fallback buffers have no data.
    std::vector<MappedFile> mapped(data->buffers_count);
    u64 fingerprint = Mix(0xCBF29CE484222325ull, kClusterBuilderVersion);
    fingerprint = FileStamp(fingerprint, file);
    for (size_t b = 0; b < data->buffers_count; ++b)
    {
        cgltf_buffer& buffer = data->buffers[b];
        if (!buffer.uri || std::strncmp(buffer.uri, "data:", 5) == 0)
        {
            continue;
        }
        std::string uri = buffer.uri;
        cgltf_decode_uri(uri.data());
        uri.resize(std::strlen(uri.c_str()));
        const std::filesystem::path bin = file.parent_path() / uri;
        std::string problem;
        if (!mapped[b].Open(bin, &problem))
        {
            return fail(problem);
        }
        if (mapped[b].Size() < buffer.size)
        {
            return fail(std::format("{}: {} bytes, the file names {}", bin.string(), mapped[b].Size(), buffer.size));
        }
        buffer.data = const_cast<u8*>(mapped[b].Bytes().data());
        buffer.data_free_method = cgltf_data_free_method_none;
        fingerprint = FileStamp(fingerprint, bin);
    }

    // Materials: the file's (one more for primitives without one), as the callback makes them by name or as
    // ImportModel reads them (textures and all; a clustered mesh emits no light, docs/architecture.md §8.22). Made
    // before the clusters: the parts of textured materials keep their texture coordinates (gpu::kClusterUvs).
    const u32 materialBase = u32(scene.materials.size());
    if (options.materialFor)
    {
        for (size_t i = 0; i <= data->materials_count; ++i)
        {
            const std::string name = i < data->materials_count && data->materials[i].name
                                         ? data->materials[i].name
                                         : std::format("Material{}", i);
            Material m = options.materialFor(name);
            m.foliage =
                m.foliage || (i < data->materials_count && data->materials[i].alpha_mode == cgltf_alpha_mode_mask);
            m.name = name;
            scene.materials.push_back(std::move(m));
        }
    }
    else
    {
        std::string problem;
        if (!detail::AddGltfMaterials(scene, *data, file, {.maxTextureSize = options.maxTextureSize}, &problem))
        {
            return fail(problem);
        }
        for (size_t i = materialBase; i < scene.materials.size(); ++i)
        {
            scene.materials[i].emissionNits = 0.0f;
        }
    }
    std::vector<u8> textured(data->materials_count + 1);
    for (size_t i = 0; i < textured.size(); ++i)
    {
        textured[i] = scene.materials[materialBase + i].textures != kNoTextures ? 1 : 0;
        fingerprint = Mix(fingerprint, textured[i]); // which parts the clusters give texture coordinates
    }
    bool leafCards = options.leafCards;
    for (size_t m = 0; m < data->meshes_count && !leafCards; ++m)
    {
        leafCards = detail::GltfLeafCards(*data, data->meshes[m]);
    }
    if (leafCards)
    {
        fingerprint = Mix(fingerprint, (u64(kLeafLevelsVersion) << 1) | (options.leafCards ? 1u : 0u));
    }

    std::filesystem::path cachePath = options.cache;
    if (cachePath.empty())
    {
        cachePath = file;
        cachePath += ".clusters";
    }
    ImportedClusters imported;
    std::string problem;
    std::shared_ptr<ClusterGeometry> geometry;
    if (!options.onlyMeshes.empty())
    {
        geometry = std::make_shared<ClusterGeometry>();
        geometry->meshes.resize(data->meshes_count);
        std::vector<u8> bytes;
        for (u32 m : options.onlyMeshes)
        {
            if (m >= data->meshes_count)
            {
                return fail(std::format("{}: no mesh {}", path, m));
            }
            MeshJob job;
            job.mesh = m;
            const auto start = std::chrono::steady_clock::now();
            RunMeshJob(*data, textured, options.leafCards, job);
            if (job.outOfMemory)
            {
                return fail(std::format("mesh {}: out of memory", m));
            }
            if (!job.error.empty())
            {
                return fail(job.error);
            }
            AIR_LOG(Info, "Clusters",
                    "mesh {} '{}': {} triangles into {} clusters in {:.2f} s (normals and blocks {:.2f} s, "
                    "measuring {:.2f} s; the measured deviation raised the errors of {} of {} groups, {} by the "
                    "texture's displacement; texture coordinates within {:.3g})",
                    m, job.result.name, job.result.originalTriangles, job.result.clusters.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                    job.result.normalSeconds, job.result.measureSeconds, job.result.errorsRaised,
                    job.result.groups.size(), job.result.textureErrorsRaised, job.result.uvError);
            for (ClusterGroup& g : job.result.groups)
            {
                g.geometryOffset += bytes.size();
            }
            bytes.insert(bytes.end(), job.geometry.begin(), job.geometry.end());
            geometry->meshes[m] = std::move(job.result);
        }
        geometry->SetGeometry(std::move(bytes));
        imported.built = true;
    }
    else
    {
        geometry = LoadClusterCache(cachePath, fingerprint, &problem);
        // A mesh with triangles but no clusters: a build that lost it (one whose failures went unnoticed).
        for (u32 m = 0; geometry && m < data->meshes_count && m < geometry->meshes.size(); ++m)
        {
            size_t triangles = 0;
            for (size_t p = 0; p < data->meshes[m].primitives_count; ++p)
            {
                const cgltf_primitive& prim = data->meshes[m].primitives[p];
                triangles += prim.type == cgltf_primitive_type_triangles && prim.indices ? prim.indices->count / 3 : 0;
            }
            if (triangles > 0 && geometry->meshes[m].groups.empty())
            {
                problem = std::format("{}: mesh {} lost its {} triangles", cachePath.string(), m, triangles);
                geometry = nullptr;
            }
        }
    }
    if (!geometry)
    {
        AIR_LOG(Info, "Clusters", "no usable cluster cache ({}): building it", problem);
        if (!BuildCache(*data, textured, options.leafCards, cachePath, fingerprint,
                        std::max<u64>(options.buildTriangleBudget, 1), &problem))
        {
            return fail(problem);
        }
        geometry = LoadClusterCache(cachePath, fingerprint, &problem);
        if (!geometry)
        {
            return fail(problem);
        }
        imported.built = true;
    }
    if (geometry->meshes.size() != data->meshes_count)
    {
        return fail(std::format("{}: {} meshes, the file has {}", cachePath.string(), geometry->meshes.size(),
                                data->meshes_count));
    }

    // Instances: one per node with a mesh, or as many as it draws (EXT_mesh_gpu_instancing).
    imported.firstInstance = u32(scene.clusterInstances.size());
    imported.boundsMin = float3(1e30f);
    imported.boundsMax = float3(-1e30f);
    for (size_t n = 0; n < data->nodes_count; ++n)
    {
        const cgltf_node& node = data->nodes[n];
        if (!node.mesh || (options.skipNode && options.skipNode(node.name ? node.name : "")))
        {
            continue;
        }
        ClusterInstance instance;
        instance.name = node.name ? node.name : std::format("Node{}", n);
        instance.mesh = u32(node.mesh - data->meshes);
        instance.materialBase = materialBase;
        const ClusteredMesh& mesh = geometry->meshes[instance.mesh];
        if (mesh.groups.empty())
        {
            continue;
        }
        std::vector<std::array<float, 16>> places;
        const auto decode = [](const cgltf_buffer_view& view, std::vector<u8>& bytes, std::string* why)
        { return !ViewBytes(&view, bytes, why).empty(); };
        if (!detail::GltfPlaces(node, places, &problem, decode))
        {
            scene.clusterInstances.resize(imported.firstInstance);
            return fail(std::format("{}: {}", path, problem));
        }
        for (const std::array<float, 16>& world : places) // column-major
        {
            for (size_t r = 0; r < 3; ++r)
            {
                for (size_t c = 0; c < 4; ++c)
                {
                    instance.transform[r][c] =
                        options.transform[r][0] * world[c * 4] + options.transform[r][1] * world[c * 4 + 1] +
                        options.transform[r][2] * world[c * 4 + 2] + (c == 3 ? options.transform[r][3] : 0.0f);
                }
            }
            for (int corner = 0; corner < 8; ++corner)
            {
                const float3 p((corner & 1) ? mesh.boundsMax.x : mesh.boundsMin.x,
                               (corner & 2) ? mesh.boundsMax.y : mesh.boundsMin.y,
                               (corner & 4) ? mesh.boundsMax.z : mesh.boundsMin.z);
                const float3 w = TransformPoint(instance.transform, p);
                imported.boundsMin = hlsl::min(imported.boundsMin, w);
                imported.boundsMax = hlsl::max(imported.boundsMax, w);
            }
            scene.clusterInstances.push_back(instance);
        }
    }
    imported.instanceCount = u32(scene.clusterInstances.size()) - imported.firstInstance;
    scene.clusterGeometry = std::move(geometry);

    // The meshes of the materials the scene reads as triangles too (decoded from the mapped buffers).
    for (size_t m = 0; options.readMeshesOf && m < data->meshes_count; ++m)
    {
        const cgltf_mesh& mesh = data->meshes[m];
        const bool picked = mesh.primitives_count > 0 &&
                            std::all_of(mesh.primitives, mesh.primitives + mesh.primitives_count,
                                        [&](const cgltf_primitive& prim)
                                        {
                                            return prim.type == cgltf_primitive_type_triangles && prim.material &&
                                                   prim.material->name && options.readMeshesOf(prim.material->name);
                                        });
        if (!picked)
        {
            continue;
        }
        ImportedClusters::Triangles& out = imported.meshTriangles[u32(m)];
        for (size_t p = 0; p < mesh.primitives_count; ++p)
        {
            const cgltf_primitive& prim = mesh.primitives[p];
            const cgltf_accessor* position = nullptr;
            for (size_t a = 0; a < prim.attributes_count; ++a)
            {
                position =
                    prim.attributes[a].type == cgltf_attribute_type_position ? prim.attributes[a].data : position;
            }
            std::vector<float3> positions;
            std::vector<u32> indices;
            problem.clear();
            if (!position || !prim.indices || !ReadPositions(position, positions, &problem) ||
                !ReadIndices(prim.indices, positions.size(), indices, &problem))
            {
                return fail(std::format("{}: mesh {}: {}", path, m, problem.empty() ? "no triangles" : problem));
            }
            const u32 base = u32(out.positions.size());
            out.positions.insert(out.positions.end(), positions.begin(), positions.end());
            for (const u32 i : indices)
            {
                out.indices.push_back(base + i);
            }
        }
    }
    return imported;
}

#else

std::optional<ImportedClusters> ImportClusteredModel(SceneDesc&, const std::filesystem::path& file,
                                                     const ClusterImportOptions&, std::string* error)
{
    if (error)
    {
        *error = std::format("{}: built without the model file libraries or meshoptimizer", file.string());
    }
    return std::nullopt;
}

#endif

} // namespace air::renderer
