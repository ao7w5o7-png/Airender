// Clustering a scene's mesh instances (SceneFiles.h, ClusterSceneMeshes): each (mesh, material) pair of the instances
// taken becomes a clustered mesh of one part (ClusterGeometry.h), built in parallel in memory or kept in a cache file
// whose fingerprint is what the meshes hold.

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/SceneFiles.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/renderer/detail/ParallelFor.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <map>

namespace air::renderer
{

namespace
{

// A 64-bit hash of `bytes` mixed into `h`: eight bytes at a time.
u64 HashBytes(u64 h, const void* data, size_t bytes)
{
    const u8* p = static_cast<const u8*>(data);
    auto mix = [&h](u64 word)
    {
        h = (h ^ word) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    };
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8)
    {
        u64 word = 0;
        std::memcpy(&word, p + i, 8);
        mix(word);
    }
    u64 tail = bytes;
    std::memcpy(&tail, p + i, bytes - i);
    mix(tail);
    return h;
}

// One clustered mesh to make: a scene mesh with an instance's material.
struct MeshToCluster
{
    u32 mesh = 0;
    u32 material = 0;
    bool textured = false;
};

// A scene mesh's vertices as the builder reads them.
struct MeshArrays
{
    std::vector<float3> positions;
    std::vector<float3> normals;
    std::vector<hlsl::float2> uvs;
};

} // namespace

std::optional<ClusteredMeshes> ClusterSceneMeshes(SceneDesc& scene, const ClusterMeshOptions& options,
                                                  std::string* error)
{
    auto fail = [&](std::string problem) -> std::optional<ClusteredMeshes>
    {
        if (error)
        {
            *error = std::move(problem);
        }
        return std::nullopt;
    };
    if (scene.clusterGeometry)
    {
        return fail(
            std::format("scene '{}' has clustered meshes already (one clustered geometry per scene)", scene.name));
    }
    auto picked = [&](u32 i)
    {
        const Instance& in = scene.instances[i];
        if (in.mesh >= scene.meshes.size() || scene.meshes[in.mesh].indices.size() < 3 ||
            in.material >= scene.materials.size() || scene.IsDynamic(i))
        {
            return false;
        }
        if (options.pick)
        {
            return options.pick(i);
        }
        const Material& m = scene.materials[in.material];
        return !(m.emissionNits > 0.0f) && !m.mirror;
    };

    // The clustered meshes, one per (mesh, material) pair: a clustered mesh's instances share its materials.
    std::map<std::pair<u32, u32>, u32> made;
    std::vector<MeshToCluster> toCluster;
    std::vector<ClusterInstance> instances;
    std::vector<u8> taken(scene.instances.size(), 0);
    for (u32 i = 0; i < scene.instances.size(); ++i)
    {
        if (!picked(i))
        {
            continue;
        }
        const Instance& in = scene.instances[i];
        const auto [it, added] = made.emplace(std::make_pair(in.mesh, in.material), u32(toCluster.size()));
        if (added)
        {
            toCluster.push_back({.mesh = in.mesh,
                                 .material = in.material,
                                 .textured = scene.materials[in.material].textures != kNoTextures});
        }
        ClusterInstance c;
        c.name = in.name;
        c.mesh = it->second;
        c.materialBase = in.material;
        std::memcpy(c.transform, in.transform, sizeof(c.transform));
        instances.push_back(std::move(c));
        taken[i] = 1;
    }
    if (toCluster.empty())
    {
        return fail(std::format("scene '{}' has no mesh instances to cluster", scene.name));
    }

    // What the builder reads, per scene mesh (shared by its materials' clustered meshes).
    std::map<u32, MeshArrays> arrays;
    for (const MeshToCluster& t : toCluster)
    {
        MeshArrays& a = arrays[t.mesh];
        const Mesh& mesh = scene.meshes[t.mesh];
        if (!a.positions.empty())
        {
            continue;
        }
        a.positions.reserve(mesh.vertices.size());
        a.normals.reserve(mesh.vertices.size());
        a.uvs.reserve(mesh.vertices.size());
        for (const gpu::Vertex& v : mesh.vertices)
        {
            a.positions.push_back(v.position);
            a.normals.push_back(v.normal);
            // Coordinates the builder can quantize (gpu::ClusterUvRange): a broken file's NaN or infinity as 0.
            a.uvs.emplace_back(std::isfinite(v.u) ? v.u : 0.0f, std::isfinite(v.v) ? v.v : 0.0f);
        }
    }
    // A cut out mesh of leaf cards (Mesh::leafCards): its levels aggregate the cards (docs/architecture.md §8.31).
    auto leafCards = [&](const MeshToCluster& t)
    { return scene.meshes[t.mesh].leafCards && scene.materials[t.material].IsCutout(); };
    auto partOf = [&](u32 i)
    {
        const MeshToCluster& t = toCluster[i];
        const MeshArrays& a = arrays.at(t.mesh);
        ClusterMeshPart part;
        part.positions = a.positions;
        part.normals = a.normals;
        if (t.textured)
        {
            part.uvs = a.uvs;
        }
        part.indices = scene.meshes[t.mesh].indices;
        part.material = 0;
        part.leafCards = leafCards(t);
        return part;
    };

    // The fingerprint of a cache: the builder's version and what every clustered mesh is made of.
    u64 fingerprint = HashBytes(0xCBF29CE484222325ull, &kClusterBuilderVersion, sizeof(kClusterBuilderVersion));
    for (const MeshToCluster& t : toCluster)
    {
        const Mesh& mesh = scene.meshes[t.mesh];
        const u32 header[2] = {u32(mesh.vertices.size()), t.textured ? 1u : 0u};
        fingerprint = HashBytes(fingerprint, header, sizeof(header));
        fingerprint = HashBytes(fingerprint, mesh.vertices.data(), mesh.vertices.size() * sizeof(gpu::Vertex));
        fingerprint = HashBytes(fingerprint, mesh.indices.data(), mesh.indices.size() * sizeof(u32));
        if (leafCards(t))
        {
            fingerprint = HashBytes(fingerprint, "leafCards", 9); // (only then: the other caches stay valid)
            std::vector<float3> positions;
            positions.reserve(mesh.vertices.size());
            for (const gpu::Vertex& v : mesh.vertices)
            {
                positions.push_back(v.position);
            }
            if (const u32 version = LeafLevelsVersion(positions, mesh.indices))
            {
                fingerprint = HashBytes(fingerprint, &version, sizeof(version));
            }
        }
    }

    ClusteredMeshes result;
    result.instances = u32(instances.size());
    result.meshes = u32(toCluster.size());
    std::shared_ptr<ClusterGeometry> geometry;
    std::string problem;
    if (!options.cache.empty())
    {
        geometry = LoadClusterCache(options.cache, fingerprint, &problem);
    }
    if (!geometry)
    {
        const auto start = std::chrono::steady_clock::now();
        struct Built
        {
            ClusteredMesh mesh;
            std::vector<u8> geometry;
        };
        std::vector<Built> built(toCluster.size());
        detail::ParallelFor(int(toCluster.size()),
                            [&](int i)
                            {
                                const ClusterMeshPart part = partOf(u32(i));
                                const MeshToCluster& t = toCluster[size_t(i)];
                                built[size_t(i)].mesh = BuildClusteredMesh(
                                    std::format("{}.{}", scene.meshes[t.mesh].name, scene.materials[t.material].name),
                                    std::span(&part, 1), built[size_t(i)].geometry);
                                if (!options.cache.empty())
                                {
                                    StoreClusterGroups(built[size_t(i)].mesh, built[size_t(i)].geometry);
                                }
                            });
        u64 groups = 0;
        u32 raised = 0;
        u32 textureRaised = 0;
        float uvError = 0.0f;
        for (const Built& b : built)
        {
            groups += b.mesh.groups.size();
            raised += b.mesh.errorsRaised;
            textureRaised += b.mesh.textureErrorsRaised;
            uvError = std::max(uvError, b.mesh.uvError);
        }
        AIR_LOG(Info, "Clusters",
                "'{}': {} instances' {} meshes clustered in {:.2f} s ({} groups; the measured deviation raised the "
                "errors of {}, the texture's of {} of them; texture coordinates within {:.3g})",
                scene.name, instances.size(), toCluster.size(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), groups, raised,
                textureRaised, uvError);
        if (!options.cache.empty())
        {
            ClusterCacheWriter writer;
            bool written = writer.Open(options.cache, u32(built.size()), &problem);
            for (u32 i = 0; written && i < built.size(); ++i)
            {
                written = writer.Add(i, std::move(built[i].mesh), built[i].geometry);
                std::vector<u8>().swap(built[i].geometry);
            }
            if (!written || !writer.Finish(fingerprint, &problem))
            {
                return fail(std::format("{}: cannot write it ({})", options.cache.string(), problem));
            }
            geometry = LoadClusterCache(options.cache, fingerprint, &problem);
            if (!geometry)
            {
                return fail(problem);
            }
        }
        else
        {
            geometry = std::make_shared<ClusterGeometry>();
            std::vector<u8> bytes;
            for (Built& b : built)
            {
                for (ClusterGroup& g : b.mesh.groups)
                {
                    g.geometryOffset += bytes.size();
                }
                bytes.insert(bytes.end(), b.geometry.begin(), b.geometry.end());
                geometry->meshes.push_back(std::move(b.mesh));
            }
            geometry->SetGeometry(std::move(bytes));
        }
        result.built = true;
    }
    if (geometry->meshes.size() != toCluster.size())
    {
        return fail(std::format("{}: {} meshes, the scene clusters {}", options.cache.string(), geometry->meshes.size(),
                                toCluster.size()));
    }

    // The instances move; the balls, the particles' bodies and the movers (after them all) keep their places among
    // those that stay.
    std::vector<u32> newIndex(scene.instances.size(), ~0u);
    std::vector<Instance> kept;
    for (u32 i = 0; i < scene.instances.size(); ++i)
    {
        if (taken[i] == 0)
        {
            newIndex[i] = u32(kept.size());
            kept.push_back(std::move(scene.instances[i]));
        }
    }
    auto moved = [&](u32 first, u32 count)
    {
        u32 removed = 0;
        for (u32 i = 0; i < first && i < taken.size(); ++i)
        {
            removed += taken[i];
        }
        AIR_CHECK(count == 0 || newIndex[first] == first - removed, "a dynamics instance was clustered");
        return first - removed;
    };
    scene.dynamics.firstBall = moved(scene.dynamics.firstBall, scene.dynamics.ballCount);
    scene.firstBody = moved(scene.firstBody, scene.bodyCount);
    for (ParticleEmitter& e : scene.particles.emitters)
    {
        e.firstInstance = moved(e.firstInstance, e.instanceCount);
    }
    scene.firstMover = moved(scene.firstMover, scene.moverCount);
    for (Figure& figure : scene.figures)
    {
        for (FigureLevel& level : figure.levels)
        {
            level.firstInstance = newIndex[level.firstInstance];
        }
        for (FigureAttachment& attachment : figure.attachments)
        {
            attachment.instance = newIndex[attachment.instance];
        }
    }
    scene.instances = std::move(kept);
    // Meshes no instance and no particle uses any more are dropped.
    std::vector<u32> meshIndex(scene.meshes.size(), ~0u);
    for (const Instance& in : scene.instances)
    {
        meshIndex[in.mesh] = 0;
    }
    for (const ParticleEmitter& e : scene.particles.emitters)
    {
        for (const ParticleMesh& m : e.meshes)
        {
            meshIndex[m.mesh] = 0;
        }
    }
    std::vector<Mesh> meshes;
    for (u32 m = 0; m < scene.meshes.size(); ++m)
    {
        if (meshIndex[m] == 0)
        {
            meshIndex[m] = u32(meshes.size());
            meshes.push_back(std::move(scene.meshes[m]));
        }
    }
    for (Instance& in : scene.instances)
    {
        in.mesh = meshIndex[in.mesh];
    }
    for (ParticleEmitter& e : scene.particles.emitters)
    {
        for (ParticleMesh& m : e.meshes)
        {
            m.mesh = meshIndex[m.mesh];
        }
    }
    scene.meshes = std::move(meshes);
    scene.clusterGeometry = std::move(geometry);
    scene.clusterInstances = std::move(instances);
    return result;
}

} // namespace air::renderer
