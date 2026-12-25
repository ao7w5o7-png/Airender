// Texture coordinates in clustered meshes (ClusterGeometry.h, docs/architecture.md §8.22): every cluster of a textured
// part carries its vertices' coordinates within its own range's quantization (and a part without pays nothing), the
// simplification keeps their seams, the errors the levels record bound how far they move the texture, and a scene's
// textured mesh instances clustered (ClusterSceneMeshes) load again from their cache and render, cutouts and all, on
// the Null backend without validation errors.

#include "TestHelpers.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/SceneFiles.h"
#include "air/scenes/Scenes.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>

using namespace air;
using namespace airtest;
using renderer::ClusteredMesh;
using renderer::ClusterGroup;
using renderer::ClusterRecord;

namespace
{

using float2 = hlsl::float2;
using float3 = hlsl::float3;

struct TexturedMesh
{
    std::vector<float3> positions;
    std::vector<float2> uvs;
    std::vector<u32> indices;
};

// An n x n grid over [-1, 1]^2 in the x-z plane, `bump` high, its texture coordinates uv(x, z).
template <typename Uv> TexturedMesh MakeTexturedGrid(u32 n, const Uv& uv, float bump)
{
    TexturedMesh mesh;
    for (u32 z = 0; z <= n; ++z)
    {
        for (u32 x = 0; x <= n; ++x)
        {
            const float u = float(x) / float(n) * 2.0f - 1.0f;
            const float v = float(z) / float(n) * 2.0f - 1.0f;
            mesh.positions.push_back(float3(u, bump * std::sin(u * 7.0f) * std::cos(v * 5.0f), v));
            mesh.uvs.push_back(uv(u, v));
        }
    }
    for (u32 z = 0; z < n; ++z)
    {
        for (u32 x = 0; x < n; ++x)
        {
            const u32 a = z * (n + 1) + x;
            mesh.indices.insert(mesh.indices.end(), {a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2});
        }
    }
    return mesh;
}

// A closed tube of `segments` x `rings` quads, its texture wrapped around it once: a seam where u comes back from 1 to
// 0, its vertices there twice (u = 0 and u = 1).
TexturedMesh MakeTexturedTube(u32 segments, u32 rings)
{
    TexturedMesh mesh;
    for (u32 r = 0; r <= rings; ++r)
    {
        for (u32 s = 0; s <= segments; ++s)
        {
            const float angle = 6.2831853f * float(s % segments) / float(segments);
            const float y = float(r) / float(rings) * 2.0f - 1.0f;
            const float radius = 0.5f + 0.05f * std::sin(y * 9.0f);
            mesh.positions.push_back(float3(radius * std::cos(angle), y, radius * std::sin(angle)));
            mesh.uvs.push_back(float2(float(s) / float(segments), float(r) / float(rings)));
        }
    }
    for (u32 r = 0; r < rings; ++r)
    {
        for (u32 s = 0; s < segments; ++s)
        {
            const u32 a = r * (segments + 1) + s;
            const u32 b = a + segments + 1;
            mesh.indices.insert(mesh.indices.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
    return mesh;
}

std::shared_ptr<renderer::ClusterGeometry> BuildTextured(const std::vector<const TexturedMesh*>& parts)
{
    return renderer::BuildClusterGeometry(1,
                                          [&](u32, std::vector<renderer::ClusterMeshPart>& out)
                                          {
                                              for (u32 p = 0; p < parts.size(); ++p)
                                              {
                                                  out.push_back({.positions = parts[p]->positions,
                                                                 .uvs = parts[p]->uvs,
                                                                 .indices = parts[p]->indices,
                                                                 .material = p});
                                              }
                                              return std::string("Textured");
                                          });
}

struct Corner
{
    float3 position;
    float2 uv;
};

float3 PositionOf(std::span<const u8> bytes, const ClusterRecord& r, u32 v)
{
    gpu::ClusterVertex vertex;
    std::memcpy(&vertex, bytes.data() + r.vertexOffset + v * sizeof(vertex), sizeof(vertex));
    return vertex.position;
}

gpu::ClusterUvRange RangeOf(std::span<const u8> bytes, const ClusterRecord& r)
{
    gpu::ClusterUvRange range;
    std::memcpy(&range, bytes.data() + r.UvOffset(), sizeof(range));
    return range;
}

float2 UvOf(std::span<const u8> bytes, const ClusterRecord& r, u32 v)
{
    u32 packed = 0;
    std::memcpy(&packed, bytes.data() + r.UvOffset() + sizeof(gpu::ClusterUvRange) + v * 4, 4);
    return gpu::ClusterDecodeUv(RangeOf(bytes, r), packed);
}

// The triangles of clusters `clusters` of a mesh: their corners' positions and texture coordinates.
std::vector<std::array<Corner, 3>> Triangles(const renderer::ClusterGeometry& geometry, const ClusteredMesh& mesh,
                                             std::span<const u32> clusters)
{
    std::vector<std::array<Corner, 3>> out;
    for (const u32 c : clusters)
    {
        const ClusterRecord& r = mesh.clusters[c];
        const ClusterGroup* group = nullptr;
        for (const ClusterGroup& g : mesh.groups)
        {
            group = c >= g.firstCluster && c < g.firstCluster + g.clusterCount ? &g : group;
        }
        const std::span<const u8> bytes = geometry.GroupGeometry(*group);
        for (u32 t = 0; t < r.triangleCount; ++t)
        {
            std::array<Corner, 3> triangle;
            for (u32 k = 0; k < 3; ++k)
            {
                const u8 v = bytes[r.indexOffset + t * 3 + k];
                triangle[k] = {PositionOf(bytes, r, v), UvOf(bytes, r, v)};
            }
            out.push_back(triangle);
        }
    }
    return out;
}

// A temporary file of this test run: runs from several trees at once must not share one (a test damages its file).
std::filesystem::path TempFile(std::string_view name)
{
    static const u64 run = u64(std::chrono::steady_clock::now().time_since_epoch().count());
    return std::filesystem::temp_directory_path() / std::format("{}_{:x}", name, run);
}

} // namespace

TEST(Cluster_TextureCoordinatesSurviveTheirQuantization)
{
    // Tiled coordinates far from 0: a cluster's own range keeps them precise.
    const TexturedMesh tiled = MakeTexturedGrid(
        64, [](float x, float z) { return float2(7.3f * (x + 1.0f) + 250.0f, 3.1f * (z + 1.0f)); }, 0.05f);
    TexturedMesh plain = tiled;
    plain.uvs.clear(); // a part without texture coordinates
    for (float3& p : plain.positions)
    {
        p.y += 1.0f;
    }
    const auto geometry = BuildTextured({&tiled, &plain});
    const ClusteredMesh& mesh = geometry->meshes[0];
    std::map<std::array<u32, 3>, float2> source; // a grid's vertices: one per position
    for (size_t v = 0; v < tiled.positions.size(); ++v)
    {
        const float3 p = tiled.positions[v];
        source[{std::bit_cast<u32>(p.x), std::bit_cast<u32>(p.y), std::bit_cast<u32>(p.z)}] = tiled.uvs[v];
    }
    float largest = 0.0f;
    u32 checked = 0;
    for (const ClusterGroup& g : mesh.groups)
    {
        const std::span<const u8> bytes = geometry->GroupGeometry(g);
        for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
        {
            const ClusterRecord& r = mesh.clusters[c];
            EXPECT(r.HasUvs() == (r.part == 0));
            if (!r.HasUvs())
            {
                EXPECT(r.indexOffset == r.vertexOffset + r.vertexCount * 16u); // nothing to pay
                continue;
            }
            EXPECT(r.indexOffset == r.UvOffset() + sizeof(gpu::ClusterUvRange) + r.vertexCount * 4u);
            EXPECT(r.UvOffset() % 16 == 0 && r.indexOffset % 4 == 0);
            const gpu::ClusterUvRange range = RangeOf(bytes, r);
            for (u32 v = 0; v < r.vertexCount; ++v)
            {
                // Every level's vertices are the source's: decoded within half a step of the cluster's range.
                const float3 p = PositionOf(bytes, r, v);
                const auto it =
                    source.find({std::bit_cast<u32>(p.x), std::bit_cast<u32>(p.y), std::bit_cast<u32>(p.z)});
                EXPECT(it != source.end());
                if (it == source.end())
                {
                    continue;
                }
                const float2 uv = UvOf(bytes, r, v);
                const float2 step = range.scale;
                const float slack = 4e-5f; // float32 at 250 + the range
                const bool close = std::abs(uv.x - it->second.x) <= step.x * 0.5f + slack &&
                                   std::abs(uv.y - it->second.y) <= step.y * 0.5f + slack;
                EXPECT(close);
                largest = std::max({largest, std::abs(uv.x - it->second.x), std::abs(uv.y - it->second.y)});
                ++checked;
            }
        }
    }
    EXPECT(checked > tiled.positions.size());
    // What the build reports: the quantization's largest error, no larger than measured here (in texture units: a
    // tenth of a texel of a 4096 texture at most for a cluster spanning 15 repeats).
    EXPECT(mesh.uvError > 0.0f && mesh.uvError <= largest + 4e-5f && largest < 15.0f / 131070.0f + 4e-5f);
}

TEST(Cluster_TextureSeamsAreKept)
{
    // Coarse levels of a wrapped texture: no triangle bridges the seam (its corners from both sides would stretch the
    // whole texture across it), and the coordinates stay where the source had them around the tube.
    const TexturedMesh tube = MakeTexturedTube(96, 48);
    const auto geometry = BuildTextured({&tube});
    const ClusteredMesh& mesh = geometry->meshes[0];
    u32 levels = 0;
    u32 checked = 0;
    for (u32 g = 0; g < mesh.groups.size(); ++g)
    {
        const ClusterGroup& group = mesh.groups[g];
        levels = std::max(levels, group.depth + 1);
        std::vector<u32> clusters;
        for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
        {
            clusters.push_back(c);
        }
        for (const std::array<Corner, 3>& t : Triangles(*geometry, mesh, clusters))
        {
            const float lo = std::min({t[0].uv.x, t[1].uv.x, t[2].uv.x});
            const float hi = std::max({t[0].uv.x, t[1].uv.x, t[2].uv.x});
            EXPECT(hi - lo < 0.5f);
            for (const Corner& c : t)
            {
                // u follows the angle around the tube (on the seam: 0 or 1).
                float angle = std::atan2(c.position.z, c.position.x) / 6.2831853f;
                angle = angle < 0.0f ? angle + 1.0f : angle;
                const float off = std::min(std::abs(angle - c.uv.x), 1.0f - std::abs(angle - c.uv.x));
                EXPECT(off < 1e-3f);
            }
            ++checked;
        }
    }
    EXPECT(levels >= 4 && checked > 0);
}

TEST(Cluster_ErrorsBoundTheTexturesDisplacement)
{
    // A flat grid whose texture is stretched unevenly: simplifying it moves no surface but moves the texture, and the
    // error each group records bounds how far any texel on its clusters moved on the clusters simplified from them
    // (searched here by brute force).
    const TexturedMesh grid = MakeTexturedGrid(
        96, [](float x, float z) { return float2(0.5f * (x + 1.0f) * (x + 1.0f) * (x + 1.0f), z + 0.3f * z * z); },
        0.0f);
    const auto geometry = BuildTextured({&grid});
    const ClusteredMesh& mesh = geometry->meshes[0];
    EXPECT(mesh.textureErrorsRaised > 0);
    u32 measured = 0;
    for (u32 g = 0; g < mesh.groups.size(); ++g)
    {
        const ClusterGroup& group = mesh.groups[g];
        std::vector<u32> own;
        std::vector<u32> simplified;
        for (u32 c = 0; c < mesh.clusters.size(); ++c)
        {
            if (c >= group.firstCluster && c < group.firstCluster + group.clusterCount)
            {
                own.push_back(c);
            }
            if (mesh.clusters[c].refined == g)
            {
                simplified.push_back(c);
            }
        }
        if (group.IsCoarsest() || simplified.empty())
        {
            continue;
        }
        const std::vector<std::array<Corner, 3>> a = Triangles(*geometry, mesh, own);
        const std::vector<std::array<Corner, 3>> b = Triangles(*geometry, mesh, simplified);
        float worst = 0.0f;
        for (const std::array<Corner, 3>& t : a)
        {
            for (const Corner& corner : t)
            {
                float nearest = std::numeric_limits<float>::max();
                for (const std::array<Corner, 3>& s : b)
                {
                    const float2 d1 = s[1].uv - s[0].uv;
                    const float2 d2 = s[2].uv - s[0].uv;
                    const float2 p = corner.uv - s[0].uv;
                    const float det = d1.x * d2.y - d1.y * d2.x;
                    if (!(std::abs(det) > 1e-30f))
                    {
                        continue;
                    }
                    const float b1 = (p.x * d2.y - p.y * d2.x) / det;
                    const float b2 = (d1.x * p.y - d1.y * p.x) / det;
                    if (b1 >= -1e-4f && b2 >= -1e-4f && b1 + b2 <= 1.0001f)
                    {
                        const float3 q = s[0].position * (1.0f - b1 - b2) + s[1].position * b1 + s[2].position * b2;
                        nearest = std::min(nearest, hlsl::length(q - corner.position));
                    }
                }
                worst = nearest != std::numeric_limits<float>::max() ? std::max(worst, nearest) : worst;
            }
        }
        const bool bounded = worst <= group.simplified.error * 1.001f + 1e-6f;
        EXPECT(bounded);
        if (!bounded)
        {
            std::fprintf(stderr, "  group %u (depth %u): the texture moved %g, its error %g\n", g, group.depth, worst,
                         group.simplified.error);
        }
        measured += worst > 0.0f ? 1u : 0u;
    }
    EXPECT(measured > 0);
}

// A glTF of one mesh in two primitives over the same grid, both with texture coordinates: one of a material with a
// colour texture (an image file next to it), one without. Clustered by ImportClusteredModel, the textured part's
// clusters keep their coordinates and the plain part's pay nothing; a callback that textures the plain material
// changes which parts keep them, and so the cache's fingerprint.
TEST(Cluster_ImportKeepsTheCoordinatesOfTexturedParts)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const std::filesystem::path dir = TempFile("airender-tests-cluster-import-uvs");
    std::error_code removed;
    std::filesystem::remove_all(dir, removed);
    std::filesystem::create_directories(dir);
    const TexturedMesh grid = MakeTexturedGrid(24, [](float x, float z) { return float2(x * 2.0f, z * 3.0f); }, 0.1f);
    std::vector<u8> buffer;
    auto put = [&](const void* data, size_t size)
    {
        const u8* p = static_cast<const u8*>(data);
        buffer.insert(buffer.end(), p, p + size);
    };
    put(grid.positions.data(), grid.positions.size() * sizeof(float3));
    put(grid.uvs.data(), grid.uvs.size() * sizeof(float2));
    put(grid.indices.data(), grid.indices.size() * sizeof(u32));
    std::ofstream(dir / "grid.bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(buffer.data()), std::streamsize(buffer.size()));
    // A 2 x 2 image (uncompressed true-colour TGA, top row first).
    const u8 tga[18 + 16] = {0,    0, 2, 0,   0,   0, 0,   0, 0,   0,   0, 0, 2,   0,   2,   0,   32,
                             0x28, 0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255, 255};
    std::ofstream(dir / "albedo.tga", std::ios::binary).write(reinterpret_cast<const char*>(tga), sizeof(tga));
    const size_t positionBytes = grid.positions.size() * sizeof(float3);
    const size_t uvBytes = grid.uvs.size() * sizeof(float2);
    const std::string json = std::format(R"({{
  "asset": {{"version": "2.0"}},
  "scene": 0,
  "scenes": [{{"nodes": [0]}}],
  "nodes": [{{"mesh": 0}}],
  "meshes": [{{"name": "Grid", "primitives": [
    {{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 2, "material": 0}},
    {{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 2, "material": 1}}]}}],
  "materials": [{{"name": "Painted", "pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}}},
                {{"name": "Plain", "pbrMetallicRoughness": {{"baseColorFactor": [0.5, 0.5, 0.5, 1]}}}}],
  "textures": [{{"source": 0}}],
  "images": [{{"uri": "albedo.tga"}}],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": {0}, "type": "VEC3", "min": [-1, -1, -1], "max": [1, 1, 1]}},
    {{"bufferView": 1, "componentType": 5126, "count": {0}, "type": "VEC2"}},
    {{"bufferView": 2, "componentType": 5125, "count": {1}, "type": "SCALAR"}}],
  "bufferViews": [{{"buffer": 0, "byteOffset": 0, "byteLength": {2}}},
                  {{"buffer": 0, "byteOffset": {2}, "byteLength": {3}}},
                  {{"buffer": 0, "byteOffset": {4}, "byteLength": {5}}}],
  "buffers": [{{"byteLength": {6}, "uri": "grid.bin"}}]
}})",
                                         grid.positions.size(), grid.indices.size(), positionBytes, uvBytes,
                                         positionBytes + uvBytes, grid.indices.size() * sizeof(u32), buffer.size());
    std::ofstream(dir / "grid.gltf") << json;

    renderer::ClusterImportOptions options;
    options.cache = dir / "grid.clusters";
    auto import = [&](renderer::SceneDesc& scene)
    {
        std::string error;
        const std::optional<renderer::ImportedClusters> imported =
            renderer::ImportClusteredModel(scene, dir / "grid.gltf", options, &error);
        EXPECT(imported.has_value());
        if (!imported)
        {
            std::fprintf(stderr, "  %s\n", error.c_str());
        }
        return imported;
    };
    // Which parts' clusters have texture coordinates; the decoded coordinates against the source's.
    auto parts = [&](const renderer::SceneDesc& scene)
    {
        std::array<u32, 2> withUvs{};
        const ClusteredMesh& mesh = scene.clusterGeometry->meshes[0];
        for (const ClusterGroup& g : mesh.groups)
        {
            const std::span<const u8> bytes = scene.clusterGeometry->GroupGeometry(g);
            for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
            {
                const ClusterRecord& r = mesh.clusters[c];
                withUvs[r.part & 1] += r.HasUvs() ? 1u : 0u;
                for (u32 v = 0; r.HasUvs() && v < r.vertexCount; ++v)
                {
                    const float3 p = PositionOf(bytes, r, v);
                    const float2 uv = UvOf(bytes, r, v);
                    EXPECT(std::abs(uv.x - p.x * 2.0f) < 1e-3f && std::abs(uv.y - p.z * 3.0f) < 1e-3f);
                }
            }
        }
        return withUvs;
    };

    renderer::SceneDesc scene;
    const std::optional<renderer::ImportedClusters> imported = import(scene);
    if (!imported)
    {
        return;
    }
    EXPECT(imported->built && imported->instanceCount == 1);
    EXPECT(scene.materials.size() == 3 && scene.materials[2].name == "Default"); // one for primitives without one
    EXPECT(scene.materials[0].textures == 0 && scene.textureSets.size() == 1);
    EXPECT(scene.materials[1].textures == renderer::kNoTextures);
    const ClusteredMesh& mesh = scene.clusterGeometry->meshes[0];
    EXPECT(mesh.partMaterials == std::vector<u32>({0, 1}));
    std::array<u32, 2> withUvs = parts(scene);
    EXPECT(withUvs[0] > 0 && withUvs[1] == 0);
    EXPECT(renderer::Validate(scene).empty());

    // The cache: loaded again as it was.
    renderer::SceneDesc again;
    const std::optional<renderer::ImportedClusters> loaded = import(again);
    EXPECT(loaded && !loaded->built && parts(again) == withUvs);

    // A callback whose materials are both textured: both parts keep their coordinates, in a cache built again (the
    // scenes that map the old one let it go first).
    renderer::SceneDesc called;
    called.textureSets.push_back(scene.textureSets[0]);
    scene.clusterGeometry.reset();
    again.clusterGeometry.reset();
    options.materialFor = [](std::string_view name)
    {
        renderer::Material m;
        m.textures = name == "Material2" ? renderer::kNoTextures : 0u;
        return m;
    };
    const std::optional<renderer::ImportedClusters> rebuilt = import(called);
    EXPECT(rebuilt && rebuilt->built);
    if (rebuilt)
    {
        withUvs = parts(called);
        EXPECT(withUvs[0] > 0 && withUvs[1] > 0);
    }
    // A failed import (a cache it cannot write, after it made the materials) leaves the scene as it was.
    renderer::SceneDesc failed = scenes::MakeCornellBox();
    const size_t materials = failed.materials.size();
    const size_t textureSets = failed.textureSets.size();
    options.materialFor = nullptr;
    options.cache = dir / "missing" / "grid.clusters";
    std::string error;
    EXPECT(!renderer::ImportClusteredModel(failed, dir / "grid.gltf", options, &error) && !error.empty());
    EXPECT(failed.materials.size() == materials && failed.textureSets.size() == textureSets && !failed.clusterGeometry);
    called.clusterGeometry.reset(); // its mapping of the cache
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// The instances that stay close up; whoever names one of them follows, and a caller cannot pick a mover.
TEST(Cluster_SceneMeshesLeaveMoversAndFigures)
{
    renderer::SceneDesc desc;
    desc.materials.push_back({.name = "Paint"});
    desc.meshes.push_back(renderer::MakeBox("Box", {0.5f, 0.5f, 0.5f}));
    desc.meshes.push_back(renderer::MakeBox("Body", {0.3f, 1.0f, 0.2f}));
    desc.meshes[1].skin = 0;
    desc.meshes[1].influences.assign(desc.meshes[1].vertices.size(), {0, 0, 65535, 0});
    desc.skeletons.push_back({.jointNames = {"Hips"}, .parents = {renderer::kNoJoint}, .rest = {{}}});
    desc.skins.push_back({0, {0}, {renderer::IdentityMatrix()}});
    for (const char* name : {"Wall", "Lamp", "Floor", "Crate", "Near", "Far", "Sword"})
    {
        desc.instances.push_back({.name = name});
    }
    desc.instances[4].mesh = desc.instances[5].mesh = 1;
    desc.firstMover = 3;
    desc.moverCount = 4;
    desc.figures.push_back({.levels = {{4, 1, 0.2f}, {5, 1, 0.0f}}, .attachments = {{.instance = 6}}});
    EXPECT(renderer::Validate(desc).empty());
    std::string problem;
    const auto pick = [&](u32 instance)
    {
        EXPECT(instance < 3); // never asked for the others
        return instance != 1;
    };
    const std::optional<renderer::ClusteredMeshes> clustered =
        renderer::ClusterSceneMeshes(desc, {.pick = pick, .cache = {}}, &problem);
    EXPECT(clustered && clustered->instances == 2 && problem.empty());
    EXPECT(desc.instances.size() == 5 && desc.instances[0].name == "Lamp" && desc.clusterInstances.size() == 2);
    EXPECT(desc.firstMover == 1 && desc.moverCount == 4 && desc.instances[1].name == "Crate");
    const renderer::Figure& figure = desc.figures[0];
    EXPECT(desc.instances[figure.levels[0].firstInstance].name == "Near");
    EXPECT(desc.instances[figure.levels[1].firstInstance].name == "Far");
    EXPECT(desc.instances[figure.attachments[0].instance].name == "Sword");
    EXPECT(renderer::Validate(desc).empty());
}

TEST(Cluster_SceneMeshesAreClusteredWithTheirTexturesHeadless)
{
    renderer::SceneDesc desc = *scenes::MakeBuiltinScene("textured");
    for (renderer::Material& m : desc.materials)
    {
        m.alphaCutoff = m.name == "Bricks" ? 0.5f : m.alphaCutoff; // a cutout: non-opaque clusters, alpha-tested raster
    }
    const size_t instances = desc.instances.size();
    const auto addMover = [](renderer::SceneDesc& scene)
    {
        scene.firstMover = u32(scene.instances.size());
        scene.moverCount = 1;
        scene.instances.push_back({.name = "Mover", .mesh = 0, .material = scene.instances[0].material});
    };
    addMover(desc);
    const std::filesystem::path cache = TempFile("air_cluster_uv_test.clusters");
    std::error_code ec;
    std::filesystem::remove(cache, ec);
    std::string problem;
    const std::optional<renderer::ClusteredMeshes> clustered =
        renderer::ClusterSceneMeshes(desc, {.cache = cache}, &problem);
    EXPECT(clustered && clustered->built && clustered->instances == instances && problem.empty());
    EXPECT(desc.instances.size() == 1 && desc.meshes.size() == 1 && desc.clusterInstances.size() == instances);
    EXPECT(desc.firstMover == 0 && desc.moverCount == 1 && desc.instances[0].name == "Mover"); // a mesh as before
    EXPECT(renderer::Validate(desc).empty());
    for (const ClusteredMesh& mesh : desc.clusterGeometry->meshes)
    {
        for (const ClusterRecord& r : mesh.clusters)
        {
            EXPECT(r.HasUvs()); // every material of the scene is textured
        }
    }
    // The cache holds them: the same scene loads them again.
    renderer::SceneDesc again = *scenes::MakeBuiltinScene("textured");
    addMover(again);
    for (renderer::Material& m : again.materials)
    {
        m.alphaCutoff = m.name == "Bricks" ? 0.5f : m.alphaCutoff;
    }
    const std::optional<renderer::ClusteredMeshes> loaded =
        renderer::ClusterSceneMeshes(again, {.cache = cache}, &problem);
    EXPECT(loaded && !loaded->built && again.clusterGeometry->meshes == desc.clusterGeometry->meshes);
    EXPECT(!renderer::ClusterSceneMeshes(again, {}, &problem)); // one clustered geometry per scene

    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, std::move(desc), {.geometryBytes = 16u << 20, .clasBytes = 16u << 20});
        renderer::FrameRunner runner(*device, tasks,
                                     {.width = 32, .height = 18, .captureCommands = true, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        EXPECT(runner.SetParameter("raytracing.accumulate", "0"));
        EXPECT(runner.SetParameter("raytracing.raster", "1"));
        renderer::Camera camera = scene.Desc().camera;
        auto render = [&]
        {
            scene.Update();
            renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            EXPECT(result.validationErrors.empty());
            for (const std::string& e : result.validationErrors)
            {
                std::fprintf(stderr, "  %s\n", e.c_str());
            }
            return result;
        };
        for (u32 frame = 0; frame < 64 && !(scene.GetClusterStats().coarseReady && frame >= 4); ++frame)
        {
            render();
        }
        EXPECT(scene.GetClusterStats().coarseReady);
        camera.position.x += 0.1f; // the shadow maps follow the camera
        renderer::FrameResult result = render();
        // The cutout's clusters with the alpha test: in the camera's view with the others (those that split in halves
        // from the list's start, the others from its end: RasterShared.h, kRasterCounts), in the sun's maps (the
        // virtual pages, docs/architecture.md §8.32, and the cascades) in a second dispatch.
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'Raster.VisibilityHalvesCutout'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'Raster.VisibilityClustersCutout'"));
        EXPECT(!ContainsLine(result.commands, "SetPipeline pipeline 'Raster.VisibilityHalves'"));
        EXPECT(!ContainsLine(result.commands, "SetPipeline pipeline 'Raster.VisibilityClusters'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'VirtualShadow.DrawCutout'"));
        EXPECT(DispatchMeshAfter(result.commands, "Raster.VisibilityClustersCutout") !=
               DispatchMeshAfter(result.commands, "Raster.VisibilityHalvesCutout"));
        EXPECT(runner.SetParameter("raytracing.virtualShadows", "0"));
        result = render();
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'ShadowCascades.Clusters'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'ShadowCascades.ClustersCutout'"));
        // From a half of the cascade's list of their own: their own groups launched.
        EXPECT(DispatchMeshAfter(result.commands, "ShadowCascades.ClustersCutout") !=
               DispatchMeshAfter(result.commands, "ShadowCascades.Clusters"));
        // Traced, the cutout's CLAS are non-opaque.
        EXPECT(runner.SetParameter("raytracing.raster", "0"));
        render();
    }
    device->WaitIdle();
    again.clusterGeometry.reset(); // its mapping of the cache
    std::filesystem::remove(cache, ec);
}
