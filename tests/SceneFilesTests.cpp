// Model files into scenes (SceneFiles.h): texture packing, glTF and OBJ imports of files written here,
// and the file scenes' names and missing assets. The downloaded scenes themselves are rendered by
// hand (docs/architecture.md §8.18): their assets are not in the repository.

#include "TestHelpers.h"

#include "air/core/Log.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/Glass.h"
#include "air/renderer/River.h"
#include "air/renderer/SceneFiles.h"
#include "air/scenes/LilyPads.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>

using namespace air;
using renderer::float3;

namespace
{

renderer::TextureImage Image(u32 w, u32 h, u32 texel)
{
    return {w, h, std::vector<u32>(size_t(w) * h, texel)};
}

u32 Channel(u32 texel, u32 channel)
{
    return (texel >> (8u * channel)) & 0xFFu;
}

std::string Base64(const std::vector<u8>& bytes)
{
    static constexpr char kDigits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < bytes.size(); i += 3)
    {
        const u32 n = u32(bytes[i]) << 16 | (i + 1 < bytes.size() ? u32(bytes[i + 1]) << 8 : 0u) |
                      (i + 2 < bytes.size() ? u32(bytes[i + 2]) : 0u);
        out += kDigits[n >> 18];
        out += kDigits[(n >> 12) & 63];
        out += i + 1 < bytes.size() ? kDigits[(n >> 6) & 63] : '=';
        out += i + 2 < bytes.size() ? kDigits[n & 63] : '=';
    }
    return out;
}

std::filesystem::path TempDir(const char* name)
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "airender-tests" / name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

} // namespace

// The surface texture takes the normal's x, its y flipped (glTF's +y is up the image, the renderer's
// towards increasing v), roughness and metallic from their channels; all textures share the largest
// size, at most maxSize.
TEST(SceneFiles_PackMaterialTextures)
{
    const renderer::TextureImage color = Image(2, 2, 0xFF336699u);
    const renderer::TextureImage normal = Image(4, 4, 200u | 60u << 8 | 255u << 16 | 255u << 24);
    const renderer::TextureImage mr = Image(4, 4, 0u | 100u << 8 | 30u << 16 | 255u << 24);
    const renderer::MaterialTextures t =
        renderer::PackMaterialTextures("Packed", &color, &normal, true, &mr, 1, &mr, 2, 1024);
    EXPECT(t.width == 4 && t.height == 4);
    EXPECT(t.color.size() == 16 && t.surface.size() == 16);
    EXPECT(t.color[5] == 0xFF336699u); // a uniform image stays uniform whatever the filter
    EXPECT(Channel(t.surface[5], 0) == 200u);
    EXPECT(Channel(t.surface[5], 1) == 255u - 60u);
    EXPECT(Channel(t.surface[5], 2) == 100u);
    EXPECT(Channel(t.surface[5], 3) == 30u);
    // Without a normal map and roughness: flat, and the material's constants as they are.
    const renderer::MaterialTextures plain =
        renderer::PackMaterialTextures("Plain", &color, nullptr, true, nullptr, 0, nullptr, 0, 1);
    EXPECT(plain.width == 1 && plain.height == 1);
    EXPECT(plain.surface[0] == (128u | 128u << 8 | 255u << 16 | 255u << 24));
    EXPECT(renderer::Validate(
               [&]
               {
                   renderer::SceneDesc scene = airtest::BuiltinScene("cornell_box");
                   scene.textureSets.push_back(t);
                   return scene;
               }())
               .empty());
}

// A leaf that fills a quarter of its texture, black around it and at its half transparent edge, as many files keep
// them: filled, it has its own colour in every level of detail. Its alpha and its opaque texels stay as they are.
TEST(SceneFiles_FillsTheColourUnderACutout)
{
    const u32 leaf[3] = {60, 120, 30};
    renderer::TextureImage image = Image(50, 37, 0u);
    for (u32 y = 0; y < image.height; ++y)
    {
        for (u32 x = 0; x < image.width; ++x)
        {
            const float alpha = std::clamp(13.0f - std::hypot(float(x) - 17.0f, float(y) - 20.0f), 0.0f, 1.0f);
            u32& t = image.texels[size_t(y) * image.width + x];
            t = u32(std::lround(alpha * 255.0f)) << 24;
            for (u32 c = 0; c < 3; ++c)
            {
                t |= u32(std::lround(alpha * float(leaf[c]))) << (8u * c);
            }
        }
    }
    const auto darkest = [&](const renderer::TextureImage& of) // the green of any texel of any level
    {
        const renderer::MaterialTextures set =
            renderer::PackMaterialTextures("Leaf", &of, nullptr, true, nullptr, 0, nullptr, 0, 1024);
        u32 least = 255;
        for (const std::vector<u32>& level : renderer::BuildMaterialTextureMips(set).color)
        {
            for (u32 t : level)
            {
                least = std::min(least, Channel(t, 1));
            }
        }
        return least;
    };
    renderer::TextureImage filled = image;
    renderer::FillUnderCutout(filled);
    bool kept = true;
    for (size_t i = 0; i < image.texels.size(); ++i)
    {
        kept = kept && Channel(filled.texels[i], 3) == Channel(image.texels[i], 3) &&
               (Channel(image.texels[i], 3) < 255u || filled.texels[i] == image.texels[i]);
    }
    EXPECT(kept);
    EXPECT(darkest(image) == 0u);
    EXPECT(darkest(filled) > 100u);
    // A film, nowhere opaque: what is least transparent keeps its colour, and what lies beside it takes it.
    renderer::TextureImage film = Image(8, 8, 0u);
    for (size_t i = 0; i < film.texels.size(); ++i)
    {
        film.texels[i] = i % 8 < 4 ? 40u | 90u << 8 | 200u << 16 | 153u << 24 : 0u;
    }
    const renderer::TextureImage before = film;
    renderer::FillUnderCutout(film);
    bool same = true;
    bool taken = true;
    for (size_t i = 0; i < film.texels.size(); ++i)
    {
        const bool there = i % 8 < 4;
        same = same && (!there || film.texels[i] == before.texels[i]);
        taken = taken && (there || (Channel(film.texels[i], 3) == 0u && Channel(film.texels[i], 2) > 180u));
    }
    EXPECT(same && taken);
    // Foil beside print in one image: blended, the foil keeps its colour.
    renderer::TextureImage foil = before;
    foil.texels[7] = 10u | 200u << 8 | 10u << 16 | 255u << 24;
    const renderer::TextureImage printed = foil;
    renderer::FillUnderCutout(foil, true);
    bool own = true;
    for (size_t i = 0; i < foil.texels.size(); ++i)
    {
        own = own && (Channel(printed.texels[i], 3) == 0u || foil.texels[i] == printed.texels[i]);
    }
    EXPECT(own);
    // One without a texel that shows stays black.
    renderer::TextureImage none = Image(8, 8, 0u);
    renderer::FillUnderCutout(none);
    EXPECT(none.texels == Image(8, 8, 0u).texels);
}

// A picture opens at any path the system can hold, and the message about one that does not has its name: neither goes
// through the system's code page. Names in text are UTF-8.
TEST(SceneFiles_OpensPicturesAtAnyPath)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    std::vector<std::filesystem::path> names = {u8"Bl\u00e4tter.tga", u8"\u706b\u82b1.tga", u8"\u0416\U0001f525.tga"};
#ifdef _WIN32
    names.emplace_back(L"half \xDC00.tga"); // which Windows takes and UTF-8 cannot say
#endif
    const std::filesystem::path folder = TempDir("any path");
    for (const std::filesystem::path& name : names)
    {
        std::string error;
        const std::string none = renderer::LoadTextureImage(folder / name, &error) ? "it is there" : error;
        EXPECT(none.find(renderer::PathToUtf8(name)) != std::string::npos);
        const char header[18] = {0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 32, 8};
        std::ofstream(folder / name, std::ios::binary) << std::string(header, sizeof(header)) + "\x10\x20\x30\xff";
        const std::optional<renderer::TextureImage> image = renderer::LoadTextureImage(folder / name, &error);
        EXPECT(image && image->texels == std::vector<u32>{0xff102030u});
    }
    const std::string fire = "\xe7\x81\xab/a.tga";
    const std::optional<std::filesystem::path> path = renderer::PathFromUtf8(fire);
    EXPECT(path && *path == std::filesystem::path(u8"\u706b/a.tga") && renderer::PathToUtf8(*path) == fire);
#ifdef _WIN32
    EXPECT(!renderer::PathFromUtf8("Bl\xe4tter.tga"));
    EXPECT(renderer::PathToUtf8(names.back()) == "half ?.tga");
#endif
}

// A quad in glTF (its buffer a data URI, no normals): its node's transform, its material's factors and
// emission, and normals from its faces.
TEST(SceneFiles_ImportsGltf)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    std::vector<u8> buffer;
    auto put = [&](const void* data, size_t size)
    {
        const u8* p = static_cast<const u8*>(data);
        buffer.insert(buffer.end(), p, p + size);
    };
    const float positions[12] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
    const u16 indices[6] = {0, 1, 2, 0, 2, 3};
    put(positions, sizeof(positions));
    put(indices, sizeof(indices));
    const std::string json = R"({
  "asset": {"version": "2.0"},
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [{"mesh": 0, "translation": [1, 2, 3], "scale": [2, 2, 2]}],
  "meshes": [{"name": "Quad", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
  "materials": [{"name": "Paint", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.25, 1, 1],
                 "roughnessFactor": 0.3, "metallicFactor": 0.7}, "emissiveFactor": [1, 0, 0]}],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
    {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 12}],
  "buffers": [{"byteLength": 60, "uri": "data:application/octet-stream;base64,)" +
                             Base64(buffer) + R"("}]
})";
    const std::filesystem::path dir = TempDir("gltf");
    std::ofstream(dir / "quad.gltf") << json;
    renderer::SceneDesc scene = airtest::BuiltinScene("cornell_box");
    const size_t meshes = scene.meshes.size();
    const size_t materials = scene.materials.size();
    std::string error;
    renderer::ImportOptions options;
    options.transform[0][3] = 10.0f; // moved 10 m along x after the file's own transform
    const std::optional<renderer::ImportedModel> model =
        renderer::ImportModel(scene, dir / "quad.gltf", options, &error);
    EXPECT(model.has_value());
    if (!model)
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
        return;
    }
    EXPECT(model->instanceCount == 1);
    EXPECT(scene.meshes.size() == meshes + 1 && scene.materials.size() == materials + 1);
    const renderer::Mesh& mesh = scene.meshes.back();
    EXPECT(mesh.vertices.size() == 4 && mesh.indices.size() == 6);
    EXPECT(std::abs(mesh.vertices[0].normal.z - 1.0f) < 1e-5f);
    const renderer::Instance& instance = scene.instances[model->firstInstance];
    EXPECT(std::abs(instance.transform[0][0] - 2.0f) < 1e-5f && std::abs(instance.transform[0][3] - 11.0f) < 1e-5f);
    EXPECT(std::abs(instance.transform[1][3] - 2.0f) < 1e-5f && std::abs(instance.transform[2][3] - 3.0f) < 1e-5f);
    EXPECT(std::abs(model->boundsMax.x - 13.0f) < 1e-4f && std::abs(model->boundsMax.y - 4.0f) < 1e-4f);
    const renderer::Material& m = scene.materials.back();
    EXPECT(m.name == "Paint" && std::abs(m.roughness - 0.3f) < 1e-6f && std::abs(m.metallic - 0.7f) < 1e-6f);
    EXPECT(std::abs(m.baseColor.y - 0.25f) < 1e-6f && m.emissionNits > 0.0f && m.textures == renderer::kNoTextures);
    EXPECT(renderer::Validate(scene).empty());
}

// The extensions scenes of plants use: a node drawn at many places (EXT_mesh_gpu_instancing), by both imports; how
// strong a surface mirrors (KHR_materials_specular); a coat over a base that mirrors nothing itself is that base's own
// surface; a thin leaf's light passed on (KHR_materials_diffuse_transmission) as Material::translucency.
TEST(SceneFiles_ImportsPlantsExtensions)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const float positions[12] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
    const u32 indices[6] = {0, 1, 2, 0, 2, 3};
    const float translations[6] = {10, 0, 0, 0, 0, 20};
    const float half = std::sqrt(0.5f);
    const float rotations[8] = {0, 0, 0, 1, 0, half, 0, half}; // the second a quarter turn about y
    const float scales[6] = {1, 1, 1, 2, 2, 2};
    std::vector<u8> buffer;
    const auto put = [&](const void* data, size_t size)
    {
        const u8* p = static_cast<const u8*>(data);
        buffer.insert(buffer.end(), p, p + size);
    };
    put(positions, sizeof(positions));
    put(indices, sizeof(indices));
    put(translations, sizeof(translations));
    put(rotations, sizeof(rotations));
    put(scales, sizeof(scales));
    const auto file = [&](const char* name, u32 places)
    {
        const std::string head = R"({
  "asset": {"version": "2.0"},
  "extensionsUsed": ["EXT_mesh_gpu_instancing", "KHR_materials_specular", "KHR_materials_clearcoat",
                     "KHR_materials_diffuse_transmission"],
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [{"name": "Plants", "mesh": 0, "translation": [1, 2, 3], "extensions": {"EXT_mesh_gpu_instancing":
             {"attributes": {"TRANSLATION": 2, "ROTATION": 3, "SCALE": 4}}}}],
  "meshes": [{"name": "Plant", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
  "materials": [
    {"name": "Leaf", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1], "roughnessFactor": 1,
     "metallicFactor": 0}, "extensions": {"KHR_materials_specular": {"specularFactor": 0},
     "KHR_materials_clearcoat": {"clearcoatFactor": 1, "clearcoatRoughnessFactor": 0.35},
     "KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 0.4,
     "diffuseTransmissionColorFactor": [0.6, 0.6, 0.6]}}},
    {"name": "Lampshade", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1], "metallicFactor": 0},
     "extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 0.8,
     "diffuseTransmissionColorFactor": [0.5, 0.5, 0.5]}}},
    {"name": "Bark", "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.8},
     "extensions": {"KHR_materials_specular": {"specularFactor": 0.25}}},
    {"name": "Paint", "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.6},
     "extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 1, "clearcoatRoughnessFactor": 0.1}}}],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
    {"bufferView": 1, "componentType": 5125, "count": 6, "type": "SCALAR"},
    {"bufferView": 2, "componentType": 5126, "count": )" +
                                 std::to_string(places) +
                                 R"(, "type": "VEC3"},
    {"bufferView": 3, "componentType": 5126, "count": 2, "type": "VEC4"},
    {"bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC3"}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 24},
                  {"buffer": 0, "byteOffset": 72, "byteLength": 24}, {"buffer": 0, "byteOffset": 96, "byteLength": 32},
                  {"buffer": 0, "byteOffset": 128, "byteLength": 24}],
  "buffers": [{"byteLength": 152, "uri": "plants.bin"}]
})";
        const std::filesystem::path dir = TempDir(name);
        std::ofstream(dir / "plants.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(buffer.data()), std::streamsize(buffer.size()));
        std::ofstream(dir / "plants.gltf") << head;
        return dir / "plants.gltf";
    };
    const auto near = [](float a, float b) { return std::abs(a - b) < 1e-4f; };
    const auto placed = [&](const float(&first)[3][4], const float(&second)[3][4])
    {
        // The node's own place, then the instance's; the second instance's x runs along -z, twice as long.
        return near(first[0][0], 1.0f) && near(first[0][3], 11.0f) && near(first[1][3], 2.0f) &&
               near(first[2][3], 3.0f) && near(second[0][0], 0.0f) && near(second[2][0], -2.0f) &&
               near(second[0][2], 2.0f) && near(second[1][1], 2.0f) && near(second[0][3], 1.0f) &&
               near(second[2][3], 23.0f);
    };
    const std::filesystem::path plants = file("gltf_plants", 2);
    renderer::SceneDesc scene;
    std::string error;
    const std::optional<renderer::ImportedModel> model = renderer::ImportModel(scene, plants, {}, &error);
    EXPECT(model.has_value() && model->instanceCount == 2 && scene.materials.size() >= 3);
    if (!model || model->instanceCount != 2 || scene.materials.size() < 3)
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
        return;
    }
    EXPECT(
        placed(scene.instances[model->firstInstance].transform, scene.instances[model->firstInstance + 1].transform));
    const auto material = [&](std::string_view name)
    {
        const auto at = std::ranges::find(scene.materials, name, &renderer::Material::name);
        EXPECT(at != scene.materials.end());
        return at != scene.materials.end() ? *at : renderer::Material{};
    };
    // Two fifths of the light go through: of 0.5 a share of 0.6 comes back, and 0.24 pass.
    const renderer::Material leaf = material("Leaf");
    EXPECT(!leaf.coat && leaf.specular == 1.0f && near(leaf.roughness, 0.35f));
    EXPECT(near(leaf.baseColor.x, 0.3f) && near(leaf.translucency * leaf.baseColor.x, 0.4f / 0.6f * 0.6f * 0.3f));
    // More goes through than comes back: the whole is kept, half to either side.
    const renderer::Material shade = material("Lampshade");
    EXPECT(shade.translucency == 1.0f && shade.baseColor.x > 0.0f && shade.baseColor.x < 0.5f);
    const renderer::Material bark = material("Bark");
    EXPECT(near(bark.specular, 0.25f) && !bark.coat && near(bark.roughness, 0.8f) && bark.translucency == 0.0f);
    const renderer::Material paint = material("Paint");
    EXPECT(paint.coat && near(paint.coatRoughness, 0.1f) && near(paint.roughness, 0.6f) && paint.specular == 1.0f);

    renderer::SceneDesc clustered;
    renderer::ClusterImportOptions options;
    options.cache = plants.parent_path() / "plants.clusters";
    const std::optional<renderer::ImportedClusters> clusters =
        renderer::ImportClusteredModel(clustered, plants, options, &error);
    EXPECT(clusters.has_value() && clustered.clusterInstances.size() == 2);
    if (clusters && clustered.clusterInstances.size() == 2)
    {
        EXPECT(placed(clustered.clusterInstances[0].transform, clustered.clusterInstances[1].transform));
    }
    else
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
    }

    // Places beyond their buffer: refused, not read.
    renderer::SceneDesc other;
    EXPECT(!renderer::ImportModel(other, file("gltf_plants_short", 3), {}, &error).has_value());
}

// A height that stands for "none" (kRiverWall), taken for a place: the scene is refused, by the mesh's name.
TEST(SceneFiles_RefusesAMeshOutOfTheWorld)
{
    renderer::SceneDesc scene;
    scene.materials.push_back({.name = "Grey"});
    renderer::Mesh mesh;
    mesh.name = "Pebbles";
    mesh.vertices.resize(3);
    mesh.vertices[1].position = {1.0f, 0.0f, 0.0f};
    mesh.vertices[2].position = {0.0f, 0.0f, 1.0f};
    mesh.indices = {0, 1, 2};
    scene.meshes.push_back(mesh);
    EXPECT(renderer::Validate(scene).find("Pebbles") == std::string::npos);
    scene.meshes[0].vertices[2].position.y = renderer::kRiverWall;
    EXPECT(renderer::Validate(scene).find("Pebbles") != std::string::npos);
    scene.meshes[0].vertices[2].position.y = std::numeric_limits<float>::quiet_NaN();
    EXPECT(renderer::Validate(scene).find("Pebbles") != std::string::npos);
}

// Places in a compressed view (EXT_meshopt_compression): the clustered import decodes them, the plain one reads the
// view's fallback (here another place, to tell them apart). The black under a cut-out's holes is gone after an import.
TEST(SceneFiles_ImportsCompressedPlacesAndCutouts)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    std::vector<u8> buffer;
    const auto put = [&](const void* data, size_t size)
    {
        const u8* p = static_cast<const u8*>(data);
        buffer.insert(buffer.end(), p, p + size);
        buffer.resize((buffer.size() + 3) / 4 * 4);
    };
    const float positions[12] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
    const float uvs[8] = {0, 0, 1, 0, 1, 1, 0, 1};
    const u16 indices[6] = {0, 1, 2, 0, 2, 3};
    // A 2 x 2 TGA, uncompressed BGRA: a red texel, the others transparent black.
    const u8 tga[18 + 16] = {0,    0, 2, 0,   0,   0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 32,
                             0x28, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    // (10, 0, 0) and (0, 0, 20) as meshoptimizer's vertex codec (version 0) writes them.
    const u8 packed[65] = {0xa0, 0x00, 0x00, 0x01, 0x30, 0x00, 0x00, 0x00, 0x3f, 0x01, 0x30, 0x00, 0x00,
                           0x00, 0x81, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x30, 0x00, 0x00, 0x00,
                           0xbf, 0x01, 0x30, 0x00, 0x00, 0x00, 0x82, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                           0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                           0x00, 0x00, 0x00, 0x20, 0x41, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    const float fallback[6] = {10, 0, 0, 0, 0, 30};
    put(positions, sizeof(positions)); // at 0
    put(uvs, sizeof(uvs));             // 48
    put(indices, sizeof(indices));     // 80
    put(tga, sizeof(tga));             // 92
    put(packed, sizeof(packed));       // 128
    put(fallback, sizeof(fallback));   // 196
    const std::string json = R"({
  "asset": {"version": "2.0"},
  "extensionsUsed": ["EXT_mesh_gpu_instancing", "EXT_meshopt_compression"],
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [{"name": "Plants", "mesh": 0,
             "extensions": {"EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": 3}}}}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
  "materials": [{"name": "Leaf", "alphaMode": "MASK", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
  "textures": [{"source": 0}],
  "images": [{"bufferView": 3, "mimeType": "image/x-tga"}],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
    {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
    {"bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC3"}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 32},
                  {"buffer": 0, "byteOffset": 80, "byteLength": 12}, {"buffer": 0, "byteOffset": 92, "byteLength": 34},
                  {"buffer": 0, "byteOffset": 196, "byteLength": 24, "extensions": {"EXT_meshopt_compression":
                   {"buffer": 0, "byteOffset": 128, "byteLength": 65, "byteStride": 12, "count": 2,
                    "mode": "ATTRIBUTES"}}}],
  "buffers": [{"byteLength": 220, "uri": "plants.bin"}]
})";
    const std::filesystem::path dir = TempDir("gltf_compressed_places");
    std::ofstream(dir / "plants.bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(buffer.data()), std::streamsize(buffer.size()));
    std::ofstream(dir / "plants.gltf") << json;
    std::string error;
    renderer::SceneDesc scene;
    const std::optional<renderer::ImportedModel> model = renderer::ImportModel(scene, dir / "plants.gltf", {}, &error);
    EXPECT(model.has_value() && model->instanceCount == 2);
    if (model && model->instanceCount == 2)
    {
        EXPECT(scene.instances[model->firstInstance].transform[0][3] == 10.0f);
        EXPECT(scene.instances[model->firstInstance + 1].transform[2][3] == 30.0f);
        const renderer::Material& leaf = scene.materials[scene.instances[model->firstInstance].material];
        EXPECT(leaf.IsCutout() && leaf.textures != renderer::kNoTextures);
        bool red = leaf.textures != renderer::kNoTextures;
        for (size_t i = 0; red && i < 4; ++i)
        {
            red = (scene.textureSets[leaf.textures].color[i] & 0xFFFFFFu) == 0x0000FFu;
        }
        EXPECT(red);
    }
    renderer::SceneDesc clustered;
    renderer::ClusterImportOptions options;
    options.cache = dir / "plants.clusters";
    const std::optional<renderer::ImportedClusters> clusters =
        renderer::ImportClusteredModel(clustered, dir / "plants.gltf", options, &error);
    EXPECT(clusters.has_value() && clustered.clusterInstances.size() == 2);
    if (clusters && clustered.clusterInstances.size() == 2)
    {
        EXPECT(clustered.clusterInstances[0].transform[0][3] == 10.0f);
        EXPECT(clustered.clusterInstances[1].transform[2][3] == 20.0f);
    }
    if (!model || !clusters)
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
    }
}

// A glTF as tools/blender's add-on writes it (docs/architecture.md §8.25), opened as a scene by its path:
// the camera its settings name, the sun and its angular radius, exposure, haze and clouds; a point light
// as a sphere of its radius emitting its candela, an area light as a disc; a material's extras
// (subsurface, emission in nits, coat colour; no coat over subsurface), its texture transform's scale and an
// image in a buffer.
TEST(SceneFiles_ModelScene)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    std::vector<u8> buffer;
    auto put = [&](const void* data, size_t size)
    {
        const u8* p = static_cast<const u8*>(data);
        buffer.insert(buffer.end(), p, p + size);
    };
    const float positions[12] = {0, 0, 0, 1, 0, 0, 1, 0, -1, 0, 0, -1};
    const float uvs[8] = {0, 0, 1, 0, 1, 1, 0, 1};
    const u16 indices[6] = {0, 1, 2, 0, 2, 3};
    // A 2 x 2 TGA, uncompressed BGRA from the top row: every texel red.
    const u8 tga[18 + 16] = {0,    0, 2, 0,   0,   0, 0, 0,   0,   0, 0, 0,   2,   0, 2, 0,   32,
                             0x28, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255};
    put(positions, sizeof(positions));
    put(uvs, sizeof(uvs));
    put(indices, sizeof(indices));
    put(tga, sizeof(tga));
    const std::string json = R"({
  "asset": {"version": "2.0"},
  "extensionsUsed": ["KHR_lights_punctual", "KHR_texture_transform"],
  "extensions": {"KHR_lights_punctual": {"lights": [
    {"type": "point", "intensity": 100, "color": [1, 1, 1]},
    {"type": "directional", "intensity": 1000, "color": [1, 1, 1]}]}},
  "scene": 0,
  "scenes": [{"nodes": [0, 1, 2, 3, 4, 5], "extras": {"airender": {"camera": "Cam", "ev100": 9.5,
    "aerosolDepth": 0.2, "clouds": {"coverage": 0.4, "bottom": 2000, "top": 3000}}}}],
  "nodes": [
    {"name": "Other", "camera": 0, "translation": [9, 9, 9]},
    {"name": "Cam", "camera": 0, "translation": [0, 1, 5]},
    {"mesh": 0},
    {"name": "Bulb", "translation": [0, 3, 0], "extensions": {"KHR_lights_punctual": {"light": 0}},
     "extras": {"airender": {"radius": 0.1}}},
    {"name": "Sun", "rotation": [-0.5, 0, 0, 0.8660254], "extensions": {"KHR_lights_punctual": {"light": 1}},
     "extras": {"airender": {"angularRadius": 0.5}}},
    {"name": "Softbox", "translation": [5, 4, 0], "rotation": [-0.7071068, 0, 0, 0.7071068],
     "extras": {"airender": {"area": {"shape": "disk", "size": [2, 1], "nits": 1000, "color": [1, 1, 1]}}}}],
  "cameras": [{"type": "perspective", "perspective": {"yfov": 0.5, "znear": 0.1}}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
  "materials": [{"name": "Jade", "pbrMetallicRoughness": {"metallicFactor": 0, "baseColorTexture": {"index": 0,
                 "extensions": {"KHR_texture_transform": {"scale": [4, 4], "offset": [0, -3]}}}},
                 "extras": {"airender": {"subsurfaceRadius": [0.1, 0.02, 0.01], "emissionNits": 500,
                 "emissionColor": [1, 0.5, 0.25], "coat": true, "coatColor": [1, 0.9, 0.7]}}}],
  "textures": [{"source": 0}],
  "images": [{"bufferView": 3, "mimeType": "image/x-tga"}],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, -1], "max": [1, 0, 0]},
    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
    {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 32},
                  {"buffer": 0, "byteOffset": 80, "byteLength": 12}, {"buffer": 0, "byteOffset": 92, "byteLength": 34}],
  "buffers": [{"byteLength": 126, "uri": "data:application/octet-stream;base64,)" +
                             Base64(buffer) + R"("}]
})";
    const std::filesystem::path file = TempDir("model_scene") / "scene.gltf";
    std::ofstream(file) << json;
    EXPECT(renderer::IsModelFile(file.string()) && renderer::IsModelFile("A.GLB") && !renderer::IsModelFile("sponza"));
    std::string error;
    const std::optional<renderer::SceneDesc> scene = scenes::MakeScene(file.string(), &error);
    EXPECT(scene.has_value());
    if (!scene)
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
        return;
    }
    const renderer::Camera& camera = scene->camera;
    EXPECT(std::abs(camera.position.y - 1.0f) < 1e-5f && std::abs(camera.position.z - 5.0f) < 1e-5f);
    EXPECT(std::abs(camera.yaw) < 1e-5f && std::abs(camera.pitch) < 1e-5f &&
           std::abs(camera.verticalFov - 0.5f) < 1e-6f);
    EXPECT(std::abs(camera.ev100 - 9.5f) < 1e-6f);
    EXPECT(scene->sky.physical && std::abs(scene->sky.sunElevation - 60.0f) < 1e-3f &&
           std::abs(scene->sky.sunAzimuth) < 1e-3f);
    EXPECT(std::abs(scene->sky.sunAngularRadius - 0.5f) < 1e-6f && std::abs(scene->sky.aerosolDepth - 0.2f) < 1e-6f);
    EXPECT(scene->clouds.enabled && std::abs(scene->clouds.coverage - 0.4f) < 1e-6f && scene->clouds.bottom == 2000.0f);
    EXPECT(scene->instances.size() == 3); // the quad and two lights
    const renderer::Material& jade = scene->materials[scene->instances[0].material];
    EXPECT(jade.name == "Jade" && std::abs(jade.subsurfaceRadius.x - 0.1f) < 1e-6f && jade.emissionNits == 500.0f);
    // No coat over light beneath the surface: the subsurface light wins.
    EXPECT(!jade.coat && std::abs(jade.coatColor.y - 0.9f) < 1e-6f && jade.uvScale == 4.0f);
    EXPECT(jade.textures != renderer::kNoTextures);
    if (jade.textures != renderer::kNoTextures)
    {
        const renderer::MaterialTextures& t = scene->textureSets[jade.textures];
        EXPECT(t.width == 2 && t.height == 2 && t.color[0] == 0xFF0000FFu); // red, from the buffer's image
    }
    const renderer::Instance& bulb = scene->instances[1];
    const float nits = 100.0f / (3.14159265f * 0.1f * 0.1f);
    EXPECT(std::abs(scene->materials[bulb.material].emissionNits - nits) < nits * 1e-5f);
    EXPECT(std::abs(bulb.transform[0][0] - 0.1f) < 1e-6f && std::abs(bulb.transform[1][3] - 3.0f) < 1e-6f);
    const renderer::Instance& softbox = scene->instances[2];
    EXPECT(scene->materials[softbox.material].emissionNits == 1000.0f);
    // The disc's x scaled to 2 m, its -z (emitting) turned down to -y.
    EXPECT(std::abs(softbox.transform[0][0] - 2.0f) < 1e-5f && std::abs(softbox.transform[1][2] - 1.0f) < 1e-5f);
    EXPECT(renderer::Validate(*scene).empty());
}

// Parts of no volume are left out, meshes and lights alike, and the log says how many.
TEST(SceneFiles_TellsWhatIsSqueezedFlat)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const std::string light = R"("extras": {"airender": {"area": {"size": [2, 1], "nits": 1000}}})";
    const std::filesystem::path file = TempDir("flat_parts") / "scene.gltf";
    std::ofstream(file) << R"({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1, 2, 3]}],
  "nodes": [{"mesh": 0}, {"mesh": 0, "scale": [1, 0, 1]}, {)" +
                               light + R"(}, {"scale": [0, 0, 0], )" + light +
                               R"(}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
  "buffers": [{"byteLength": 36, "uri": "data:application/octet-stream;base64,)"
                               R"(AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}]})";
    std::vector<std::string> warnings;
    SetLogSink(
        [&](LogLevel level, std::string_view, std::string_view message)
        {
            if (level == LogLevel::Warning)
            {
                warnings.emplace_back(message);
            }
        });
    renderer::SceneDesc scene;
    std::string error;
    const std::optional<renderer::ImportedModel> model = renderer::ImportModel(scene, file, {}, &error);
    SetLogSink({});
    EXPECT(model && model->instanceCount == 2);
    EXPECT(warnings.size() == 1 && warnings[0].find("2 of its parts are squeezed flat") != std::string::npos);
}

// An OBJ through ufbx: centimetres to metres by an override, texture coordinates counted from the
// top of the image, a material replaced by name and one left out with its geometry.
TEST(SceneFiles_ImportsObj)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const std::filesystem::path dir = TempDir("obj");
    std::ofstream(dir / "tri.obj") << "v 0 0 0\nv 100 0 0\nv 0 100 0\nv 0 0 50\n"
                                      "vt 0 0\nvt 1 0\nvt 0 1\n"
                                      "usemtl Kept\nf 1/1 2/2 3/3\nusemtl Dropped\nf 1/1 3/3 4/1\n";
    renderer::SceneDesc scene = airtest::BuiltinScene("cornell_box");
    renderer::ImportOptions options;
    options.metresPerUnit = 0.01f;
    options.materialFor = [](std::string_view name) -> std::optional<renderer::Material>
    {
        if (name == "Kept")
        {
            return renderer::Material{.baseColor = {0.1f, 0.2f, 0.3f}, .roughness = 0.9f};
        }
        return std::nullopt;
    };
    options.skipMaterial = [](std::string_view name) { return name == "Dropped"; };
    std::string error;
    const std::optional<renderer::ImportedModel> model = renderer::ImportModel(scene, dir / "tri.obj", options, &error);
    EXPECT(model.has_value());
    if (!model)
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
        return;
    }
    EXPECT(model->instanceCount == 1);
    const renderer::Mesh& mesh = scene.meshes[scene.instances[model->firstInstance].mesh];
    EXPECT(mesh.indices.size() == 3);
    EXPECT(std::abs(model->boundsMax.x - 1.0f) < 1e-4f && std::abs(model->boundsMax.y - 1.0f) < 1e-4f);
    EXPECT(std::abs(model->boundsMax.z) < 1e-4f); // the dropped triangle's vertex is not there
    bool flipped = false;
    for (const gpu::Vertex& v : mesh.vertices)
    {
        flipped = flipped || (v.position.y > 0.5f && std::abs(v.v) < 1e-6f); // vt 0 1: the top row
    }
    EXPECT(flipped);
    const renderer::Material& m = scene.materials[scene.instances[model->firstInstance].material];
    EXPECT(m.name == "Kept" && std::abs(m.roughness - 0.9f) < 1e-6f);
}

// One scene list: cornell_box, the showcases of the large worlds and the sea, and the file scenes; the test scenes are
// made by name but not listed; a file scene without its assets says how to fetch them.
TEST(SceneFiles_NamesAndMissingAssets)
{
    const std::vector<std::string> names = scenes::SceneNames();
    auto listed = [&](const char* name) { return std::find(names.begin(), names.end(), name) != names.end(); };
    for (const char* name :
         {"cornell_box", "cumulus_golden", "particles", "particles_blast", "terrain_forest", "grassland", "ocean",
          "coast", "prop_world", "picapica", "sponza", "zorah", "zorah_courtyard", "landscape"})
    {
        EXPECT(listed(name));
    }
    EXPECT(names.size() == 16);
    EXPECT(names.front() == "cornell_box" && names.back() == "landscape"); // the built-in scenes first
    EXPECT(!listed("coated") && scenes::MakeScene("coated").has_value());
    EXPECT(scenes::MakeScene("cornell_box").has_value());
    std::string error;
    EXPECT(!scenes::MakeScene("no_such_scene", &error) && error.find("unknown scene") != std::string::npos);
    const airtest::ScopedEnv noAssets("AIR_SCENE_ASSETS", TempDir("assets").string());
    EXPECT(!scenes::MakeScene("picapica", &error) && error.find("fetch-scenes picapica") != std::string::npos);
}

// Lily pads on a pond of 10 x 6 m at y 1 (AddLilyPads): every pad and flower on the water, above it by little, and
// clear of what crosses its level (paving over its west margin, a floating bowl); a beam over the water is no
// obstacle, and the same seed lays the same pads.
TEST(SceneFiles_LilyPadsFloatOnOpenWater)
{
    auto pond = [](bool beam)
    {
        renderer::SceneDesc scene;
        renderer::Material stone;
        stone.name = "Stone";
        scene.materials.push_back(stone);
        auto box = [&](const char* name, float3 centre, float3 halfExtent)
        {
            scene.meshes.push_back(renderer::MakeBox(name, halfExtent));
            renderer::Instance& instance = scene.instances.emplace_back();
            instance.name = name;
            instance.mesh = u32(scene.meshes.size() - 1);
            renderer::SetTransform(instance, centre);
        };
        box("Paving", {1.0f, 1.0f, 3.0f}, {1.0f, 0.1f, 3.0f}); // x 0 - 2
        box("Bowl", {6.0f, 1.0f, 3.0f}, {0.2f, 0.08f, 0.2f});
        if (beam)
        {
            box("Beam", {5.0f, 3.2f, 3.0f}, {0.2f, 0.2f, 3.0f});
        }
        return scene;
    };
    const std::array<float3, 4> water = {float3(0.0f, 1.0f, 0.0f), float3(10.0f, 1.0f, 0.0f), float3(10.0f, 1.0f, 6.0f),
                                         float3(0.0f, 1.0f, 6.0f)};
    renderer::SceneDesc scene = pond(false);
    const size_t before = scene.meshes.size();
    const u32 pads = scenes::AddLilyPads(scene, water, 7);
    EXPECT(pads >= 20 && pads <= 150);
    // One mesh in one material, textured by the atlas the pond added.
    EXPECT(scene.meshes.size() == before + 1 && scene.instances.size() == scene.meshes.size());
    const renderer::Instance& lilies = scene.instances.back();
    EXPECT(lilies.name == scene.meshes[lilies.mesh].name && lilies.name.starts_with("Lily"));
    const renderer::Material& material = scene.materials[lilies.material];
    EXPECT(scene.textureSets.size() == 1 && material.textures == 0);
    const renderer::MaterialTextures& atlas = scene.textureSets[0];
    EXPECT(atlas.width == 2048 && atlas.height == 2048 && atlas.color.size() == 2048u * 2048u &&
           atlas.surface.size() == atlas.color.size());
    const renderer::Mesh& mesh = scene.meshes[lilies.mesh];
    EXPECT(mesh.indices.size() % 3 == 0 && !mesh.vertices.empty());
    for (const u32 index : mesh.indices)
    {
        EXPECT(index < mesh.vertices.size());
    }
    for (const gpu::Vertex& v : mesh.vertices)
    {
        const float3 p = v.position;
        EXPECT(p.x > 2.0f && p.x < 10.0f && p.z > 0.0f && p.z < 6.0f);
        EXPECT(p.y > 0.99f && p.y < 1.3f);
        EXPECT(std::abs(p.x - 6.0f) > 0.2f || std::abs(p.z - 3.0f) > 0.2f); // not on the bowl
        EXPECT(v.u >= 0.0f && v.u <= 1.0f && v.v >= 0.0f && v.v <= 1.0f);
        EXPECT(std::abs(hlsl::length(v.normal) - 1.0f) < 1e-3f);
    }

    // The same seed lays the same lilies, whatever stands high above the pond; a second pond shares the atlas and
    // the material.
    renderer::SceneDesc again = pond(true);
    EXPECT(scenes::AddLilyPads(again, water, 7) == pads);
    const renderer::Mesh& same = again.meshes.back();
    EXPECT(same.vertices.size() == mesh.vertices.size() &&
           std::memcmp(same.vertices.data(), mesh.vertices.data(), mesh.vertices.size() * sizeof(gpu::Vertex)) == 0);
    EXPECT(again.textureSets.size() == 1 && again.textureSets[0].color == atlas.color &&
           again.textureSets[0].surface == atlas.surface);
    const std::array<float3, 4> second = {float3(0.0f, 1.0f, 10.0f), float3(10.0f, 1.0f, 10.0f),
                                          float3(10.0f, 1.0f, 16.0f), float3(0.0f, 1.0f, 16.0f)};
    const size_t materials = again.materials.size();
    EXPECT(scenes::AddLilyPads(again, second, 8) > 0);
    EXPECT(again.textureSets.size() == 1 && again.materials.size() == materials &&
           again.instances.back().material == again.instances[again.instances.size() - 2].material);

    // A pond walled in to slivers gets none.
    renderer::SceneDesc narrow;
    const std::array<float3, 4> sliver = {float3(0.0f, 1.0f, 0.0f), float3(10.0f, 1.0f, 0.0f),
                                          float3(10.0f, 1.0f, 0.5f), float3(0.0f, 1.0f, 0.5f)};
    EXPECT(scenes::AddLilyPads(narrow, sliver, 7) == 0 && narrow.meshes.empty());
}

// Lily pads from templates (AddLilyPads with models, as LoadLilyModels imports them): the same pads in the same
// places as without, each an instance of every part of a template, on the water within the pad's disc; flowers
// standing on the water; the templates' meshes, materials and textures added once, by the first pond. Without the
// built file LoadLilyModels says how to build it.
TEST(SceneFiles_LilyPadsFromTemplates)
{
    renderer::SceneDesc models;
    auto part = [&](const std::string& name, renderer::Mesh mesh, const std::string& material)
    {
        mesh.name = name;
        models.meshes.push_back(std::move(mesh));
        u32 m = 0;
        while (m < models.materials.size() && models.materials[m].name != material)
        {
            ++m;
        }
        if (m == models.materials.size())
        {
            renderer::Material made;
            made.name = material;
            made.textures = u32(models.textureSets.size());
            renderer::MaterialTextures textures;
            textures.name = material;
            textures.width = textures.height = 2;
            textures.color.assign(4, 0xff336644u);
            textures.surface.assign(4, 0x00808080u);
            models.textureSets.push_back(textures);
            models.materials.push_back(made);
        }
        renderer::Instance& instance = models.instances.emplace_back();
        instance.name = name;
        instance.mesh = u32(models.meshes.size() - 1);
        instance.material = m;
        renderer::SetTransform(instance, float3(0.0f));
    };
    const float3 up(0.0f, 1.0f, 0.0f);
    auto square = [&](float y, float half)
    { return renderer::MakeQuad("", {-half, y, -half}, {-half, y, half}, {half, y, half}, {half, y, -half}, up); };
    for (const char* name : {"LilyPad_a_0", "LilyPad_a_1", "LilyPad_b_0", "LilyPadCurled_a"})
    {
        const std::string pad = name;
        part(pad + ".0", square(0.0f, 0.7f), pad.find("_b") != std::string::npos ? "LilyPad_b" : "LilyPad_a");
        part(pad + ".1", square(-0.01f, 0.7f), "LilyPadUnderside");
    }
    part("WaterLily_White.0", renderer::MakeBox("", {0.5f, 0.2f, 0.5f}), "LilyPetal_White");
    part("WaterLily_Pink.0", renderer::MakeBox("", {0.5f, 0.2f, 0.5f}), "LilyPetal_Pink");
    part("LilyBud_Closed.0",
         renderer::MakeQuad("", {-0.1f, 0.0f, 0.0f}, {0.1f, 0.0f, 0.0f}, {0.1f, 1.0f, 0.0f}, {-0.1f, 1.0f, 0.0f},
                            {0.0f, 0.0f, 1.0f}),
         "LilySepal");

    const std::array<float3, 4> water = {float3(0.0f, 1.0f, 0.0f), float3(10.0f, 1.0f, 0.0f), float3(10.0f, 1.0f, 6.0f),
                                         float3(0.0f, 1.0f, 6.0f)};
    renderer::SceneDesc made;
    const u32 madePads = scenes::AddLilyPads(made, water, 7);
    renderer::SceneDesc scene;
    const u32 pads = scenes::AddLilyPads(scene, water, 7, &models);
    EXPECT(pads == madePads && pads > 0);
    EXPECT(scene.meshes.size() == models.meshes.size() && scene.materials.size() == models.materials.size() &&
           scene.textureSets.size() == models.textureSets.size());
    u32 padParts = 0;
    u32 blooms = 0;
    for (const renderer::Instance& in : scene.instances)
    {
        const renderer::Mesh& mesh = scene.meshes[in.mesh];
        EXPECT(in.name == mesh.name && scene.materials[in.material].textures < scene.textureSets.size());
        float3 lo(1e30f);
        float3 hi(-1e30f);
        for (const gpu::Vertex& v : mesh.vertices)
        {
            const float3 p = renderer::TransformPoint(in.transform, v.position);
            lo = hlsl::min(lo, p);
            hi = hlsl::max(hi, p);
        }
        EXPECT(lo.x > 0.0f && hi.x < 10.0f && lo.z > 0.0f && hi.z < 6.0f);
        if (mesh.name.starts_with("LilyPad"))
        {
            ++padParts;
            // 12 - 30 cm across the square's half diagonal (0.99 of the pad's radius), its lowest point 1 - 4 mm
            // above the water.
            EXPECT(hi.x - lo.x > 0.1f && hi.x - lo.x < 0.62f && lo.y > 1.0f && hi.y < 1.02f);
        }
        else if (mesh.name.starts_with("WaterLily"))
        {
            ++blooms;
            EXPECT(std::abs(lo.y - 1.001f) < 1e-4f && hi.y - lo.y > 0.03f);
        }
        else
        {
            EXPECT(mesh.name.starts_with("LilyBud") && lo.y < 1.0f && hi.y > 1.04f);
            ++blooms;
        }
    }
    EXPECT(padParts == 2 * pads && blooms > 0);

    // The same seed, the same instances; a second pond adds instances of what the first added.
    renderer::SceneDesc again;
    EXPECT(scenes::AddLilyPads(again, water, 7, &models) == pads && again.instances.size() == scene.instances.size());
    for (size_t i = 0; i < scene.instances.size(); ++i)
    {
        EXPECT(again.instances[i].mesh == scene.instances[i].mesh &&
               SameBits(again.instances[i].transform, scene.instances[i].transform));
    }
    const std::array<float3, 4> second = {float3(0.0f, 1.0f, 10.0f), float3(10.0f, 1.0f, 10.0f),
                                          float3(10.0f, 1.0f, 16.0f), float3(0.0f, 1.0f, 16.0f)};
    EXPECT(scenes::AddLilyPads(again, second, 8, &models) > 0);
    EXPECT(again.meshes.size() == models.meshes.size() && again.materials.size() == models.materials.size() &&
           again.textureSets.size() == models.textureSets.size() && again.instances.size() > scene.instances.size());

    const airtest::ScopedEnv noLilies("AIR_SCENE_ASSETS", TempDir("no-lilies").string());
    std::string error;
    EXPECT(!scenes::LoadLilyModels(&error) && error.find("fetch-scenes lilies") != std::string::npos);
}

// The fallen leaves' templates built in Blender from photos (LoadLeafTemplates, docs/architecture.md §8.28): the meshes
// of leaves.glb named DryLeaf_*, each moved to its area's middle (a leaf of two layers, its upper side and its
// underside), their materials taken once however often they are loaded; other meshes left out; none without the file.
TEST(SceneFiles_LeafTemplates)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const std::filesystem::path dir = TempDir("leaves");
    {
        renderer::SceneDesc none;
        std::string problem;
        EXPECT(renderer::LoadLeafTemplates(none, dir.string(), &problem).meshes.empty());
        EXPECT(problem.find("fetch-scenes leaves") != std::string::npos);
    }
    // A leaf 10 cm long and 4 cm wide whose middle lies off its origin, its underside 0.25 mm below; and a twig.
    std::vector<u8> bin;
    auto put = [&](const void* data, size_t size)
    {
        const u8* p = static_cast<const u8*>(data);
        bin.insert(bin.end(), p, p + size);
    };
    const float d = -0.00025f;
    const float leaf[24] = {-0.04f, 0.0f, -0.02f, -0.04f, 0.0f, 0.02f, 0.06f, 0.0f, 0.02f, 0.06f, 0.0f, -0.02f,
                            -0.04f, d,    -0.02f, -0.04f, d,    0.02f, 0.06f, d,    0.02f, 0.06f, d,    -0.02f};
    const u16 leafIndices[12] = {0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6};
    const float twig[9] = {0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.0f, 0.1f, 0.0f};
    const u16 twigIndices[3] = {0, 1, 2};
    put(leaf, sizeof(leaf));               // 96 bytes at 0
    put(leafIndices, sizeof(leafIndices)); // 24 at 96
    put(twig, sizeof(twig));               // 36 at 120
    put(twigIndices, sizeof(twigIndices)); // 6 at 156
    bin.resize((bin.size() + 3) / 4 * 4, 0);
    std::string json = R"({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
  "nodes": [{"mesh": 0, "translation": [1, 2, 3]}, {"mesh": 1}],
  "meshes": [{"name": "DryLeaf_Test_Gold_0",
              "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]},
             {"name": "Twig", "primitives": [{"attributes": {"POSITION": 2}, "indices": 3, "material": 1}]}],
  "materials": [{"name": "LeafPhoto_Test_Gold", "pbrMetallicRoughness": {"baseColorFactor": [0.6, 0.4, 0.1, 1]}},
                {"name": "Bark"}],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3", "min": [-0.04, -0.00025, -0.02],
     "max": [0.06, 0, 0.02]},
    {"bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR"},
    {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [0.1, 0.1, 0]},
    {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96},
                  {"buffer": 0, "byteOffset": 96, "byteLength": 24},
                  {"buffer": 0, "byteOffset": 120, "byteLength": 36},
                  {"buffer": 0, "byteOffset": 156, "byteLength": 6}],
  "buffers": [{"byteLength": )" +
                       std::to_string(bin.size()) + "}]}";
    json.resize((json.size() + 3) / 4 * 4, ' ');
    // A binary glTF: its header, the JSON chunk and the binary chunk.
    std::vector<u8> glb;
    auto word = [&](u32 w)
    {
        for (u32 b = 0; b < 4; ++b)
        {
            glb.push_back(u8(w >> (8u * b)));
        }
    };
    word(0x46546C67u); // "glTF"
    word(2u);
    word(u32(12 + 8 + json.size() + 8 + bin.size()));
    word(u32(json.size()));
    word(0x4E4F534Au); // "JSON"
    glb.insert(glb.end(), json.begin(), json.end());
    word(u32(bin.size()));
    word(0x004E4942u); // "BIN"
    glb.insert(glb.end(), bin.begin(), bin.end());
    std::ofstream(dir / "leaves.glb", std::ios::binary)
        .write(reinterpret_cast<const char*>(glb.data()), std::streamsize(glb.size()));

    renderer::SceneDesc desc;
    std::string problem;
    const renderer::LeafKinds kinds = renderer::LoadLeafTemplates(desc, dir.string(), &problem);
    EXPECT(kinds.meshes.size() == 1 && kinds.materials.size() == 1);
    if (kinds.meshes.size() == 1 && kinds.materials.size() == 1)
    {
        const renderer::Mesh& mesh = desc.meshes[kinds.meshes[0]];
        const gpu::LeafShape shape = renderer::LeafShapeOf(mesh);
        EXPECT(std::abs(shape.halfLength - 0.05f) < 1e-4f && std::abs(shape.halfWidth - 0.02f) < 1e-4f);
        EXPECT(std::abs(shape.area - 0.004f) < 1e-5f && std::abs(shape.curl) < 1e-3f); // one side's area
        float3 lo(1e30f);
        float3 hi(-1e30f);
        for (const gpu::Vertex& v : mesh.vertices)
        {
            lo = hlsl::min(lo, v.position);
            hi = hlsl::max(hi, v.position);
        }
        EXPECT(std::abs(lo.x + hi.x) < 1e-4f && std::abs(lo.z + hi.z) < 1e-4f); // centred, wherever the file put it
        EXPECT(std::abs(hi.y) < 5e-4f && hi.y - lo.y < 5e-4f);
        EXPECT(desc.materials[kinds.materials[0]].name == "LeafPhoto_Test_Gold");
    }
    // Loaded again (another patch of leaves in the same scene): the same meshes and materials, none added.
    const size_t meshes = desc.meshes.size();
    const size_t materials = desc.materials.size();
    const renderer::LeafKinds again = renderer::LoadLeafTemplates(desc, dir.string());
    EXPECT(again.meshes == kinds.meshes && again.materials == kinds.materials);
    EXPECT(desc.meshes.size() == meshes && desc.materials.size() == materials);
}

TEST(SceneFiles_ImportsThinGlassAndKeepsVolumesDistinct)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const auto file = TempDir("glass") / "pane.gltf";
    const float positions[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    std::vector<u8> buffer(sizeof(positions));
    std::memcpy(buffer.data(), positions, sizeof(positions));
    for (bool solid : {false, true})
    {
        std::ofstream(file) << R"({
  "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
  "materials": [{"name": "Pane", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.9, 1, 1]},
    "extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.8},
                   "KHR_materials_ior": {"ior": 1.45},
                   "KHR_materials_volume": {"thicknessFactor": )"
                            << (solid ? 0.04 : 0.0) << R"(}}}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
  "bufferViews": [{"buffer": 0, "byteLength": 36}],
  "buffers": [{"byteLength": 36, "uri": "data:application/octet-stream;base64,)"
                            << Base64(buffer) << R"("}]})";
        renderer::SceneDesc scene;
        std::string error;
        const auto model = renderer::ImportModel(scene, file, {}, &error);
        EXPECT(model.has_value());
        if (!model || scene.materials.empty())
        {
            std::fprintf(stderr, "  %s\n", error.c_str());
            return;
        }
        const renderer::Material& m = scene.materials.back();
        EXPECT(renderer::IsThinGlass(m) == !solid);
        const auto gpu = m.ToGpu();
        EXPECT(gpu.waterIor == (solid ? 0.0f : -1.45f));
        EXPECT(gpu.waterAbsorption.x == (solid ? 0.0f : 0.8f));
        EXPECT(gpu.baseColor.x == 0.5f);
    }
}

TEST(SceneFiles_ThinGlassFixturesKeepGeometry)
{
    const auto live = airtest::BuiltinScene("glass");
    const auto control = airtest::BuiltinScene("glass_opaque");
    EXPECT(renderer::Validate(live).empty() && renderer::Validate(control).empty());
    EXPECT(live.camera == control.camera && live.sky.physical);
    EXPECT(live.textureSets.size() >= 2 && live.meshes.size() == control.meshes.size());
    EXPECT(live.firstMover == control.firstMover && live.moverCount == control.moverCount);
    EXPECT(live.instances.size() == control.instances.size() && live.materials.size() == control.materials.size());
    if (live.instances.size() != control.instances.size() || live.materials.size() != control.materials.size())
        return;
    u32 panes = 0;
    for (size_t i = 0; i < live.instances.size(); ++i)
    {
        const auto& a = live.instances[i];
        const auto& b = control.instances[i];
        EXPECT(a.mesh == b.mesh && a.material == b.material && SameBits(a.transform, b.transform));
        const auto& material = live.materials[a.material];
        EXPECT(!renderer::IsThinGlass(control.materials[b.material]));
        if (!renderer::IsThinGlass(material))
            continue;
        ++panes;
        EXPECT(!material.IsCutout() && material.ToGpu().waterAbsorption.x == 1.0f);
    }
    EXPECT(panes == 3 && live.moverCount == 1 && !renderer::BuildLightTriangles(live).empty());
}

TEST(SceneFiles_ThinGlassEditsPreserveTheAccelerationMask)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        renderer::Scene scene(*device, airtest::BuiltinScene("glass"));
        const u32 pane = scene.Desc().instances[scene.Desc().firstMover].material;
        const renderer::Material original = scene.Desc().materials[pane];
        EXPECT(renderer::IsLayerPane(original));
        scene.SetMaterial(pane, renderer::Material{});
        EXPECT(scene.Desc().materials[pane] == original);
        renderer::Material tint = original;
        tint.baseColor = {0.12f, 0.67f, 0.48f};
        scene.SetMaterial(pane, tint);
        EXPECT(scene.Desc().materials[pane] == tint);
        for (u32 i = 0; i < scene.Desc().materials.size(); ++i)
        {
            const auto old = scene.Desc().materials[i];
            if (!renderer::IsLayerPane(old))
            {
                scene.SetMaterial(i, tint);
                EXPECT(scene.Desc().materials[i] == old);
            }
        }
    }
    device->WaitIdle();
}

TEST(SceneFiles_ThinGlassSlidingPaneMovesWithoutAHistoryReset)
{
    airtest::Headless h({"raytracing"});
    h.scene = std::make_unique<renderer::Scene>(*h.device, airtest::BuiltinScene("glass"));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.Frame().validationErrors.empty());
    const u32 index = h.scene->Desc().firstMover;
    auto pane = h.scene->Desc().instances[index];
    EXPECT(renderer::IsThinGlass(h.scene->Desc().materials[pane.material]));
    const auto version = h.scene->Get().version;
    const auto motion = h.scene->Get().motionVersion;
    pane.transform[0][3] -= 0.25f;
    pane.transform[2][3] += 0.08f;
    EXPECT(h.scene->SetMoverTransform(index, pane.transform));
    const auto result = h.Frame();
    EXPECT(result.validationErrors.empty() && !airtest::TlasBuilds(result.commands).empty());
    EXPECT(h.scene->Get().motionVersion > motion && h.scene->Get().version == version);
}

TEST(SceneFiles_GlassBottleHasAClosedConsistentlyWoundBoundary)
{
    const auto scene = airtest::BuiltinScene("glass_solid");
    EXPECT(renderer::Validate(scene).empty());
    u32 media = 0, bottles = 0;
    for (const auto& instance : scene.instances)
    {
        const auto& material = scene.materials[instance.material];
        if (!material.water)
            continue;
        ++media;
        EXPECT(material.waterIor > 1.4f && material.waterAbsorption.x > material.waterAbsorption.y);
        EXPECT(material.waterScattering == float3(0));
        if (instance.name != "Bottle")
            continue;
        ++bottles;
        const auto& mesh = scene.meshes[instance.mesh];
        std::map<std::pair<u32, u32>, int> edges;
        for (size_t i = 0; i < mesh.indices.size(); i += 3)
        {
            for (u32 j = 0; j < 3; ++j)
                ++edges[{mesh.indices[i + j], mesh.indices[i + (j + 1) % 3]}];
        }
        // Every directed edge is unique, and its opposite connects the adjacent triangle.
        bool closed = !edges.empty();
        for (const auto& [edge, count] : edges)
            closed &= count == 1 && edges.contains({edge.second, edge.first});
        EXPECT(closed);
    }
    EXPECT(media == 2 && bottles == 1);
}
