#include "air/renderer/ForestPack.h"

#include "air/core/Log.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/ForestPlacement.h"
#include "air/renderer/PlantCards.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/Terrain.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <tuple>

namespace air::renderer
{
namespace
{

using hlsl::float2;
using hlsl::float4;

std::optional<std::string> ReadText(const std::filesystem::path& file)
{
    std::ifstream in(file, std::ios::binary);
    if (!in)
    {
        return std::nullopt;
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

float3 Vector(const json::Value* v, float3 fallback)
{
    if (!v || !v->IsArray() || v->AsArray().size() < 3)
    {
        return fallback;
    }
    const json::Value::Array& a = v->AsArray();
    return {float(a[0].AsNumber()), float(a[1].AsNumber()), float(a[2].AsNumber())};
}

const json::Value* Path(const json::Value& root, std::initializer_list<const char*> keys)
{
    const json::Value* v = &root;
    for (const char* key : keys)
    {
        v = v ? v->Find(key) : nullptr;
    }
    return v;
}

float Number(const json::Value& root, std::initializer_list<const char*> keys, float fallback)
{
    const json::Value* v = Path(root, keys);
    return v && v->IsNumber() ? float(v->AsNumber()) : fallback;
}

// The texture set of a plant material, keyed by its files; made once per key.
u32 PlantTextureSet(SceneDesc& scene, const PlantMaterial& material, const std::filesystem::path& folder,
                    PlantTextureCache& cache, u32 maxTextureSize)
{
    // Bark: an ORM file (occlusion, roughness, metallic); leaves and needles: an ORS file (occlusion, roughness,
    // specular). Roughness is the green channel of either.
    const std::string& surface = !material.roughness.empty() ? material.roughness : material.metallic;
    const bool metallicMap = !material.metallic.empty();
    const std::string key =
        (folder / material.color).generic_string() + "|" + material.normal + "|" + surface + (metallicMap ? "|m" : "");
    if (auto found = cache.find(key); found != cache.end())
    {
        return found->second;
    }
    auto load = [&](const std::string& name) -> std::optional<TextureImage>
    {
        if (name.empty())
        {
            return std::nullopt;
        }
        std::string error;
        std::optional<TextureImage> image = LoadTextureImage(folder / name, &error);
        if (!image)
        {
            AIR_LOG(Warning, "Forest", "{}", error);
        }
        return image;
    };
    const std::optional<TextureImage> color = load(material.color);
    const std::optional<TextureImage> normal = load(material.normal);
    const std::optional<TextureImage> orm = load(surface);
    MaterialTextures set = PackMaterialTextures(
        std::filesystem::path(material.color).stem().string(), color ? &*color : nullptr, normal ? &*normal : nullptr,
        /*normalGreenUp*/ false, orm ? &*orm : nullptr, 1, metallicMap && orm ? &*orm : nullptr, 2, maxTextureSize);
    if (!metallicMap)
    {
        for (u32& s : set.surface)
        {
            s &= 0x00FFFFFFu; // no metal in leaves
        }
    }
    const u32 index = u32(scene.textureSets.size());
    scene.textureSets.push_back(std::move(set));
    cache.emplace(key, index);
    return index;
}

void QuaternionMatrix(float4 q, float scale, float m[3][3])
{
    const float x = q.x, y = q.y, z = q.z, w = q.w;
    m[0][0] = (1.0f - 2.0f * (y * y + z * z)) * scale;
    m[0][1] = 2.0f * (x * y - z * w) * scale;
    m[0][2] = 2.0f * (x * z + y * w) * scale;
    m[1][0] = 2.0f * (x * y + z * w) * scale;
    m[1][1] = (1.0f - 2.0f * (x * x + z * z)) * scale;
    m[1][2] = 2.0f * (y * z - x * w) * scale;
    m[2][0] = 2.0f * (x * z - y * w) * scale;
    m[2][1] = 2.0f * (y * z + x * w) * scale;
    m[2][2] = (1.0f - 2.0f * (x * x + y * y)) * scale;
}

// a * b for row-major 3x4 affine transforms.
void Compose(const float a[3][4], const float b[3][4], float out[3][4])
{
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + (c == 3 ? a[r][3] : 0.0f);
        }
    }
}

} // namespace

void PlantTwigTransform(const PlantTwig& twig, float out[3][4])
{
    float rotation[3][3];
    QuaternionMatrix(twig.rotation, twig.scale, rotation);
    for (int r = 0; r < 3; ++r)
    {
        out[r][0] = rotation[r][0];
        out[r][1] = rotation[r][1];
        out[r][2] = rotation[r][2];
    }
    out[0][3] = twig.position.x;
    out[1][3] = twig.position.y;
    out[2][3] = twig.position.z;
}

const char* ToString(PlantCategory category)
{
    switch (category)
    {
    case PlantCategory::GroundCover: return "groundcover";
    case PlantCategory::Small: return "small";
    case PlantCategory::Medium: return "medium";
    case PlantCategory::Large: return "large";
    case PlantCategory::Count: break;
    }
    return "?";
}

std::filesystem::path ForestPackDirectory()
{
    return SceneAssetsDirectory() / "forest_pack";
}

std::optional<ForestPack> OpenForestPack(const std::filesystem::path& folder, std::string* error)
{
    auto fail = [&](std::string message) -> std::optional<ForestPack>
    {
        if (error)
        {
            *error = std::move(message);
        }
        return std::nullopt;
    };
    std::error_code ec;
    if (!std::filesystem::is_directory(folder, ec))
    {
        return fail(std::format("{}: not there (python3 tools/air.py fetch-scenes forest_pack)", folder.string()));
    }
    ForestPack pack;
    pack.folder = folder;
    std::filesystem::path configFile;
    for (const auto& entry : std::filesystem::directory_iterator(folder, ec))
    {
        if (entry.path().extension() == ".nvforest")
        {
            configFile = entry.path();
            break;
        }
    }
    if (configFile.empty())
    {
        return fail(folder.string() + ": no scene configuration");
    }
    std::string problem;
    const std::optional<std::string> configText = ReadText(configFile);
    std::optional<json::Value> config = configText ? json::Parse(*configText, &problem) : std::nullopt;
    if (!config)
    {
        return fail(std::format("{}: {}", configFile.string(), configText ? problem : "cannot read it"));
    }
    pack.config = std::move(*config);
    const json::Value& c = pack.config;
    pack.eye = Vector(Path(c, {"camera", "eye"}), pack.eye);
    pack.target = Vector(Path(c, {"camera", "ctr"}), pack.target);
    pack.verticalFovDegrees = Number(c, {"camera", "fov"}, pack.verticalFovDegrees);
    pack.timeOfDay = Number(c, {"environment", "timeOfDay"}, pack.timeOfDay);
    pack.dayOfYear = Number(c, {"environment", "dayOfYear"}, pack.dayOfYear);
    pack.cloudCover = std::clamp(Number(c, {"environment", "cloudCover"}, pack.cloudCover), 0.0f, 1.0f);
    pack.cloudBase = Number(c, {"rendering", "clouds", "height"}, pack.cloudBase);
    pack.cloudThickness = std::max(Number(c, {"rendering", "clouds", "thickness"}, pack.cloudThickness), 0.0f);
    pack.haze = std::clamp(Number(c, {"rendering", "clouds", "atmosphericHaze"}, pack.haze), 0.0f, 1.0f);
    pack.windStrength = Number(c, {"animation", "windStrength"}, pack.windStrength);
    pack.scatterRadius = std::max(Number(c, {"scatterRadius"}, pack.scatterRadius), 0.0f);
    pack.leaves.specular = std::clamp(Number(c, {"rendering", "leafSpecularity"}, pack.leaves.specular), 0.0f, 1.0f);
    pack.leaves.translucency =
        std::clamp(Number(c, {"rendering", "leafSubsurfaceStrength"}, pack.leaves.translucency), 0.0f, 1.0f);
    pack.terrainSize = Number(c, {"terrain", "geometry", "terrainsizex"}, pack.terrainSize);
    const char* densityKeys[] = {"maxPlantsPerHectareGroundCover", "maxPlantsPerHectareSmall",
                                 "maxPlantsPerHectareMedium", "maxPlantsPerHectareLarge"};
    for (size_t k = 0; k < pack.plantsPerHectare.size(); ++k)
    {
        pack.plantsPerHectare[k] = std::max(Number(c, {densityKeys[k]}, pack.plantsPerHectare[k]), 0.0f);
    }
    if (const json::Value* maps = Path(c, {"terrain", "geometry", "maps"}))
    {
        auto add = [&](const char* key, const json::Value* file)
        {
            if (file && file->IsString())
            {
                pack.terrainMaps[key] = folder / file->AsString();
            }
        };
        add("albedo", maps->Find("albedo"));
        add("height", Path(*maps, {"height", "file"}));
        add("normal", Path(*maps, {"normal", "file"}));
        add("highVegetation", maps->Find("highVegetationDensityMap"));
        add("mediumVegetation", maps->Find("mediumVegetationDensityMap"));
        add("lowVegetation", maps->Find("lowVegetationDensityMap"));
        if (const json::Value* attributes = maps->Find("attributes"))
        {
            for (size_t i = 0; i < attributes->AsArray().size(); ++i)
            {
                add(i == 0 ? "mask0" : "mask1", attributes->AsArray()[i].Find("file"));
            }
        }
    }
    // The plant library: biome/plant_categorization.json lists the models by size class.
    const std::filesystem::path biome = folder / "biome";
    const std::optional<std::string> categoriesText = ReadText(biome / "plant_categorization.json");
    std::optional<json::Value> categories = categoriesText ? json::Parse(*categoriesText, &problem) : std::nullopt;
    const json::Value* byCategory = categories ? categories->Find("plant_categories") : nullptr;
    if (!byCategory)
    {
        return fail(biome.string() + ": no plant_categorization.json");
    }
    const std::pair<const char*, PlantCategory> names[] = {{"groundcover", PlantCategory::GroundCover},
                                                           {"small", PlantCategory::Small},
                                                           {"medium", PlantCategory::Medium},
                                                           {"large", PlantCategory::Large}};
    for (const auto& [key, category] : names)
    {
        const json::Value* list = byCategory->Find(key);
        if (!list)
        {
            continue;
        }
        for (const json::Value& entry : list->AsArray())
        {
            std::string relative = entry.AsString();
            std::replace(relative.begin(), relative.end(), '\\', '/');
            ForestPackPlant plant;
            plant.file = biome / std::filesystem::path(relative);
            plant.species = std::filesystem::path(relative).begin()->string();
            plant.category = category;
            if (!std::filesystem::exists(plant.file, ec))
            {
                AIR_LOG(Warning, "Forest", "{}: listed but not there", plant.file.string());
                continue;
            }
            pack.plants.push_back(std::move(plant));
        }
    }
    if (pack.plants.empty())
    {
        return fail(biome.string() + ": no plants");
    }
    return pack;
}

bool AddPlantMeshes(SceneDesc& scene, const PlantModel& model, const std::filesystem::path& folder,
                    PlantTextureCache& textures, u32 maxTextureSize, PlantMeshes& meshes, std::string* error,
                    bool fullDetail, const PlantLeafLook& leaves)
{
    meshes = {};
    // The card material (its look is its records' materials'), then the plant's: textures multiply 1; leaves
    // (two-sided) as `leaves` says.
    meshes.cardMaterial = u32(scene.materials.size());
    scene.materials.push_back({.name = model.name + ".Cards", .foliage = true});
    for (size_t m = 0; m < model.materials.size(); ++m)
    {
        const PlantMaterial& source = model.materials[m];
        Material material;
        material.name = std::format("{}.{}", model.name, m);
        material.baseColor = {1.0f, 1.0f, 1.0f};
        material.roughness = 1.0f;
        material.metallic = source.metallic.empty() ? 0.0f : 1.0f;
        material.textures = PlantTextureSet(scene, source, folder, textures, maxTextureSize);
        if (source.twoSided)
        {
            material.translucency = leaves.translucency;
            material.specular = leaves.specular;
            material.foliage = true;
        }
        meshes.materials.push_back(u32(scene.materials.size()));
        scene.materials.push_back(std::move(material));
    }
    if (!fullDetail)
    {
        return true;
    }
    auto addMesh = [&](std::string name, std::span<const float3> positions, std::span<const float3> normals,
                       std::span<const float2> uvs, std::span<const u32> indices)
    {
        Mesh mesh;
        mesh.name = std::move(name);
        mesh.vertices.resize(positions.size());
        for (size_t i = 0; i < positions.size(); ++i)
        {
            const float2 uv = PlantTextureUv(uvs[i]);
            mesh.vertices[i] = {positions[i], uv.x, normals[i], uv.y};
        }
        mesh.indices.assign(indices.begin(), indices.end());
        meshes.triangles += indices.size() / 3;
        const u32 index = u32(scene.meshes.size());
        scene.meshes.push_back(std::move(mesh));
        return index;
    };
    for (size_t t = 0; t < model.templates.size(); ++t)
    {
        const PlantTemplate& templ = model.templates[t];
        const u32 mesh = addMesh(std::format("{}.{}", model.name, templ.name), templ.positions, templ.normals,
                                 templ.uvs, templ.indices);
        meshes.templates.push_back({mesh, meshes.materials[templ.material], 0});
    }
    // A bone's branches of one material in one mesh.
    std::map<std::pair<u32, u32>, std::vector<const PlantBranch*>> byBone;
    for (const PlantBranch& branch : model.branches)
    {
        byBone[{branch.bone, branch.material}].push_back(&branch);
    }
    for (const auto& [key, branches] : byBone)
    {
        std::vector<float3> positions, normals;
        std::vector<float2> uvs;
        std::vector<u32> indices;
        for (const PlantBranch* b : branches)
        {
            const u32 base = u32(positions.size());
            positions.insert(positions.end(), b->positions.begin(), b->positions.end());
            normals.insert(normals.end(), b->normals.begin(), b->normals.end());
            uvs.insert(uvs.end(), b->uvs.begin(), b->uvs.end());
            for (u32 i : b->indices)
            {
                indices.push_back(base + i);
            }
        }
        const u32 mesh = addMesh(std::format("{}.Bone{}", model.name, key.first), positions, normals, uvs, indices);
        meshes.branches.push_back({mesh, meshes.materials[key.second], key.first});
    }
    if (meshes.templates.empty() && meshes.branches.empty())
    {
        if (error)
        {
            *error = model.name + ": no geometry";
        }
        return false;
    }
    return true;
}

u32 AddPlantInstances(SceneDesc& scene, const PlantModel& model, const PlantMeshes& meshes, const float transform[3][4])
{
    u32 added = 0;
    for (const PlantMeshes::Part& part : meshes.branches)
    {
        Instance& instance = scene.instances.emplace_back();
        instance.name = scene.meshes[part.mesh].name;
        instance.mesh = part.mesh;
        instance.material = part.material;
        std::copy(&transform[0][0], &transform[0][0] + 12, &instance.transform[0][0]);
        ++added;
    }
    for (const PlantTwig& twig : model.twigs)
    {
        const PlantMeshes::Part& part = meshes.templates[twig.templ];
        float local[3][4];
        PlantTwigTransform(twig, local);
        Instance& instance = scene.instances.emplace_back();
        instance.name = scene.meshes[part.mesh].name;
        instance.mesh = part.mesh;
        instance.material = part.material;
        Compose(transform, local, instance.transform);
        ++added;
    }
    return added;
}

PlantLodMeshes AddPlantLodMeshes(SceneDesc& scene, const PlantLods& lods, const PlantMeshes& meshes,
                                 const std::vector<bool>* levels, u32 firstRigid)
{
    PlantLodMeshes out;
    Material& cards = scene.materials[meshes.cardMaterial];
    cards.plantCards = u32(scene.plantCards.size());
    scene.plantCards.push_back(std::make_shared<PlantCards>(lods.cards));
    const std::string name = cards.name;
    for (size_t k = 0; k < lods.levels.size(); ++k)
    {
        std::vector<PlantLodMeshes::Part>& parts = out.levels.emplace_back();
        if (levels && (k >= levels->size() || !(*levels)[k]))
        {
            continue;
        }
        if (k >= firstRigid)
        {
            // Per material (the cards' last), every part's geometry in one mesh.
            std::map<u32, Mesh> byMaterial;
            for (const PlantLodPart& part : lods.levels[k].parts)
            {
                Mesh& mesh = byMaterial[part.material];
                const u32 base = u32(mesh.vertices.size());
                mesh.vertices.insert(mesh.vertices.end(), part.vertices.begin(), part.vertices.end());
                for (u32 i : part.indices)
                {
                    mesh.indices.push_back(base + i);
                }
            }
            for (auto& [material, mesh] : byMaterial)
            {
                if (mesh.indices.empty())
                {
                    continue;
                }
                mesh.name = std::format("{}.Lod{}.{}", name, k + 1,
                                        material == kPlantCardPart ? std::string("Cards") : std::to_string(material));
                out.triangles += mesh.indices.size() / 3;
                parts.push_back({u32(scene.meshes.size()),
                                 material == kPlantCardPart ? meshes.cardMaterial : meshes.materials[material], 0});
                scene.meshes.push_back(std::move(mesh));
            }
            continue;
        }
        for (const PlantLodPart& part : lods.levels[k].parts)
        {
            if (part.indices.empty())
            {
                continue;
            }
            Mesh mesh;
            mesh.name =
                std::format("{}.Lod{}.{}.{}", name, k + 1, part.group,
                            part.material == kPlantCardPart ? std::string("Cards") : std::to_string(part.material));
            mesh.vertices = part.vertices;
            mesh.indices = part.indices;
            out.triangles += part.indices.size() / 3;
            const u32 material =
                part.material == kPlantCardPart ? meshes.cardMaterial : meshes.materials[part.material];
            parts.push_back({u32(scene.meshes.size()), material, part.group});
            scene.meshes.push_back(std::move(mesh));
        }
    }
    return out;
}

u32 AddPlantLodInstances(SceneDesc& scene, const PlantLodMeshes& meshes, u32 level, const float transform[3][4])
{
    u32 added = 0;
    for (const PlantLodMeshes::Part& part : meshes.levels[level])
    {
        Instance instance;
        instance.name = scene.meshes[part.mesh].name;
        instance.mesh = part.mesh;
        instance.material = part.material;
        std::memcpy(instance.transform, transform, sizeof(instance.transform));
        scene.instances.push_back(std::move(instance));
        ++added;
    }
    return added;
}

namespace
{

// The pack's terrain materials as the terrain's layers, in TerrainLayerKind's slots: its low vegetation in the grass's,
// its dirty ground in the soil's, its rock, its dry ground (a pebbly meadow) in the scree's, the floor of its stands of
// trees (its high vegetation) in the snow's and its road in the sand's: the layers MakePackTerrainCover's map puts
// where the pack's maps say. nullopt with `error` where a texture cannot be read or is not 1024 texels a side.
std::optional<std::vector<TerrainLayer>> LoadPackTerrainLayers(const ForestPack& pack, std::string* error)
{
    struct Source
    {
        const char* material;
        const char* variant;
        float tile; // metres
    };
    static_assert(u32(TerrainLayerKind::Count) == gpu::kTerrainLayers);
    const std::array<Source, gpu::kTerrainLayers> sources = {{{"lowVegetation", "dry", 3.0f},
                                                              {"ground", "dirty", 3.0f},
                                                              {"rock", "dry", 6.0f},
                                                              {"ground", "dry", 3.0f},
                                                              {"highVegetation", "dry", 3.0f},
                                                              {"road", "dry", 4.0f}}};
    // A texture of a material: the file its variant names, or where the configuration names a folder for the material
    // (its road), the file of the variant's folder whose name ends so.
    constexpr u32 kTextures = 5; // basecolor (required), roughness, normal, displacement, occlusion
    const std::array<const char*, kTextures> keys = {"basecolor", "roughness", "normal", "displacement", "occlusion"};
    const std::array<const char*, kTextures> endings = {"_Base_Color.jpg", "_Roughness.jpg", "_Normal.jpg",
                                                        "_Height.png", "_Ambient_Occlusion.jpg"};
    auto file = [&](const Source& s, u32 k) -> std::filesystem::path
    {
        const json::Value* material = Path(pack.config, {"terrain", "materials", s.material});
        if (!material)
        {
            return {};
        }
        if (material->IsString())
        {
            std::error_code ec;
            for (const auto& entry :
                 std::filesystem::directory_iterator(pack.folder / material->AsString() / s.variant, ec))
            {
                const std::string name = entry.path().filename().string();
                if (name.size() > std::strlen(endings[k]) && name.ends_with(endings[k]))
                {
                    return entry.path();
                }
            }
            return {};
        }
        const json::Value* f = Path(*material, {"variants", s.variant, keys[k]});
        return f && f->IsString() ? pack.folder / f->AsString() : std::filesystem::path();
    };
    constexpr u32 kSize = 1024;
    std::array<std::optional<TextureImage>, gpu::kTerrainLayers * kTextures> images;
    std::array<std::string, gpu::kTerrainLayers * kTextures> problems;
    TaskSystem::Current().ParallelFor(
        u32(images.size()),
        [&](u32 i)
        {
            const std::filesystem::path path = file(sources[i / kTextures], i % kTextures);
            if (path.empty())
            {
                problems[i] = std::format("no {} for the terrain's {} ({})", keys[i % kTextures],
                                          sources[i / kTextures].material, sources[i / kTextures].variant);
                return;
            }
            images[i] = LoadTextureImage(path, &problems[i]);
            if (images[i] && (images[i]->width != kSize || images[i]->height != kSize))
            {
                problems[i] = std::format("{}: {} x {}, not {} a side", path.string(), images[i]->width,
                                          images[i]->height, kSize);
                images[i].reset();
            }
        });
    std::vector<TerrainLayer> layers;
    for (u32 l = 0; l < gpu::kTerrainLayers; ++l)
    {
        const auto image = [&](u32 k) { return images[l * kTextures + k] ? &*images[l * kTextures + k] : nullptr; };
        if (!image(0))
        {
            if (error)
            {
                *error = problems[l * kTextures];
            }
            return std::nullopt;
        }
        // Colour: the sRGB albedo, the roughness in alpha (0.85 without a map); surface: the normal map's x and y (as
        // the procedural layers': y down the rows), the height for blending, the occlusion.
        std::vector<u32> color(size_t(kSize) * kSize);
        std::vector<u32> surface(color.size());
        for (size_t t = 0; t < color.size(); ++t)
        {
            const u32 roughness = image(1) ? image(1)->texels[t] & 0xFFu : 217u;
            const u32 normal = image(2) ? image(2)->texels[t] & 0xFFFFu : 0x8080u;
            const u32 height = image(3) ? image(3)->texels[t] & 0xFFu : 128u;
            const u32 occlusion = image(4) ? image(4)->texels[t] & 0xFFu : 255u;
            color[t] = (image(0)->texels[t] & 0xFFFFFFu) | (roughness << 24);
            surface[t] = normal | (height << 16) | (occlusion << 24);
        }
        layers.push_back(MakeTerrainLayer(std::string(sources[l].material) + "." + sources[l].variant, sources[l].tile,
                                          kSize, std::move(color), std::move(surface)));
    }
    return layers;
}

// The terrain's cover from the placement's maps: per texel of a map of at most 2048 a side (each the mean of the maps'
// texels it covers), the shares of the low vegetation (its density where the ground holds plants: neither road nor
// rock), rock, road and the stands of trees' floor (the medium and high vegetation's density there); its colour from
// the pack's albedo map where that has the maps' size (else none, with `error`).
TerrainCover MakePackTerrainCover(const ForestPack& pack, const ForestMaps& maps, std::string* error)
{
    TerrainCover cover;
    const u32 size = std::min(maps.size, 2048u);
    const u32 f = maps.size / size;
    if (size == 0 || f * size != maps.size || !std::has_single_bit(size))
    {
        return cover;
    }
    std::optional<TextureImage> albedo;
    if (const auto it = pack.terrainMaps.find("albedo"); it != pack.terrainMaps.end())
    {
        albedo = LoadTextureImage(it->second, error);
        if (albedo && (albedo->width != maps.size || albedo->height != maps.size))
        {
            *error = std::format("{}: {} x {}, not the maps' {}", it->second.string(), albedo->width, albedo->height,
                                 maps.size);
            albedo.reset();
        }
    }
    if (albedo)
    {
        cover.color.resize(size_t(size) * size);
    }
    cover.size = size;
    cover.originX = -0.5f * maps.terrainSize;
    cover.originZ = -0.5f * maps.terrainSize;
    cover.extent = maps.terrainSize;
    cover.texels.resize(size_t(size) * size);
    TaskSystem::Current().ParallelFor(
        size,
        [&](u32 y)
        {
            for (u32 x = 0; x < size; ++x)
            {
                u32 low = 0;
                u32 rock = 0;
                u32 road = 0;
                u32 floor = 0;
                for (u32 j = 0; j < f; ++j)
                {
                    for (u32 i = 0; i < f; ++i)
                    {
                        const size_t t = size_t(y * f + j) * maps.size + x * f + i;
                        const ForestGround ground = ForestGround(maps.ground[t]);
                        const bool open = ground != ForestGround::Road && ground != ForestGround::Rock;
                        low += open ? maps.low[t] : 0u;
                        rock += ground == ForestGround::Rock ? 255u : 0u;
                        road += ground == ForestGround::Road ? 255u : 0u;
                        floor += open ? std::max(maps.medium[t], maps.high[t]) : 0u;
                    }
                }
                const u32 n = f * f;
                cover.texels[size_t(y) * size + x] =
                    (low + n / 2) / n | (rock + n / 2) / n << 8 | (road + n / 2) / n << 16 | (floor + n / 2) / n << 24;
                if (albedo)
                {
                    u32 packed = 0xFF000000u;
                    for (u32 c = 0; c < 3; ++c)
                    {
                        u32 sum = n / 2;
                        for (u32 j = 0; j < f; ++j)
                        {
                            for (u32 i = 0; i < f; ++i)
                            {
                                sum += (albedo->texels[size_t(y * f + j) * maps.size + x * f + i] >> (8 * c)) & 0xFFu;
                            }
                        }
                        packed |= (sum / n) << (8 * c);
                    }
                    cover.color[size_t(y) * size + x] = packed;
                }
            }
        },
        16);
    return cover;
}

} // namespace

std::shared_ptr<const Terrain> MakeForestPackTerrain(const ForestPack& pack, const ForestMaps* placement,
                                                     std::string* error)
{
    auto fail = [&](std::string message) -> std::shared_ptr<const Terrain>
    {
        if (error)
        {
            *error = std::move(message);
        }
        return nullptr;
    };
    const std::filesystem::path maps = pack.folder / "terrain" / "maps";
    std::string problem;
    const std::optional<std::string> infoText = ReadText(maps / "height.json");
    const std::optional<json::Value> info = infoText ? json::Parse(*infoText, &problem) : std::nullopt;
    if (!info)
    {
        return fail((maps / "height.json").string() + ": " +
                    (infoText ? problem : "not there (fetch-scenes forest_pack)"));
    }
    const u32 width = u32(Number(*info, {"width"}, 0.0f));
    const u32 height = u32(Number(*info, {"height"}, 0.0f));
    // The pack's heights stand on their lowest sample: the ground is the map's value less its minimum.
    const float lowest = Number(*info, {"min"}, 0.0f);
    std::vector<float> map(size_t(width) * height);
    {
        std::ifstream in(maps / "height.r32", std::ios::binary);
        if (width < 2 || height < 2 || !in ||
            !in.read(reinterpret_cast<char*>(map.data()), std::streamsize(map.size() * sizeof(float))))
        {
            return fail((maps / "height.r32").string() + ": not a " + std::to_string(width) + " x " +
                        std::to_string(height) + " map of floats");
        }
    }
    Terrain::Desc desc;
    desc.levels = 10; // 8192 quads a side
    desc.spacing = 1.0f;
    const float half = 0.5f * float(gpu::kTerrainGrid << desc.levels) * desc.spacing;
    desc.originX = -half;
    desc.originZ = -half;
    desc.heightStep = 1.0f / 32.0f; // 2048 m of range
    desc.heightBase = -64.0f;
    const u32 samples = (gpu::kTerrainGrid << desc.levels) + 1;
    std::vector<u16> heights(size_t(samples) * samples);
    // The map's texels cover [-size / 2, size / 2], each sample at its texel's centre (ForestPackMapTexel); beyond, its
    // mirror image (the heights stay continuous).
    const float size = pack.terrainSize;
    auto mapCoordinate = [&](float p, u32 count)
    {
        float t = p / size + 0.5f;
        t = t - 2.0f * std::floor(t * 0.5f); // [0, 2)
        t = t > 1.0f ? 2.0f - t : t;
        return std::clamp(t * float(count) - 0.5f, 0.0f, float(count - 1));
    };
    TaskSystem::Current().ParallelFor(
        samples,
        [&](u32 z)
        {
            const float fz = mapCoordinate(desc.originZ + float(z) * desc.spacing, height);
            const u32 z0 = std::min(u32(fz), height - 2);
            const float tz = fz - float(z0);
            for (u32 x = 0; x < samples; ++x)
            {
                const float fx = mapCoordinate(desc.originX + float(x) * desc.spacing, width);
                const u32 x0 = std::min(u32(fx), width - 2);
                const float tx = fx - float(x0);
                const float* row0 = &map[size_t(z0) * width + x0];
                const float* row1 = row0 + width;
                const float h = (row0[0] * (1.0f - tx) + row0[1] * tx) * (1.0f - tz) +
                                (row1[0] * (1.0f - tx) + row1[1] * tx) * tz - lowest;
                const float value = std::floor((h - desc.heightBase) / desc.heightStep + 0.5f);
                heights[size_t(z) * samples + x] = u16(std::clamp(value, 0.0f, 65535.0f));
            }
        },
        16);
    TerrainLook look;
    look.snowLine = 1e9f; // midsummer
    look.treeLine = 1e9f;
    std::optional<std::vector<TerrainLayer>> layers;
    TerrainCover cover;
    if (placement)
    {
        // The layers' 30 textures and the albedo map at once.
        std::string colorProblem;
        TaskSystem::Current().ParallelFor(2,
                                          [&](u32 i)
                                          {
                                              if (i == 0)
                                              {
                                                  layers = LoadPackTerrainLayers(pack, &problem);
                                              }
                                              else
                                              {
                                                  cover = MakePackTerrainCover(pack, *placement, &colorProblem);
                                              }
                                          });
        if (!layers)
        {
            AIR_LOG(Warning, "Scene", "the pack's terrain in the default layers: {}", problem);
            cover = {};
        }
        else if (cover.color.empty())
        {
            AIR_LOG(Warning, "Scene", "the pack's terrain without its colour map: {}", colorProblem);
        }
    }
    return std::make_shared<const Terrain>(
        desc, std::move(heights), layers ? std::move(*layers) : MakeTerrainLayers(1024, 1), look, std::move(cover));
}

} // namespace air::renderer
