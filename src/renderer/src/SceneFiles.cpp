// Model files into scenes (SceneFiles.h): FBX and OBJ through ufbx, glTF through cgltf, textures through
// stb_image, packed into the renderer's MaterialTextures.

#include "air/renderer/SceneFiles.h"

#include "air/core/Log.h"
#include "air/renderer/Glass.h"
#include "air/renderer/detail/ParallelFor.h"
#include "air/renderer/detail/SceneBuilders.h"

#include "GltfMaterials.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <numbers>
#include <span>
#include <system_error>
#include <tuple>

#if AIR_WITH_MODEL_FILES
#include "cgltf.h"
#include "stb_image.h"
#include "ufbx.h"
#endif

namespace air::renderer
{

std::filesystem::path SceneAssetsDirectory()
{
    // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing in the engine writes the environment
    if (const char* dir = std::getenv("AIR_SCENE_ASSETS"); dir && *dir)
    {
        return dir;
    }
#ifdef AIR_SCENE_ASSETS_DIR
    return AIR_SCENE_ASSETS_DIR;
#else
    return ".deps/scenes";
#endif
}

bool ModelFilesAvailable()
{
#if AIR_WITH_MODEL_FILES
    return true;
#else
    return false;
#endif
}

namespace
{

u32 Channel(u32 texel, u32 channel)
{
    return (texel >> (8u * channel)) & 0xFFu;
}

// `image` at w x h: the mean of the texels each target texel covers when shrinking, bilinear (repeating)
// when growing, per channel in its stored encoding.
std::vector<u32> Resample(const TextureImage& image, u32 w, u32 h)
{
    if (image.width == w && image.height == h)
    {
        return image.texels;
    }
    std::vector<u32> out(size_t(w) * h);
    const float sx = float(image.width) / float(w);
    const float sy = float(image.height) / float(h);
    for (u32 y = 0; y < h; ++y)
    {
        for (u32 x = 0; x < w; ++x)
        {
            float sum[4] = {};
            float weight = 0.0f;
            auto add = [&](u32 u, u32 v, float wgt)
            {
                const u32 t = image.texels[size_t(v % image.height) * image.width + u % image.width];
                for (u32 c = 0; c < 4; ++c)
                {
                    sum[c] += wgt * float(Channel(t, c));
                }
                weight += wgt;
            };
            if (sx >= 1.0f && sy >= 1.0f)
            {
                const u32 x0 = u32(float(x) * sx);
                const u32 y0 = u32(float(y) * sy);
                const u32 x1 = std::max(x0 + 1, u32(float(x + 1) * sx));
                const u32 y1 = std::max(y0 + 1, u32(float(y + 1) * sy));
                for (u32 v = y0; v < y1; ++v)
                {
                    for (u32 u = x0; u < x1; ++u)
                    {
                        add(u, v, 1.0f);
                    }
                }
            }
            else
            {
                const float fx = (float(x) + 0.5f) * sx - 0.5f + float(image.width);
                const float fy = (float(y) + 0.5f) * sy - 0.5f + float(image.height);
                const u32 u0 = u32(fx);
                const u32 v0 = u32(fy);
                const float ax = fx - float(u0);
                const float ay = fy - float(v0);
                add(u0, v0, (1.0f - ax) * (1.0f - ay));
                add(u0 + 1, v0, ax * (1.0f - ay));
                add(u0, v0 + 1, (1.0f - ax) * ay);
                add(u0 + 1, v0 + 1, ax * ay);
            }
            u32 texel = 0;
            for (u32 c = 0; c < 4; ++c)
            {
                texel |= u32(std::clamp(std::lround(sum[c] / weight), 0l, 255l)) << (8u * c);
            }
            out[size_t(y) * w + x] = texel;
        }
    }
    return out;
}

#if AIR_WITH_MODEL_FILES

float Luminance(float3 c)
{
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

// The transform `a` after `b` (both row-major 3x4 object-to-world).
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

// What an import collects before the textures are decoded: the materials, each with the images of
// its texture set (empty paths: none).
struct PendingMaterial
{
    Material material;
    std::filesystem::path color, normal, roughness, metallic;
    u32 roughnessChannel = 1; // glTF: green
    u32 metallicChannel = 2;  // glTF: blue
    bool normalGreenUp = true;
    bool blended = false; // the colour's alpha is how much of the surface there is, not where it is cut out
    bool HasTextures() const { return !color.empty() || !normal.empty() || !roughness.empty() || !metallic.empty(); }
};

std::optional<TextureImage> DecodeTextureImage(std::span<const unsigned char> bytes, const std::string& name,
                                               std::string* error);

// Images stored in a model file's own buffers (a .glb), by the name AddMaterials knows them by.
using EmbeddedImages = std::map<std::filesystem::path, std::span<const unsigned char>>;

// Decodes the materials' images (each once, in parallel), packs their texture sets and adds the
// materials to the scene; returns their indices.
std::optional<std::vector<u32>> AddMaterials(SceneDesc& scene, std::vector<PendingMaterial>& pending, u32 maxSize,
                                             std::string* error, const EmbeddedImages& embedded = {})
{
    std::map<std::filesystem::path, std::optional<TextureImage>> images;
    for (const PendingMaterial& p : pending)
    {
        for (const std::filesystem::path* file : {&p.color, &p.normal, &p.roughness, &p.metallic})
        {
            if (!file->empty())
            {
                images.emplace(*file, std::nullopt);
            }
        }
    }
    std::vector<std::pair<const std::filesystem::path, std::optional<TextureImage>>*> work;
    for (auto& entry : images)
    {
        work.push_back(&entry);
    }
    // Every image owns its slot (no lock), and the problem reported is the first in path order.
    std::vector<std::string> problems(work.size());
    detail::ParallelFor(int(work.size()),
                        [&](int i)
                        {
                            const std::filesystem::path& file = work[size_t(i)]->first;
                            const auto inside = embedded.find(file);
                            work[size_t(i)]->second =
                                inside != embedded.end()
                                    ? DecodeTextureImage(inside->second, PathToUtf8(file), &problems[size_t(i)])
                                    : LoadTextureImage(file, &problems[size_t(i)]);
                        });
    for (size_t i = 0; i < work.size(); ++i)
    {
        if (!work[i]->second)
        {
            if (error)
            {
                *error = problems[i];
            }
            return std::nullopt;
        }
    }
    auto image = [&](const std::filesystem::path& file) -> const TextureImage*
    { return file.empty() ? nullptr : &*images.at(file); };
    std::vector<MaterialTextures> sets(pending.size());
    detail::ParallelFor(int(pending.size()),
                        [&](int i)
                        {
                            const PendingMaterial& p = pending[size_t(i)];
                            if (p.HasTextures())
                            {
                                const TextureImage* color = image(p.color);
                                TextureImage filled; // a copy: an opaque material may show the same image whole
                                if (color && p.material.alphaCutoff > 0.0f)
                                {
                                    filled = *color;
                                    FillUnderCutout(filled, p.blended);
                                    color = &filled;
                                }
                                sets[size_t(i)] = PackMaterialTextures(
                                    p.material.name, color, image(p.normal), p.normalGreenUp, image(p.roughness),
                                    p.roughnessChannel, image(p.metallic), p.metallicChannel, maxSize);
                            }
                        });
    std::vector<u32> indices;
    for (size_t i = 0; i < pending.size(); ++i)
    {
        Material m = pending[i].material;
        if (pending[i].HasTextures())
        {
            m.textures = u32(scene.textureSets.size());
            scene.textureSets.push_back(std::move(sets[i]));
        }
        indices.push_back(u32(scene.materials.size()));
        scene.materials.push_back(std::move(m));
    }
    return indices;
}

// A texture the file names: as named, else by its file name next to the model (exports often keep the
// author's folders).
std::filesystem::path FindTexture(const std::filesystem::path& folder, const std::string& named)
{
    if (named.empty())
    {
        return {};
    }
    std::string clean = named;
    std::replace(clean.begin(), clean.end(), '\\', '/');
    const std::filesystem::path path(clean);
    std::error_code ec;
    if (std::filesystem::exists(folder / path, ec))
    {
        return folder / path;
    }
    if (std::filesystem::exists(path, ec))
    {
        return path;
    }
    if (std::filesystem::exists(folder / path.filename(), ec))
    {
        return folder / path.filename();
    }
    return {};
}

void GrowBounds(ImportedModel& model, float3 p)
{
    model.boundsMin = hlsl::min(model.boundsMin, p);
    model.boundsMax = hlsl::max(model.boundsMax, p);
}

// Smooth normals from the faces where a file has none.
void ComputeNormals(Mesh& mesh)
{
    for (gpu::Vertex& v : mesh.vertices)
    {
        v.normal = float3(0.0f);
    }
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3)
    {
        gpu::Vertex& a = mesh.vertices[mesh.indices[i]];
        gpu::Vertex& b = mesh.vertices[mesh.indices[i + 1]];
        gpu::Vertex& c = mesh.vertices[mesh.indices[i + 2]];
        const float3 n = hlsl::cross(b.position - a.position, c.position - a.position); // area weighted
        a.normal += n;
        b.normal += n;
        c.normal += n;
    }
    for (gpu::Vertex& v : mesh.vertices)
    {
        const float len = hlsl::length(v.normal);
        v.normal = len > 0.0f ? v.normal / len : float3(0.0f, 1.0f, 0.0f);
    }
}

std::string ToString(ufbx_string s)
{
    return std::string(s.data, s.length);
}

void TellFlat(const std::string& path, u32 parts)
{
    if (parts > 0)
    {
        AIR_LOG(Warning, "Scene", "{}: {} of its parts are squeezed flat where they are placed, and left out", path,
                parts);
    }
}

std::optional<ImportedModel> ImportUfbx(SceneDesc& scene, const std::filesystem::path& file,
                                        const ImportOptions& options, std::string* error)
{
    ufbx_load_opts opts = {};
    opts.target_axes = ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0f;
    opts.space_conversion = UFBX_SPACE_CONVERSION_MODIFY_GEOMETRY;
    opts.generate_missing_normals = true;
    ufbx_error problem;
    const std::string path = file.string();
    std::unique_ptr<ufbx_scene, void (*)(ufbx_scene*)> fbx(ufbx_load_file(path.c_str(), &opts, &problem),
                                                           ufbx_free_scene);
    if (!fbx)
    {
        if (error)
        {
            *error = std::format("{}: {}", path, std::string(problem.description.data, problem.description.length));
        }
        return std::nullopt;
    }
    // ufbx converted to metres by the file's unit; an override scales by what it should have been.
    const double fileUnit = fbx->settings.unit_meters > 0.0 ? fbx->settings.unit_meters : 1.0;
    const float scale = options.metresPerUnit > 0.0f ? float(options.metresPerUnit / fileUnit) : 1.0f;
    const std::filesystem::path folder = file.parent_path();

    // Materials: the file's (or the override), each once.
    std::vector<PendingMaterial> pending;
    std::vector<bool> skipped;
    std::map<const ufbx_material*, size_t> materialIndex;
    auto materialOf = [&](const ufbx_material* m) -> size_t
    {
        if (auto it = materialIndex.find(m); it != materialIndex.end())
        {
            return it->second;
        }
        const std::string name = m ? ToString(m->name) : "Default";
        PendingMaterial p;
        p.material.name = name;
        p.normalGreenUp = true;
        if (std::optional<Material> override = options.materialFor ? options.materialFor(name) : std::nullopt)
        {
            p.material = *override;
            p.material.name = name;
        }
        else if (m)
        {
            const ufbx_material_map& base = m->pbr.base_color;
            p.material.baseColor = float3(float(base.value_vec4.x), float(base.value_vec4.y), float(base.value_vec4.z));
            if (m->pbr.roughness.has_value)
            {
                p.material.roughness = std::clamp(float(m->pbr.roughness.value_real), 0.0f, 1.0f);
            }
            if (m->pbr.metalness.has_value)
            {
                p.material.metallic = std::clamp(float(m->pbr.metalness.value_real), 0.0f, 1.0f);
            }
            if (base.texture)
            {
                p.color = FindTexture(folder, ToString(base.texture->relative_filename));
                if (p.color.empty())
                {
                    p.color = FindTexture(folder, ToString(base.texture->filename));
                }
                if (!p.color.empty())
                {
                    p.material.baseColor = float3(1.0f);
                }
            }
            if (m->pbr.normal_map.texture)
            {
                p.normal = FindTexture(folder, ToString(m->pbr.normal_map.texture->relative_filename));
            }
        }
        const size_t index = pending.size();
        pending.push_back(std::move(p));
        skipped.push_back(options.skipMaterial && options.skipMaterial(name));
        materialIndex.emplace(m, index);
        return index;
    };

    // Meshes: one per mesh and material part, positions and normals as ufbx converted them, texture
    // coordinates with v flipped (FBX and OBJ count it upwards, the renderer from the top row).
    struct Part
    {
        u32 mesh = 0;
        size_t material = 0;
    };
    std::map<std::pair<const ufbx_mesh*, size_t>, Part> parts;
    std::vector<std::pair<std::pair<const ufbx_mesh*, size_t>, const ufbx_node*>> placements;
    std::vector<Mesh> meshes;
    for (const ufbx_node* node : fbx->nodes)
    {
        const ufbx_mesh* mesh = node->mesh;
        if (!mesh || (options.skipNode && options.skipNode(ToString(node->name))))
        {
            continue;
        }
        for (size_t pi = 0; pi < mesh->material_parts.count; ++pi)
        {
            const ufbx_mesh_part& part = mesh->material_parts.data[pi];
            if (part.num_triangles == 0)
            {
                continue;
            }
            const ufbx_material* material =
                part.index < mesh->materials.count ? mesh->materials.data[part.index] : nullptr;
            const size_t mi = materialOf(material);
            if (skipped[mi])
            {
                continue;
            }
            const auto key = std::make_pair(mesh, pi);
            if (!parts.contains(key))
            {
                std::vector<gpu::Vertex> corners;
                corners.reserve(part.num_triangles * 3);
                std::vector<uint32_t> triangle(mesh->max_face_triangles * 3);
                for (size_t f = 0; f < part.face_indices.count; ++f)
                {
                    const ufbx_face face = mesh->faces.data[part.face_indices.data[f]];
                    const u32 count = ufbx_triangulate_face(triangle.data(), triangle.size(), mesh, face);
                    for (u32 k = 0; k < count * 3; ++k)
                    {
                        const uint32_t i = triangle[k];
                        const ufbx_vec3 p = ufbx_get_vertex_vec3(&mesh->vertex_position, i);
                        const ufbx_vec3 n = mesh->vertex_normal.exists ? ufbx_get_vertex_vec3(&mesh->vertex_normal, i)
                                                                       : ufbx_vec3{0.0, 1.0, 0.0};
                        const ufbx_vec2 uv =
                            mesh->vertex_uv.exists ? ufbx_get_vertex_vec2(&mesh->vertex_uv, i) : ufbx_vec2{0.0, 0.0};
                        corners.push_back({float3(float(p.x), float(p.y), float(p.z)), float(uv.x),
                                           hlsl::normalize(float3(float(n.x), float(n.y), float(n.z))),
                                           1.0f - float(uv.y)});
                    }
                }
                Mesh out;
                out.name =
                    std::format("{}.{}", ToString(mesh->name).empty() ? ToString(node->name) : ToString(mesh->name),
                                pending[mi].material.name);
                out.indices.resize(corners.size());
                ufbx_vertex_stream stream = {corners.data(), corners.size(), sizeof(gpu::Vertex)};
                ufbx_error indexError;
                const size_t unique =
                    ufbx_generate_indices(&stream, 1, out.indices.data(), out.indices.size(), nullptr, &indexError);
                corners.resize(unique);
                out.vertices = std::move(corners);
                parts.emplace(key, Part{u32(meshes.size()), mi});
                meshes.push_back(std::move(out));
            }
            placements.emplace_back(key, node);
        }
    }
    if (placements.empty())
    {
        if (error)
        {
            *error = std::format("{}: no geometry", path);
        }
        return std::nullopt;
    }
    const std::optional<std::vector<u32>> materials = AddMaterials(scene, pending, options.maxTextureSize, error);
    if (!materials)
    {
        return std::nullopt;
    }
    const u32 meshBase = u32(scene.meshes.size());
    for (Mesh& mesh : meshes)
    {
        scene.meshes.push_back(std::move(mesh));
    }
    ImportedModel model;
    model.firstInstance = u32(scene.instances.size());
    model.boundsMin = float3(1e30f);
    model.boundsMax = float3(-1e30f);
    u32 flat = 0;
    for (const auto& [key, node] : placements)
    {
        const Part& part = parts.at(key);
        float local[3][4];
        const ufbx_matrix& m = node->geometry_to_world;
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 4; ++c)
            {
                local[r][c] = float(m.cols[c].v[r]) * scale;
            }
        }
        Instance instance;
        instance.name = ToString(node->name);
        instance.mesh = meshBase + part.mesh;
        instance.material = (*materials)[part.material];
        Compose(options.transform, local, instance.transform);
        if (!ValidInstanceTransform(instance.transform)) // squeezed flat, as some hide what they do not want
        {
            ++flat;
            continue;
        }
        for (const gpu::Vertex& v : scene.meshes[instance.mesh].vertices)
        {
            GrowBounds(model, TransformPoint(instance.transform, v.position));
        }
        scene.instances.push_back(std::move(instance));
    }
    TellFlat(path, flat);
    model.instanceCount = u32(scene.instances.size()) - model.firstInstance;
    return model;
}

// The `airender` object of a glTF element's extras, where tools/blender's add-on writes what glTF has no
// place for (docs/architecture.md §8.25); null when there is none.
json::Value AirenderExtras(const cgltf_extras& extras)
{
    if (!extras.data || !std::strstr(extras.data, "\"airender\""))
    {
        return {};
    }
    const std::optional<json::Value> parsed = json::Parse(extras.data);
    const json::Value* air = parsed ? parsed->Find("airender") : nullptr;
    return air ? *air : json::Value();
}

float ReadFloat(const json::Value& object, const char* key, float fallback)
{
    const json::Value* v = object.Find(key);
    return v ? float(v->AsNumber(fallback)) : fallback;
}

float3 ReadFloat3(const json::Value& object, const char* key, float3 fallback)
{
    const json::Value* v = object.Find(key);
    if (!v || v->AsArray().size() != 3)
    {
        return fallback;
    }
    const json::Value::Array& a = v->AsArray();
    return float3(float(a[0].AsNumber()), float(a[1].AsNumber()), float(a[2].AsNumber()));
}

// The material values the add-on writes (Blender's Principled BSDF beyond glTF's material, its emission in
// nits): each replaces what the glTF material said.
void ApplyMaterialExtras(Material& m, const json::Value& air)
{
    if (!air.IsObject())
    {
        return;
    }
    m.emissionNits = std::max(ReadFloat(air, "emissionNits", m.emissionNits), 0.0f);
    m.emissionColor = ReadFloat3(air, "emissionColor", m.emissionColor);
    m.subsurfaceRadius = hlsl::max(ReadFloat3(air, "subsurfaceRadius", m.subsurfaceRadius), float3(0.0f));
    m.subsurfaceAnisotropy = std::clamp(ReadFloat(air, "subsurfaceAnisotropy", m.subsurfaceAnisotropy), 0.0f, 0.9f);
    if (const json::Value* coat = air.Find("coat"))
    {
        m.coat = coat->AsBool();
    }
    if (const json::Value* mirror = air.Find("mirror"))
    {
        m.mirror = mirror->AsBool() || mirror->AsNumber() != 0.0;
    }
    m.coatRoughness = std::clamp(ReadFloat(air, "coatRoughness", m.coatRoughness), 0.0f, 1.0f);
    m.coatColor = hlsl::saturate(ReadFloat3(air, "coatColor", m.coatColor));
    m.flakes = std::clamp(ReadFloat(air, "flakes", m.flakes), 0.0f, 1.0f);
    m.flakeRoughness = std::clamp(ReadFloat(air, "flakeRoughness", m.flakeRoughness), 0.0f, 1.0f);
    m.flakeColor = hlsl::saturate(ReadFloat3(air, "flakeColor", m.flakeColor));
    m.undersideOffset = ReadFloat(air, "undersideOffset", m.undersideOffset);
    m.translucency = ReadFloat(air, "translucency", m.translucency);
    m.grass = ReadFloat(air, "grass", m.grass);
    m.ripples = ReadFloat(air, "ripples", m.ripples);
    // Light beneath the surface is the renderer's only for a dielectric without a coat (Blender's Principled
    // BSDF mixes them): a metal keeps its metal, else the subsurface light wins over the coat.
    if (std::max({m.subsurfaceRadius.x, m.subsurfaceRadius.y, m.subsurfaceRadius.z}) > 0.0f)
    {
        if (m.metallic > 0.0f)
        {
            m.subsurfaceRadius = float3(0.0f);
        }
        else
        {
            m.coat = false;
        }
    }
}

// A node's world transform (cgltf: column-major 4x4) as an object-to-world one in metres.
void NodeToWorld(const cgltf_node& node, float scale, float out[3][4])
{
    float world[16];
    cgltf_node_transform_world(&node, world);
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            out[r][c] = world[c * 4 + r] * scale;
        }
    }
}

// The materials of a glTF file as its imports read them (ImportGltf, and ImportClusteredModel through
// detail::AddGltfMaterials), one per material of the file; the images in its buffers (a .glb's) go into `embedded`.
std::vector<PendingMaterial> GltfMaterials(const cgltf_data& data, const std::filesystem::path& file,
                                           const ImportOptions& options, EmbeddedImages& embedded)
{
    const std::string path = file.string();
    const std::filesystem::path folder = file.parent_path();
    auto imageFile = [&](const cgltf_texture_view& view) -> std::filesystem::path
    {
        const cgltf_image* image = view.texture ? view.texture->image : nullptr;
        if (image && image->buffer_view && cgltf_buffer_view_data(image->buffer_view))
        {
            // In the file's buffers (a .glb): named by the file and the image's index.
            std::filesystem::path name = std::format("{}#image{}", path, cgltf_image_index(&data, image));
            embedded.emplace(name, std::span(cgltf_buffer_view_data(image->buffer_view), image->buffer_view->size));
            return name;
        }
        if (!image || !image->uri || std::strncmp(image->uri, "data:", 5) == 0)
        {
            return {};
        }
        std::string uri = image->uri;
        cgltf_decode_uri(uri.data());
        uri.resize(std::strlen(uri.c_str()));
        return FindTexture(folder, uri);
    };

    std::vector<PendingMaterial> pending;
    for (size_t i = 0; i < data.materials_count; ++i)
    {
        const cgltf_material& m = data.materials[i];
        PendingMaterial p;
        p.material.name = m.name ? m.name : std::format("Material{}", i);
        p.normalGreenUp = true; // glTF: +y up in the image, towards decreasing v
        if (std::optional<Material> override =
                options.materialFor ? options.materialFor(p.material.name) : std::nullopt)
        {
            const std::string name = p.material.name;
            p.material = *override;
            p.material.name = name;
            p.material.foliage = p.material.foliage || m.alpha_mode == cgltf_alpha_mode_mask;
        }
        else
        {
            if (m.has_pbr_metallic_roughness)
            {
                const cgltf_pbr_metallic_roughness& pbr = m.pbr_metallic_roughness;
                p.material.baseColor =
                    float3(pbr.base_color_factor[0], pbr.base_color_factor[1], pbr.base_color_factor[2]);
                p.material.roughness = std::clamp(pbr.roughness_factor, 0.0f, 1.0f);
                p.material.metallic = std::clamp(pbr.metallic_factor, 0.0f, 1.0f);
                p.color = imageFile(pbr.base_color_texture);
                p.roughness = imageFile(pbr.metallic_roughness_texture);
                p.metallic = p.roughness;
            }
            p.normal = imageFile(m.normal_texture);
            if (m.alpha_mode != cgltf_alpha_mode_opaque && !p.color.empty())
            {
                p.material.alphaCutoff = m.alpha_mode == cgltf_alpha_mode_mask ? m.alpha_cutoff : 0.5f;
                p.blended = m.alpha_mode == cgltf_alpha_mode_blend;
            }
            p.material.foliage = m.alpha_mode == cgltf_alpha_mode_mask;
            // Constant emission only: an emissive texture (lights painted on a surface) is left out.
            const float3 emissive(m.emissive_factor[0], m.emissive_factor[1], m.emissive_factor[2]);
            if (!m.emissive_texture.texture && Luminance(emissive) > 0.0f)
            {
                const float strength = m.has_emissive_strength ? m.emissive_strength.emissive_strength : 1.0f;
                p.material.emissionColor = emissive;
                p.material.emissionNits = 100.0f * strength * Luminance(emissive);
            }
            if (m.has_specular && !m.specular.specular_texture.texture)
            {
                p.material.specular = std::clamp(m.specular.specular_factor, 0.0f, 1.0f);
            }
            if (m.has_clearcoat && m.clearcoat.clearcoat_factor > 0.5f)
            {
                const float coatRoughness = std::clamp(m.clearcoat.clearcoat_roughness_factor, 0.0f, 1.0f);
                if (p.material.specular == 0.0f && p.material.metallic == 0.0f)
                {
                    // A coat over a base that mirrors nothing itself is that base's own interface.
                    p.material.specular = 1.0f;
                    p.material.roughness = coatRoughness;
                    p.roughness.clear();
                    p.metallic.clear();
                }
                else
                {
                    p.material.coat = true;
                    p.material.coatRoughness = coatRoughness;
                }
            }
            if (m.has_diffuse_transmission && m.diffuse_transmission.diffuse_transmission_factor > 0.0f)
            {
                // A thin sheet that sends this share of the light on through itself, coloured, and the rest back: what
                // passes counts in the colour that comes back (Material::translucency, 1 at most).
                const cgltf_diffuse_transmission& through = m.diffuse_transmission;
                const float share = std::clamp(through.diffuse_transmission_factor, 0.0f, 1.0f);
                const bool sameTexture = through.diffuse_transmission_color_texture.texture &&
                                         through.diffuse_transmission_color_texture.texture ==
                                             m.pbr_metallic_roughness.base_color_texture.texture;
                const float passed = Luminance(float3(through.diffuse_transmission_color_factor[0],
                                                      through.diffuse_transmission_color_factor[1],
                                                      through.diffuse_transmission_color_factor[2]));
                const float kept = sameTexture ? std::max(Luminance(p.material.baseColor), 1e-3f) : 1.0f;
                // A sheet that passes more than it sends back scatters the whole evenly to both sides.
                const float back = 1.0f - share;
                const float on = share * passed / kept;
                p.material.baseColor *= on > back ? 0.5f * (back + on) : back;
                p.material.translucency = on > back ? 1.0f : on / std::max(back, 1e-6f);
                if (through.diffuse_transmission_texture.texture ||
                    (through.diffuse_transmission_color_texture.texture && !sameTexture))
                {
                    AIR_LOG(Warning, "Scene",
                            "material '{}': its diffuse transmission's own textures are not read, their factors hold "
                            "all over",
                            p.material.name);
                }
            }
            // KHR_texture_transform: its scale repeats the material's textures (all of them, by the
            // first transformed one's; offsets and turns are left out).
            for (const cgltf_texture_view* view : {&m.pbr_metallic_roughness.base_color_texture, &m.normal_texture,
                                                   &m.pbr_metallic_roughness.metallic_roughness_texture})
            {
                if (view->texture && view->has_transform && view->transform.scale[0] > 0.0f)
                {
                    p.material.uvScale = view->transform.scale[0];
                    break;
                }
            }
            ApplyMaterialExtras(p.material, AirenderExtras(m.extras));
            // A nonzero thickness describes a volume. Do not turn a closed body into a stack of panes.
            if (m.has_transmission && (!m.has_volume || m.volume.thickness_factor == 0.0f) &&
                !m.transmission.transmission_texture.texture)
            {
                SetThinGlass(p.material, m.has_ior ? m.ior.ior : 1.5f, m.transmission.transmission_factor);
            }
        }
        pending.push_back(std::move(p));
    }
    return pending;
}

// Stage a glTF skin and its tracks before appending anything to the destination scene. Include armature
// nodes above the joints, which may themselves carry scale, orientation or root motion.
struct GltfRig
{
    Skeleton skeleton;
    Skin skin;
    std::vector<Clip> clips;
    u32 sceneSkin = kNoSkin;
};

gpu::JointMatrix GltfMatrix(const float* m)
{
    return {{m[0], m[4], m[8], m[12]}, {m[1], m[5], m[9], m[13]}, {m[2], m[6], m[10], m[14]}};
}

bool ReadRig(const cgltf_data& data, const cgltf_skin& source, GltfRig& rig)
{
    if (!source.joints_count || source.joints_count > gpu::kMaxSkinJoints)
    {
        return false;
    }
    Skeleton& sk = rig.skeleton;
    sk.name = source.name ? source.name : "Rig";
    std::vector<u32> indices(data.nodes_count, kNoJoint);
    const auto index = [&](const cgltf_node* node) -> u32& { return indices[size_t(node - data.nodes)]; };
    std::vector<const cgltf_node*> ancestors;
    for (size_t i = 0; i < source.joints_count; ++i)
    {
        for (const cgltf_node* n = source.joints[i]; n && index(n) == kNoJoint; n = n->parent)
        {
            ancestors.push_back(n);
        }
        while (!ancestors.empty())
        {
            const cgltf_node* n = ancestors.back();
            ancestors.pop_back();
            const u32 j = sk.JointCount();
            index(n) = j;
            sk.jointNames.emplace_back(n->name ? n->name : std::format("Joint{}", j));
            sk.parents.push_back(n->parent ? index(n->parent) : kNoJoint);
            if (n->has_matrix)
            {
                sk.rest.push_back(ToPose(GltfMatrix(n->matrix)));
            }
            else
            {
                const auto* t = n->translation;
                const auto* q = n->rotation;
                const auto* s = n->scale;
                sk.rest.push_back({{t[0], t[1], t[2]}, Normalize({q[0], q[1], q[2], q[3]}), {s[0], s[1], s[2]}});
            }
        }
        rig.skin.joints.push_back(index(source.joints[i]));
    }
    for (const char* name : {"Hips", "hips", "Pelvis", "pelvis"})
    {
        sk.hips = sk.FindJoint(name);
        if (sk.hips != kNoJoint)
        {
            break;
        }
    }
    rig.skin.inverseBind.assign(source.joints_count, IdentityMatrix());
    if (const auto* bind = source.inverse_bind_matrices)
    {
        std::vector<float> matrices(source.joints_count * 16);
        if (bind->type != cgltf_type_mat4 || bind->count != source.joints_count ||
            cgltf_accessor_unpack_floats(bind, matrices.data(), matrices.size()) != matrices.size())
        {
            return false;
        }
        for (size_t i = 0; i < source.joints_count; ++i)
        {
            rig.skin.inverseBind[i] = GltfMatrix(matrices.data() + i * 16);
        }
    }
    for (size_t i = 0; i < data.animations_count; ++i)
    {
        const auto& sourceClip = data.animations[i];
        Clip clip;
        clip.name = sourceClip.name ? sourceClip.name : std::format("Clip{}", i);
        std::map<const cgltf_accessor*, u32> timeArrays;
        for (size_t c = 0; c < sourceClip.channels_count; ++c)
        {
            const auto& channel = sourceClip.channels[c];
            if (!channel.target_node || index(channel.target_node) == kNoJoint ||
                channel.target_path == cgltf_animation_path_type_weights)
            {
                continue; // This skin's skeletal transforms only. Morph targets are separate.
            }
            ClipTrack track;
            track.joint = index(channel.target_node);
            switch (channel.target_path)
            {
            case cgltf_animation_path_type_translation: track.property = ClipProperty::Translation; break;
            case cgltf_animation_path_type_rotation: track.property = ClipProperty::Rotation; break;
            case cgltf_animation_path_type_scale: track.property = ClipProperty::Scale; break;
            default: return false;
            }
            const auto& sampler = *channel.sampler;
            if (sampler.interpolation == cgltf_interpolation_type_cubic_spline)
            {
                track.interpolation = ClipInterpolation::Cubic;
            }
            else if (sampler.interpolation == cgltf_interpolation_type_step)
            {
                track.interpolation = ClipInterpolation::Step;
            }
            const auto* input = sampler.input;
            const auto* output = sampler.output;
            const bool rotation = track.property == ClipProperty::Rotation;
            const size_t samples = track.interpolation == ClipInterpolation::Cubic ? 3 : 1;
            if (input->type != cgltf_type_scalar || !input->count || output->count != input->count * samples ||
                output->type != (rotation ? cgltf_type_vec4 : cgltf_type_vec3))
            {
                return false;
            }
            const auto [it, fresh] = timeArrays.emplace(input, u32(clip.timeArrays.size()));
            track.timeArray = it->second;
            if (fresh)
            {
                const size_t first = clip.times.size();
                clip.timeArrays.push_back({u32(first), u32(input->count)});
                clip.times.resize(first + input->count);
                if (cgltf_accessor_unpack_floats(input, clip.times.data() + first, input->count) != input->count)
                {
                    return false;
                }
                for (size_t k = first; k < clip.times.size(); ++k)
                {
                    if (!std::isfinite(clip.times[k]) || clip.times[k] < 0 ||
                        (k > first && clip.times[k] <= clip.times[k - 1]))
                    {
                        return false;
                    }
                }
                clip.duration = std::max(clip.duration, clip.times.back());
            }
            const size_t count = output->count * (rotation ? 4 : 3);
            track.firstValue = u32(clip.values.size());
            clip.values.resize(clip.values.size() + count);
            if (cgltf_accessor_unpack_floats(output, clip.values.data() + track.firstValue, count) != count)
            {
                return false;
            }
            clip.tracks.push_back(track);
        }
        if (!clip.tracks.empty())
        {
            rig.clips.push_back(std::move(clip));
        }
    }
    return true;
}

// Keep the strongest four influences across all attribute sets. Rounding cumulative sums gives an exact
// total of 65535. Equal weights retain the order in which the file listed them.
bool ReadInfluences(const cgltf_primitive& prim, size_t paletteSize, Mesh& mesh)
{
    struct Influence
    {
        float weight = 0;
        u32 joint = 0;
    };
    std::vector<std::array<Influence, 4>> best(mesh.vertices.size());
    std::vector<float> joints(best.size() * 4);
    std::vector<float> weights(joints.size());
    for (int set = 0;; ++set)
    {
        const auto* j = cgltf_find_accessor(&prim, cgltf_attribute_type_joints, set);
        const auto* w = cgltf_find_accessor(&prim, cgltf_attribute_type_weights, set);
        if (!j && !w)
        {
            break;
        }
        if (!j || !w || j->type != cgltf_type_vec4 || w->type != cgltf_type_vec4 || j->count != best.size() ||
            w->count != best.size() || cgltf_accessor_unpack_floats(j, joints.data(), joints.size()) != joints.size() ||
            cgltf_accessor_unpack_floats(w, weights.data(), weights.size()) != weights.size())
        {
            return false;
        }
        for (size_t i = 0; i < joints.size(); ++i)
        {
            if (!(joints[i] >= 0 && joints[i] < float(paletteSize) && std::floor(joints[i]) == joints[i]) ||
                !std::isfinite(weights[i]) || weights[i] < 0)
            {
                return false;
            }
            Influence item{weights[i], u32(joints[i])};
            for (auto& slot : best[i / 4])
            {
                if (item.weight > slot.weight)
                {
                    std::swap(item, slot);
                }
            }
        }
    }
    mesh.influences.reserve(best.size());
    for (const auto& vertex : best)
    {
        double sum = 0;
        for (const auto& slot : vertex)
        {
            sum += slot.weight;
        }
        if (!(sum > 0))
        {
            return false;
        }
        u32 joint[4] = {};
        u32 weight[4] = {};
        double cumulative = 0;
        u32 previous = 0;
        for (u32 k = 0; k < 4; ++k)
        {
            cumulative += vertex[k].weight;
            const u32 rounded = u32(std::lround(cumulative / sum * double(gpu::kSkinWeightOne)));
            weight[k] = rounded - previous;
            joint[k] = weight[k] ? vertex[k].joint : 0;
            previous = rounded;
        }
        mesh.influences.push_back({joint[0] | (joint[1] << 16), joint[2] | (joint[3] << 16),
                                   weight[0] | (weight[1] << 16), weight[2] | (weight[3] << 16)});
    }
    return true;
}

std::optional<ImportedModel> ImportGltf(SceneDesc& scene, const std::filesystem::path& file,
                                        const ImportOptions& options, std::string* error)
{
    const std::string path = file.string();
    cgltf_options opts = {};
    cgltf_data* raw = nullptr;
    cgltf_result result = cgltf_parse_file(&opts, path.c_str(), &raw);
    std::unique_ptr<cgltf_data, void (*)(cgltf_data*)> data(raw, cgltf_free);
    if (result == cgltf_result_success)
    {
        result = cgltf_load_buffers(&opts, data.get(), path.c_str());
    }
    if (result == cgltf_result_success)
    {
        result = cgltf_validate(data.get());
    }
    if (result != cgltf_result_success)
    {
        if (error)
        {
            *error = std::format("{}: cannot read it as glTF (cgltf error {})", path, int(result));
        }
        return std::nullopt;
    }
    const float scale = options.metresPerUnit > 0.0f ? options.metresPerUnit : 1.0f;
    EmbeddedImages embedded;
    std::vector<PendingMaterial> pending = GltfMaterials(*data, file, options, embedded);
    std::vector<bool> skipped;
    for (const PendingMaterial& p : pending)
    {
        skipped.push_back(options.skipMaterial && options.skipMaterial(p.material.name));
    }
    PendingMaterial fallback; // for primitives without a material, added only when one has none
    fallback.material.name = "Default";
    const size_t defaultMaterial = pending.size();
    pending.push_back(fallback);
    skipped.push_back(false);
    bool defaultUsed = false;

    std::map<std::tuple<size_t, size_t, u32>, std::pair<u32, size_t>> primitives;
    std::map<u32, GltfRig> rigs;
    std::string skinError;
    std::vector<Mesh> meshes;
    auto meshOf = [&](size_t mi, size_t pi, u32 skin) -> std::optional<std::pair<u32, size_t>>
    {
        const auto key = std::make_tuple(mi, pi, skin);
        if (auto it = primitives.find(key); it != primitives.end())
        {
            return it->second;
        }
        const cgltf_primitive& prim = data->meshes[mi].primitives[pi];
        const size_t material = prim.material ? size_t(prim.material - data->materials) : defaultMaterial;
        if (prim.type != cgltf_primitive_type_triangles || skipped[material])
        {
            return std::nullopt;
        }
        defaultUsed = defaultUsed || material == defaultMaterial;
        const cgltf_accessor* positions = nullptr;
        const cgltf_accessor* normals = nullptr;
        const cgltf_accessor* uvs = nullptr;
        for (size_t a = 0; a < prim.attributes_count; ++a)
        {
            const cgltf_attribute& attribute = prim.attributes[a];
            if (attribute.type == cgltf_attribute_type_position)
            {
                positions = attribute.data;
            }
            else if (attribute.type == cgltf_attribute_type_normal)
            {
                normals = attribute.data;
            }
            else if (attribute.type == cgltf_attribute_type_texcoord && attribute.index == 0)
            {
                uvs = attribute.data;
            }
        }
        if (!positions || positions->count == 0)
        {
            return std::nullopt;
        }
        Mesh out;
        out.name = std::format("{}.{}", data->meshes[mi].name ? data->meshes[mi].name : "Mesh", pi);
        out.vertices.resize(positions->count);
        for (size_t v = 0; v < positions->count; ++v)
        {
            float p[3] = {};
            float n[3] = {0.0f, 1.0f, 0.0f};
            float uv[2] = {};
            cgltf_accessor_read_float(positions, v, p, 3);
            if (normals)
            {
                cgltf_accessor_read_float(normals, v, n, 3);
            }
            if (uvs)
            {
                cgltf_accessor_read_float(uvs, v, uv, 2);
            }
            out.vertices[v] = {float3(p[0], p[1], p[2]), uv[0], float3(n[0], n[1], n[2]), uv[1]};
        }
        if (prim.indices)
        {
            out.indices.resize(prim.indices->count);
            for (size_t i = 0; i < prim.indices->count; ++i)
            {
                out.indices[i] = u32(cgltf_accessor_read_index(prim.indices, i));
            }
        }
        else
        {
            out.indices.resize(positions->count);
            for (size_t i = 0; i < positions->count; ++i)
            {
                out.indices[i] = u32(i);
            }
        }
        out.indices.resize(out.indices.size() / 3 * 3);
        if (!normals)
        {
            ComputeNormals(out);
        }
        out.leafCards = prim.material && prim.material->alpha_mode == cgltf_alpha_mode_mask &&
                        detail::GltfLeafCards(*data, data->meshes[mi]);
        if (skin != kNoSkin)
        {
            const auto [it, fresh] = rigs.try_emplace(skin);
            if ((fresh && !ReadRig(*data, data->skins[skin], it->second)) ||
                !ReadInfluences(prim, it->second.skin.joints.size(), out))
            {
                skinError = std::format("{}: invalid skin, tracks or vertex influences on '{}'", path, out.name);
                return std::nullopt;
            }
            out.skin = skin;
        }
        const std::pair<u32, size_t> made(u32(meshes.size()), material);
        meshes.push_back(std::move(out));
        primitives.emplace(key, made);
        return made;
    };

    const cgltf_scene* gltfScene = data->scene ? data->scene : (data->scenes_count > 0 ? &data->scenes[0] : nullptr);
    std::vector<std::pair<std::pair<u32, size_t>, std::array<float, 16>>> placements;
    std::vector<const cgltf_node*> stack;
    if (gltfScene)
    {
        stack.assign(gltfScene->nodes, gltfScene->nodes + gltfScene->nodes_count);
    }
    else
    {
        for (size_t i = 0; i < data->nodes_count; ++i)
        {
            if (!data->nodes[i].parent)
            {
                stack.push_back(&data->nodes[i]);
            }
        }
    }
    std::vector<const cgltf_node*> cameras;
    std::vector<const cgltf_node*> lights; // KHR_lights_punctual, and the add-on's area lights
    while (!stack.empty())
    {
        const cgltf_node* node = stack.back();
        stack.pop_back();
        for (size_t c = 0; c < node->children_count; ++c)
        {
            stack.push_back(node->children[c]);
        }
        if (node->camera && node->camera->type == cgltf_camera_type_perspective)
        {
            cameras.push_back(node);
        }
        if (node->light || AirenderExtras(node->extras).Find("area"))
        {
            lights.push_back(node);
        }
        if (!node->mesh)
        {
            continue;
        }
        std::array<float, 16> world{};
        const u32 skin = node->skin ? u32(node->skin - data->skins) : kNoSkin;
        if (node->skin)
        {
            // glTF skins already place vertices in the scene's frame through joint * inverseBind.
            world[0] = world[5] = world[10] = world[15] = 1;
        }
        else
        {
            cgltf_node_transform_world(node, world.data());
        }
        const size_t mi = size_t(node->mesh - data->meshes);
        std::vector<std::array<float, 16>> places = {world};
        if (node->has_mesh_gpu_instancing && !node->skin)
        {
            std::string problem;
            if (!detail::GltfPlaces(*node, places, &problem))
            {
                if (error)
                {
                    *error = std::format("{}: {}", path, problem);
                }
                return std::nullopt;
            }
        }
        for (size_t pi = 0; pi < node->mesh->primitives_count; ++pi)
        {
            if (const std::optional<std::pair<u32, size_t>> made = meshOf(mi, pi, skin))
            {
                for (const std::array<float, 16>& place : places)
                {
                    placements.emplace_back(*made, place);
                }
            }
        }
    }
    if (!skinError.empty() ||
        (!rigs.empty() && scene.moverCount && u64(scene.firstMover) + scene.moverCount != scene.instances.size()))
    {
        if (error)
        {
            *error = skinError.empty() ? path + ": append figures next to the existing mover range" : skinError;
        }
        return std::nullopt;
    }
    if (placements.empty())
    {
        if (error)
        {
            *error = std::format("{}: no geometry", path);
        }
        return std::nullopt;
    }
    if (!defaultUsed)
    {
        pending.pop_back();
    }
    const std::optional<std::vector<u32>> materials =
        AddMaterials(scene, pending, options.maxTextureSize, error, embedded);
    if (!materials)
    {
        return std::nullopt;
    }
    const u32 meshBase = u32(scene.meshes.size());
    if (!rigs.empty())
    {
        // Rigid instances keep their order after the contiguous run of skinned movers.
        std::stable_sort(placements.begin(), placements.end(), [&](const auto& a, const auto& b)
                         { return meshes[a.first.first].skin < meshes[b.first.first].skin; });
        if (!scene.moverCount)
        {
            scene.firstMover = u32(scene.instances.size());
        }
        for (auto& [sourceSkin, rig] : rigs)
        {
            Figure figure;
            figure.name = rig.skeleton.name;
            figure.skeleton = u32(scene.skeletons.size());
            figure.clip = rig.clips.empty() ? kNoClip : u32(scene.clips.size());
            const u32 count = u32(std::count_if(placements.begin(), placements.end(), [&](const auto& p)
                                                { return meshes[p.first.first].skin == sourceSkin; }));
            figure.levels.push_back({scene.firstMover + scene.moverCount, count});
            scene.moverCount += count;
            rig.sceneSkin = u32(scene.skins.size());
            rig.skin.skeleton = figure.skeleton;
            for (Clip& clip : rig.clips)
            {
                clip.skeleton = figure.skeleton;
                scene.clips.push_back(std::move(clip));
            }
            scene.skeletons.push_back(std::move(rig.skeleton));
            scene.skins.push_back(std::move(rig.skin));
            scene.figures.push_back(std::move(figure));
        }
    }
    for (Mesh& mesh : meshes)
    {
        if (mesh.skin != kNoSkin)
        {
            mesh.skin = rigs.at(mesh.skin).sceneSkin;
        }
        scene.meshes.push_back(std::move(mesh));
    }
    ImportedModel model;
    model.firstInstance = u32(scene.instances.size());
    model.boundsMin = float3(1e30f);
    model.boundsMax = float3(-1e30f);
    u32 flat = 0;
    for (const auto& [made, world] : placements)
    {
        float local[3][4];
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 4; ++c)
            {
                local[r][c] = world[size_t(c) * 4 + size_t(r)] * scale; // column-major
            }
        }
        Instance instance;
        instance.name = scene.meshes[meshBase + made.first].name;
        instance.mesh = meshBase + made.first;
        instance.material = (*materials)[made.second];
        Compose(options.transform, local, instance.transform);
        if (!ValidInstanceTransform(instance.transform)) // squeezed flat, as some hide what they do not want
        {
            ++flat;
            continue;
        }
        for (const gpu::Vertex& v : scene.meshes[instance.mesh].vertices)
        {
            GrowBounds(model, TransformPoint(instance.transform, v.position));
        }
        scene.instances.push_back(std::move(instance));
    }

    // Lights in the order of the file's nodes: the first directional one is the sun; point and spot lights
    // (spots without their cone) become spheres of the radius the add-on gives, emitting their intensity
    // (candela: a sphere's radiance times its projected area); the add-on's area lights become quads or
    // discs in the node's x-y plane emitting towards its -z.
    auto byIndex = [&](const cgltf_node* a, const cgltf_node* b)
    { return cgltf_node_index(data.get(), a) < cgltf_node_index(data.get(), b); };
    std::sort(lights.begin(), lights.end(), byIndex);
    std::sort(cameras.begin(), cameras.end(), byIndex);
    u32 sphere = gpu::kInvalidIndex;
    u32 quad = gpu::kInvalidIndex;
    u32 disc = gpu::kInvalidIndex;
    for (const cgltf_node* node : lights)
    {
        const json::Value air = AirenderExtras(node->extras);
        float world[3][4];
        NodeToWorld(*node, scale, world);
        const json::Value* area = air.Find("area");
        if (!area && node->light->type == cgltf_light_type_directional)
        {
            if (!model.sun)
            {
                float placed[3][4];
                Compose(options.transform, world, placed);
                // The light shines down its -z: its +z points at the sun.
                model.sun = hlsl::normalize(float3(placed[0][2], placed[1][2], placed[2][2]));
                model.sunSettings = air;
            }
            continue;
        }
        Material light{.name = node->name ? node->name : "Light", .baseColor = float3(0.0f), .roughness = 1.0f};
        float shape[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
        u32 mesh = 0;
        if (area)
        {
            light.emissionColor = ReadFloat3(*area, "color", float3(1.0f));
            light.emissionNits = ReadFloat(*area, "nits", 0.0f);
            const json::Value* size = area->Find("size"); // x, y
            auto extent = [&](size_t i, float fallback)
            { return size && size->AsArray().size() > i ? float(size->AsArray()[i].AsNumber(fallback)) : fallback; };
            shape[0][0] = extent(0, 1.0f);
            shape[1][1] = extent(1, shape[0][0]);
            const json::Value* kind = area->Find("shape");
            const bool round = kind && (kind->AsString() == "disk" || kind->AsString() == "ellipse");
            u32& unit = round ? disc : quad;
            if (unit == gpu::kInvalidIndex)
            {
                unit = detail::AddMesh(
                    scene, round ? detail::MakeDisc("AreaLight", float3(0.0f), {0.0f, 0.0f, -1.0f}, 0.5f, 32)
                                 : MakeQuad("AreaLight", {-0.5f, -0.5f, 0.0f}, {0.5f, -0.5f, 0.0f}, {0.5f, 0.5f, 0.0f},
                                            {-0.5f, 0.5f, 0.0f}, {0.0f, 0.0f, -1.0f}));
            }
            mesh = unit;
        }
        else
        {
            const float radius =
                std::max(ReadFloat(air, "radius", ReadFloat(AirenderExtras(node->light->extras), "radius", 0.05f)),
                         0.01f) *
                scale;
            const float3 color(node->light->color[0], node->light->color[1], node->light->color[2]);
            light.emissionColor = color;
            light.emissionNits =
                node->light->intensity * Luminance(color) / (std::numbers::pi_v<float> * radius * radius);
            // A sphere only moves with its node: its radius is the light's, not scaled by the node.
            for (int r = 0; r < 3; ++r)
            {
                world[r][0] = world[r][1] = world[r][2] = 0.0f;
                world[r][r] = radius;
            }
            if (sphere == gpu::kInvalidIndex)
            {
                sphere = detail::AddMesh(scene, MakeSphere("PointLight", 1.0f, 16));
            }
            mesh = sphere;
        }
        if (!(light.emissionNits > 0.0f) || Luminance(light.emissionColor) <= 0.0f)
        {
            continue;
        }
        float local[3][4], placed[3][4];
        Compose(world, shape, local);
        Compose(options.transform, local, placed);
        if (!ValidInstanceTransform(placed))
        {
            ++flat;
            continue;
        }
        Instance& instance = detail::AddInstance(scene, light.name, mesh, detail::AddMaterial(scene, light));
        std::memcpy(instance.transform, placed, sizeof(placed));
        for (const gpu::Vertex& v : scene.meshes[mesh].vertices)
        {
            GrowBounds(model, TransformPoint(instance.transform, v.position));
        }
    }
    TellFlat(path, flat);
    model.instanceCount = u32(scene.instances.size()) - model.firstInstance;

    // The view: the camera the scene's settings name (the add-on: Blender's active one), else the first.
    model.settings = gltfScene ? AirenderExtras(gltfScene->extras) : json::Value();
    const json::Value* named = model.settings.Find("camera");
    auto chosen = std::find_if(cameras.begin(), cameras.end(), [&](const cgltf_node* node)
                               { return named && node->name && named->AsString() == node->name; });
    if (chosen == cameras.end() && !cameras.empty())
    {
        chosen = cameras.begin();
    }
    if (chosen != cameras.end())
    {
        float world[3][4];
        NodeToWorld(**chosen, scale, world);
        float placed[3][4];
        Compose(options.transform, world, placed);
        const float3 eye(placed[0][3], placed[1][3], placed[2][3]);
        const float3 forward(-placed[0][2], -placed[1][2], -placed[2][2]); // glTF cameras look down -z
        Camera camera;
        detail::LookAt(camera, eye, eye + hlsl::normalize(forward));
        camera.verticalFov = (*chosen)->camera->data.perspective.yfov;
        model.camera = camera;
    }
    return model;
}

std::optional<TextureImage> DecodeTextureImage(std::span<const unsigned char> bytes, const std::string& name,
                                               std::string* error)
{
    int w = 0;
    int h = 0;
    int channels = 0;
    stbi_uc* pixels = stbi_load_from_memory(bytes.data(), int(bytes.size()), &w, &h, &channels, 4);
    if (!pixels)
    {
        if (error)
        {
            *error = std::format("{}: {}", name, stbi_failure_reason());
        }
        return std::nullopt;
    }
    TextureImage image;
    image.width = u32(w);
    image.height = u32(h);
    image.texels.resize(size_t(w) * size_t(h));
    std::memcpy(image.texels.data(), pixels, image.texels.size() * 4);
    stbi_image_free(pixels);
    return image;
}

#endif

} // namespace

#if AIR_WITH_MODEL_FILES

bool detail::GltfLeafCards(const cgltf_data& data, const cgltf_mesh& mesh)
{
    // cgltf keeps a mesh's extras only as their place in the JSON (it reads their targetNames itself).
    const cgltf_extras& e = mesh.extras;
    if (!data.json || e.end_offset <= e.start_offset || e.end_offset > data.json_size)
    {
        return false;
    }
    const std::string_view text(data.json + e.start_offset, e.end_offset - e.start_offset);
    if (text.find("\"leafCards\"") == std::string_view::npos)
    {
        return false;
    }
    const std::optional<json::Value> extras = json::Parse(text);
    const json::Value* air = extras ? extras->Find("airender") : nullptr;
    const json::Value* cards = air ? air->Find("leafCards") : nullptr;
    return cards && (cards->AsBool() || cards->AsNumber() != 0.0); // true, or 1 (as a custom property may be)
}

bool detail::GltfPlaces(const cgltf_node& node, std::vector<std::array<float, 16>>& places, std::string* error,
                        const ViewDecoder& decode)
{
    std::array<float, 16> world{};
    cgltf_node_transform_world(&node, world.data());
    places.assign(1, world);
    if (!node.has_mesh_gpu_instancing)
    {
        return true;
    }
    const cgltf_accessor* translations = nullptr;
    const cgltf_accessor* rotations = nullptr;
    const cgltf_accessor* scales = nullptr;
    size_t count = 0;
    struct Decoded // a compressed view's bytes, and the attribute reading them in place of its own
    {
        std::vector<u8> bytes;
        cgltf_buffer_view view;
        cgltf_accessor accessor;
    };
    std::array<Decoded, 3> decoded;
    for (size_t a = 0; a < node.mesh_gpu_instancing.attributes_count; ++a)
    {
        const cgltf_attribute& attribute = node.mesh_gpu_instancing.attributes[a];
        const std::string_view name = attribute.name ? attribute.name : "";
        const cgltf_accessor** slot = name == "TRANSLATION" ? &translations
                                      : name == "ROTATION"  ? &rotations
                                      : name == "SCALE"     ? &scales
                                                            : nullptr;
        if (!slot) // an application's own attribute
        {
            continue;
        }
        const cgltf_accessor* data = attribute.data;
        if (data && data->buffer_view && data->buffer_view->has_meshopt_compression && decode)
        {
            Decoded& d = decoded[slot == &translations ? 0 : slot == &rotations ? 1 : 2];
            if (!decode(*data->buffer_view, d.bytes, error))
            {
                return false;
            }
            d.view = *data->buffer_view;
            d.view.data = d.bytes.data();
            d.view.size = d.bytes.size();
            d.view.has_meshopt_compression = false;
            d.accessor = *data;
            d.accessor.buffer_view = &d.view;
            d.accessor.stride = data->buffer_view->meshopt_compression.stride;
            data = &d.accessor;
        }
        const cgltf_type type = name == "ROTATION" ? cgltf_type_vec4 : cgltf_type_vec3;
        const cgltf_buffer_view* view = data ? data->buffer_view : nullptr;
        const size_t element = data ? cgltf_calc_size(data->type, data->component_type) : 0;
        if (!data || data->type != type || data->is_sparse || data->count == 0 || (count && data->count != count) ||
            !view || !cgltf_buffer_view_data(view) || view->size < element || data->offset > view->size - element ||
            (data->count - 1) > (view->size - element - data->offset) / std::max<size_t>(data->stride, 1))
        {
            if (error)
            {
                *error = std::format("the instances of node '{}': their {} cannot be read", node.name ? node.name : "",
                                     name);
            }
            return false;
        }
        *slot = data;
        count = data->count;
    }
    if (count == 0)
    {
        return true;
    }
    places.resize(count);
    for (size_t i = 0; i < count; ++i)
    {
        float t[3] = {0.0f, 0.0f, 0.0f};
        float q[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        float s[3] = {1.0f, 1.0f, 1.0f};
        if (translations)
        {
            cgltf_accessor_read_float(translations, i, t, 3);
        }
        if (rotations)
        {
            cgltf_accessor_read_float(rotations, i, q, 4);
        }
        if (scales)
        {
            cgltf_accessor_read_float(scales, i, s, 3);
        }
        const float length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        for (float& v : q)
        {
            v = length > 1e-6f ? v / length : 0.0f;
        }
        q[3] = length > 1e-6f ? q[3] : 1.0f;
        const auto [x, y, z, w] = std::to_array(q);
        // The instance's columns: its turned and scaled axes and its place.
        const float local[4][4] = {
            {s[0] * (1 - 2 * (y * y + z * z)), s[0] * 2 * (x * y + z * w), s[0] * 2 * (x * z - y * w), 0},
            {s[1] * 2 * (x * y - z * w), s[1] * (1 - 2 * (x * x + z * z)), s[1] * 2 * (y * z + x * w), 0},
            {s[2] * 2 * (x * z + y * w), s[2] * 2 * (y * z - x * w), s[2] * (1 - 2 * (x * x + y * y)), 0},
            {t[0], t[1], t[2], 1}};
        for (size_t c = 0; c < 4; ++c)
        {
            for (size_t r = 0; r < 4; ++r)
            {
                places[i][c * 4 + r] = world[r] * local[c][0] + world[4 + r] * local[c][1] +
                                       world[8 + r] * local[c][2] + world[12 + r] * local[c][3];
            }
        }
    }
    return true;
}

std::optional<std::vector<u32>> detail::AddGltfMaterials(SceneDesc& scene, const cgltf_data& data,
                                                         const std::filesystem::path& file,
                                                         const ImportOptions& options, std::string* error)
{
    EmbeddedImages embedded;
    std::vector<PendingMaterial> pending = GltfMaterials(data, file, options, embedded);
    PendingMaterial fallback; // for primitives without a material
    fallback.material.name = "Default";
    pending.push_back(fallback);
    return AddMaterials(scene, pending, options.maxTextureSize, error, embedded);
}

#endif

std::optional<std::filesystem::path> PathFromUtf8(std::string_view name)
{
    try
    {
        return std::filesystem::path(std::u8string(name.begin(), name.end()));
    }
    catch (const std::system_error&)
    {
        return std::nullopt;
    }
}

std::string PathToUtf8(const std::filesystem::path& path)
{
    const auto text = [](const std::filesystem::path& p)
    {
        const std::u8string name = p.generic_u8string();
        return std::string(name.begin(), name.end());
    };
    try
    {
        return text(path);
    }
    catch (const std::system_error&)
    {
        // Half a pair of surrogates, which only names of 16 bit units have.
        std::filesystem::path::string_type name = path.native();
        for (auto& c : name)
        {
            c = u32(c) >= 0xD800u && u32(c) <= 0xDFFFu ? std::filesystem::path::value_type('?') : c;
        }
        return text(name);
    }
}

std::optional<TextureImage> LoadTextureImage(const std::filesystem::path& file, std::string* error)
{
#if AIR_WITH_MODEL_FILES
    std::ifstream in(file, std::ios::binary);
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.empty())
    {
        if (error)
        {
            *error = std::format("{}: cannot read it", PathToUtf8(file));
        }
        return std::nullopt;
    }
    return DecodeTextureImage(bytes, PathToUtf8(file), error);
#else
    if (error)
    {
        *error = std::format("{}: built without the model file libraries (AIR_WITH_MODEL_FILES)", PathToUtf8(file));
    }
    return std::nullopt;
#endif
}

void FillUnderCutout(TextureImage& color, bool blended)
{
    // A pyramid of the opaque texels' mean colours, each level half the last, its alpha how much of it is known (whole
    // where anything opaque lies below); then from the top down every texel takes from the level above what it does not
    // know itself. A texel at a leaf's soft edge knows the less the more transparent it is, next to nothing from a
    // quarter on: files that keep black under the holes have mixed it in there. A film (a decal, tinted foil) is
    // nowhere opaque: what is least transparent in the image knows its colour, and all that shows (alphaCutoff 0.5) in
    // one that is blended.
    u32 most = 0;
    for (const u32 texel : color.texels)
    {
        most = std::max(most, Channel(texel, 3));
    }
    const u32 from = most * 3 / 4;
    const auto known = [&](u32 texel, bool image)
    {
        const u32 alpha = Channel(texel, 3);
        if (!image)
        {
            return alpha;
        }
        return blended && alpha >= 128u ? 255u
               : alpha > from           ? 255u * (alpha - from) / (most - from)
                                        : u32(alpha >= 64u); // so little that it counts only where nothing else is near
    };
    struct Level
    {
        u32 width;
        u32 height;
        std::vector<u32> texels;
    };
    std::vector<Level> levels;
    auto below = [&](size_t level) -> const std::vector<u32>&
    { return level == 0 ? color.texels : levels[level - 1].texels; };
    u32 w = color.width;
    u32 h = color.height;
    while (w > 1 || h > 1)
    {
        Level next{(w + 1) / 2, (h + 1) / 2, {}};
        next.texels.resize(size_t(next.width) * next.height);
        const std::vector<u32>& finer = below(levels.size());
        for (u32 y = 0; y < next.height; ++y)
        {
            for (u32 x = 0; x < next.width; ++x)
            {
                u32 sum[3] = {};
                u32 weight = 0;
                for (u32 v = 2 * y; v < std::min(2 * y + 2, h); ++v)
                {
                    for (u32 u = 2 * x; u < std::min(2 * x + 2, w); ++u)
                    {
                        const u32 t = finer[size_t(v) * w + u];
                        const u32 own = known(t, levels.empty());
                        weight += own;
                        for (u32 c = 0; c < 3; ++c)
                        {
                            sum[c] += own * Channel(t, c);
                        }
                    }
                }
                u32 texel = std::min(weight, 255u) << 24;
                for (u32 c = 0; c < 3 && weight > 0; ++c)
                {
                    texel |= ((sum[c] + weight / 2) / weight) << (8u * c);
                }
                next.texels[size_t(y) * next.width + x] = texel;
            }
        }
        w = next.width;
        h = next.height;
        levels.push_back(std::move(next));
    }
    for (size_t level = levels.size(); level-- > 0;)
    {
        const Level& above = levels[level];
        std::vector<u32>& texels = level == 0 ? color.texels : levels[level - 1].texels;
        const u32 width = level == 0 ? color.width : levels[level - 1].width;
        const u32 height = level == 0 ? color.height : levels[level - 1].height;
        for (u32 y = 0; y < height; ++y)
        {
            for (u32 x = 0; x < width; ++x)
            {
                u32& t = texels[size_t(y) * width + x];
                const u32 own = known(t, level == 0);
                if (own == 255u)
                {
                    continue;
                }
                const u32 around = above.texels[size_t(y / 2) * above.width + x / 2];
                u32 filled = (level == 0 ? Channel(t, 3) : 255u) << 24;
                for (u32 c = 0; c < 3; ++c)
                {
                    filled |= ((own * Channel(t, c) + (255u - own) * Channel(around, c) + 127u) / 255u) << (8u * c);
                }
                t = filled;
            }
        }
    }
}

MaterialTextures PackMaterialTextures(std::string name, const TextureImage* color, const TextureImage* normal,
                                      bool normalGreenUp, const TextureImage* roughness, u32 roughnessChannel,
                                      const TextureImage* metallic, u32 metallicChannel, u32 maxSize)
{
    u32 w = 1;
    u32 h = 1;
    for (const TextureImage* image : {color, normal, roughness, metallic})
    {
        if (image)
        {
            w = std::max(w, image->width);
            h = std::max(h, image->height);
        }
    }
    const float shrink = std::min(1.0f, float(std::max(maxSize, 1u)) / float(std::max(w, h)));
    w = std::max(1u, u32(std::lround(float(w) * shrink)));
    h = std::max(1u, u32(std::lround(float(h) * shrink)));
    MaterialTextures t;
    t.name = std::move(name);
    t.width = w;
    t.height = h;
    const size_t texels = size_t(w) * h;
    t.color = color ? Resample(*color, w, h) : std::vector<u32>(texels, 0xFFFFFFFFu);
    const std::vector<u32> n = normal ? Resample(*normal, w, h) : std::vector<u32>();
    const std::vector<u32> r = roughness ? Resample(*roughness, w, h) : std::vector<u32>();
    const std::vector<u32> m = metallic == roughness && roughness ? r
                               : metallic                         ? Resample(*metallic, w, h)
                                                                  : std::vector<u32>();
    t.surface.resize(texels);
    for (size_t i = 0; i < texels; ++i)
    {
        const u32 x = n.empty() ? 128u : Channel(n[i], 0);
        const u32 y = n.empty() ? 128u : normalGreenUp ? 255u - Channel(n[i], 1) : Channel(n[i], 1);
        const u32 rough = r.empty() ? 255u : Channel(r[i], roughnessChannel);
        const u32 metal = m.empty() ? 255u : Channel(m[i], metallicChannel);
        t.surface[i] = x | y << 8 | rough << 16 | metal << 24;
    }
    return t;
}

namespace
{

std::string LowerExtension(std::string_view name)
{
    std::string extension = std::filesystem::path(name).extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return extension;
}

} // namespace

bool IsModelFile(std::string_view name)
{
    const std::string extension = LowerExtension(name);
    return extension == ".gltf" || extension == ".glb" || extension == ".fbx" || extension == ".obj";
}

std::optional<ImportedModel> ImportModel(SceneDesc& scene, const std::filesystem::path& file,
                                         const ImportOptions& options, std::string* error)
{
#if AIR_WITH_MODEL_FILES
    std::error_code ec;
    if (!std::filesystem::exists(file, ec))
    {
        if (error)
        {
            *error = std::format("{}: no such file", file.string());
        }
        return std::nullopt;
    }
    const std::string extension = LowerExtension(file.string());
    if (extension == ".gltf" || extension == ".glb")
    {
        return ImportGltf(scene, file, options, error);
    }
    if (extension == ".fbx" || extension == ".obj")
    {
        return ImportUfbx(scene, file, options, error);
    }
    if (error)
    {
        *error = std::format("{}: not a model file this reads (glTF, FBX, OBJ)", file.string());
    }
    return std::nullopt;
#else
    (void)scene;
    (void)options;
    if (error)
    {
        *error = std::format("{}: built without the model file libraries (AIR_WITH_MODEL_FILES)", file.string());
    }
    return std::nullopt;
#endif
}

void PlaceModel(SceneDesc& scene, const ImportedModel& model, float scale, float yawDegrees, float3 at)
{
    const float yaw = yawDegrees * std::numbers::pi_v<float> / 180.0f;
    const float c = std::cos(yaw) * scale;
    const float s = std::sin(yaw) * scale;
    const float turn[3][4] = {{c, 0.0f, s, 0.0f}, {0.0f, scale, 0.0f, 0.0f}, {-s, 0.0f, c, 0.0f}};
    float3 lo(1e30f);
    float3 hi(-1e30f);
    for (u32 i = model.firstInstance; i < model.firstInstance + model.instanceCount; ++i)
    {
        Instance& instance = scene.instances[i];
        float moved[3][4];
        for (int r = 0; r < 3; ++r)
        {
            for (int k = 0; k < 4; ++k)
            {
                moved[r][k] = turn[r][0] * instance.transform[0][k] + turn[r][1] * instance.transform[1][k] +
                              turn[r][2] * instance.transform[2][k];
            }
        }
        std::memcpy(instance.transform, moved, sizeof(moved));
        for (const gpu::Vertex& v : scene.meshes[instance.mesh].vertices)
        {
            const float3 p = TransformPoint(instance.transform, v.position);
            lo = hlsl::min(lo, p);
            hi = hlsl::max(hi, p);
        }
    }
    const float3 offset = at - float3((lo.x + hi.x) * 0.5f, lo.y, (lo.z + hi.z) * 0.5f);
    for (u32 i = model.firstInstance; i < model.firstInstance + model.instanceCount; ++i)
    {
        Instance& instance = scene.instances[i];
        instance.transform[0][3] += offset.x;
        instance.transform[1][3] += offset.y;
        instance.transform[2][3] += offset.z;
    }
}

std::optional<SceneDesc> MakeModelScene(const std::filesystem::path& file, std::string* error)
{
    SceneDesc scene;
    scene.name = file.stem().string();
    const std::optional<ImportedModel> model = ImportModel(scene, file, {}, error);
    if (!model)
    {
        return std::nullopt;
    }
    auto number = [](const json::Value& object, const char* key, float fallback)
    {
        const json::Value* v = object.Find(key);
        return v ? float(v->AsNumber(fallback)) : fallback;
    };
    const json::Value& settings = model->settings;
    if (model->sun)
    {
        constexpr float kDegrees = 180.0f / std::numbers::pi_v<float>;
        const float3 d = *model->sun;
        detail::SetSun(scene, std::asin(std::clamp(d.y, -1.0f, 1.0f)) * kDegrees, std::atan2(d.x, d.z) * kDegrees);
        scene.sky.sunAngularRadius = number(model->sunSettings, "angularRadius", scene.sky.sunAngularRadius);
        scene.sky.aerosolDepth = number(settings, "aerosolDepth", scene.sky.aerosolDepth);
        scene.sky.altitude = number(settings, "altitude", scene.sky.altitude);
        scene.sky.groundAlbedo = number(settings, "groundAlbedo", scene.sky.groundAlbedo);
        if (const json::Value* clouds = settings.Find("clouds"); clouds && clouds->IsObject())
        {
            scene.clouds.enabled = true;
            scene.clouds.coverage = number(*clouds, "coverage", scene.clouds.coverage);
            scene.clouds.bottom = number(*clouds, "bottom", scene.clouds.bottom);
            scene.clouds.top = std::max(number(*clouds, "top", scene.clouds.top), scene.clouds.bottom + 100.0f);
            scene.clouds.towering = number(*clouds, "towering", scene.clouds.towering);
        }
    }
    else
    {
        // Without a sun: the uniform environment the settings give (nits), else an overcast one.
        const json::Value* environment = settings.Find("environment");
        const bool given = environment && environment->AsArray().size() == 3;
        scene.environment =
            given ? float3(float(environment->AsArray()[0].AsNumber()), float(environment->AsArray()[1].AsNumber()),
                           float(environment->AsArray()[2].AsNumber()))
                  : float3(1000.0f);
    }
    if (model->camera)
    {
        scene.camera = *model->camera;
    }
    else
    {
        // A view of the whole model from above one corner.
        const float3 centre = (model->boundsMin + model->boundsMax) * 0.5f;
        const float radius = std::max(hlsl::length(model->boundsMax - model->boundsMin) * 0.5f, 0.01f);
        detail::LookAt(scene.camera, centre + hlsl::normalize(float3(0.8f, 0.5f, 1.2f)) * radius * 2.2f, centre);
        scene.camera.verticalFov = 0.7f;
    }
    scene.camera.ev100 = number(settings, "ev100", model->sun ? 14.0f : 10.0f);
    return scene;
}

} // namespace air::renderer
