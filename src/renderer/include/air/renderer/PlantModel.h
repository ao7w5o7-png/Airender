#pragma once

// A plant model of the forest content pack (docs/architecture.md §8.42): its skeleton, its branches each rigidly
// attached to one bone, and its twigs, instances of template meshes (the leaves and needles with their stems) placed
// on the branches, each moved by one bone too. What the pack's XML plant export holds, read into the renderer's
// frame: y up, metres (the file's z is up; a point (x, y, z) of the file is (x, z, -y) here).
//
// Nothing here moves or simplifies anything: the plant's levels of detail are made from it (PlantLod.h).

#include "air/core/Types.h"
#include "air/renderer/shader/HlslCompat.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace air::renderer
{

inline constexpr u32 kNoBone = ~0u;

struct PlantBone
{
    u32 parent = kNoBone; // a bone before it (kNoBone: a root)
    hlsl::float3 start{}; // the joint it turns about
    hlsl::float3 end{};
};

// A material's texture files (next to the model; empty: none) as the export names them.
struct PlantMaterial
{
    bool twoSided = false;
    std::string color;
    std::string normal;
    std::string opacity;
    std::string roughness; // a channel of an ORM or ORS file (occlusion, roughness, metallic or specular)
    std::string metallic;
    std::string specular;
};

// A mesh placed many times (PlantTwig): a twig's stem and its leaves or needles, in one material.
struct PlantTemplate
{
    std::string name; // names the same template in every model of a species
    u32 material = 0;
    std::vector<hlsl::float3> positions;
    std::vector<hlsl::float3> normals; // area-weighted over the triangles at each vertex (the file has none)
    std::vector<hlsl::float2> uvs;
    std::vector<u32> indices;
};

// A piece of branch, moved by one bone, in one material.
struct PlantBranch
{
    u32 bone = 0;
    u32 material = 0;
    u32 geometryType = 0; // the export's (0: branches)
    std::vector<hlsl::float3> positions;
    std::vector<hlsl::float3> normals; // smooth across the export's shared points, split where its texture is
    std::vector<hlsl::float2> uvs;
    std::vector<u32> indices;
};

// A template placed on a bone: a point p of the template is at position + rotation(scale * p).
struct PlantTwig
{
    u32 templ = 0;
    u32 bone = 0;
    hlsl::float3 position{};
    hlsl::float4 rotation{0.0f, 0.0f, 0.0f, 1.0f}; // a unit quaternion (x, y, z, w)
    float scale = 1.0f;
};

struct PlantModel
{
    std::string name; // the file's stem
    std::vector<PlantMaterial> materials;
    std::vector<PlantTemplate> templates;
    std::vector<PlantBone> bones;
    std::vector<PlantBranch> branches;
    std::vector<PlantTwig> twigs;
    hlsl::float3 boundsMin{}; // of every branch and placed twig
    hlsl::float3 boundsMax{};

    u64 BranchTriangles() const;
    u64 TwigTriangles() const; // every placed twig's
};

// Reads an XML plant export (the text itself, `name` for the model and the messages). nullopt with `error` when it is
// malformed or refers to what it does not hold (a bone, a template, a material).
std::optional<PlantModel> ParsePlantModel(std::string_view xml, std::string_view name, std::string* error = nullptr);
std::optional<PlantModel> LoadPlantModel(const std::filesystem::path& file, std::string* error = nullptr);

// The renderer's texture coordinates of the export's (whose v runs up the image).
inline hlsl::float2 PlantTextureUv(hlsl::float2 uv)
{
    return {uv.x, 1.0f - uv.y};
}

// Where a template's point p lands when placed by `twig`.
hlsl::float3 PlaceTwigPoint(const PlantTwig& twig, hlsl::float3 p);
hlsl::float3 PlaceTwigNormal(const PlantTwig& twig, hlsl::float3 n);

} // namespace air::renderer
