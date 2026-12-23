#include "air/renderer/ForestScatter.h"
#include "air/core/Assert.h"

#include "air/core/Json.h"
#include "air/core/Log.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/SceneFiles.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

#if AIR_WITH_MESHOPTIMIZER
#include "meshoptimizer.h"
#endif

namespace air::renderer
{
namespace
{

using float3 = hlsl::float3;

std::optional<std::string> ReadFile(const std::filesystem::path& file)
{
    std::ifstream in(file, std::ios::binary);
    if (!in)
    {
        return std::nullopt;
    }
    std::ostringstream text;
    text << in.rdbuf();
    return std::move(text).str();
}

// The manifest's name of each class of ground (ForestGround's order).
constexpr const char* kClassNames[kForestGroundClasses] = {"ground",         "lowVegetation", "mediumVegetation",
                                                           "highVegetation", "rock",          "road"};

// Integer hashes (a lowbias32 round) of a place of the grid and a stream.
u32 Mix(u32 x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

u32 PlaceHash(i32 i, i32 j, u32 seed)
{
    return Mix(u32(i) * 0x8da6b343u ^ Mix(u32(j) * 0xd8163841u ^ seed));
}

float Unit(u32 h)
{
    return float(h >> 8) * (1.0f / 16777216.0f); // [0, 1), 24 bits
}

float Smooth(float t)
{
    return t * t * (3.0f - 2.0f * t);
}

// Value noise in [0, 1): the lattice's hashed values, blended by smooth weights.
float ValueNoise(float x, float z, u32 seed)
{
    const float fx = std::floor(x);
    const float fz = std::floor(z);
    const i32 i = i32(fx);
    const i32 j = i32(fz);
    const float u = Smooth(x - fx);
    const float v = Smooth(z - fz);
    const float a = Unit(PlaceHash(i, j, seed));
    const float b = Unit(PlaceHash(i + 1, j, seed));
    const float c = Unit(PlaceHash(i, j + 1, seed));
    const float d = Unit(PlaceHash(i + 1, j + 1, seed));
    return (a + (b - a) * u) + ((c + (d - c) * u) - (a + (b - a) * u)) * v;
}

// Two octaves of it, over patches of `size` metres.
float Patches(float x, float z, float size, u32 seed)
{
    const float s = 1.0f / std::max(size, 0.01f);
    return 0.65f * ValueNoise(x * s, z * s, seed) +
           0.35f * ValueNoise(x * s * 2.03f + 17.1f, z * s * 2.03f, seed ^ 0x5bd1e995u);
}

// Whether the patches keep a prop at (x, z): over `share` of the ground (the noise's level that much of it exceeds,
// about), with a soft edge.
bool InPatch(float noise, float share, float u)
{
    const float level = 0.5f + 0.42f * (0.5f - std::clamp(share, 0.0f, 1.0f));
    const float t = std::clamp((noise - level + 0.06f) / 0.12f, 0.0f, 1.0f);
    return u < Smooth(t);
}

// A merged mesh of one material, in the model's frame.
struct Merged
{
    std::vector<gpu::Vertex> vertices;
    std::vector<u32> indices;
};

// Simplified while that moves it by at most `error` metres (its pieces smaller than that pruned), its vertices those it
// keeps. The simplifier finds the vertices that share a place (seams of texture coordinates or normals) by their
// positions and keeps the seams whole. Without the simplifier, as it is.
void Simplify(Merged& mesh, float error)
{
#if AIR_WITH_MESHOPTIMIZER
    if (error <= 0.0f || mesh.indices.size() < 3 * 64)
    {
        return;
    }
    std::vector<u32> kept(mesh.indices.size());
    float reached = 0.0f;
    kept.resize(meshopt_simplify(kept.data(), mesh.indices.data(), mesh.indices.size(), &mesh.vertices[0].position.x,
                                 mesh.vertices.size(), sizeof(gpu::Vertex), 3, error,
                                 meshopt_SimplifyErrorAbsolute | meshopt_SimplifyPrune, &reached));
    std::vector<u32> remap(mesh.vertices.size(), ~0u);
    std::vector<gpu::Vertex> vertices;
    for (u32& i : kept)
    {
        if (remap[i] == ~0u)
        {
            remap[i] = u32(vertices.size());
            vertices.push_back(mesh.vertices[i]);
        }
        i = remap[i];
    }
    mesh.vertices = std::move(vertices);
    mesh.indices = std::move(kept);
#else
    (void)mesh;
    (void)error;
#endif
}

// The texture sets of all models, each distinct one once (by its texels).
struct TextureSets
{
    std::unordered_map<u64, std::vector<u32>> byHash; // the hash of a set's texels: the scene's sets with it
    u32 Add(SceneDesc& scene, MaterialTextures&& set)
    {
        u64 h = 1469598103934665603ull ^ (u64(set.width) << 32 | set.height);
        auto mixIn = [&](const std::vector<u32>& texels)
        {
            for (size_t i = 0; i < texels.size(); i += 7)
            {
                h = (h ^ texels[i]) * 1099511628211ull;
            }
            h = (h ^ texels.size()) * 1099511628211ull;
        };
        mixIn(set.color);
        mixIn(set.surface);
        std::vector<u32>& same = byHash[h];
        for (const u32 index : same)
        {
            const MaterialTextures& other = scene.textureSets[index];
            if (other.width == set.width && other.height == set.height && other.color == set.color &&
                other.surface == set.surface)
            {
                return index;
            }
        }
        const u32 index = u32(scene.textureSets.size());
        scene.textureSets.push_back(std::move(set));
        same.push_back(index);
        return index;
    }
};

// A model's meshes merged per material in its frame: y up, metres, scaled; resting on the ground with 15% of its height
// below it; simplified within `error` metres. Empty when it has no triangles.
struct MergedModel
{
    std::map<u32, Merged> meshes; // by the file's material
    float height = 0.0f;
    float reach = 0.0f; // the farthest from its axis
    float size = 0.0f;  // its bounds' largest side
    float bound = 0.0f; // its bounding sphere's radius (half its bounds' diagonal)
    u64 trianglesRead = 0;
};

MergedModel MergeModel(const SceneDesc& file, float scale, float error)
{
    MergedModel out;
    float3 lo(1e30f);
    float3 hi(-1e30f);
    for (const Instance& instance : file.instances)
    {
        const Mesh& mesh = file.meshes[instance.mesh];
        const auto& t = instance.transform;
        // The normals' matrix: the inverse transpose of the transform's 3x3, as its cofactors (rows c0 - c2, the
        // inverse transpose times the determinant) times the determinant's sign.
        const float3 r0(t[0][0], t[0][1], t[0][2]);
        const float3 r1(t[1][0], t[1][1], t[1][2]);
        const float3 r2(t[2][0], t[2][1], t[2][2]);
        const float det = dot(r0, cross(r1, r2));
        const float sign = det < 0.0f ? -1.0f : 1.0f;
        const float3 c0 = sign * cross(r1, r2);
        const float3 c1 = sign * cross(r2, r0);
        const float3 c2 = sign * cross(r0, r1);
        Merged& into = out.meshes[instance.material];
        const u32 base = u32(into.vertices.size());
        for (gpu::Vertex v : mesh.vertices)
        {
            const float3 p = v.position;
            v.position = scale * float3(dot(r0, p) + t[0][3], dot(r1, p) + t[1][3], dot(r2, p) + t[2][3]);
            const float3 n(dot(c0, v.normal), dot(c1, v.normal), dot(c2, v.normal));
            const float len = length(n);
            v.normal = len > 1e-20f ? n / len : float3(0.0f, 1.0f, 0.0f);
            lo = min(lo, v.position);
            hi = max(hi, v.position);
            into.vertices.push_back(v);
        }
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3)
        {
            // A mirroring transform turns the triangles' winding: turn it back.
            const u32 a = mesh.indices[i];
            const u32 b = det < 0.0f ? mesh.indices[i + 2] : mesh.indices[i + 1];
            const u32 c = det < 0.0f ? mesh.indices[i + 1] : mesh.indices[i + 2];
            into.indices.insert(into.indices.end(), {base + a, base + b, base + c});
        }
    }
    std::erase_if(out.meshes, [](const auto& entry) { return entry.second.indices.empty(); });
    if (out.meshes.empty() || !(hi.y > lo.y))
    {
        return {};
    }
    out.height = hi.y - lo.y;
    out.size = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
    out.bound = 0.5f * length(hi - lo);
    const float lift = -lo.y - 0.15f * out.height;
    for (auto& [material, mesh] : out.meshes)
    {
        out.trianglesRead += mesh.indices.size() / 3;
        Simplify(mesh, error);
        for (gpu::Vertex& v : mesh.vertices)
        {
            v.position.y += lift;
            out.reach = std::max(out.reach, std::sqrt(v.position.x * v.position.x + v.position.z * v.position.z));
        }
    }
    return out;
}

} // namespace

std::optional<ForestScatter> ReadForestScatter(const ForestPack& pack, std::string* error)
{
    auto fail = [&](std::string message) -> std::optional<ForestScatter>
    {
        if (error)
        {
            *error = std::move(message);
        }
        return std::nullopt;
    };
    std::string folderName = "scatter";
    if (const json::Value* name = pack.config.Find("scatter"); name && name->IsString())
    {
        folderName = name->AsString();
    }
    const std::filesystem::path folder = pack.folder / folderName;
    const std::filesystem::path file = folder / "scatter_manifest.json";
    const std::optional<std::string> text = ReadFile(file);
    if (!text)
    {
        return fail(file.string() + ": no scatter manifest");
    }
    std::string problem;
    const std::optional<json::Value> manifest = json::Parse(*text, &problem);
    if (!manifest || !manifest->IsObject())
    {
        return fail(std::format("{}: {}", file.string(), manifest ? "not an object" : problem));
    }
    ForestScatter scatter;
    std::map<std::pair<std::string, float>, u32> modelOf;
    for (size_t c = 0; c < kForestGroundClasses; ++c)
    {
        const json::Value* entry = manifest->Find(kClassNames[c]);
        if (!entry)
        {
            continue;
        }
        const json::Value* multiplier = entry->Find("densityMultiplier");
        scatter.density[c] =
            multiplier && multiplier->IsNumber() ? std::max(float(multiplier->AsNumber()), 0.0f) : 1.0f;
        const json::Value* variants = entry->Find("variants");
        const json::Value* list = variants ? variants->Find("default") : nullptr;
        if (!list || !list->IsArray())
        {
            continue;
        }
        for (const json::Value& item : list->AsArray())
        {
            const json::Value* path = item.Find("path");
            const json::Value* weight = item.Find("weight");
            if (!path || !path->IsString() || !weight || !weight->IsNumber() || weight->AsNumber() <= 0.0)
            {
                continue;
            }
            const json::Value* scale = item.Find("scale");
            const json::Value* foliage = item.Find("foliage");
            const json::Value* cliff = item.Find("cliff");
            const float s = scale && scale->IsNumber() ? std::max(float(scale->AsNumber()), 0.01f) : 1.0f;
            const auto key = std::make_pair(path->AsString(), s);
            auto [it, added] = modelOf.emplace(key, u32(scatter.models.size()));
            if (added)
            {
                scatter.models.push_back({.file = folder / path->AsString(),
                                          .foliage = foliage && foliage->IsBool() && foliage->AsBool(),
                                          .cliff = cliff && cliff->IsBool() && cliff->AsBool(),
                                          .scale = s});
            }
            scatter.classes[c].push_back({.model = it->second, .weight = float(weight->AsNumber())});
        }
    }
    if (scatter.models.empty())
    {
        return fail(file.string() + ": no models");
    }
    return scatter;
}

float ForestScatterRadius(float size, float pixels, float pixelAngle, float limit)
{
    return std::clamp(size / std::max(pixels * pixelAngle, 1e-6f), std::min(12.0f, limit), limit);
}

ForestScatterPlacer::ForestScatterPlacer(const ForestMaps& maps, const ForestScatter& scatter,
                                         std::vector<ForestScatterExtent> extents,
                                         std::function<float(float, float)> height,
                                         const ForestScatterSettings& settings)
    : mSettings(settings), mModels(scatter.models), mExtents(std::move(extents)), mHeight(std::move(height)),
      mDensity(scatter.density)
{
    AIR_CHECK(mExtents.size() == mModels.size(), "scatter placement: {} extents for {} models", mExtents.size(),
              mModels.size());
    mSettings.cell = std::max(settings.cell, 0.05f);
    mMaps.size = maps.size;
    mMaps.terrainSize = maps.terrainSize;
    mMaps.ground = maps.ground;
    for (size_t c = 0; c < kForestGroundClasses; ++c)
    {
        float sum = 0.0f;
        for (const ForestScatterChoice& choice : scatter.classes[c])
        {
            sum += choice.weight;
            mChoices[c].push_back({choice.model, sum});
        }
    }
}

void ForestScatterPlacer::Place(i32 x0, i32 z0, i32 x1, i32 z1, std::span<const ForestScatterTargets> targets,
                                std::vector<ForestPlant>& props) const
{
    if (mMaps.size == 0)
    {
        return;
    }
    // The picks of a model that give one of the targets on any ground, in steps of 1 / kPicks (and a step around them:
    // rounding): most places are none of a layer's, and end before the ground's map is read for them.
    constexpr u32 kPicks = 4096;
    std::array<u8, kPicks> wanted{};
    for (size_t c = 0; c < kForestGroundClasses; ++c)
    {
        float from = 0.0f;
        for (const Choice& choice : mChoices[c])
        {
            if (choice.upTo > from && targets[choice.model][c] != kNoScatterTarget)
            {
                const float steps = float(kPicks) / mChoices[c].back().upTo;
                const u32 first = u32(std::max(from * steps - 1.0f, 0.0f));
                const u32 last = std::min(u32(choice.upTo * steps + 1.0f), kPicks - 1);
                std::fill(wanted.begin() + first, wanted.begin() + last + 1, u8(1));
            }
            from = choice.upTo;
        }
    }
    const float cell = mSettings.cell;
    const float half = 0.5f * mMaps.terrainSize;
    for (i32 j = z0; j < z1; ++j)
    {
        for (i32 i = x0; i < x1; ++i)
        {
            // The place's random numbers, a hash each.
            u32 h[8];
            h[0] = PlaceHash(i, j, mSettings.seed);
            if (Unit(h[0]) >= std::min(mSettings.spawn, 1.0f))
            {
                continue;
            }
            for (size_t k = 1; k < std::size(h); ++k)
            {
                h[k] = Mix(h[k - 1] ^ (0x68e31da4u * u32(k)));
            }
            if (wanted[std::min(u32(Unit(h[4]) * float(kPicks)), kPicks - 1)] == 0)
            {
                continue;
            }
            const float x = (float(i) + Unit(h[1])) * cell;
            const float z = (float(j) + Unit(h[2])) * cell;
            if (x < -half || x >= half || z < -half || z >= half)
            {
                continue;
            }
            const size_t c = mMaps.ground[mMaps.Texel(x, z)];
            const std::vector<Choice>& choices = mChoices[c];
            // The class's density factor thins its places (at most one prop a place).
            if (choices.empty() || Unit(h[3]) >= std::min(mDensity[c], 1.0f))
            {
                continue;
            }
            const float pick = Unit(h[4]) * choices.back().upTo;
            const auto choice = std::upper_bound(choices.begin(), choices.end() - 1, pick,
                                                 [](float p, const Choice& o) { return p < o.upTo; });
            const u32 target = targets[choice->model][c];
            if (target == kNoScatterTarget)
            {
                continue;
            }
            const ForestScatterModel& model = mModels[choice->model];
            const ForestScatterExtent& extent = mExtents[choice->model];
            const float noise = model.foliage ? Patches(x, z, mSettings.foliagePatch, mSettings.seed ^ 0x2c1b3c6du)
                                              : Patches(x, z, mSettings.propPatch, mSettings.seed ^ 0x297a2d39u);
            if (!InPatch(noise, mSettings.patchShare, Unit(h[6])))
            {
                continue;
            }
            // The ground: its normal over 2 m, its slope as 1 - n.y.
            const float centre = mHeight(x, z);
            const float west = mHeight(x - 1.0f, z);
            const float east = mHeight(x + 1.0f, z);
            const float north = mHeight(x, z - 1.0f);
            const float south = mHeight(x, z + 1.0f);
            const float3 n = normalize(float3(west - east, 2.0f, north - south));
            const float slope = 1.0f - n.y;
            if (model.cliff)
            {
                // A cliff's boulder on steep ground alone, sunk into the face.
                if (slope < mSettings.cliffSlope)
                {
                    continue;
                }
                const float3 at = float3(x, centre, z) - n * (mSettings.cliffBite * extent.bound);
                props.push_back({.x = at.x, .y = at.y, .z = at.z, .model = target});
                continue;
            }
            if (slope > mSettings.maxSlope ||
                Unit(h[7]) >= 1.0f + (0.15f - 1.0f) * std::clamp(slope * 2.2f, 0.0f, 1.0f))
            {
                continue;
            }
            // On the lowest of the ground there and around it, sunk with its footprint.
            const float seat = std::min(centre, 0.25f * (west + east + north + south));
            const float bite = std::min(0.03f + 0.03f * extent.reach, std::min(0.35f, 0.16f * extent.bound));
            props.push_back({.x = x, .y = seat - bite, .z = z, .model = target});
        }
    }
}

float ForestScatterPlacer::Expected(i32 x0, i32 z0, i32 x1, i32 z1, std::span<const ForestScatterTargets> targets) const
{
    if (mMaps.size == 0)
    {
        return 0.0f;
    }
    // Per class of ground the chance that a place holds one of them; the ground at 8 x 8 points of the square.
    std::array<float, kForestGroundClasses> chances{};
    for (size_t c = 0; c < kForestGroundClasses; ++c)
    {
        float weight = 0.0f;
        float before = 0.0f;
        for (const Choice& choice : mChoices[c])
        {
            weight += targets[choice.model][c] != kNoScatterTarget ? choice.upTo - before : 0.0f;
            before = choice.upTo;
        }
        chances[c] = before > 0.0f ? weight / before * std::min(mDensity[c], 1.0f) : 0.0f;
    }
    constexpr u32 kPoints = 8;
    const float half = 0.5f * mMaps.terrainSize;
    float chance = 0.0f;
    for (u32 i = 0; i < kPoints * kPoints; ++i)
    {
        const u32 column = i % kPoints;
        const u32 row = i / kPoints;
        const float u = (float(column) + 0.5f) / float(kPoints);
        const float v = (float(row) + 0.5f) / float(kPoints);
        const float x = (float(x0) + float(x1 - x0) * u) * mSettings.cell;
        const float z = (float(z0) + float(z1 - z0) * v) * mSettings.cell;
        const bool inside = x >= -half && x < half && z >= -half && z < half;
        chance += inside ? chances[mMaps.ground[mMaps.Texel(x, z)]] / float(kPoints * kPoints) : 0.0f;
    }
    return float(x1 - x0) * float(z1 - z0) * chance * std::min(mSettings.spawn, 1.0f) * mSettings.patchShare;
}

void AddForestScatterLayers(Forest& forest, const std::shared_ptr<const ForestScatterPlacer>& placer,
                            const ForestScatterModels& made, const ForestScatterReach& reach)
{
    // Per scatter model and class of ground that lists it the radius of a prop of it there; the forest's models of
    // them, one per radius.
    struct Kind
    {
        size_t model = 0;
        size_t ground = 0;
        float radius = 0.0f;
        u32 target = 0;
    };
    std::vector<Kind> kinds;
    float furthest = 0.0f;
    for (size_t m = 0; m < made.forestModel.size(); ++m)
    {
        const size_t first = kinds.size();
        for (size_t c = 0; c < kForestGroundClasses; ++c)
        {
            const float radius = made.extents[m].radius * reach.classes[c] * reach.scale;
            if (made.forestModel[m] == kNoScatterTarget || !placer->Lists(c, u32(m)) || !(radius > 0.0f))
            {
                continue;
            }
            const auto same = std::find_if(kinds.begin() + i64(first), kinds.end(),
                                           [&](const Kind& k) { return k.radius == radius; });
            u32 target = same != kinds.end() ? same->target : u32(forest.models.size());
            if (same == kinds.end())
            {
                ForestModel& model = forest.models.emplace_back(ForestModel(forest.models[made.forestModel[m]]));
                model.radius = radius;
            }
            kinds.push_back({m, c, radius, target});
            furthest = std::max(furthest, radius);
        }
    }
    // A layer for the radii of each factor of two: the cells that reach far need not make the small things between.
    constexpr u32 kLayers = 6;
    const float half = 0.5f * placer->TerrainSize();
    const float cell = placer->Settings().cell;
    const i32 corner = i32(std::floor(-half / cell));
    for (u32 l = 0; l < kLayers; ++l)
    {
        const float to = furthest * std::exp2(-float(l));
        const float from = l + 1 < kLayers ? 0.5f * to : 0.0f;
        const auto targets = std::make_shared<std::vector<ForestScatterTargets>>(made.forestModel.size());
        for (ForestScatterTargets& t : *targets)
        {
            t.fill(kNoScatterTarget);
        }
        ForestLayer layer;
        for (const Kind& kind : kinds)
        {
            if (kind.radius > from && kind.radius <= to)
            {
                (*targets)[kind.model][kind.ground] = kind.target;
                layer.models.push_back(kind.target);
            }
        }
        if (layer.models.empty())
        {
            continue;
        }
        std::sort(layer.models.begin(), layer.models.end());
        layer.models.erase(std::unique(layer.models.begin(), layer.models.end()), layer.models.end());
        const i32 places = std::max(i32(std::ceil(std::clamp(0.25f * to, 16.0f, 128.0f) / cell)), 1);
        layer.x = float(corner) * cell;
        layer.z = layer.x;
        layer.cellSize = float(places) * cell;
        layer.side = std::max(u32(std::ceil((half - layer.x) / layer.cellSize)), 1u);
        layer.cellPlants.resize(size_t(layer.side) * layer.side);
        TaskSystem::Current().ParallelFor(layer.side,
                                          [&](u32 z)
                                          {
                                              for (u32 x = 0; x < layer.side; ++x)
                                              {
                                                  const i32 x0 = corner + i32(x) * places;
                                                  const i32 z0 = corner + i32(z) * places;
                                                  layer.cellPlants[size_t(z) * layer.side + x] =
                                                      placer->Expected(x0, z0, x0 + places, z0 + places, *targets);
                                              }
                                          });
        layer.place = [placer, targets, corner, places](u32 x, u32 z, std::vector<ForestPlant>& props)
        {
            const i32 x0 = corner + i32(x) * places;
            const i32 z0 = corner + i32(z) * places;
            placer->Place(x0, z0, x0 + places, z0 + places, *targets, props);
        };
        forest.layers.push_back(std::move(layer));
    }
}

ForestScatterModels AddForestScatterModels(SceneDesc& scene, Forest& forest, const ForestScatter& scatter,
                                           const ForestScatterDrawing& drawing)
{
    const size_t count = scatter.models.size();
    ForestScatterModels out;
    out.forestModel.assign(count, ~0u);
    out.extents.assign(count, {});
    // Every file at once, each into a scene of its own, its meshes merged and simplified.
    std::vector<SceneDesc> files(count);
    std::vector<MergedModel> made(count);
    std::vector<std::string> problems(count);
    TaskSystem::Current().ParallelFor(u32(count),
                                      [&](u32 m)
                                      {
                                          ImportOptions options;
                                          options.maxTextureSize = drawing.maxTextureSize;
                                          if (!ImportModel(files[m], scatter.models[m].file, options, &problems[m]))
                                          {
                                              return;
                                          }
                                          made[m] = MergeModel(files[m], scatter.models[m].scale, drawing.error);
                                          if (made[m].meshes.empty())
                                          {
                                              problems[m] = scatter.models[m].file.string() + ": no triangles";
                                          }
                                      });
    TextureSets sets;
    for (size_t m = 0; m < count; ++m)
    {
        if (made[m].meshes.empty())
        {
            AIR_LOG(Warning, "Forest", "scatter: {}", problems[m]);
            continue;
        }
        SceneDesc& file = files[m];
        MergedModel& merged = made[m];
        out.trianglesRead += merged.trianglesRead;
        // Its materials (their textures shared with the models' before where they are the same), its meshes and parts.
        const std::string name = scatter.models[m].file.stem().string();
        ForestModel& model = forest.models.emplace_back();
        model.name = name;
        model.firstLevel = u32(forest.levels.size());
        model.levelCount = 2;
        model.height = merged.height;
        model.reach = merged.reach;
        model.firstBone = u32(forest.bones.size());
        model.boneCount = 0;
        model.radius = ForestScatterRadius(merged.size, drawing.pixels, drawing.pixelAngle, drawing.limit);
        const u32 firstPart = u32(forest.parts.size());
        for (auto& [material, mesh] : merged.meshes)
        {
            Material look = file.materials[material];
            if (look.textures != kNoTextures)
            {
                look.textures = sets.Add(scene, std::move(file.textureSets[look.textures]));
            }
            if (look.IsFoliage())
            {
                look.foliage = true;
                look.specular = drawing.leaves.specular;
                look.translucency = drawing.leaves.translucency;
            }
            look.name = std::format("{}.{}", name, look.name);
            const u32 sceneMaterial = u32(scene.materials.size());
            scene.materials.push_back(std::move(look));
            const u32 sceneMesh = u32(scene.meshes.size());
            out.triangles += mesh.indices.size() / 3;
            scene.meshes.push_back({.name = std::format("{}.{}", name, sceneMaterial),
                                    .vertices = std::move(mesh.vertices),
                                    .indices = std::move(mesh.indices)});
            forest.parts.push_back({.mesh = sceneMesh, .material = sceneMaterial});
        }
        // Two levels of the same parts: the first, a plant's full detail (a partition of its own a plant), never drawn;
        // the second from any distance, into its cell's partition.
        const u32 partCount = u32(forest.parts.size()) - firstPart;
        forest.levels.push_back({.firstPart = firstPart, .partCount = partCount, .distance = 0.0f});
        forest.levels.push_back({.firstPart = firstPart, .partCount = partCount, .distance = 0.0f});
        out.forestModel[m] = u32(forest.models.size() - 1);
        out.extents[m] = {.radius = model.radius, .reach = merged.reach, .bound = merged.bound};
        files[m] = {};
    }
    return out;
}

} // namespace air::renderer
