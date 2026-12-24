// Laubwerk's Landscape (pbrt-v4's scene collection as glTF, `fetch-scenes landscape`, CC BY 4.0): a meadow between
// woods, a stone path, a pond, and a brook that widens into a lake and leaves it again. Its 177 trees, its shrubs,
// nettles and cattails are clustered meshes. Its meadow is the raster grass (MakeLandscapeMeadow): the file plants one
// of 27479 modelled patches of a metre or so, which hold most of its 4.1 billion triangles and stand still.
// Its brook, level water over bare earth in the file, runs (docs/architecture.md §8.43) over gravel and round stones.

#include "LandscapeScene.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/River.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/Water.h"
#include "air/renderer/detail/SceneBuilders.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <format>
#include <iterator>
#include <numbers>
#include <set>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;
namespace
{

using hlsl::float2;
using hlsl::float3;
using Triangles = ImportedClusters::Triangles;

constexpr float kPi = std::numbers::pi_v<float>;

float SmoothStep(float low, float high, float x)
{
    const float t = std::clamp((x - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

bool IsMeadowPatch(const ClusterInstance& in)
{
    return in.name.starts_with("meadow_") || in.name.starts_with("Short_mowed");
}

// After the file's patches, measured leaf by leaf: how much of each lies on a square metre, how large its leaves,
// grains and flowers are, in the mean colours of their textures. A fresh sward whose blades lie over one another, oat
// grasses gone to seed, clouds of bedstraw, bunches of dry leaves and small grey-green ones, vetches, daisies,
// plantains, in patches of a few metres.
void MakeLandscapeMeadow(SceneDesc& scene)
{
    GroundCover& cover = scene.groundCover;
    cover.density = 1500.0f;
    cover.height = 0.19f;
    cover.width = 0.006f;
    cover.tussock = 0.6f;
    cover.arch = 1.4f;
    cover.gaps = 0.3f;
    cover.variety = 0.8f;
    cover.fresh = {0.074f, 0.096f, 0.0125f};
    cover.groundTint = 0.0f; // its ground is bare earth
    cover.dry = {0.19f, 0.155f, 0.056f};
    cover.dryness = 0.03f;
    cover.gloss = 0.0f; // the file's leaves are matt
    using Form = GroundPlantForm;
    const auto plant = [&](Form form, float density, float height, float patch, float share, float3 color)
    {
        cover.plants.push_back({.form = form,
                                .density = density,
                                .height = height,
                                .patchSize = patch,
                                .patchShare = share,
                                .color = color});
    };
    plant(Form::Panicle, 17.0f, 0.62f, 2.0f, 0.4f, {0.3f, 0.25f, 0.08f});
    plant(Form::Spray, 1.6f, 1.05f, 8.0f, 0.36f, {0.135f, 0.137f, 0.036f});
    plant(Form::Spike, 5.0f, 0.75f, 4.0f, 0.4f, {0.12f, 0.11f, 0.045f});
    plant(Form::Tuft, 5.0f, 0.28f, 2.0f, 0.35f, {0.25f, 0.21f, 0.085f});
    plant(Form::Tuft, 8.0f, 0.12f, 2.0f, 0.4f, {0.09f, 0.15f, 0.13f});
    plant(Form::Sage, 5.0f, 0.28f, 2.0f, 0.35f, {0.155f, 0.08f, 0.2f});
    plant(Form::Daisy, 4.0f, 0.4f, 4.0f, 0.4f, {0.45f, 0.47f, 0.45f});
    plant(Form::Herb, 5.0f, 0.14f, 2.0f, 0.5f, {0.028f, 0.058f, 0.015f});
}

// Where the brook runs, over x and z: from the ground's eastern edge through the lake to its western one.
constexpr float2 kBrookLow = {-48.0f, 12.5f};
constexpr float2 kBrookHigh = {49.6f, 43.0f};
constexpr float kBrookCell = 0.125f;
constexpr float kGravelCell = 0.5f * kBrookCell;

// The lake stands where the file has it; the brook brings what its bed carries without leaving it.
RiverFlow SolveBrook(RiverGrid bed)
{
    RiverDesc brook;
    brook.bed = std::move(bed);
    brook.level = -0.775f; // where it comes to rest
    brook.seconds = 100.0f;
    brook.sources = {{.position = {48.3f, 35.7f}, .radius = 0.7f, .discharge = 0.09f}};
    brook.outlets = {{.position = {-46.8f, 27.7f}, .radius = 0.6f, .level = -0.93f}};
    return SolveRiver(brook);
}

// The water within half a metre of a place.
struct WaterNear
{
    float wet = 0.0f;   // the share of the cells that have some
    float level = 0.0f; // its mean surface
    float speed = 0.0f; // its fastest, m/s
};

WaterNear LookForWater(const RiverFlow& flow, float x, float z)
{
    const RiverGrid& grid = flow.level;
    const int reach = int(std::ceil(0.5f / grid.cell));
    const int i = int(std::lround((x - grid.origin.x) / grid.cell));
    const int k = int(std::lround((z - grid.origin.y) / grid.cell));
    WaterNear found;
    float cells = 0.0f;
    for (int cz = std::max(k - reach, 0); cz <= std::min(k + reach, int(grid.height) - 1); ++cz)
    {
        for (int cx = std::max(i - reach, 0); cx <= std::min(i + reach, int(grid.width) - 1); ++cx)
        {
            const size_t c = grid.Index(u32(cx), u32(cz));
            cells += 1.0f;
            if (flow.depth[c] > 0.0f)
            {
                found.wet += 1.0f;
                found.level += grid.values[c];
                found.speed = std::max(found.speed, hlsl::length(flow.velocity[c]));
            }
        }
    }
    found.level /= std::max(found.wet, 1.0f);
    found.wet /= std::max(cells, 1.0f);
    return found;
}

// Lowers the heights that stand more than `slope` over those about them.
void LayAtSlope(const RiverGrid& grid, std::vector<float>& heights, float slope)
{
    const float rise = slope * grid.cell;
    for (int sweep = 0; sweep < 4; ++sweep)
    {
        const bool back = (sweep & 1) != 0;
        for (u32 j = 0; j < grid.height; ++j)
        {
            const u32 z = back ? grid.height - 1 - j : j;
            for (u32 i = 0; i < 2 * grid.width; ++i) // along the row and back
            {
                const bool turned = i >= grid.width;
                const u32 x = turned ? 2 * grid.width - 1 - i : i;
                float& h = heights[grid.Index(x, z)];
                const auto from = [&](int ox, int oz, float far)
                {
                    const i64 nx = i64(x) + ox;
                    const i64 nz = i64(z) + oz;
                    if (nx >= 0 && nz >= 0 && nx < i64(grid.width) && nz < i64(grid.height))
                    {
                        h = std::min(h, heights[grid.Index(u32(nx), u32(nz))] + far * rise);
                    }
                };
                const int dz = back ? 1 : -1;
                from(turned ? 1 : -1, 0, 1.0f);
                from(0, dz, 1.0f);
                from(-1, dz, std::numbers::sqrt2_v<float>);
                from(1, dz, std::numbers::sqrt2_v<float>);
            }
        }
    }
}

// The gravel it runs over, from where it has left the lake: it fills the bottom of its cut a hand's breadth or two, in
// bars and hollows, and lies up its sides to the water's edge, no steeper than loose stones lie; above, they are earth.
// `bed`, the ground, takes its height. Returns how far above the ground its top lies.
std::vector<float> AddBrookGravel(SceneDesc& scene, const RiverFlow& flow, RiverGrid& bed)
{
    constexpr float kUnder = -0.03f;
    constexpr float kFrom = 26.5f;
    std::vector<float> top(bed.values.size());
    for (u32 z = 0; z < bed.height; ++z)
    {
        for (u32 x = 0; x < bed.width; ++x)
        {
            const size_t c = bed.Index(x, z);
            const float px = bed.origin.x + float(x) * bed.cell;
            const float pz = bed.origin.y + float(z) * bed.cell;
            const float ground = bed.values[c];
            top[c] = ground + kUnder;
            if (px < kFrom || ground >= kRiverWall)
            {
                continue;
            }
            const WaterNear water = LookForWater(flow, px, pz);
            const float uneven = std::sin(2.9f * px + 1.3f * pz) * std::sin(4.1f * pz - 1.7f * px) +
                                 0.5f * std::sin(7.3f * px + 2.0f) * std::sin(8.9f * pz + 0.7f * px);
            const float bars = 0.5f + 0.5f * std::sin(1.15f * px + 0.5f * pz + 0.8f) * std::sin(0.37f * px - 0.9f * pz);
            const float bank = SmoothStep(-0.02f, 0.1f, ground - water.level + 0.03f * uneven);
            const float runs =
                water.wet * SmoothStep(0.02f, 0.08f, water.speed) * (1.0f - bank) * SmoothStep(kFrom, kFrom + 2.5f, px);
            const float thick = 0.06f + 0.1f * bars + 0.012f * uneven;
            top[c] += (thick - kUnder) * SmoothStep(0.05f, 0.4f, runs + 0.05f * uneven);
        }
    }
    LayAtSlope(bed, top, 0.65f);
    std::vector<float> over(top.size());
    for (size_t c = 0; c < top.size(); ++c)
    {
        over[c] = top[c] - bed.values[c];
        bed.values[c] = std::max(bed.values[c], top[c]);
    }
    Mesh mesh;
    mesh.name = "BrookGravel";
    std::vector<u32> vertexOf(top.size(), ~0u);
    const auto vertex = [&](size_t c, u32 x, u32 z)
    {
        if (vertexOf[c] == ~0u)
        {
            vertexOf[c] = u32(mesh.vertices.size());
            const float3 at(bed.origin.x + float(x) * bed.cell, top[c], bed.origin.y + float(z) * bed.cell);
            const float3 normal = hlsl::normalize(
                float3(top[c - 1] - top[c + 1], 2.0f * bed.cell, top[c - bed.width] - top[c + bed.width]));
            mesh.vertices.push_back({at, at.x, normal, at.z});
        }
        return vertexOf[c];
    };
    for (u32 z = 1; z + 2 < bed.height; ++z)
    {
        for (u32 x = 1; x + 2 < bed.width; ++x)
        {
            const size_t c = bed.Index(x, z);
            // Not where all of it lies under the ground, nor beside the ground's end.
            const float highest = std::max({over[c], over[c + 1], over[c + bed.width], over[c + bed.width + 1]});
            float ground = 0.0f;
            for (int j = -1; j <= 2; ++j)
            {
                for (int i = -1; i <= 2; ++i)
                {
                    ground = std::max(ground, bed.values[size_t(i64(c) + j * i64(bed.width) + i)]);
                }
            }
            if (highest > 0.0f && ground < 100.0f)
            {
                const u32 corners[4] = {vertex(c, x, z), vertex(c + bed.width, x, z + 1), vertex(c + 1, x + 1, z),
                                        vertex(c + bed.width + 1, x + 1, z + 1)};
                mesh.indices.insert(mesh.indices.end(),
                                    {corners[0], corners[1], corners[2], corners[2], corners[1], corners[3]});
            }
        }
    }
    scene.textureSets.push_back(MakeGravelTextures(1024)); // two metres of it
    const u32 gravel = AddMaterial(scene, {.name = "Gravel",
                                           .baseColor = {0.62f, 0.6f, 0.56f},
                                           .roughness = 1.0f,
                                           .textures = u32(scene.textureSets.size() - 1),
                                           .uvScale = 0.5f});
    AddInstance(scene, mesh.name, AddMesh(scene, mesh), gravel);
    return over;
}

// A stone that water has rounded, a metre long: an ellipsoid worn down to a few broad faces. Each side of a cube has
// its own part of the surface, `steps` quads a side, with texture coordinates in metres.
Mesh MakeStone(std::string name, u32 seed, u32 steps)
{
    Random random(seed);
    const float high = random.Range(0.26f, 0.38f);
    const float3 axes(0.5f, high, random.Range(0.34f, 0.47f));
    struct Face
    {
        float3 normal;
        float distance;
    };
    std::array<Face, 9> faces;
    for (Face& f : faces)
    {
        const float y = random.Range(-1.0f, 1.0f);
        const float turn = random.Range(0.0f, 2.0f * kPi);
        const float across = std::sqrt(1.0f - y * y);
        f.normal = float3(across * std::cos(turn), y, across * std::sin(turn));
        f.distance = hlsl::length(f.normal * axes) * random.Range(0.7f, 0.95f); // of the ellipsoid's there
    }
    std::array<Face, 7> bumps; // waves over the directions
    for (Face& b : bumps)
    {
        const float x = random.Range(-1.0f, 1.0f);
        const float y = random.Range(-1.0f, 1.0f);
        b.normal = float3(x, y, random.Range(-1.0f, 1.0f)) * 7.0f;
        b.distance = random.Range(0.0f, 2.0f * kPi);
    }
    const auto surface = [&](float3 way)
    {
        const float3 d = hlsl::normalize(way);
        float r = 1.0f / hlsl::length(d / axes);
        for (const Face& f : faces)
        {
            const float c = hlsl::dot(d, f.normal);
            if (c > 0.05f)
            {
                // The smaller of the two, rounded where they meet.
                constexpr float kWorn = 0.16f;
                const float other = f.distance / c;
                const float h = std::max(kWorn - std::abs(r - other), 0.0f) / kWorn;
                r = std::min(r, other) - 0.25f * kWorn * h * h;
            }
        }
        float bump = 0.0f;
        for (const Face& b : bumps)
        {
            bump += std::cos(hlsl::dot(d, b.normal) + b.distance);
        }
        return d * (r * (1.0f + 0.011f * bump));
    };
    Mesh mesh;
    mesh.name = std::move(name);
    constexpr float3 kX(1.0f, 0.0f, 0.0f);
    constexpr float3 kY(0.0f, 1.0f, 0.0f);
    constexpr float3 kZ(0.0f, 0.0f, 1.0f);
    struct Side
    {
        float3 along, up;
    };
    const Side sides[] = {{kY, kZ}, {kZ, kY}, {kZ, kX}, {kX, kZ}, {kX, kY}, {kY, kX}};
    for (const Side& side : sides)
    {
        const float3 out = hlsl::cross(side.along, side.up);
        const auto at = [&](float a, float b)
        { return surface(out + side.along * std::tan(a) + side.up * std::tan(b)); };
        const u32 first = u32(mesh.vertices.size());
        for (u32 j = 0; j <= steps; ++j)
        {
            for (u32 i = 0; i <= steps; ++i)
            {
                const float a = (float(i) / float(steps) - 0.5f) * 0.5f * kPi;
                const float b = (float(j) / float(steps) - 0.5f) * 0.5f * kPi;
                constexpr float kNear = 0.02f;
                const float3 p = at(a, b);
                const float3 n = hlsl::normalize(
                    hlsl::cross(at(a + kNear, b) - at(a - kNear, b), at(a, b + kNear) - at(a, b - kNear)));
                mesh.vertices.push_back({p, hlsl::dot(p, side.along), n, hlsl::dot(p, side.up)});
            }
        }
        for (u32 j = 0; j < steps; ++j)
        {
            for (u32 i = 0; i < steps; ++i)
            {
                const u32 v = first + j * (steps + 1) + i;
                mesh.indices.insert(mesh.indices.end(), {v, v + 1, v + steps + 1, v + 1, v + steps + 2, v + steps + 1});
            }
        }
    }
    return mesh;
}

// How steep the ground lies at cell x, z, metres per metre, over a hand's breadth or two.
float SlopeAt(const RiverGrid& bed, u32 x, u32 z)
{
    constexpr u32 kReach = 2;
    const u32 x0 = x > kReach ? x - kReach : 0;
    const u32 x1 = std::min(x + kReach, bed.width - 1);
    const u32 z0 = z > kReach ? z - kReach : 0;
    const u32 z1 = std::min(z + kReach, bed.height - 1);
    const float dx = (bed.values[bed.Index(x1, z)] - bed.values[bed.Index(x0, z)]) / (float(x1 - x0) * bed.cell);
    const float dz = (bed.values[bed.Index(x, z1)] - bed.values[bed.Index(x, z0)]) / (float(z1 - z0) * bed.cell);
    return std::sqrt(dx * dx + dz * dz);
}

// Pebbles strewn over the gravel and past its rim on the banks' earth, ever fewer, so that it does not end in a line:
// one mesh. `over`: how far above the ground the gravel's top lies; `look`: their material, whose texture each meets
// at a place of its own, and so in a tone of its own.
void AddBrookPebbles(SceneDesc& scene, const RiverGrid& bed, const std::vector<float>& over, u32 look)
{
    // How far each cell lies from the gravel, metres: along the rows and columns and across the corners.
    std::vector<float> away(over.size());
    std::ranges::transform(over, away.begin(), [](float o) { return o > 0.0f ? 0.0f : 1e6f; });
    const float straight = bed.cell;
    const float across = std::numbers::sqrt2_v<float> * bed.cell;
    const size_t w = bed.width;
    for (u32 z = 1; z + 1 < bed.height; ++z)
    {
        for (u32 x = 1; x + 1 < bed.width; ++x)
        {
            const size_t c = bed.Index(x, z);
            away[c] = std::min({away[c], away[c - 1] + straight, away[c - w] + straight, away[c - w - 1] + across,
                                away[c - w + 1] + across});
        }
    }
    for (u32 z = bed.height - 2; z > 0; --z)
    {
        for (u32 x = bed.width - 2; x > 0; --x)
        {
            const size_t c = bed.Index(x, z);
            away[c] = std::min({away[c], away[c + 1] + straight, away[c + w] + straight, away[c + w + 1] + across,
                                away[c + w - 1] + across});
        }
    }
    std::array<Mesh, 24> shapes; // the second half plainer, for the small ones
    for (u32 i = 0; i < u32(shapes.size()); ++i)
    {
        shapes[i] = MakeStone("", 9101u + i, i < 12 ? 3 : 2);
    }
    Mesh mesh;
    mesh.name = "BrookPebbles";
    Random random(20261224u);
    constexpr float kEachSquareMetre = 420.0f;
    const u32 darts = u32(kEachSquareMetre * bed.cell * bed.cell * float(over.size()));
    for (u32 dart = 0; dart < darts; ++dart)
    {
        const float x = random.Range(0.0f, float(bed.width - 1));
        const float z = random.Range(0.0f, float(bed.height - 1));
        const float chance = random.Next();
        const float pick = random.Next();
        const u32 kind = random.NextU32();
        const u32 i = u32(x);
        const u32 k = u32(z);
        const size_t c = bed.Index(i, k);
        if (i < 2 || k < 2 || i + 3 > bed.width || k + 3 > bed.height || away[c] > 1.0f)
        {
            continue;
        }
        const float wanted = away[c] > 0.0f ? 0.75f * std::exp(-away[c] / 0.2f) : 0.12f;
        const float slope = SlopeAt(bed, i, k);
        // (None where there is no ground: up on the walls, a million kilometres high, a few unseen ones stretched the
        // mesh's acceleration structure so far that every ray near the brook took ten times as long.)
        if (chance > wanted || slope > 1.1f || bed.values[c] >= kRiverWall)
        {
            continue;
        }
        // From 1.4 to 7 cm, the number of those above a size falling as this power of it.
        constexpr float kFalls = 1.4f;
        const float size = 0.014f * std::pow(1.0f - pick * (1.0f - std::pow(0.2f, kFalls)), -1.0f / kFalls);
        const float turn = random.Range(0.0f, 2.0f * kPi);
        const float tones = random.Range(0.0f, 4.0f);
        const Mesh& shape = shapes[kind % 12 + (size > 0.03f ? 0 : 12)];
        const float3 at(bed.origin.x + x * bed.cell, bed.values[c] + (0.04f - 0.3f * slope) * size,
                        bed.origin.y + z * bed.cell);
        const float co = std::cos(turn);
        const float si = std::sin(turn);
        const auto turned = [&](float3 v) { return float3(co * v.x + si * v.z, v.y, co * v.z - si * v.x); };
        const u32 first = u32(mesh.vertices.size());
        for (const gpu::Vertex& v : shape.vertices)
        {
            mesh.vertices.push_back(
                {at + turned(v.position) * size, v.u * size + tones, turned(v.normal), v.v * size + 0.37f * tones});
        }
        std::ranges::transform(shape.indices, std::back_inserter(mesh.indices),
                               [&](u32 index) { return first + index; });
    }
    if (!mesh.indices.empty())
    {
        AddInstance(scene, mesh.name, AddMesh(scene, mesh), look);
    }
}

// Stones along it where it runs: many small ones in its bed, a few that stand out of the water, larger ones at its
// edges, each a third sunk into what it lies on. The larger ones' triangles join `ground`: the water runs round them.
// `textures`: MakeStoneTextures'.
void AddBrookStones(SceneDesc& scene, const RiverFlow& flow, const RiverGrid& bed, u32 textures, Triangles& ground)
{
    // Those the water reaches are wet: darker, with a sheen.
    const float3 tints[] = {{1.2f, 1.17f, 1.1f}, {0.95f, 0.95f, 0.93f}, {1.05f, 0.93f, 0.8f}, {0.55f, 0.56f, 0.6f}};
    constexpr u32 kTints = u32(std::size(tints));
    const u32 firstLook = u32(scene.materials.size());
    for (u32 i = 0; i < 2 * kTints; ++i)
    {
        const bool wet = i >= kTints;
        AddMaterial(scene, {.name = std::format("BrookStone{}", i),
                            .baseColor = tints[i % kTints] * (wet ? 0.6f : 1.0f),
                            .roughness = wet ? 0.45f : 1.0f,
                            .textures = textures});
    }
    std::array<u32, 8> shapes;
    for (u32 i = 0; i < u32(shapes.size()); ++i)
    {
        shapes[i] = AddMesh(scene, MakeStone(std::format("BrookStone{}", i), 9001u + i, 14));
    }
    struct Stone
    {
        float x, z, size;
    };
    std::vector<Stone> placed;
    Random random(20261223u);
    for (u32 dart = 0; dart < 90000; ++dart)
    {
        const float x = random.Range(kBrookLow.x, kBrookHigh.x);
        const float z = random.Range(kBrookLow.y, kBrookHigh.y);
        const float pick = random.Next();
        const float chance = random.Next();
        const float turn = random.Range(0.0f, 2.0f * kPi);
        const u32 kind = random.NextU32();
        const WaterNear water = LookForWater(flow, x, z);
        const u32 i = u32(std::clamp((x - bed.origin.x) / bed.cell + 0.5f, 0.0f, float(bed.width - 1)));
        const u32 k = u32(std::clamp((z - bed.origin.y) / bed.cell + 0.5f, 0.0f, float(bed.height - 1)));
        const float foot = bed.values[bed.Index(i, k)];
        const float above = foot - water.level;
        if (water.wet < 0.12f || water.speed < 0.13f || above > 0.22f)
        {
            continue;
        }
        // From 9 to 50 cm, the number of those above a size falling as this power of it.
        constexpr float kFalls = 1.35f;
        const float size = 0.09f * std::pow(1.0f - pick * (1.0f - std::pow(0.09f / 0.5f, kFalls)), -1.0f / kFalls);
        const bool edge = above > -0.1f;
        const float slope = SlopeAt(bed, i, k);
        if (slope > (size > 0.22f ? 0.45f : 0.8f)) // they would have rolled down
        {
            continue;
        }
        const float gathered = 0.65f + 0.35f * std::sin(1.7f * x + 0.6f * z) * std::sin(2.3f * z - 0.9f * x + 1.0f);
        const float wanted = edge ? 1.0f - SmoothStep(0.0f, 0.22f, above) : size < 0.24f ? 0.6f : 0.22f;
        const auto touches = [&](const Stone& s)
        { return hlsl::length(float2(s.x - x, s.z - z)) < 0.4f * (s.size + size); };
        if (chance > wanted * gathered || std::ranges::any_of(placed, touches))
        {
            continue;
        }
        placed.push_back({x, z, size});
        const u32 shape = shapes[kind % shapes.size()];
        const bool wet = above + 0.35f * size < 0.07f;
        const u32 look = firstLook + (kind >> 8) % kTints + (wet ? kTints : 0u);
        Instance& stone = AddInstance(scene, "BrookStone", shape, look);
        SetTransform(stone, {x, foot + (0.12f - 0.35f * slope) * size, z}, turn, size);
        if (size > 1.5f * kBrookCell)
        {
            const u32 first = u32(ground.positions.size());
            for (const gpu::Vertex& v : scene.meshes[shape].vertices)
            {
                ground.positions.push_back(TransformPoint(stone.transform, v.position));
            }
            std::ranges::transform(scene.meshes[shape].indices, std::back_inserter(ground.indices),
                                   [&](u32 index) { return first + index; });
        }
    }
}

// Still water over the ground from `low` to `high` up to `level`: the basin about its deepest place, not the hollows
// beside it that lie as low, which the file's plants hide.
Mesh MakePond(const Triangles& ground, float2 low, float2 high, float level)
{
    const RiverGrid bed = MakeRiverBed(ground.positions, ground.indices, low, high, 0.25f);
    std::vector<u8> wet(bed.values.size(), 0);
    std::vector<size_t> open = {size_t(std::ranges::min_element(bed.values) - bed.values.begin())};
    wet[open.front()] = 1;
    while (!open.empty())
    {
        const size_t c = open.back();
        open.pop_back();
        const u32 x = u32(c % bed.width);
        const u32 z = u32(c / bed.width);
        if (x == 0 || z == 0 || x + 1 == bed.width || z + 1 == bed.height)
        {
            continue;
        }
        for (const size_t next : {c - 1, c + 1, c - bed.width, c + bed.width})
        {
            // The last cells lie in the bank, dry: the water ends where it meets the ground.
            if (!wet[next] && bed.values[c] < level)
            {
                wet[next] = 1;
                open.push_back(next);
            }
        }
    }
    Mesh mesh;
    mesh.name = "Pond";
    for (u32 z = 0; z < bed.height; ++z)
    {
        for (u32 x = 0; x < bed.width; ++x)
        {
            const u32 from = x;
            while (x < bed.width && wet[bed.Index(x, z)])
            {
                ++x;
            }
            if (x == from)
            {
                continue;
            }
            const u32 first = u32(mesh.vertices.size());
            for (u32 corner = 0; corner < 4; ++corner)
            {
                const float3 at(bed.origin.x + (float((corner & 1) ? x : from) - 0.5f) * bed.cell, level,
                                bed.origin.y + (float(z + (corner >> 1)) - 0.5f) * bed.cell);
                mesh.vertices.push_back({at, at.x, {0.0f, 1.0f, 0.0f}, at.z});
            }
            mesh.indices.insert(mesh.indices.end(), {first, first + 2, first + 1, first + 1, first + 2, first + 3});
        }
    }
    return mesh;
}

// The file has its water as closed bodies, their tops the surface and the ground their bed. The pond stands still; the
// brook and its lake, one body of level water over there, flow.
void AddLandscapeWater(SceneDesc& scene, const ImportedClusters& imported)
{
    Triangles ground;
    std::vector<std::pair<float3, float3>> ponds; // their boxes
    const u32 pond =
        AddMaterial(scene, MakeWaterMaterial("Pond", {{3.0f, 2.4f, 3.4f}, {0.3f, 0.33f, 0.36f}, 0.91f}, 0.02f));
    scene.materials[pond].ripples = 0.03f;
    const auto isWater = [&](const ClusterInstance& in)
    {
        const std::vector<u32>& parts = scene.clusterGeometry->meshes[in.mesh].partMaterials;
        return !parts.empty() && scene.materials[in.materialBase + parts.front()].name == "dielectric_136";
    };
    for (const ClusterInstance& in : scene.clusterInstances)
    {
        const auto at = imported.meshTriangles.find(in.mesh);
        if (at == imported.meshTriangles.end())
        {
            continue;
        }
        const std::vector<u32>& indices = at->second.indices;
        std::vector<float3> p;
        float3 low(1e30f);
        float3 high(-1e30f);
        for (const float3& v : at->second.positions)
        {
            p.push_back(TransformPoint(in.transform, v));
            low = hlsl::min(low, p.back());
            high = hlsl::max(high, p.back());
        }
        if (!isWater(in))
        {
            const u32 first = u32(ground.positions.size());
            ground.positions.insert(ground.positions.end(), p.begin(), p.end());
            std::ranges::transform(indices, std::back_inserter(ground.indices), [&](u32 i) { return first + i; });
            continue;
        }
        if (high.x - low.x > 60.0f)
        {
            continue; // the brook and its lake
        }
        ponds.push_back({low, high});
    }
    std::erase_if(scene.clusterInstances, isWater);
    if (ground.indices.empty())
    {
        return;
    }
    for (const auto& [low, high] : ponds)
    {
        AddInstance(scene, "Pond", AddMesh(scene, MakePond(ground, {low.x, low.z}, {high.x, high.z}, high.y)), pond);
    }
    // Where it runs over the bare ground says where gravel lies, and where it runs over that, where stones do; then it
    // finds its way among them.
    const auto bedOf = [&](float cell)
    { return MakeRiverBed(ground.positions, ground.indices, kBrookLow, kBrookHigh, cell); };
    RiverGrid gravel = bedOf(kGravelCell);
    const std::vector<float> over = AddBrookGravel(scene, SolveBrook(bedOf(2.0f * kBrookCell)), gravel);
    const auto bedOverGravel = [&](u32 cells) // of the gravel's across one of its own
    {
        RiverGrid bed = bedOf(float(cells) * kGravelCell);
        for (u32 z = 0; z < bed.height; ++z)
        {
            for (u32 x = 0; x < bed.width; ++x)
            {
                float sum = 0.0f;
                for (u32 k = 0; k < cells * cells; ++k)
                {
                    sum += gravel.values[gravel.Index(std::min(cells * x + k % cells, gravel.width - 1),
                                                      std::min(cells * z + k / cells, gravel.height - 1))];
                }
                float& height = bed.values[bed.Index(x, z)];
                height = std::max(height, sum / float(cells * cells));
            }
        }
        return bed;
    };
    scene.textureSets.push_back(MakeStoneTextures(512));
    const u32 stones = u32(scene.textureSets.size() - 1);
    const u32 pebbles =
        AddMaterial(scene, {.name = "BrookPebbles", .roughness = 1.0f, .textures = stones, .uvScale = 0.25f});
    scene.materials[pebbles].baseColor = {0.9f, 0.88f, 0.83f};
    AddBrookPebbles(scene, gravel, over, pebbles);
    AddBrookStones(scene, SolveBrook(bedOverGravel(4)), gravel, stones, ground);
    // Clear, a little brown from the woods' soil: dark over the lake's bed.
    Material water = MakeWaterMaterial("Brook", {{0.5f, 0.36f, 0.68f}, {0.06f, 0.07f, 0.08f}, 0.91f}, 0.02f);
    water.ripples = 0.03f;
    AddRiver(scene, "Brook", SolveBrook(bedOverGravel(2)), water);
}

// What grows there gives way to the wind: the file's plants, nodes it named after their models, each about its origin;
// five trees it has in parts (nodes named by numbers), about their trunks' feet.
void SwayLandscape(SceneDesc& scene)
{
    struct Tree
    {
        int first, last, trunk;
    };
    constexpr Tree kTrees[] = {{300, 306, 300}, {307, 313, 307}, {315, 321, 315}, {322, 336, 336}, {337, 341, 337}};
    const auto number = [](const std::string& name)
    {
        int n = -1;
        std::from_chars(name.data(), name.data() + name.size(), n);
        return n;
    };
    const auto top = [&](const ClusterInstance& in)
    {
        const ClusteredMesh& mesh = scene.clusterGeometry->meshes[in.mesh];
        float y = -1e30f;
        for (int corner = 0; corner < 8; ++corner)
        {
            y = std::max(y, TransformPoint(in.transform, {(corner & 1) ? mesh.boundsMax.x : mesh.boundsMin.x,
                                                          (corner & 2) ? mesh.boundsMax.y : mesh.boundsMin.y,
                                                          (corner & 4) ? mesh.boundsMax.z : mesh.boundsMin.z})
                                .y);
        }
        return y;
    };
    for (const Tree& tree : kTrees)
    {
        std::vector<ClusterInstance*> parts;
        const ClusterInstance* trunk = nullptr;
        float highest = -1e30f;
        for (ClusterInstance& in : scene.clusterInstances)
        {
            const int n = number(in.name);
            if (n >= tree.first && n <= tree.last)
            {
                parts.push_back(&in);
                highest = std::max(highest, top(in));
                trunk = n == tree.trunk ? &in : trunk;
            }
        }
        if (!trunk)
        {
            continue;
        }
        // To a quarter of a metre: its parts must agree on it to the bit (PlantSway.hlsli hashes it).
        const float3 foot(std::round(trunk->transform[0][3] * 4.0f) * 0.25f, trunk->transform[1][3],
                          std::round(trunk->transform[2][3] * 4.0f) * 0.25f);
        for (ClusterInstance* in : parts)
        {
            in->sway = {
                .foot = {foot.x - in->transform[0][3], foot.y - in->transform[1][3], foot.z - in->transform[2][3]},
                .height = highest - foot.y,
                .give = PlantGive(highest - foot.y)};
        }
    }
    for (ClusterInstance& in : scene.clusterInstances)
    {
        const float height = top(in) - in.transform[1][3];
        if (number(in.name) < 0 && height > 0.0f)
        {
            in.sway.height = height;
            in.sway.give = PlantGive(height);
        }
    }
}

// The file's ground, a hundred metres of it under one photograph, is as dark as the gaps between its plants wanted it,
// a quarter of a percent: the brook's banks, which little covers, are damp earth.
void BareTheEarth(SceneDesc& scene)
{
    constexpr float kRepeats = 16.0f; // of two metres along the photograph's 32
    scene.textureSets.push_back(MakeSoilTextures(1024));
    const u32 earth = AddMaterial(scene, {.name = "Earth",
                                          .baseColor = {0.17f, 0.17f, 0.16f}, // damp, black with humus
                                          .roughness = 1.0f,
                                          .textures = u32(scene.textureSets.size() - 1),
                                          .uvScale = kRepeats});
    scene.materials[earth].grass = 1.0f;
    scene.materials[earth].specular =
        0.0f; // crumbs mirror nothing: Fresnel's 4% would be thrice what this earth reflects
    for (ClusterInstance& in : scene.clusterInstances)
    {
        if (in.name == "366_diffuse_119")
        {
            in.materialBase = earth - scene.clusterGeometry->meshes[in.mesh].partMaterials.front();
        }
    }
}

} // namespace

SceneDesc MakeLandscape(const std::filesystem::path& root, std::string* error)
{
    SceneDesc scene;
    scene.name = "landscape";
    ClusterImportOptions options;
    options.maxTextureSize = 2048;
    options.leafCards = true; // the file does not name its leaves
    options.readMeshesOf = [](std::string_view material)
    { return material == "dielectric_136" || material == "diffuse_119"; }; // the water and the ground
    const std::optional<ImportedClusters> imported =
        ImportClusteredModel(scene, root / "gltf" / "landscape_extended.gltf", options, error);
    if (!imported)
    {
        return scene;
    }
    // Nor the two sheets that its reeds and flowers were strewn over: they mirror the sky between them.
    std::erase_if(scene.clusterInstances, [](const ClusterInstance& in)
                  { return IsMeadowPatch(in) || in.name.ends_with("_coateddiffuse_00"); });
    for (Material& m : scene.materials)
    {
        const bool path = m.name == "coateddiffuse_135"; // hardly walked on: the file's meadow has grown over it
        m.grass = m.name == "diffuse_119" ? 1.0f : path ? 0.3f : 0.0f;
    }
    BareTheEarth(scene);
    MakeLandscapeMeadow(scene);
    AddLandscapeWater(scene, *imported);
    SwayLandscape(scene);
    // The meshes with cut out leaves take opacity micromaps.
    std::set<u32> cutouts;
    for (const ClusterInstance& in : scene.clusterInstances)
    {
        const std::vector<u32>& parts = scene.clusterGeometry->meshes[in.mesh].partMaterials;
        if (std::ranges::any_of(parts, [&](u32 part) { return scene.materials[in.materialBase + part].IsCutout(); }) &&
            cutouts.insert(in.mesh).second)
        {
            scene.clusterMicromaps.push_back({.mesh = in.mesh, .materialBase = in.materialBase});
        }
    }
    // The file's sky (a photograph of an afternoon) names the sun: 28 degrees high.
    SetSun(scene, 28.1f, 84.0f);
    scene.sky.altitude = 60.0f;
    scene.sky.aerosolDepth = 0.03f; // a clear day
    LookAt(scene.camera, {30.3828f, 1.8f, -36.8917f}, {26.4465f, 2.2013f, -27.7077f});
    scene.camera.verticalFov = 0.76962f;
    scene.camera.ev100 = 12.5f; // the file's exposure under this sun
    scene.dynamics.wind = {.speed = 2.5f, .heading = 160.0f, .gustiness = 0.5f};
    scene.clusterLodScale = 2.0f; // nearly all of them leaves
    return scene;
}

} // namespace air::scenes
