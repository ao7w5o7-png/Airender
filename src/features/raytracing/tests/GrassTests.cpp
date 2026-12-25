// The raster grass (docs/architecture.md §8.31): the plants the ground cover names as the program makes them, its
// passes on the Null backend with and without them, and what presses it down.

#include "TestFramework.h"
#include "TestHelpers.h"

#include "../shaders/lighting/HybridShared.h"
#include "air/renderer/GrassPlants.h"
#include "air/renderer/GrassWindows.h"
#include "air/renderer/shader/GrassFrameShared.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/shader/DynamicsShared.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <vector>

// The leaves' scattering and thinning and the clustered plants' motion as the shaders compile them.
namespace air::pt::gpu
{
using namespace air::hlsl;
struct uint4 // what GrassRecord.hlsli packs into
{
    uint x = 0, y = 0, z = 0, w = 0;
};
using std::acos;
using std::cos;
using std::floor;
using std::max;
using std::min;
using std::pow;
using std::round;
using std::sin;
using std::sqrt;
#include "air/renderer/shader/GrassRecord.hlsli"
#include "air/renderer/shader/PlantMotion.hlsli"

#include "air/renderer/shader/GrassThin.hlsli"
#include "lighting/GrassSky.hlsli"
} // namespace air::pt::gpu

using namespace air;
using airtest::ContainsLine;
using airtest::Headless;
using airtest::PassReads;
using hlsl::float2;
using renderer::float3;
using renderer::GroundPlantForm;

namespace
{

renderer::GroundCover EveryForm()
{
    renderer::GroundCover cover;
    for (u32 form = 0; form < u32(GroundPlantForm::Count); ++form)
    {
        cover.plants.push_back({.form = GroundPlantForm(form),
                                .density = form == u32(GroundPlantForm::Shrub) ? 0.05f : 4.0f,
                                .height = 0.2f + 0.1f * float(form),
                                .patchShare = 0.5f});
    }
    return cover;
}

// A level square of ground that grows grass, a walker on it.
renderer::SceneDesc MeadowWithPlants()
{
    renderer::SceneDesc desc;
    renderer::Mesh mesh;
    mesh.name = "Ground";
    const auto vertex = [](float x, float z) { return gpu::Vertex{{x, 0.0f, z}, 0.0f, {0.0f, 1.0f, 0.0f}, 0.0f}; };
    mesh.vertices = {vertex(-60.0f, -60.0f), vertex(60.0f, -60.0f), vertex(60.0f, 60.0f), vertex(-60.0f, 60.0f)};
    mesh.indices = {0, 2, 1, 0, 3, 2};
    desc.meshes.push_back(mesh);
    desc.materials.push_back({.name = "Ground", .baseColor = {0.1f, 0.15f, 0.05f}, .grass = 1.0f});
    desc.instances.push_back({.name = "Ground", .mesh = 0, .material = 0});
    desc.sky = {.physical = true, .sunElevation = 25.0f, .sunAzimuth = 20.0f};
    desc.camera.position = {0.0f, 1.7f, 0.0f};
    desc.groundCover = EveryForm();
    return desc;
}

// Whether the frame ran the pass named (its line in RenderGraph::DumpText).
bool HasPass(const std::string& graph, std::string_view name)
{
    const size_t at = graph.find("] " + std::string(name) + " (");
    return at != std::string::npos && graph.substr(at, graph.find('\n', at) - at).find("CULLED") == std::string::npos;
}

float Low(u32 pair)
{
    return renderer::HalfToFloat(u16(pair & 0xFFFFu));
}

float High(u32 pair)
{
    return renderer::HalfToFloat(u16(pair >> 16));
}

} // namespace

// Every form: a layer with its variants, whose quads are finite, stand on the ground, keep within the reach and the
// height their template says (the culling's boxes) and within what the ids address, the structure first.
TEST(Grass_PlantsKeepWithinTheirTemplates)
{
    const renderer::GroundCover cover = EveryForm();
    const pt::GrassPlantSet set = pt::MakeGrassPlants(cover);
    EXPECT(set.layers.size() == cover.plants.size());
    u32 cells = 0;
    for (size_t i = 0; i < set.layers.size(); ++i)
    {
        const pt::gpu::GrassPlantLayer& layer = set.layers[i];
        const float exponent = std::log2(layer.cell);
        EXPECT(exponent == std::round(exponent)); // cells divide the render origin's steps
        EXPECT(layer.places >= 1 && layer.places <= pt::gpu::kGrassMaxCellPlants);
        EXPECT(layer.share > 0.0f && layer.share <= 1.0f);
        EXPECT(layer.headArea >= 0.0f && layer.headArea < 10.0f); // (not a number: neither)
        EXPECT(layer.headArea > 0.0f || cover.plants[i].height <= cover.height ||
               cover.plants[i].form == GroundPlantForm::Shrub); // (drawn to its end)
        EXPECT(layer.firstCell == cells && layer.side % 2 == 1);
        EXPECT(0.5f * float(layer.side) * layer.cell >= layer.radius);
        cells += layer.side * layer.side;
        EXPECT(layer.templates > 1);
        for (u32 t = 0; t < layer.templates; ++t)
        {
            const pt::gpu::GrassPlantTemplate& shape = set.templates[layer.firstTemplate + t];
            EXPECT(shape.quads > 8 && shape.quads <= pt::gpu::kGrassMaxPlantQuads);
            EXPECT(shape.firstQuad + shape.quads <= set.quads.size());
            const float asked = cover.plants[i].height;
            const float least = cover.plants[i].form == GroundPlantForm::Herb ? 0.15f : 0.4f; // a herb's leaves spread
            EXPECT(shape.height > least * asked && shape.height < 2.2f * asked);
            bool within = true;
            for (u32 q = 0; q < shape.quads; ++q)
            {
                const pt::gpu::GrassPlantQuad& quad = set.quads[shape.firstQuad + q];
                const float3 base = {Low(quad.base0), High(quad.base0), Low(quad.base1)};
                const float3 end = {base.x + High(quad.base1), base.y + Low(quad.axis), base.z + High(quad.axis)};
                for (const float3 p : {base, end})
                {
                    within = within && std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
                    within = within && p.y <= shape.height + 0.01f && p.y > -0.1f;
                    within = within && std::sqrt(p.x * p.x + p.z * p.z) <= shape.reach + 0.01f;
                }
            }
            EXPECT(within);
        }
    }
    EXPECT(set.cells == cells);

    // The same for the same cover: nothing about them is random from run to run.
    const pt::GrassPlantSet again = pt::MakeGrassPlants(cover);
    EXPECT(again.quads.size() == set.quads.size());
    EXPECT(std::memcmp(again.quads.data(), set.quads.data(), set.quads.size() * sizeof(set.quads[0])) == 0);

    // Kinds without density or height are left out, and so are those beyond the ids' layers.
    renderer::GroundCover many;
    many.plants.assign(pt::gpu::kGrassMaxPlantLayers + 3, {.form = GroundPlantForm::Herb, .height = 0.1f});
    many.plants[0].density = 0.0f;
    many.plants[1].height = 0.0f;
    EXPECT(pt::MakeGrassPlants(many).layers.size() == pt::gpu::kGrassMaxPlantLayers);
}

// A herb's broad leaves: every strip knows where on its leaf it lies, and each leaf's cover it from stalk to tip.
TEST(Grass_BroadLeavesKnowTheirStrips)
{
    renderer::GroundCover cover;
    cover.plants = {{.form = GroundPlantForm::Herb, .density = 4.0f, .height = 0.15f}};
    const pt::GrassPlantSet set = pt::MakeGrassPlants(cover);
    EXPECT(!set.templates.empty());
    for (const pt::gpu::GrassPlantTemplate& shape : set.templates)
    {
        std::map<u32, u32> covered; // of each leaf, 255ths of its length
        for (u32 q = 0; q < shape.quads; ++q)
        {
            const u32 leaf = set.quads[shape.firstQuad + q].leaf;
            EXPECT(leaf >> 24 != 0);
            const int from = int(leaf & 0xFF);
            const int to = int((leaf >> 8) & 0xFF);
            EXPECT(from != to);
            covered[leaf >> 24] += u32(std::abs(to - from));
            const pt::gpu::GrassPlantQuad& quad = set.quads[shape.firstQuad + q];
            if (to == 255)
            {
                EXPECT(((quad.side1 >> 16) & 0xFF) < 64); // it comes to a tip
            }
            // Its end towards the tip lies over the ground, 2 cm above the root, and it faces up.
            const float base = High(quad.base0);
            EXPECT((to > from ? base + Low(quad.axis) : base) > 0.0445f);
            const int x = int(quad.normal & 0xFF) - 128;
            const int z = int((quad.normal >> 8) & 0xFF) - 128;
            EXPECT(std::abs(x) + std::abs(z) <= 130); // the octahedron's upper half
        }
        EXPECT(covered.size() >= 5);
        for (const auto& [leaf, length] : covered)
        {
            EXPECT(length % 255 == 0); // (two leaves may have one number)
        }
    }
}

// From afar only the first quads of a template are drawn: a shrub's are leaves, not the twigs its crown hides.
TEST(Grass_FarShrubsShowTheirLeaves)
{
    renderer::GroundCover cover;
    cover.plants = {{.form = GroundPlantForm::Shrub, .height = 0.75f}};
    const pt::GrassPlantSet set = pt::MakeGrassPlants(cover);
    const pt::gpu::GrassPlantLayer& layer = set.layers.front();
    const u32 drawn = u32(layer.leastQuads);
    for (u32 t = 0; t < layer.templates; ++t)
    {
        const pt::gpu::GrassPlantTemplate& shape = set.templates[layer.firstTemplate + t];
        u32 leaves = 0;
        for (u32 q = drawn - pt::gpu::kGrassLeastShrubQuads; q < drawn; ++q)
        {
            leaves += ((set.quads[shape.firstQuad + q].side1 >> 24) & pt::gpu::kGrassQuadStem) == 0u ? 1u : 0u;
        }
        EXPECT(4 * leaves > 3 * pt::gpu::kGrassLeastShrubQuads);
    }
}

// An oat's heads nod to one side, its template's +x, which the shaders turn down the wind.
TEST(Grass_HeadsNodDownTheWind)
{
    renderer::GroundCover cover;
    cover.plants = {{.form = GroundPlantForm::Panicle, .height = 0.7f}, {.form = GroundPlantForm::Tuft}};
    const pt::GrassPlantSet set = pt::MakeGrassPlants(cover);
    EXPECT(set.layers.size() == 2);
    EXPECT((set.layers[0].flags & pt::gpu::kGrassPlantLee) != 0u);
    EXPECT((set.layers[1].flags & pt::gpu::kGrassPlantLee) == 0u);
    for (u32 t = 0; t < set.layers[0].templates; ++t)
    {
        const pt::gpu::GrassPlantTemplate& shape = set.templates[set.layers[0].firstTemplate + t];
        float2 middle = {0.0f, 0.0f};
        float heads = 0.0f;
        for (u32 q = 0; q < shape.quads; ++q)
        {
            const pt::gpu::GrassPlantQuad& quad = set.quads[shape.firstQuad + q];
            if (High(quad.base0) > 0.6f * shape.height)
            {
                middle = middle + float2(Low(quad.base0), Low(quad.base1));
                heads += 1.0f;
            }
        }
        middle = middle / std::max(heads, 1.0f);
        EXPECT(heads > 50.0f && middle.x > 0.1f * shape.height && std::abs(middle.y) < middle.x);
    }
}

// What the plants show above the sward, which blades and the ground stand for where the plants are not drawn: the heads
// of grasses and flowers in their colours, nothing of a herb that stays below it, nor of a shrub, which is drawn as far
// as it shows.
TEST(Grass_HeadsStandAboveTheSward)
{
    renderer::GroundCover cover;
    cover.height = 0.3f;
    cover.plants = {{.form = GroundPlantForm::Panicle, .density = 6.0f, .height = 0.6f},
                    {.form = GroundPlantForm::Daisy, .density = 4.0f, .height = 0.5f},
                    {.form = GroundPlantForm::Herb, .density = 4.0f, .height = 0.15f},
                    {.form = GroundPlantForm::Shrub, .density = 0.03f, .height = 0.8f}};
    const pt::GrassPlantSet set = pt::MakeGrassPlants(cover);
    EXPECT(set.layers.size() == 4);
    for (size_t i = 0; i < 2; ++i)
    {
        const pt::gpu::GrassPlantLayer& layer = set.layers[i];
        EXPECT(layer.headArea > 1e-5f && layer.headArea < 0.05f); // square metres a plant
        EXPECT(layer.headColor.x > 0.0f && layer.headColor.x <= 1.0f);
        EXPECT(set.headsRadius >= std::min(set.layers[0].radius, set.layers[1].radius));
        EXPECT(set.headsRadius <= std::max(set.layers[0].radius, set.layers[1].radius));
    }
    EXPECT(set.layers[1].headColor.z > set.layers[0].headColor.z); // a daisy's white against a panicle's brown
    EXPECT(set.layers[2].headArea == 0.0f);
    EXPECT(set.layers[3].headArea == 0.0f);
    EXPECT(set.layers[3].headColor.y > 0.05f); // its mean leaf, which its twigs show from afar
    cover.height = 2.0f;
    const pt::GrassPlantSet deep = pt::MakeGrassPlants(cover);
    for (const pt::gpu::GrassPlantLayer& layer : deep.layers)
    {
        EXPECT(layer.headArea == 0.0f);
    }
    EXPECT(deep.layers[3].headColor.y == set.layers[3].headColor.y);
}

// Stems thinner than what is drawn at least cover as much as they would: those left out make up for the width of those
// that stay, at any distance, and none of them goes at once.
TEST(Grass_FineStemsKeepTheirArea)
{
    constexpr u32 kStems = 4000;
    for (const float share : {0.03f, 0.2f, 0.5f, 0.9f, 0.98f, 1.0f})
    {
        float covered = 0.0f;
        u32 between = 0;
        for (u32 i = 0; i < kStems; ++i)
        {
            const float width = pt::gpu::GrassThinned(share, (float(i) + 0.5f) / float(kStems));
            EXPECT(width >= 0.0f && width <= 1.0f);
            covered += width / float(kStems);
            between += width > 0.0f && width < 1.0f;
        }
        EXPECT(std::abs(covered - share) < 0.002f);
        EXPECT(between > 0 || share >= 1.0f);
    }
}

// A look from above passes few blades: as many are drawn as cover the ground there, while they are more than specks. A
// flat look passes many, and takes no more of them than fall by the square of the distance.
TEST(Grass_SeenFromAboveHidesItsGround)
{
    constexpr float kFull = 7.0f;
    constexpr float kWidth = 0.006f;
    constexpr float kHeight = 0.2f;
    constexpr float kPixel = 0.001f; // radians
    const auto kept = [&](float distance, float facing)
    {
        const float least = 0.6f * kPixel * distance;
        const float drawn = std::sqrt(kWidth * kWidth + least * least);
        const float share = pt::gpu::GrassKept(kFull / distance, kWidth / drawn, kHeight / (kPixel * distance), facing,
                                               pt::gpu::kGrassFacingReach);
        return std::pair(share, share * drawn / kWidth); // of the blades, of the area they cover
    };
    for (const float distance : {8.0f, 15.0f, 30.0f, 45.0f})
    {
        EXPECT(kept(distance, 0.6f).second > 0.95f);
    }
    for (const float distance : {30.0f, 60.0f, 120.0f})
    {
        const float square = kFull * kFull / (distance * distance);
        EXPECT(std::abs(kept(distance, 0.0f).first - square) < 1e-4f);
        EXPECT(kept(distance, 1.0f).first <= square * pt::gpu::kGrassFacingReach * pt::gpu::kGrassFacingReach * 1.001f);
    }
    // The more squarely one looks, the more of them, never more than cover it.
    for (float distance = 1.0f; distance < 200.0f; distance *= 1.3f)
    {
        float before = 0.0f;
        for (float facing = 0.0f; facing <= 1.0f; facing += 0.1f)
        {
            const auto [share, area] = kept(distance, facing);
            EXPECT(share >= before && share <= 1.0f && area <= 1.001f);
            before = share;
        }
    }
}

// Flecks of sun on the leaves let in as much of it as comes through the leaves above, whatever that is.
TEST(Grass_FlecksOfSunKeepItsMean)
{
    constexpr u32 kSteps = 60;
    const auto middle = [&](u32 i) { return (float(i) + 0.5f) / float(kSteps); };
    for (const float share : {0.0f, 0.1f, 0.45f, 0.8f, 1.0f})
    {
        float sum = 0.0f;
        for (u32 i = 0; i < kSteps * kSteps * kSteps; ++i)
        {
            sum += pt::gpu::GrassFleck(share, middle(i % kSteps), middle(i / kSteps % kSteps),
                                       middle(i / (kSteps * kSteps)));
        }
        EXPECT(std::abs(sum / float(kSteps * kSteps * kSteps) - share) < 0.01f);
    }
}

// Leaves too small to tell apart scatter what they do not absorb, no more and no less: over all directions their light
// adds up to what a leaf reflects and passes on, whatever the sun's; and a sward of them (GrassCanopy) sends less back
// than that at any height of the sun, and looks brighter over the horizon round about than from above.
// The indirect light on the raster grass (GrassSky.hlsli) is what summing it over every direction gives, whichever way
// a leaf faces: a sky brighter towards one side, over a darker ground.
TEST(Grass_TheIndirectLightIsItsDirections)
{
    using namespace air::pt::gpu;
    constexpr u32 kDirections = 256; // HybridGrassSky.hlsl's
    const float3 ground(0.10f, 0.14f, 0.04f);
    const auto skyAt = [](const float3& d) { return float3(0.4f, 0.6f, 1.0f) * (1.0f + 0.7f * d.x - 0.3f * d.y); };
    const auto direction = [](u32 i, u32 count, float lowest)
    {
        const float y = lowest + (1.0f - lowest) * (float(i) + 0.5f) / float(count);
        const float across = std::sqrt(1.0f - y * y);
        const float turn = float(i) * 2.39996323f;
        return float3(across * std::cos(turn), y, across * std::sin(turn));
    };
    GrassSkyLight sky{};
    for (u32 i = 0; i < kDirections; ++i)
    {
        const float3 d = direction(i, kDirections, 0.0f);
        GrassSkyAdd(sky, skyAt(d), d, 2.0f * 3.14159265f / float(kDirections));
    }
    constexpr u32 kFine = 40000;
    for (const float3& n : {float3(0.0f, 1.0f, 0.0f), float3(0.0f, -1.0f, 0.0f), float3(1.0f, 0.0f, 0.0f),
                            float3(0.0f, 0.0f, 1.0f), normalize(float3(-0.6f, 0.5f, 0.3f))})
    {
        float3 sum(0.0f);
        for (u32 i = 0; i < kFine; ++i)
        {
            const float3 d = direction(i, kFine, -1.0f);
            sum = sum + (d.y > 0.0f ? skyAt(d) : ground) * (std::max(dot(d, n), 0.0f) * 4.0f / float(kFine));
        }
        const float3 found = GrassIndirectLight(sky, float3(1.0f), ground, n);
        EXPECT(std::abs(found.x - sum.x) < 0.02f && std::abs(found.y - sum.y) < 0.03f &&
               std::abs(found.z - sum.z) < 0.05f);
        // Under a crown that lets a quarter of the sky's light to the ground, a quarter of it.
        const float3 under = GrassIndirectLight(sky, float3(0.25f), float3(0.0f), n);
        EXPECT(std::abs(under.y - 0.25f * GrassSkyIrradiance(sky, n).y) < 1e-5f);
    }
}

TEST(Grass_LeavesScatterWhatTheyDoNotAbsorb)
{
    const float3 color = {0.10f, 0.16f, 0.04f};
    const float translucency = 0.6f;
    const float gloss = 0.0f; // no mirror light on their skins
    const float3 whole = color + pt::gpu::GrassPassed(color, translucency);
    constexpr u32 kSteps = 200;
    constexpr float kPi = 3.14159265f;
    for (const float elevation : {0.15f, 0.6f, 1.3f})
    {
        const float3 wi = {std::cos(elevation), std::sin(elevation), 0.0f};
        const float3 up = {0.0f, 1.0f, 0.0f};
        float3 leaves = {0.0f, 0.0f, 0.0f};
        float3 sward = {0.0f, 0.0f, 0.0f};
        for (u32 i = 0; i < kSteps; ++i)
        {
            const float y = -1.0f + 2.0f * (float(i) + 0.5f) / float(kSteps);
            const float across = std::sqrt(1.0f - y * y);
            for (u32 k = 0; k < kSteps; ++k)
            {
                const float turn = 2.0f * kPi * (float(k) + 0.5f) / float(kSteps);
                const float3 wo = {across * std::cos(turn), y, across * std::sin(turn)};
                const float solid = 4.0f * kPi / float(kSteps * kSteps);
                leaves = leaves + pt::gpu::GrassLeaves(color, translucency, gloss, wo, wi) * solid;
                if (y > 0.0f)
                {
                    sward = sward + pt::gpu::GrassCanopy(color, translucency, gloss, up, wo, wi) * (y * solid);
                }
            }
        }
        EXPECT(std::abs(leaves.x / whole.x - 1.0f) < 0.01f && std::abs(leaves.y / whole.y - 1.0f) < 0.01f &&
               std::abs(leaves.z / whole.z - 1.0f) < 0.01f);
        const float received = wi.y;
        EXPECT(sward.x < whole.x * received && sward.y < whole.y * received && sward.z < whole.z * received);
        EXPECT(sward.y > 0.1f * whole.y * received);
        float around = 0.0f;
        for (u32 k = 0; k < 64; ++k)
        {
            const float turn = 2.0f * kPi * float(k) / 64.0f;
            const float3 grazing = {0.995f * std::cos(turn), 0.0998f, 0.995f * std::sin(turn)};
            around += pt::gpu::GrassCanopy(color, translucency, gloss, up, grazing, wi).y / 64.0f;
        }
        EXPECT(around > pt::gpu::GrassCanopy(color, translucency, gloss, up, up, wi).y);
    }
}

// How a clustered plant gives way (PlantMotion.hlsli): never further than the culling allows for (PlantReach), nothing
// at its foot, one plant's meshes alike, and from frame to frame no faster than leaves move.
TEST(Grass_PlantsMoveWithinTheirReach)
{
    u32 state = 7;
    const auto random = [&]
    {
        state = state * 1664525u + 1013904223u;
        return float(state >> 8) / float(1u << 24);
    };
    float most = 0.0f; // the largest share of its reach a point went
    for (u32 i = 0; i < 200000; ++i)
    {
        pt::gpu::PlantStand s;
        s.foot = {random() * 100.0f - 50.0f, random() * 10.0f, random() * 100.0f - 50.0f};
        s.height = 0.2f * std::pow(100.0f, random()); // 0.2 - 20 m
        s.give = renderer::PlantGive(s.height);
        s.phase = random();
        s.tree = std::clamp(0.5f * s.height - 0.75f, 0.0f, 1.0f);
        const float top = s.height * 1.1f * random();
        const float3 rest = {s.foot.x + (random() - 0.5f) * s.height, s.foot.y + top,
                             s.foot.z + (random() - 0.5f) * s.height};
        const float windMost = 1.0f + 24.0f * random();
        const hlsl::float2 wind = {(random() - 0.5f) * 3.0f * windMost, (random() - 0.5f) * 3.0f * windMost};
        const bool trodden = i % 3 == 0;
        const float turn = 6.2831853f * random();
        const float down = trodden ? random() : 0.0f;
        const hlsl::float2 pressed = {down * std::cos(turn), down * std::sin(turn)};
        const float time = pt::gpu::kGrassTimeWrap * random();
        const float3 offset = pt::gpu::PlantOffset(s, rest, wind, pressed, time, windMost);
        const float reach = pt::gpu::PlantReach(s, top, windMost, trodden);
        EXPECT(std::isfinite(offset.x) && std::isfinite(offset.y) && std::isfinite(offset.z));
        most = std::max(most, hlsl::length(offset) / reach);
        // At the foot nothing but a flutter moves.
        const float3 low = pt::gpu::PlantOffset(s, s.foot, wind, pressed, time, windMost);
        EXPECT(hlsl::length(low) <= 0.0073f * windMost);
    }
    EXPECT(most <= 1.0f && most > 0.7f); // allowed for, and not much more than needed
    std::printf("  at most %g of the reach\n", most);
}

// The passes on the Null backend: the plants' own only where the scene has some and the parameter lets them, every
// pass valid, also while the ground cover's plants change under a running scene's grass.
TEST(Grass_PlantsHeadless)
{
    Headless h({"raytracing", "tonemap"});
    h.device->WaitIdle();
    const auto use = [&](const renderer::SceneDesc& desc)
    {
        h.device->WaitIdle();
        h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
        h.camera = h.scene->Desc().camera;
    };
    const auto frame = [&]
    {
        const renderer::FrameResult r = h.Frame();
        for (const std::string& e : r.validationErrors)
        {
            std::fprintf(stderr, "  %s\n", e.c_str());
        }
        EXPECT(r.validationErrors.empty());
        return r;
    };
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.hybrid", "1"));
    const char* own[] = {"Grass.CullPlants", "Grass.Plants"};
    const char* always[] = {"Grass.Ground", "Grass.Wind",   "Grass.Trample", "Grass.Cull",
                            "Grass.Args",   "Grass.Blades", "Grass.Surfaces"};
    const auto expect = [&](const renderer::FrameResult& r, bool plants)
    {
        for (const char* pass : always)
        {
            EXPECT(HasPass(r.graphText, pass));
        }
        for (const char* pass : own)
        {
            EXPECT(HasPass(r.graphText, pass) == plants);
        }
        EXPECT(ContainsLine(r.commands, "SetPipeline pipeline 'Grass.Plants'") == plants);
    };
    renderer::SceneDesc desc = MeadowWithPlants();
    use(desc);
    for (int i = 0; i < 2; ++i)
    {
        expect(frame(), true);
        h.camera.position.x += 3.0f;
    }
    EXPECT(h.runner->SetParameter("raytracing.grassPlants", "0"));
    expect(frame(), false);
    EXPECT(h.runner->SetParameter("raytracing.grassPlants", "1"));
    expect(frame(), true);
    // Another cover: other templates. Then none.
    desc.groundCover.plants.resize(1);
    use(desc);
    expect(frame(), true);
    desc.groundCover.plants.clear();
    use(desc);
    expect(frame(), false);
}

// The sixteen bytes a pixel of the grass is kept in give back what they were given, within their steps: a plant's
// distance, normal, light and motion, and the ground's under the sward, and which of the two it is.
TEST(Grass_RecordsKeepWhatTheyAreGiven)
{
    const auto close = [](float a, float b, float within) { return std::abs(a - b) <= within; };
    for (u32 i = 0; i < 400; ++i)
    {
        const auto at = [&](u32 of) { return std::fmod(float(i + 1) * (0.618034f + 0.1307f * float(of)), 1.0f); };
        const float y = 2.0f * at(0) - 1.0f;
        const float turn = 6.2831853f * at(1);
        const float flat = std::sqrt(1.0f - y * y);
        pt::gpu::GrassRecord r{};
        r.plant = i % 2 == 0;
        r.ground = !r.plant;
        r.distance = 0.1f * std::pow(3000.0f, at(2));
        r.normal = {flat * std::cos(turn), y, flat * std::sin(turn)};
        r.canopy = at(3);
        r.color = {at(4), 0.1f * at(5), at(6) * at(6)};
        r.roughness = at(7);
        r.translucency = at(8);
        r.sunlit = 4.0f * at(9);
        const float reach = pt::gpu::kGrassRecordMoved * std::max(r.distance, 0.25f);
        r.moved = {reach * (2.0f * at(10) - 1.0f), reach * (2.0f * at(11) - 1.0f), reach * (2.0f * at(12) - 1.0f)};
        r.open = at(13);
        r.mirror = at(14);
        const pt::gpu::GrassRecord b = pt::gpu::GrassUnpackRecord(pt::gpu::GrassPackRecord(r));
        EXPECT(b.plant == r.plant && b.ground == r.ground);
        EXPECT(hlsl::dot(b.normal, r.normal) > 0.99999f);
        EXPECT(close(b.sunlit, r.sunlit, 4.0f / 500.0f));
        for (const auto& [now, given] :
             {std::pair{b.color.x, r.color.x}, {b.color.y, r.color.y}, {b.color.z, r.color.z}})
        {
            EXPECT(close(std::sqrt(now), std::sqrt(given), 1.0f / 500.0f));
        }
        EXPECT(close(b.roughness, r.roughness, 1.0f / 29.0f) && close(b.translucency, r.translucency, 1.0f / 29.0f));
        EXPECT(close(b.canopy, r.canopy, r.plant ? 1.0f / 29.0f : 1.0f / 500.0f));
        EXPECT(close(b.open, r.open, r.plant ? 1.0f / 29.0f : 1.0f / 500.0f));
        if (r.plant)
        {
            EXPECT(close(b.distance, r.distance, r.distance / 30000.0f));
            EXPECT(close(b.moved.x, r.moved.x, reach / 1900.0f) && close(b.moved.y, r.moved.y, reach / 900.0f) &&
                   close(b.moved.z, r.moved.z, reach / 1900.0f));
        }
        else
        {
            EXPECT(close(b.mirror, r.mirror, 1.0f / 500.0f));
        }
    }
    const pt::gpu::GrassRecord none = pt::gpu::GrassUnpackRecord(pt::gpu::GrassPackRecord(pt::gpu::GrassRecord{}));
    EXPECT(!none.plant && !none.ground);
}

// The render origin moves by whole texels of every level of the ground's maps, though not by whole maps of the coarser
// ones: a place keeps its storage texel, and with it what was traced there.
TEST(Grass_GroundMapsKeepTheirPlacesOverOriginMoves)
{
    const i32 size = i32(pt::gpu::kGrassMapSize);
    pt::GrassWindows windows;
    for (u32 level = 0; level < pt::gpu::kGrassMapLevels; ++level)
    {
        windows.at[2 * level] = 37 - size / 2;
        windows.at[2 * level + 1] = -211 - size / 2;
    }
    const pt::GrassWindows start = windows;
    const double moves[][2] = {{1024.0, -2048.0}, {-3072.0, 1024.0}, {1024.0, 5120.0}};
    double origin[2] = {0.0, 0.0};
    for (const auto& move : moves)
    {
        windows.MoveOrigin(move[0], move[1]);
        origin[0] += move[0];
        origin[1] += move[1];
        for (u32 i = 0; i < 2 * pt::gpu::kGrassMapLevels; ++i)
        {
            const double texel = double(pt::gpu::kGrassMapTexel) * double(1u << (i / 2));
            const i32 moved = i32(std::llround(origin[i % 2] / texel)); // in the level's texels
            EXPECT(windows.at[i] == start.at[i] - moved);
            EXPECT(windows.phase[i] >= 0 && windows.phase[i] < size);
            // The window's first texel, before and now.
            EXPECT(((windows.at[i] + windows.phase[i]) & (size - 1)) == ((start.at[i] + start.phase[i]) & (size - 1)));
        }
    }
}

// Another scene under a running renderer, its plants swaying where the last one's rested and its cover another: the
// grass takes both up at once.
TEST(Grass_AnotherSceneTakesItsPlace)
{
    std::vector<float3> positions = {
        {-0.05f, 0.0f, 0.0f}, {0.05f, 0.0f, 0.0f}, {0.05f, 2.0f, 0.0f}, {-0.05f, 2.0f, 0.0f}};
    std::vector<u32> indices = {0, 1, 2, 0, 2, 3};
    const auto geometry =
        renderer::BuildClusterGeometry(1,
                                       [&](u32, std::vector<renderer::ClusterMeshPart>& parts)
                                       {
                                           parts.push_back({.positions = positions, .indices = indices});
                                           return std::string("Stem");
                                       });
    const auto scene = [&](bool sways)
    {
        renderer::SceneDesc desc = MeadowWithPlants();
        desc.materials[0].grass = 0.0f;
        desc.clusterGeometry = geometry;
        renderer::ClusterInstance plant{.name = "Plant"};
        plant.transform[2][3] = 4.0f;
        if (sways)
        {
            plant.sway = {.height = 2.0f, .give = renderer::PlantGive(2.0f)};
        }
        desc.clusterInstances = {plant};
        return desc;
    };
    Headless h({"raytracing", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.hybrid", "1"));
    const auto shows = [&](const renderer::SceneDesc& desc, bool wind, bool ground)
    {
        h.device->WaitIdle();
        h.scene.reset(); // the next one may lie where it did
        h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
        h.camera = h.scene->Desc().camera;
        for (int i = 0; i < 2; ++i)
        {
            const renderer::FrameResult r = h.Frame();
            EXPECT(r.validationErrors.empty());
            EXPECT(HasPass(r.graphText, "Grass.Wind") == wind);
            // Nothing grows and nothing presses: nobody looks for the ground.
            EXPECT(HasPass(r.graphText, "Grass.Ground") == ground);
        }
    };
    shows(scene(false), false, false);
    shows(scene(true), true, false);
    shows(MeadowWithPlants(), true, true);
    shows(scene(false), false, false);
    shows(scene(true), true, false);
}

// What presses the grass: the capsules a game sets, from the next frame until set again, and the shins and feet of the
// scene's figures where the camera is near, moving as the figures' poses do.
TEST(Grass_FiguresAndSetPressersReachTheGrass)
{
    renderer::SceneDesc desc = MeadowWithPlants();
    // Legs: hips a metre up, a knee, an ankle, a foot; one skinned triangle.
    renderer::Skeleton skeleton;
    skeleton.name = "Legs";
    skeleton.jointNames = {"Hips", "Knee", "Ankle", "Toes"};
    skeleton.parents = {renderer::kNoJoint, 0, 1, 2};
    skeleton.rest.resize(4);
    skeleton.rest[0].translation = {0.0f, 1.0f, 0.0f};
    skeleton.rest[1].translation = {0.0f, -0.5f, 0.0f};
    skeleton.rest[2].translation = {0.0f, -0.45f, 0.0f};
    skeleton.rest[3].translation = {0.0f, -0.04f, 0.15f};
    skeleton.hips = 0;
    desc.skeletons.push_back(skeleton);
    desc.skins.push_back({0, {0}, {renderer::IdentityMatrix()}});
    renderer::Mesh mesh;
    mesh.name = "Walker";
    mesh.vertices.resize(3);
    mesh.vertices[1].position.x = 1.0f;
    mesh.vertices[2].position.y = 1.0f;
    mesh.indices = {0, 1, 2};
    mesh.skin = 0;
    mesh.influences.assign(3, {0, 0, 65535, 0});
    desc.meshes.push_back(mesh);
    renderer::Instance walker{.name = "Walker", .mesh = 1};
    walker.transform[0][3] = 3.0f;
    desc.instances.push_back(walker);
    desc.firstMover = 1;
    desc.moverCount = 1;
    desc.figures = {{.levels = {{1, 1, 0}}}};
    EXPECT(renderer::Validate(desc).empty());

    Headless h({"raytracing", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.hybrid", "1"));
    const auto frame = [&]
    {
        h.scene->SetTimeStep(1.0f / 60.0f);
        h.scene->Update();
        const renderer::FrameResult r = h.Frame();
        EXPECT(r.validationErrors.empty());
        EXPECT(HasPass(r.graphText, "Grass.Trample"));
    };
    frame();
    // The shin and the foot; the thigh hangs too high to press anything.
    const std::vector<gpu::Collider>& pressers = h.scene->Get().pressers;
    EXPECT(pressers.size() == 2);
    if (pressers.size() != 2)
    {
        return;
    }
    EXPECT(std::abs(pressers[0].a.y - 0.5f) < 1e-4f && std::abs(pressers[0].b.y - 0.05f) < 1e-4f);
    EXPECT(std::abs(pressers[1].b.x - 3.0f) < 1e-4f && std::abs(pressers[1].b.z - 0.15f) < 1e-4f);
    EXPECT(pressers[0].radius > 0.03f && pressers[0].radius < 0.12f);

    // The figure steps on: its limbs move, at the speed of their lower ends.
    std::vector<gpu::JointMatrix> model(4);
    std::vector<renderer::JointPose> pose = skeleton.rest;
    pose[0].translation.z += 0.05f;
    renderer::ModelTransforms(skeleton, pose, model);
    EXPECT(h.scene->SetFigurePose(0, model));
    frame();
    EXPECT(pressers.size() == 2 && std::abs(pressers[0].velocity.z - 0.05f * 60.0f) < 1e-2f);

    // Put elsewhere at once it did not sweep over what lies between, and out of sight it presses nothing.
    walker.transform[2][3] = -2.0f;
    EXPECT(h.scene->PlaceMover(1, walker.transform));
    frame();
    EXPECT(pressers.size() == 2 && pressers[0].velocity.z == 0.0f);
    EXPECT(h.scene->HideMover(1));
    frame();
    EXPECT(pressers.empty());
    walker.transform[2][3] = 0.0f;
    EXPECT(h.scene->SetMoverTransform(1, walker.transform));
    frame();
    EXPECT(pressers.size() == 2 && pressers[0].velocity.z == 0.0f);

    // Capsules of the game's own come before the figures', until set again.
    const gpu::Collider wheel{.a = {-0.2f, 0.4f, 2.0f}, .radius = 0.4f, .b = {0.2f, 0.4f, 2.0f}};
    h.scene->SetGroundPressers({&wheel, 1});
    frame();
    frame();
    EXPECT(pressers.size() == 3 && pressers[0].radius == 0.4f);
    // Limbs that find no place among them have not come from far away when they do.
    const std::vector<gpu::Collider> wheels(64, wheel);
    EXPECT(h.scene->HideMover(1));
    frame();
    h.scene->SetGroundPressers(wheels);
    EXPECT(h.scene->SetMoverTransform(1, walker.transform));
    frame();
    EXPECT(pressers.size() == 64 && pressers.back().radius == 0.4f);
    h.scene->SetGroundPressers({});
    frame();
    EXPECT(pressers.size() == 2 && pressers[0].velocity.x == 0.0f && pressers[1].velocity.x == 0.0f);
}

// The scene's clustered plants give way to the wind as the camera's raster draws them (renderer::PlantSway): its draws
// and the passes that find its hits again read the wind's map and the trampled ground's, which are there for them alone
// where nothing grows on the ground. Without the parameter, or where no plant sways, there is none of it.
TEST(Grass_ClusteredPlantsSwayHeadless)
{
    std::vector<float3> positions; // a stem of 24 lengths, two metres high
    std::vector<u32> indices;
    for (u32 i = 0; i <= 24; ++i)
    {
        const float y = float(i) / 12.0f;
        const u32 b = u32(positions.size());
        positions.insert(positions.end(), {{-0.05f, y, 0.0f}, {0.05f, y, 0.0f}});
        if (i < 24)
        {
            indices.insert(indices.end(), {b, b + 1, b + 3, b, b + 3, b + 2});
        }
    }
    const auto geometry =
        renderer::BuildClusterGeometry(1,
                                       [&](u32, std::vector<renderer::ClusterMeshPart>& parts)
                                       {
                                           parts.push_back({.positions = positions, .indices = indices});
                                           return std::string("Stem");
                                       });
    const auto run = [&](bool sways, bool parameter)
    {
        renderer::SceneDesc desc = MeadowWithPlants();
        desc.materials[0].grass = 0.0f; // bare ground
        desc.clusterGeometry = geometry;
        for (u32 i = 0; i < 3; ++i)
        {
            renderer::ClusterInstance plant{.name = "Plant"};
            plant.transform[0][3] = float(i) - 1.0f;
            plant.transform[2][3] = 4.0f;
            if (sways)
            {
                plant.sway = {.height = 2.0f, .give = renderer::PlantGive(2.0f)};
            }
            desc.clusterInstances.push_back(plant);
        }
        EXPECT(renderer::Validate(desc).empty());
        Headless h({"raytracing", "tonemap"});
        h.device->WaitIdle();
        h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
        h.camera = h.scene->Desc().camera;
        EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
        EXPECT(h.runner->SetParameter("raytracing.hybrid", "1"));
        EXPECT(h.runner->SetParameter("raytracing.plantSway", parameter ? "1" : "0"));
        renderer::FrameResult r;
        for (u32 frame = 0; frame < 6; ++frame)
        {
            h.scene->SetTimeStep(1.0f / 60.0f);
            h.scene->Update();
            r = h.Frame();
            for (const std::string& e : r.validationErrors)
            {
                std::fprintf(stderr, "  %s\n", e.c_str());
            }
            EXPECT(r.validationErrors.empty());
        }
        const bool expected = sways && parameter;
        EXPECT(HasPass(r.graphText, "Grass.Wind") == expected);
        for (const char* pass : {"Raster.Visibility", "Raster.VisibilityLate", "Hybrid.Surfaces"})
        {
            EXPECT(HasPass(r.graphText, pass));
            EXPECT(PassReads(r.graphText, pass, "Grass.Wind") == expected);
            EXPECT(PassReads(r.graphText, pass, "Grass.Trample") == expected);
        }
        EXPECT(!HasPass(r.graphText, "Grass.Blades"));
    };
    run(true, true);
    run(true, false);
    run(false, true);

    // A plant's give and height are finite and not negative.
    renderer::SceneDesc desc = MeadowWithPlants();
    desc.clusterGeometry = geometry;
    desc.clusterInstances = {{.name = "Plant", .sway = {.height = -1.0f, .give = 0.05f}}};
    EXPECT(!renderer::Validate(desc).empty());
}
