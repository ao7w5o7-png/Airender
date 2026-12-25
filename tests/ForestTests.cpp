// The forest (docs/architecture.md §8.42): plant models read from the content pack's XML exports into the renderer's
// frame (y up), their branches split by bone, their twigs placed by quaternion; malformed exports are refused.

#include "RefusedPipelines.h"
#include "TestHelpers.h"

#include "air/core/Json.h"
#include "air/renderer/ForestLayout.h"
#include "air/renderer/ForestNear.h"
#include "air/renderer/ForestPlacement.h"
#include "air/renderer/ForestScatter.h"
#include "air/renderer/OpacityMicromaps.h"
#include "air/renderer/PlantCards.h"
#include "air/renderer/PlantLod.h"
#include "air/renderer/PlantModel.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/shader/ForestShared.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numbers>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>

using namespace air;
using namespace airtest;

namespace
{

void SortPlants(std::vector<renderer::ForestPlant>& plants)
{
    std::sort(plants.begin(), plants.end(), [](const renderer::ForestPlant& a, const renderer::ForestPlant& b)
              { return std::tie(a.x, a.z, a.y, a.model) < std::tie(b.x, b.z, b.y, b.model); });
}

bool SamePlants(const std::vector<renderer::ForestPlant>& a, const std::vector<renderer::ForestPlant>& b)
{
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), SameBits<renderer::ForestPlant>);
}

// A plant of two bones (a trunk, a branch from its middle), one branch object on each and one twig on the branch:
// a template of a single triangle, turned a quarter about the file's z axis and doubled.
constexpr std::string_view kSmallPlant = R"(<?xml version='1.0' encoding='utf-8'?>
<SpeedTreeRaw>
    <Materials>
        <Material ID="0" TwoSided="0">
            <Map Name="Color" File="bark.png" Source="bark.png" />
            <Map Name="Roughness" File="bark_orm.png" Source="bark_orm.png" />
        </Material>
        <Material ID="1" TwoSided="1">
            <Map Name="Color" File="atlas.png" Source="atlas.png" />
            <Map Name="Opacity" File="atlas_opacity.png" Source="atlas_opacity.png" />
        </Material>
    </Materials>
    <Meshes>
        <Mesh ID="0" Name="TwigTemplate_a" Material="1" Texture="atlas.png">
            <LOD Level="0" OriginalScale="1">
                <Vertices>
                    <X>0 1 0</X>
                    <Y>0 0 1</Y>
                    <Z>0 0 0</Z>
                    <TexcoordU>0 1 0</TexcoordU>
                    <TexcoordV>0 0 1</TexcoordV>
                </Vertices>
                <TriangleIndices>0 1 2</TriangleIndices>
            </LOD>
        </Mesh>
    </Meshes>
    <Bones>
        <Bone ID="0" ParentID="-1" StartX="0" StartY="0" StartZ="0" EndX="0" EndY="0" EndZ="4"/>
        <Bone ID="1" ParentID="0" StartX="0" StartY="0" StartZ="2" EndX="1" EndY="0" EndZ="2"/>
    </Bones>
    <Objects>
        <Object>
            <Points>
                <X>0 1 0 1</X>
                <Y>0 0 0 0</Y>
                <Z>0 0 4 4</Z>
            </Points>
            <Vertices>
                <BoneID>0 0 0 0 0</BoneID>
                <TexcoordU>0 1 0 1 0.5</TexcoordU>
                <TexcoordV>0 0 1 1 0.5</TexcoordV>
                <GeometryType>0 0 0 0 0</GeometryType>
            </Vertices>
            <Triangles Material="0">
                <PointIndices>0 1 2 1 3 2</PointIndices>
                <VertexIndices>0 1 2 1 3 4</VertexIndices>
            </Triangles>
        </Object>
        <Object>
            <Points>
                <X>0 1 1</X>
                <Y>0 0 0</Y>
                <Z>2 2 2.5</Z>
            </Points>
            <Vertices>
                <BoneID>1 1 1</BoneID>
                <TexcoordU>0 1 1</TexcoordU>
                <TexcoordV>0 0 1</TexcoordV>
                <GeometryType>0 0 0</GeometryType>
            </Vertices>
            <Triangles Material="0">
                <PointIndices>0 1 2</PointIndices>
                <VertexIndices>0 1 2</VertexIndices>
            </Triangles>
        </Object>
        <Object>
            <LeafReferences>
                <X>1</X>
                <Y>0</Y>
                <Z>2</Z>
                <Scale>2</Scale>
                <RotAxisX>0</RotAxisX>
                <RotAxisY>0</RotAxisY>
                <RotAxisZ>1</RotAxisZ>
                <RotAngle>90</RotAngle>
                <MeshID>0</MeshID>
                <BoneID>1</BoneID>
            </LeafReferences>
        </Object>
    </Objects>
</SpeedTreeRaw>
)";

bool Near(hlsl::float3 a, hlsl::float3 b, float eps = 1e-5f)
{
    return std::abs(a.x - b.x) <= eps && std::abs(a.y - b.y) <= eps && std::abs(a.z - b.z) <= eps;
}

} // namespace

TEST(Forest_PlantModelReadsTheExport)
{
    std::string error;
    const auto model = renderer::ParsePlantModel(kSmallPlant, "small", &error);
    EXPECT(model.has_value());
    if (!model)
    {
        std::printf("%s\n", error.c_str());
        return;
    }
    EXPECT(model->name == "small");
    EXPECT(model->materials.size() == 2);
    EXPECT(model->materials[1].twoSided && model->materials[1].opacity == "atlas_opacity.png");
    EXPECT(model->materials[0].roughness == "bark_orm.png");
    // The skeleton, y up: the trunk from the ground 4 m up, the branch from its middle along +x.
    EXPECT(model->bones.size() == 2);
    EXPECT(model->bones[0].parent == renderer::kNoBone && model->bones[1].parent == 0);
    EXPECT(Near(model->bones[0].end, {0.0f, 4.0f, 0.0f}));
    EXPECT(Near(model->bones[1].start, {0.0f, 2.0f, 0.0f}));
    // Branches by bone; the first's four points make five vertices (point 2 takes two texture coordinates), its
    // normals smooth over the points: the quad's, facing the file's -y (the renderer's +z).
    EXPECT(model->branches.size() == 2);
    const renderer::PlantBranch& trunk = model->branches[0];
    EXPECT(trunk.bone == 0 && trunk.material == 0);
    EXPECT(trunk.positions.size() == 5 && trunk.indices.size() == 6);
    for (hlsl::float3 n : trunk.normals)
    {
        EXPECT(Near(n, {0.0f, 0.0f, 1.0f}));
    }
    EXPECT(model->branches[1].bone == 1);
    EXPECT(model->BranchTriangles() == 3);
    // The twig: a quarter turn about the file's z (the renderer's y) and twice the size, at (1, 2, 0) here.
    EXPECT(model->twigs.size() == 1);
    const renderer::PlantTwig& twig = model->twigs[0];
    EXPECT(twig.templ == 0 && twig.bone == 1 && twig.scale == 2.0f);
    EXPECT(Near(twig.position, {1.0f, 2.0f, 0.0f}));
    // The template's (1, 0, 0) (file) is (1, 0, 0) here; turned a quarter about +y it points along -z, twice as far.
    EXPECT(Near(renderer::PlaceTwigPoint(twig, model->templates[0].positions[1]), {1.0f, 2.0f, -2.0f}));
    EXPECT(model->TwigTriangles() == 1);
    // Its (0, 1, 0) (file) is (0, 0, -1) here and lands at (-1, 2, 0).
    EXPECT(Near(model->boundsMin, {-1.0f, 0.0f, -2.0f}) && Near(model->boundsMax, {1.0f, 4.0f, 0.0f}));
}

TEST(Forest_PlantModelRefusesMalformedExports)
{
    auto parses = [](const std::string& text)
    {
        std::string error;
        bool ok = renderer::ParsePlantModel(text, "broken", &error).has_value();
        EXPECT(ok || !error.empty());
        return ok;
    };
    std::string good(kSmallPlant);
    EXPECT(parses(good));
    auto replaced = [&](std::string_view from, std::string_view to)
    {
        std::string text = good;
        size_t at = text.find(from);
        EXPECT(at != std::string::npos);
        text.replace(at, from.size(), to);
        return text;
    };
    EXPECT(!parses(replaced("<MeshID>0</MeshID>", "<MeshID>3</MeshID>")));         // no such template
    EXPECT(!parses(replaced("<BoneID>1</BoneID>", "<BoneID>7</BoneID>")));         // no such bone
    EXPECT(!parses(replaced("<BoneID>1 1 1</BoneID>", "<BoneID>1 9 1</BoneID>"))); // a branch off the skeleton
    EXPECT(!parses(replaced("ParentID=\"0\"", "ParentID=\"1\"")));                 // a bone its own parent
    EXPECT(!parses(replaced("<PointIndices>0 1 2</PointIndices>", "<PointIndices>0 1 5</PointIndices>")));
    EXPECT(!parses(replaced("</Objects>", "</Object>")));   // mismatched tags
    EXPECT(!parses(replaced("<SpeedTreeRaw>", "<Plant>"))); // not an export
}

// A hit's micro-triangle (gpu::OpacityMicroTriangleIndex, for the proxy cards' shading records) inverts the curve the
// micromaps are laid along: every micro-triangle's centre and points near its corners map back to it, at every level.
TEST(Forest_MicroTriangleIndexInvertsTheCurve)
{
    for (u32 level = 0; level <= 8; ++level)
    {
        u32 wrong = 0;
        for (u32 i = 0; i < (1u << (2 * level)); ++i)
        {
            const std::array<hlsl::float2, 3> c = renderer::OpacityMicroTriangle(i, level);
            const hlsl::float2 centre = (c[0] + c[1] + c[2]) * (1.0f / 3.0f);
            for (int k = -1; k < 3; ++k)
            {
                const hlsl::float2 p = k < 0 ? centre : c[k] + (centre - c[k]) * 0.05f;
                wrong += gpu::OpacityMicroTriangleIndex(p, level) != i ? 1 : 0;
            }
        }
        EXPECT(wrong == 0);
    }
}

namespace
{

using hlsl::float3;

// A random tree of `bones` bones: a trunk, branches off earlier bones (each with a strip of triangles along it, some
// way off its axis), and a second root beside the trunk (a shrub's second stem).
renderer::PlantModel RandomTree(u32 bones, u32 seed)
{
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    renderer::PlantModel model;
    model.name = "random";
    model.bones.push_back({renderer::kNoBone, {0.0f, 0.0f, 0.0f}, {0.0f, 6.0f, 0.0f}});
    for (u32 b = 1; b < bones; ++b)
    {
        renderer::PlantBone bone;
        if (b == bones / 2)
        {
            bone.start = {1.5f, 0.0f, 0.5f};
            bone.end = {1.7f, 3.0f, 0.4f};
        }
        else
        {
            bone.parent = u32(unit(random) * float(b)) % b;
            const renderer::PlantBone& parent = model.bones[bone.parent];
            bone.start = parent.start + (parent.end - parent.start) * (0.3f + 0.7f * unit(random));
            const float3 direction =
                hlsl::normalize(float3(unit(random) - 0.5f, 0.4f + unit(random), unit(random) - 0.5f));
            bone.end =
                bone.start + direction * (hlsl::length(parent.end - parent.start) * (0.4f + 0.3f * unit(random)));
        }
        model.bones.push_back(bone);
    }
    for (u32 b = 0; b < bones; ++b)
    {
        const renderer::PlantBone& bone = model.bones[b];
        renderer::PlantBranch branch;
        branch.bone = b;
        const float radius = 0.02f + 0.1f / float(1 + b);
        for (u32 i = 0; i < 6; ++i)
        {
            const u32 ring = i / 2;
            const float t = float(ring) / 2.0f;
            const float3 side = (i & 1) != 0 ? float3(radius, 0.0f, 0.0f) : float3(0.0f, 0.0f, radius);
            branch.positions.push_back(bone.start + (bone.end - bone.start) * t + side);
            branch.normals.push_back({0.0f, 1.0f, 0.0f});
            branch.uvs.push_back({0.0f, 0.0f});
        }
        branch.indices = {0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4};
        model.branches.push_back(std::move(branch));
    }
    return model;
}

// A rigid motion: x -> rotation * x + translation.
struct Pose
{
    float3 r[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}; // rows
    float3 t{};
    float3 Apply(float3 x) const { return float3(hlsl::dot(r[0], x), hlsl::dot(r[1], x), hlsl::dot(r[2], x)) + t; }
    Pose Then(const Pose& outer) const // outer after this
    {
        Pose out;
        for (int i = 0; i < 3; ++i)
        {
            const float3 column[3] = {{r[0].x, r[1].x, r[2].x}, {r[0].y, r[1].y, r[2].y}, {r[0].z, r[1].z, r[2].z}};
            out.r[i] = float3(hlsl::dot(outer.r[i], column[0]), hlsl::dot(outer.r[i], column[1]),
                              hlsl::dot(outer.r[i], column[2]));
        }
        out.t = outer.Apply(t);
        return out;
    }
};

// A turn by `angle` about the unit `axis` through `pivot`.
Pose TurnAbout(float3 pivot, float3 axis, float angle)
{
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    const float k = 1.0f - c;
    Pose p;
    p.r[0] = {c + axis.x * axis.x * k, axis.x * axis.y * k - axis.z * s, axis.x * axis.z * k + axis.y * s};
    p.r[1] = {axis.y * axis.x * k + axis.z * s, c + axis.y * axis.y * k, axis.y * axis.z * k - axis.x * s};
    p.r[2] = {axis.z * axis.x * k - axis.y * s, axis.z * axis.y * k + axis.x * s, c + axis.z * axis.z * k};
    p.t = pivot - p.Apply(pivot);
    return p;
}

} // namespace

// The bones' proportions: lengths and depths as made, a bone's reach holding its descendants', the bones of a limb
// swaying together, slender limbs turning further and thick short ones swaying slower.
TEST(Forest_PlantBonesMeasureTheirBranches)
{
    const renderer::PlantModel model = RandomTree(40, 7);
    const std::vector<renderer::PlantBoneMotion> motion = renderer::AnalyzePlantBones(model);
    EXPECT(motion.size() == model.bones.size());
    std::vector<float> limbLength(motion.size(), 0.0f);
    for (size_t b = 0; b < model.bones.size(); ++b)
    {
        const renderer::PlantBone& bone = model.bones[b];
        EXPECT(std::abs(motion[b].length - hlsl::length(bone.end - bone.start)) < 1e-5f);
        EXPECT(motion[b].maxAngle > 0.0f && motion[b].maxAngle <= 0.35f);
        EXPECT(motion[b].frequency >= 0.15f && motion[b].frequency <= 2.5f);
        EXPECT(motion[b].mass > 0.0f);
        EXPECT(motion[b].limb <= b && motion[motion[b].limb].limb == motion[b].limb);
        EXPECT(motion[b].frequency == motion[motion[b].limb].frequency);
        limbLength[motion[b].limb] += motion[b].length;
        if (bone.parent != renderer::kNoBone)
        {
            const renderer::PlantBone& parent = model.bones[bone.parent];
            EXPECT(motion[b].depth == motion[bone.parent].depth + 1);
            EXPECT(motion[bone.parent].reach + 1e-4f >= hlsl::length(bone.start - parent.start) + motion[b].reach);
            EXPECT(motion[bone.parent].mass > motion[b].mass);
            // A limb goes on from its parent's end.
            EXPECT(motion[b].limb == b ||
                   (motion[b].limb == motion[bone.parent].limb &&
                    hlsl::length(bone.start - parent.end) <= 0.05f * motion[bone.parent].length + 0.01f));
        }
    }
    // A limb's angle is shared by its bones by their lengths; the trunk is the thickest; of any two limbs the more
    // slender turns further, the stiffer sways faster.
    const auto limbAngle = [&](size_t b) { return motion[b].maxAngle * limbLength[motion[b].limb] / motion[b].length; };
    for (size_t b = 0; b < motion.size(); ++b)
    {
        EXPECT(std::abs(limbAngle(b) - limbAngle(motion[b].limb)) <= 1e-4f + 1e-3f * limbAngle(b));
    }
    for (size_t a = 1; a < motion.size(); ++a)
    {
        EXPECT(motion[0].radius >= motion[a].radius);
        for (size_t b = 1; b < motion.size(); ++b)
        {
            if (motion[a].limb != a || motion[b].limb != b)
            {
                continue;
            }
            const bool roots = model.bones[a].parent == renderer::kNoBone || model.bones[b].parent == renderer::kNoBone;
            if (!roots && limbLength[a] / motion[a].radius > limbLength[b] / motion[b].radius)
            {
                EXPECT(limbAngle(a) >= limbAngle(b) * 0.999f);
            }
            if (motion[a].radius / (limbLength[a] * limbLength[a]) > motion[b].radius / (limbLength[b] * limbLength[b]))
            {
                EXPECT(motion[a].frequency >= motion[b].frequency);
            }
        }
    }
}

// Limbs: a bone that starts at its parent's end and points the way it does goes on with the parent's limb (the
// straightest of such children); one that starts along its parent, or turns away from it, starts a limb of its own.
TEST(Forest_PlantLimbsBendAsOne)
{
    renderer::PlantModel model;
    model.name = "limbs";
    const auto add = [&](u32 parent, float3 start, float3 end)
    {
        model.bones.push_back({parent, start, end});
        renderer::PlantBranch branch;
        branch.bone = u32(model.bones.size() - 1);
        const float3 side = hlsl::normalize(hlsl::cross(end - start, float3(0.3f, 0.2f, 1.0f))) * 0.05f;
        for (u32 i = 0; i < 4; ++i)
        {
            branch.positions.push_back((i < 2 ? start : end) + ((i & 1) != 0 ? side : -side));
            branch.normals.push_back({0.0f, 1.0f, 0.0f});
            branch.uvs.push_back({0.0f, 0.0f});
        }
        branch.indices = {0, 1, 2, 1, 3, 2};
        model.branches.push_back(std::move(branch));
    };
    add(renderer::kNoBone, {0, 0, 0}, {0, 2, 0}); // 0: the trunk
    add(0, {0, 2, 0}, {0, 4, 0.1f});              // 1: goes on
    add(1, {0, 4, 0.1f}, {0, 6, 0.1f});           // 2: goes on
    add(1, {0, 4, 0.1f}, {1.5f, 4.3f, 0.1f});     // 3: at the end, but turned away
    add(0, {0, 1, 0}, {1, 1.5f, 0});              // 4: along the trunk
    add(4, {1, 1.5f, 0}, {2, 2.2f, 0});           // 5: goes on with 4
    add(4, {1, 1.5f, 0}, {1.9f, 1.7f, 0});        // 6: also at 4's end, less straight than 5
    const std::vector<renderer::PlantBoneMotion> motion = renderer::AnalyzePlantBones(model);
    const std::vector<u32> limbs = {0, 0, 0, 3, 4, 4, 6};
    for (size_t b = 0; b < limbs.size(); ++b)
    {
        EXPECT(motion[b].limb == limbs[b]);
    }
    // The trunk's three bones share its angle by their lengths, and its frequency.
    EXPECT(std::abs(motion[0].maxAngle / motion[0].length - motion[2].maxAngle / motion[2].length) < 1e-6f);
    EXPECT(motion[0].frequency == motion[1].frequency && motion[1].frequency == motion[2].frequency);
    EXPECT(motion[4].frequency == motion[5].frequency);
}

// The merge schedule: every bone but the first merged once, in the order of their arcs; and the arcs bound what
// freezing moves: posed with every bone turned at most its largest angle, about any axis, no point of a group moved
// rigidly with its root lies further from where its own bones put it than the arc of the merges that made the group.
TEST(Forest_PlantMergeArcsBoundTheFrozenMotion)
{
    const renderer::PlantModel model = RandomTree(48, 3);
    const std::vector<renderer::PlantBoneMotion> motion = renderer::AnalyzePlantBones(model);
    const renderer::PlantMergeSchedule schedule = renderer::MakePlantMergeSchedule(model, motion);
    EXPECT(schedule.bones.size() == model.bones.size() - 1);
    EXPECT(std::set<u32>(schedule.bones.begin(), schedule.bones.end()).size() == schedule.bones.size());
    EXPECT(std::is_sorted(schedule.arcs.begin(), schedule.arcs.end()));
    EXPECT(schedule.frozenArc == schedule.arcs.back());
    const std::vector<u32> none = schedule.GroupRoots(model, -1.0f);
    const std::vector<u32> all = schedule.GroupRoots(model, schedule.frozenArc);
    for (u32 b = 0; b < model.bones.size(); ++b)
    {
        EXPECT(none[b] == b && all[b] == 0);
    }
    std::mt19937 random(11);
    std::uniform_real_distribution<float> signedUnit(-1.0f, 1.0f);
    for (size_t level = 0; level < schedule.arcs.size(); level += 5)
    {
        const float arc = schedule.arcs[level];
        const std::vector<u32> roots = schedule.GroupRoots(model, arc);
        float worst = 0.0f;
        for (u32 pose = 0; pose < 16; ++pose)
        {
            std::vector<Pose> bones(model.bones.size());
            for (size_t b = 0; b < bones.size(); ++b)
            {
                const float3 axis =
                    hlsl::normalize(float3(signedUnit(random), signedUnit(random), signedUnit(random)) + 1e-3f);
                const float angle = motion[b].maxAngle * (pose == 0 ? 1.0f : signedUnit(random));
                const Pose own = TurnAbout(model.bones[b].start, axis, angle);
                const u32 parent = model.bones[b].parent;
                bones[b] = parent == renderer::kNoBone ? own : own.Then(bones[parent]);
            }
            for (const renderer::PlantBranch& branch : model.branches)
            {
                for (const float3& p : branch.positions)
                {
                    worst =
                        std::max(worst, hlsl::length(bones[branch.bone].Apply(p) - bones[roots[branch.bone]].Apply(p)));
                }
            }
        }
        EXPECT(worst <= arc * 1.0001f + 1e-5f);
    }
}

namespace
{

// A twig of leaves: `count` small quads tilted a little about a mean normal, scattered over a disc of 15 cm, and a stem
// of a few long thin triangles.
struct LeafCluster
{
    std::vector<float3> positions;
    std::vector<float3> normals;
    std::vector<hlsl::float2> uvs;
    std::vector<u32> indices;
    float3 mean{0.0f, 1.0f, 0.0f};
    renderer::PlantCardSource Source() const { return {positions, normals, uvs, indices, {}}; }
};

LeafCluster MakeLeafCluster(u32 count, u32 seed)
{
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    LeafCluster c;
    for (u32 i = 0; i < count; ++i)
    {
        const float angle = unit(random) * 6.2831853f;
        const float radius = 0.15f * std::sqrt(unit(random));
        const float3 at(radius * std::cos(angle), 0.02f * (unit(random) - 0.5f), radius * std::sin(angle));
        const float3 n = hlsl::normalize(c.mean + float3(unit(random) - 0.5f, 0.0f, unit(random) - 0.5f) * 0.3f);
        const float3 t = hlsl::normalize(hlsl::cross(n, float3(0.0f, 0.0f, 1.0f)));
        const float3 b = hlsl::cross(n, t);
        const u32 base = u32(c.positions.size());
        const float s = 0.02f;
        const float3 corners[4] = {at - t * s - b * s, at + t * s - b * s, at + t * s + b * s, at - t * s + b * s};
        for (u32 k = 0; k < 4; ++k)
        {
            c.positions.push_back(corners[k]);
            c.normals.push_back(n);
            c.uvs.push_back({float(k & 1), float(k >> 1)});
        }
        for (u32 index : {0u, 1u, 2u, 0u, 2u, 3u})
        {
            c.indices.push_back(base + index);
        }
    }
    return c;
}

// The record pair of fragment `fragment` of card triangle `triangle` (its front record; the back one follows), ~0u
// where it holds none.
u32 RecordPair(const renderer::PlantCards& cards, u32 triangle, u32 fragment)
{
    const u32 word = cards.maskOffsets[triangle] + fragment / 32;
    u32 prefix = 0;
    for (u32 w = cards.maskOffsets[triangle]; w < word; ++w)
    {
        prefix += u32(std::popcount(cards.masks[w]));
    }
    return gpu::PlantCardRecordIndex(cards.masks[word], prefix, cards.recordBase[triangle], fragment % 32);
}

} // namespace

// Cards of a leaf cluster: the flat cluster keeps one card a box, its micromap opaque over as much of the card as the
// leaves cover seen along its normal, and a hit on an opaque micro-triangle finds its fragment's records (the curve,
// the sparse mask) with the leaves' normal; a handful of triangles are kept as they are.
TEST(Forest_PlantCardsCoverWhatTheyStandFor)
{
    const LeafCluster cluster = MakeLeafCluster(300, 5);
    renderer::PlantCardSettings settings;
    const renderer::PlantCards cards = renderer::MakePlantCards(cluster.Source(), settings);
    EXPECT(cards.boxes >= 1 && cards.keptTriangles.empty());
    EXPECT(cards.Triangles() == 2 * cards.boxes); // flat boxes: a card each
    EXPECT(cards.levels.size() == cards.Triangles() && cards.fragmentLevels.size() == cards.Triangles() &&
           cards.maskOffsets.size() == cards.Triangles() && cards.opacityOffsets.size() == cards.Triangles() &&
           cards.recordBase.size() == cards.Triangles());
    // Coverage: the leaves' projected area (overlaps counted once) against the opaque share of the cards, estimated by
    // the same points on both.
    std::mt19937 random(9);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    u32 opaque = 0;
    u32 total = 0;
    float worstNormal = 1.0f;
    u32 missingRecords = 0;
    for (u32 t = 0; t < cards.Triangles(); ++t)
    {
        const float3 p0 = cards.positions[t * 3];
        const float3 p1 = cards.positions[t * 3 + 1];
        const float3 p2 = cards.positions[t * 3 + 2];
        const float3 frameT = hlsl::normalize(p1 - p0);
        const float3 frameN = hlsl::normalize(hlsl::cross(p1 - p0, p2 - p0));
        const float3 frameB = hlsl::cross(frameN, frameT);
        const u32 micro = 1u << (2 * cards.levels[t]);
        for (u32 i = 0; i < micro; ++i)
        {
            opaque += cards.Opaque(t, i) ? 1u : 0u;
        }
        total += micro;
        for (u32 sample = 0; sample < 4000; ++sample)
        {
            float b1 = unit(random);
            float b2 = unit(random);
            if (b1 + b2 > 1.0f)
            {
                b1 = 1.0f - b1;
                b2 = 1.0f - b2;
            }
            const u32 index = gpu::OpacityMicroTriangleIndex({b1, b2}, cards.levels[t]);
            if (!cards.Opaque(t, index))
            {
                continue;
            }
            const u32 pair = RecordPair(cards, t, index >> (2 * (cards.levels[t] - cards.fragmentLevels[t])));
            if (pair == ~0u)
            {
                ++missingRecords;
                continue;
            }
            for (u32 side = 0; side < 2; ++side)
            {
                const float3 local = gpu::PlantDecodeCardRecordNormal(cards.records[pair * 2 + side].normal);
                const float3 n = frameT * local.x + frameB * local.y + frameN * local.z;
                worstNormal = std::min(worstNormal, std::abs(hlsl::dot(n, cluster.mean)));
            }
        }
    }
    EXPECT(missingRecords == 0);
    EXPECT(worstNormal > 0.9f); // the leaves lean at most some 20 degrees
    // The leaves cover some of the disc of the box: the micromap neither empty nor full.
    const float share = float(opaque) / float(total);
    EXPECT(share > 0.1f && share < 0.95f);

    // Few triangles: kept.
    const LeafCluster few = MakeLeafCluster(5, 2);
    const renderer::PlantCards kept = renderer::MakePlantCards(few.Source(), settings);
    EXPECT(kept.Triangles() == 0 && kept.keptTriangles.size() == 10);
}

// A plant's bounds cards: three cards about its box, each with records wherever its micromap is opaque, the one
// across the leaves' mean normal showing them as they lie; also at levels whose fragment masks take several words.
TEST(Forest_PlantBoundsCardsSeeThePlant)
{
    const LeafCluster cluster = MakeLeafCluster(300, 5);
    float3 lo(1e30f, 1e30f, 1e30f);
    float3 hi(-1e30f, -1e30f, -1e30f);
    for (const float3& p : cluster.positions)
    {
        lo = hlsl::min(lo, p);
        hi = hlsl::max(hi, p);
    }
    renderer::PlantCardSettings fine;
    fine.level = 7;
    fine.fragmentLevel = 5;
    for (const renderer::PlantCardSettings& settings : {renderer::PlantCardSettings{}, fine})
    {
        const renderer::PlantCards cards =
            renderer::MakePlantBoundsCards(lo, hi, settings,
                                           [&](const renderer::PlantTriangleSink& sink)
                                           {
                                               for (size_t i = 0; i < cluster.indices.size(); i += 3)
                                               {
                                                   float3 p[3];
                                                   float3 n[3];
                                                   hlsl::float2 uv[3];
                                                   for (u32 c = 0; c < 3; ++c)
                                                   {
                                                       p[c] = cluster.positions[cluster.indices[i + c]];
                                                       n[c] = cluster.normals[cluster.indices[i + c]];
                                                       uv[c] = cluster.uvs[cluster.indices[i + c]];
                                                   }
                                                   sink(p, n, uv, 0u);
                                               }
                                           });
        EXPECT(cards.Triangles() == 6 && cards.boxes == 1 && cards.keptTriangles.empty());
        EXPECT(cards.levels[0] == settings.level && cards.fragmentLevels[0] == settings.fragmentLevel);
        const u32 micro = 1u << (2 * settings.level);
        const u32 fragmentMicro = 1u << (2 * (settings.level - settings.fragmentLevel));
        u32 missingRecords = 0;
        float worstNormal = 1.0f;
        u32 opaqueAcross = 0;
        for (u32 t = 0; t < cards.Triangles(); ++t)
        {
            const float3 p0 = cards.positions[t * 3];
            const float3 p1 = cards.positions[t * 3 + 1];
            const float3 p2 = cards.positions[t * 3 + 2];
            const float3 frameT = hlsl::normalize(p1 - p0);
            const float3 frameN = hlsl::normalize(hlsl::cross(p1 - p0, p2 - p0));
            const float3 frameB = hlsl::cross(frameN, frameT);
            for (u32 i = 0; i < micro; ++i)
            {
                if (!cards.Opaque(t, i))
                {
                    continue;
                }
                const u32 pair = RecordPair(cards, t, i / fragmentMicro);
                if (pair == ~0u)
                {
                    ++missingRecords;
                    continue;
                }
                if (std::abs(frameN.y) > 0.99f)
                {
                    ++opaqueAcross;
                    for (u32 side = 0; side < 2; ++side)
                    {
                        const float3 local = gpu::PlantDecodeCardRecordNormal(cards.records[pair * 2 + side].normal);
                        const float3 n = frameT * local.x + frameB * local.y + frameN * local.z;
                        worstNormal = std::min(worstNormal, std::abs(hlsl::dot(n, cluster.mean)));
                    }
                }
            }
        }
        EXPECT(missingRecords == 0);
        EXPECT(opaqueAcross > micro / 2); // the leaves cover most of the disc's box, seen from above
        EXPECT(worstNormal > 0.9f);
    }
    // Upright: three cards through the vertical axis, 60 degrees apart, each as wide as the box seen along its normal,
    // with records wherever their micromaps are opaque.
    const renderer::PlantCards upright = renderer::MakePlantBoundsCards(
        lo, hi, {},
        [&](const renderer::PlantTriangleSink& sink)
        {
            for (size_t i = 0; i < cluster.indices.size(); i += 3)
            {
                float3 p[3];
                float3 n[3];
                hlsl::float2 uv[3];
                for (u32 c = 0; c < 3; ++c)
                {
                    p[c] = cluster.positions[cluster.indices[i + c]];
                    n[c] = cluster.normals[cluster.indices[i + c]];
                    uv[c] = cluster.uvs[cluster.indices[i + c]];
                }
                sink(p, n, uv, 0u);
            }
        },
        renderer::PlantBoundsCards::Upright);
    EXPECT(upright.Triangles() == 6);
    u32 uprightMissing = 0;
    u32 uprightOpaque = 0;
    for (u32 t = 0; t < upright.Triangles(); ++t)
    {
        const float3 p0 = upright.positions[t * 3];
        const float3 p1 = upright.positions[t * 3 + 1];
        const float3 p2 = upright.positions[t * 3 + 2];
        const float3 frameN = hlsl::normalize(hlsl::cross(p1 - p0, p2 - p0));
        EXPECT(std::abs(frameN.y) < 1e-4f);
        for (const float3& p : {p0, p1, p2})
        {
            EXPECT(p.y >= lo.y - 1e-4f && p.y <= hi.y + 1e-4f);
        }
        const u32 fragmentMicro = 1u << (2 * (upright.levels[t] - upright.fragmentLevels[t]));
        for (u32 i = 0; i < (1u << (2 * upright.levels[t])); ++i)
        {
            if (upright.Opaque(t, i))
            {
                ++uprightOpaque;
                uprightMissing += RecordPair(upright, t, i / fragmentMicro) == ~0u ? 1u : 0u;
            }
        }
    }
    EXPECT(uprightOpaque > 0 && uprightMissing == 0);
}

namespace
{

// The share of parallel rays along `d` through a sphere about `centre` (radius `radius`) that a set of triangles
// stops, each triangle asked by `stops(t, b1, b2)` whether it stops a ray that meets it at those barycentrics.
float StoppedShare(std::span<const float3> corners, float3 centre, float radius, float3 d,
                   const std::function<bool(u32, float, float)>& stops)
{
    const float3 helper = std::abs(d.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    const float3 u = hlsl::normalize(hlsl::cross(helper, d));
    const float3 v = hlsl::cross(d, u);
    constexpr u32 kSide = 48;
    u32 stopped = 0;
    u32 rays = 0;
    for (u32 y = 0; y < kSide; ++y)
    {
        for (u32 x = 0; x < kSide; ++x)
        {
            const float a = (2.0f * (float(x) + 0.5f) / float(kSide) - 1.0f) * radius;
            const float b = (2.0f * (float(y) + 0.5f) / float(kSide) - 1.0f) * radius;
            if (a * a + b * b > radius * radius)
            {
                continue;
            }
            ++rays;
            const float3 origin = centre - d * (2.0f * radius) + u * a + v * b;
            for (u32 t = 0; t < corners.size() / 3; ++t)
            {
                const float3 e1 = corners[t * 3 + 1] - corners[t * 3];
                const float3 e2 = corners[t * 3 + 2] - corners[t * 3];
                const float3 q = hlsl::cross(d, e2);
                const float det = hlsl::dot(e1, q);
                if (std::abs(det) < 1e-12f)
                {
                    continue;
                }
                const float3 s = origin - corners[t * 3];
                const float b1 = hlsl::dot(s, q) / det;
                const float3 r = hlsl::cross(s, e1);
                const float b2 = hlsl::dot(d, r) / det;
                if (b1 < 0.0f || b2 < 0.0f || b1 + b2 > 1.0f || stops(t, b1, b2) == false)
                {
                    continue;
                }
                ++stopped;
                break;
            }
        }
    }
    return float(stopped) / float(rays);
}

} // namespace

// Cards stop about as many rays as the leaves they stand for, from any direction: a leaf counts on each card of its box
// by how much it faces it (PlantCards.h), not on all three in full.
TEST(Forest_PlantCardsStopWhatTheLeavesStop)
{
    // Leaves in every orientation in a box about 0.3 m wide, some half of it covered seen from any side.
    std::mt19937 random(3);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    LeafCluster leaves;
    for (u32 i = 0; i < 110; ++i)
    {
        const float3 at(0.3f * (unit(random) - 0.5f), 0.3f * (unit(random) - 0.5f), 0.3f * (unit(random) - 0.5f));
        const float z = 2.0f * unit(random) - 1.0f;
        const float phi = 6.2831853f * unit(random);
        const float3 n(std::sqrt(1.0f - z * z) * std::cos(phi), z, std::sqrt(1.0f - z * z) * std::sin(phi));
        const float3 t = hlsl::normalize(hlsl::cross(n, std::abs(n.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0)));
        const float3 b = hlsl::cross(n, t);
        const u32 base = u32(leaves.positions.size());
        const float s = 0.02f;
        for (const float3& corner : {at - t * s - b * s, at + t * s - b * s, at + t * s + b * s, at - t * s + b * s})
        {
            leaves.positions.push_back(corner);
            leaves.normals.push_back(n);
            leaves.uvs.push_back({0.5f, 0.5f});
        }
        for (u32 index : {0u, 1u, 2u, 0u, 2u, 3u})
        {
            leaves.indices.push_back(base + index);
        }
    }
    renderer::PlantCardSettings settings;
    settings.boxSize = 1.0f; // one box (its axes the leaves' principal axes, 0.3 - 0.5 m along them)
    const renderer::PlantCards cards = renderer::MakePlantCards(leaves.Source(), settings);
    EXPECT(cards.boxes == 1 && cards.Triangles() == 6 && cards.keptTriangles.empty());
    std::vector<float3> corners;
    for (u32 i : leaves.indices)
    {
        corners.push_back(leaves.positions[i]);
    }
    float sumLeaves = 0.0f;
    float sumCards = 0.0f;
    float worst = 1.0f;
    float best = 1.0f;
    for (u32 k = 0; k < 13; ++k)
    {
        // Along the axes, the faces' diagonals and the space diagonals of some frame turned from the box's.
        const float3 directions[13] = {{1, 0, 0}, {0, 1, 0},  {0, 0, 1}, {1, 1, 0},  {1, -1, 0}, {1, 0, 1}, {1, 0, -1},
                                       {0, 1, 1}, {0, 1, -1}, {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {-1, 1, 1}};
        const float3 d = hlsl::normalize(directions[k] + float3(0.05f, 0.03f, 0.02f));
        const float byLeaves = StoppedShare(corners, {}, 0.3f, d, [](u32, float, float) { return true; });
        const float byCards =
            StoppedShare(cards.positions, {}, 0.3f, d, [&](u32 t, float b1, float b2)
                         { return cards.Opaque(t, gpu::OpacityMicroTriangleIndex({b1, b2}, cards.levels[t])); });
        sumLeaves += byLeaves;
        sumCards += byCards;
        worst = std::min(worst, byCards / byLeaves);
        best = std::max(best, byCards / byLeaves);
    }
    const float ratio = sumCards / sumLeaves;
    std::printf("  cards stop %.3f of what the leaves stop (directions %.3f - %.3f), leaves %.3f\n", ratio, worst, best,
                sumLeaves / 13.0f);
    EXPECT(ratio > 0.85f && ratio < 1.15f);
    EXPECT(worst > 0.65f && best < 1.35f);
}

namespace
{

// RandomTree's bones and branches (material 0) with a leaf cluster's template (material 1) at the end of every bone but
// the trunk, turned about the vertical and scaled a little.
renderer::PlantModel LeafyTree(u32 bones, u32 seed)
{
    renderer::PlantModel model = RandomTree(bones, seed);
    model.materials.resize(2);
    const LeafCluster cluster = MakeLeafCluster(120, seed);
    renderer::PlantTemplate leaves;
    leaves.name = "leaves";
    leaves.material = 1;
    leaves.positions = cluster.positions;
    leaves.normals = cluster.normals;
    leaves.uvs = cluster.uvs;
    leaves.indices = cluster.indices;
    model.templates.push_back(std::move(leaves));
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (u32 b = 1; b < bones; ++b)
    {
        renderer::PlantTwig twig;
        twig.bone = b;
        twig.position = model.bones[b].end;
        const float angle = unit(random) * 6.2831853f;
        twig.rotation = {0.0f, std::sin(angle * 0.5f), 0.0f, std::cos(angle * 0.5f)};
        twig.scale = 0.8f + 0.4f * unit(random);
        model.twigs.push_back(twig);
    }
    model.boundsMin = float3(1e30f, 1e30f, 1e30f);
    model.boundsMax = float3(-1e30f, -1e30f, -1e30f);
    const auto grow = [&](float3 p)
    {
        model.boundsMin = hlsl::min(model.boundsMin, p);
        model.boundsMax = hlsl::max(model.boundsMax, p);
    };
    for (const renderer::PlantBranch& branch : model.branches)
    {
        for (const float3& p : branch.positions)
        {
            grow(p);
        }
    }
    for (const renderer::PlantTwig& twig : model.twigs)
    {
        for (const float3& p : model.templates[0].positions)
        {
            grow(renderer::PlaceTwigPoint(twig, p));
        }
    }
    return model;
}

} // namespace

// A plant's levels of detail: drawn from further each, in fewer motion groups and fewer triangles than the model; the
// leaves become cards (whose triangles name cards of their material's table, all three corners the same) and the last
// level the plant's three bounds cards, rigid; nothing lies further out than a card box beyond the plant.
TEST(Forest_PlantLodsCoarsenWithDistance)
{
    const renderer::PlantModel model = LeafyTree(40, 7);
    const renderer::PlantLodSettings settings;
    const renderer::PlantLods lods = renderer::MakePlantLods(model, settings);
    EXPECT(lods.levels.size() >= 3);
    const u64 full = model.BranchTriangles() + model.TwigTriangles();
    size_t groups = model.bones.size();
    float distance = 0.0f;
    u32 wrongCards = 0;
    u32 outside = 0;
    for (const renderer::PlantLodLevel& level : lods.levels)
    {
        EXPECT(level.distance > distance);
        distance = level.distance;
        EXPECT(!level.groupRoots.empty() && level.groupRoots.size() <= groups);
        groups = level.groupRoots.size();
        EXPECT(level.Triangles() < full);
        const float margin = 2.0f * level.error * settings.ommScale * 1.2f;
        for (const renderer::PlantLodPart& part : level.parts)
        {
            EXPECT(part.group < level.groupRoots.size());
            EXPECT(part.material == renderer::kPlantCardPart || part.material < model.materials.size());
            EXPECT(part.indices.size() % 3 == 0);
            u32 cardTriangles = 0;
            for (size_t i = 0; i < part.indices.size(); i += 3)
            {
                const gpu::Vertex& v = part.vertices[part.indices[i]];
                const bool card = v.v == gpu::kPlantCardMarker;
                cardTriangles += card ? 1u : 0u;
                wrongCards += card != (part.material == renderer::kPlantCardPart) ? 1u : 0u;
                for (u32 c = 0; c < 3; ++c)
                {
                    const gpu::Vertex& corner = part.vertices[part.indices[i + c]];
                    if (card &&
                        (corner.v != gpu::kPlantCardMarker || corner.u != v.u || u32(v.u) >= lods.cards.Triangles()))
                    {
                        ++wrongCards;
                    }
                    const float3 below = model.boundsMin - corner.position;
                    const float3 above = corner.position - model.boundsMax;
                    outside += std::max({below.x, below.y, below.z, above.x, above.y, above.z}) > margin ? 1u : 0u;
                }
            }
            EXPECT(cardTriangles == part.cardTriangles);
        }
    }
    EXPECT(wrongCards == 0 && outside == 0);
    EXPECT(lods.levels[0].CardTriangles() > 0 && lods.levels[0].Triangles() * 4 < full);
    const renderer::PlantLodLevel& last = lods.levels.back();
    EXPECT(last.bounds && last.groupRoots.size() == 1 && last.Triangles() == 6 && last.CardTriangles() == 6);
    // The bounds cards' fragments a pixel or so where they begin (32 pixels tall: 2^5 fragments across), their
    // micromaps two levels finer; the twigs' cards at the settings' levels.
    const u32 boundsCard = u32(last.parts[0].vertices[0].u);
    EXPECT(lods.cards.fragmentLevels[boundsCard] == 5 && lods.cards.levels[boundsCard] == 7);
    EXPECT(lods.cards.fragmentLevels[0] == settings.fragmentLevel && lods.cards.levels[0] == settings.micromapLevel);
}

namespace
{

// A leaf cluster's cards as one mesh of card triangles and a plain triangle, its material naming the cards' table.
renderer::SceneDesc PlantCardScene()
{
    renderer::SceneDesc desc;
    desc.name = "plantcards";
    const LeafCluster cluster = MakeLeafCluster(300, 5);
    auto cards = std::make_shared<renderer::PlantCards>(renderer::MakePlantCards(cluster.Source()));
    renderer::Material leaf;
    leaf.name = "Leaf";
    leaf.plantCards = 0;
    desc.materials.push_back(leaf);
    renderer::Mesh mesh;
    mesh.name = "Cards";
    for (u32 t = 0; t < cards->Triangles(); ++t)
    {
        for (u32 c = 0; c < 3; ++c)
        {
            mesh.indices.push_back(u32(mesh.vertices.size()));
            mesh.vertices.push_back({cards->positions[t * 3 + c], float(t), {0.0f, 1.0f, 0.0f}, gpu::kPlantCardMarker});
        }
    }
    for (const float3& p : {float3(0.0f, -0.1f, 0.0f), float3(0.1f, -0.1f, 0.0f), float3(0.0f, -0.1f, 0.1f)})
    {
        mesh.indices.push_back(u32(mesh.vertices.size()));
        mesh.vertices.push_back({p, 0.0f, {0.0f, 1.0f, 0.0f}, 0.0f});
    }
    desc.meshes.push_back(std::move(mesh));
    desc.instances.push_back({.name = "Cards", .mesh = 0, .material = 0});
    desc.plantCards.push_back(std::move(cards));
    desc.camera.position = {0.0f, 0.6f, 0.6f};
    desc.camera.pitch = -0.78f;
    return desc;
}

} // namespace

// A mesh of plant cards links each card triangle to its card's micromap (as baked, opaque or transparent, never
// unknown) and its other triangles to none (opaque); the scene builds them before the BLAS and renders without errors.
TEST(Forest_PlantCardSceneLinksTheirMicromaps)
{
    const renderer::SceneDesc desc = PlantCardScene();
    EXPECT(renderer::Validate(desc).empty());
    const renderer::PlantCards& cards = *desc.plantCards[0];
    const renderer::OpacityMicromaps baked = renderer::BakeOpacityMicromaps(desc);
    EXPECT(baked.indices.size() == 1 && baked.indices[0].size() == cards.Triangles() + 1);
    EXPECT(baked.descs.size() == cards.Triangles());
    EXPECT(baked.microTriangles[rhi::kOpacityMicromapUnknownOpaque] == 0 &&
           baked.microTriangles[rhi::kOpacityMicromapUnknownTransparent] == 0);
    for (u32 t = 0; t < cards.Triangles(); ++t)
    {
        EXPECT(baked.indices[0][t] == i32(t));
        const rhi::OpacityMicromapDesc& d = baked.descs[t];
        EXPECT(d.level == cards.levels[t]);
        for (u32 i = 0; i < (1u << (2 * cards.levels[t])); i += 7)
        {
            const u32 state = (baked.data[d.byteOffset + i / 4] >> ((i & 3u) * 2u)) & 3u;
            EXPECT(state == (cards.Opaque(t, i) ? rhi::kOpacityMicromapOpaque : rhi::kOpacityMicromapTransparent));
        }
    }
    EXPECT(baked.indices[0].back() == rhi::kOpacityMicromapFullyOpaque);
    // The table the any-hit shader and the raster read where no micromap does: the same states, levels and records,
    // found as PlantCards.hlsli finds them.
    const std::vector<u32> words = renderer::PlantCardTableWords(cards);
    EXPECT(words[0] == cards.Triangles());
    u32 wrongBits = 0;
    u32 wrongRecords = 0;
    for (u32 t = 0; t < cards.Triangles(); ++t)
    {
        const u32* entry = &words[(gpu::kPlantCardTableHeader + 16u * t) / 4];
        EXPECT((entry[3] & 255u) == cards.levels[t] && ((entry[3] >> 8) & 255u) == cards.fragmentLevels[t]);
        for (u32 i = 0; i < (1u << (2 * cards.levels[t])); ++i)
        {
            wrongBits += ((words[entry[2] / 4 + i / 32] >> (i % 32)) & 1u) != (cards.Opaque(t, i) ? 1u : 0u) ? 1u : 0u;
        }
        for (u32 f = 0; f < (1u << (2 * cards.fragmentLevels[t])); ++f)
        {
            const u32 mask = (entry[0] + 8u * (f >> 5)) / 4;
            const u32 pair = gpu::PlantCardRecordIndex(words[mask], words[mask + 1], entry[1], f & 31u);
            wrongRecords += pair != RecordPair(cards, t, f) ? 1u : 0u;
            if (pair != ~0u)
            {
                const u32 at = words[1] / 4 + pair * 4;
                wrongRecords +=
                    words[at] != cards.records[pair * 2].normal || words[at + 3] != cards.records[pair * 2 + 1].uv ? 1u
                                                                                                                   : 0u;
            }
        }
    }
    EXPECT(wrongBits == 0 && wrongRecords == 0);

    Headless h({"raytracing", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, PlantCardScene());
    h.camera = h.scene->Desc().camera;
    std::vector<std::string> commands;
    for (int frame = 0; frame < 2; ++frame)
    {
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        commands.insert(commands.end(), result.commands.begin(), result.commands.end());
    }
    const auto at = [&](std::string_view needle) {
        return std::ranges::find_if(commands,
                                    [&](const std::string& l) { return l.find(needle) != std::string::npos; });
    };
    EXPECT(at("BuildOpacityMicromapArray") != commands.end());
    EXPECT(at("BuildOpacityMicromapArray") < at("BuildBlas blas 'Cards.BLAS'"));
}

namespace
{

// Maps of 64 x 64 texels over 640 m: the large plants' density rising along x on the right half, the medium plants'
// over rows below 48, the ground cover's everywhere; a road along row 10, rock in the corner of rows and columns 56 on.
renderer::ForestMaps TestForestMaps()
{
    renderer::ForestMaps maps;
    maps.size = 64;
    maps.terrainSize = 640.0f;
    const size_t texels = size_t(maps.size) * maps.size;
    maps.high.assign(texels, 0);
    maps.medium.assign(texels, 0);
    maps.low.assign(texels, 0);
    std::vector<u8> road(texels, 0);
    std::vector<u8> rock(texels, 0);
    for (u32 r = 0; r < maps.size; ++r)
    {
        for (u32 c = 0; c < maps.size; ++c)
        {
            const size_t t = size_t(r) * maps.size + c;
            maps.high[t] = c >= 32 ? u8(4 * (c - 32) + 1) : 0;
            maps.medium[t] = r < 48 ? 100 : 0;
            maps.low[t] = 60;
            road[t] = r == 10 ? 255 : 0;
            rock[t] = r >= 56 && c >= 56 ? 255 : 0;
        }
    }
    maps.ClassGround(road, rock);
    return maps;
}

// Gentle slopes (at most 0.5), the same bits everywhere.
float TestForestGround(float x, float z)
{
    return 0.25f * x + 0.001f * z * z;
}

const std::array<std::vector<u32>, renderer::kPlantCategories> kTestForestModels = {
    std::vector<u32>{0, 1}, std::vector<u32>{2}, std::vector<u32>{3, 4, 5}, std::vector<u32>{6, 7}};

// Whether ground `g` holds class k's plants (ForestPlacement.h).
bool TestHolds(renderer::ForestGround g, size_t k)
{
    using G = renderer::ForestGround;
    switch (renderer::PlantCategory(k))
    {
    case renderer::PlantCategory::Large: return g == G::High;
    case renderer::PlantCategory::Medium: return g == G::High || g == G::Medium;
    default: return g == G::High || g == G::Medium || g == G::Low;
    }
}

// A hash of every plant's bits and of the classes' starts, to see that placement makes the same plants everywhere.
u64 HashPlants(std::span<const renderer::ForestPlant> plants, std::span<const u32> starts = {})
{
    u64 h = 0xcbf29ce484222325ull;
    const auto mix = [&h](u32 v)
    {
        for (int b = 0; b < 4; ++b)
        {
            h = (h ^ ((v >> (8 * b)) & 0xFFu)) * 0x100000001b3ull;
        }
    };
    for (const renderer::ForestPlant& p : plants)
    {
        mix(std::bit_cast<u32>(p.x));
        mix(std::bit_cast<u32>(p.y));
        mix(std::bit_cast<u32>(p.z));
        mix(p.model);
    }
    std::ranges::for_each(starts, mix);
    return h;
}

} // namespace

// The pack's rules: each class on the ground that holds it, as many as its density per hectare of that ground gives,
// from its own models, on the lowest ground under its trunk; a cell made alone holds the same plants.
TEST(Forest_PlacementFollowsTheMapsAndClasses)
{
    const renderer::ForestMaps maps = TestForestMaps();
    const renderer::ForestPlacementSettings settings;
    const renderer::ForestPlacer placer(maps, kTestForestModels, TestForestGround, settings);
    const renderer::ForestPlacement all = renderer::PlaceForestPlants(placer);
    std::array<u64, renderer::kPlantCategories> holds{};
    for (u8 g : maps.ground)
    {
        for (size_t k = 0; k < holds.size(); ++k)
        {
            holds[k] += TestHolds(renderer::ForestGround(g), k) ? 1u : 0u;
        }
    }
    u32 wrongGround = 0;
    u32 wrongModel = 0;
    u32 floating = 0;
    for (size_t k = 0; k < renderer::kPlantCategories; ++k)
    {
        // Texels of 10 m: a hundred square metres each.
        const double expected = double(settings.plantsPerHectare[k]) * double(holds[k]) * 100.0 / 10000.0;
        const u64 total = placer.Total(renderer::PlantCategory(k));
        EXPECT(std::abs(double(total) - expected) < 0.02 * expected);
        const u32 placed = all.classStart[k + 1] - all.classStart[k];
        EXPECT(placed <= total && double(placed) > 0.97 * double(total));
        std::vector<u32> perModel(8, 0);
        for (u32 p = all.classStart[k]; p < all.classStart[k + 1]; ++p)
        {
            const renderer::ForestPlant& plant = all.plants[p];
            wrongGround += TestHolds(renderer::ForestGround(maps.ground[maps.Texel(plant.x, plant.z)]), k) ? 0u : 1u;
            wrongModel += std::ranges::count(kTestForestModels[k], plant.model) == 1 ? 0u : 1u;
            floating += plant.y <= TestForestGround(plant.x, plant.z) ? 0u : 1u;
            ++perModel[plant.model];
        }
        for (u32 model : kTestForestModels[k]) // picked uniformly
        {
            EXPECT(std::abs(double(perModel[model]) * double(kTestForestModels[k].size()) / double(placed) - 1.0) <
                   0.1);
        }
    }
    EXPECT(wrongGround == 0 && wrongModel == 0 && floating == 0);
    // The large plants' density rises along x: more on the right quarter than on the quarter before it.
    u32 right = 0;
    u32 middle = 0;
    for (u32 p = all.classStart[3]; p < all.classStart[4]; ++p)
    {
        right += all.plants[p].x >= 160.0f ? 1u : 0u;
        middle += all.plants[p].x < 160.0f ? 1u : 0u;
    }
    EXPECT(right > 2 * middle);

    // Each cell alone, the last first: its plants bit for bit, in its square, as many as it is to have, rounded.
    const std::array one = {renderer::PlantCategory::GroundCover};
    const std::vector<renderer::ForestPlant> cover = renderer::PlaceForestPlants(placer, one).plants;
    EXPECT(cover.size() == all.classStart[1]);
    size_t end = cover.size();
    u32 different = 0;
    u32 outside = 0;
    u32 wrongCount = 0;
    const std::vector<float> expectedPlants = placer.Expected(renderer::PlantCategory::GroundCover);
    EXPECT(expectedPlants.size() == size_t(placer.Side()) * placer.Side());
    for (u32 cell = placer.Side() * placer.Side(); cell-- > 0;)
    {
        const u32 cx = cell % placer.Side();
        const u32 cz = cell / placer.Side();
        std::vector<renderer::ForestPlant> plants;
        const u32 given = placer.Place(renderer::PlantCategory::GroundCover, cx, cz, plants);
        wrongCount += std::abs(float(given) - expectedPlants[cell]) <= 1.0f ? 0u : 1u;
        const float x0 = -0.5f * maps.terrainSize + float(cx) * placer.CellSize();
        const float z0 = -0.5f * maps.terrainSize + float(cz) * placer.CellSize();
        EXPECT(end >= plants.size());
        end -= plants.size();
        for (size_t p = 0; p < plants.size(); ++p)
        {
            const renderer::ForestPlant& plant = plants[p];
            different += SameBits(plant, cover[end + p]) ? 0u : 1u;
            outside +=
                plant.x >= x0 && plant.x < x0 + placer.CellSize() && plant.z >= z0 && plant.z < z0 + placer.CellSize()
                    ? 0u
                    : 1u;
        }
    }
    EXPECT(end == 0 && different == 0 && outside == 0 && wrongCount == 0);
}

// Ground steeper than 60 degrees is rock: no plant stands on it.
TEST(Forest_PlacementLeavesTheSteepBare)
{
    const renderer::ForestMaps maps = TestForestMaps();
    const auto ground = [](float x, float z) { return x < 0.0f ? -2.0f * x + 0.01f * z : 0.01f * z; };
    const renderer::ForestPlacement placement =
        renderer::PlaceForestPlants(renderer::ForestPlacer(maps, kTestForestModels, ground, {}));
    u32 steep = 0;
    u32 flat = 0;
    for (const renderer::ForestPlant& plant : placement.plants)
    {
        steep += plant.x < -1.0f ? 1u : 0u;
        flat += plant.x > 1.0f ? 1u : 0u;
    }
    EXPECT(steep == 0 && flat > 1000);
}

// Placement makes the same plants on every platform (integer and float arithmetic alone): its hash is held here. A
// change to the rules shows as a new hash: check it, then take it.
TEST(Forest_PlacementIsTheSameEverywhere)
{
    const renderer::ForestMaps maps = TestForestMaps();
    renderer::ForestPlacementSettings settings;
    settings.seed = 7;
    const renderer::ForestPlacement placement =
        renderer::PlaceForestPlants(renderer::ForestPlacer(maps, kTestForestModels, TestForestGround, settings));
    const u64 hash = HashPlants(placement.plants, placement.classStart);
    std::printf("  placement hash 0x%016llx (%zu plants)\n", static_cast<unsigned long long>(hash),
                placement.plants.size());
    EXPECT(hash == 0xf146a46bd2e44a22ull);
    settings.seed = 8;
    const renderer::ForestPlacement other =
        renderer::PlaceForestPlants(renderer::ForestPlacer(maps, kTestForestModels, TestForestGround, settings));
    EXPECT(HashPlants(other.plants, other.classStart) != hash);
}

namespace
{

// A scatter of four models: grass (foliage) on low, medium and high vegetation; stones on bare ground, low vegetation
// and rock; boulders (drawn three times their size) on rock, whose density is halved; ferns (foliage) on medium and
// high vegetation; nothing on roads.
renderer::ForestScatter TestScatter()
{
    using G = renderer::ForestGround;
    renderer::ForestScatter s;
    s.models = {{.file = "grass.gltf", .foliage = true},
                {.file = "stone.gltf"},
                {.file = "boulder.gltf", .scale = 3.0f},
                {.file = "fern.gltf", .foliage = true}};
    const auto add = [&](G g, std::vector<renderer::ForestScatterChoice> list, float density)
    {
        s.classes[size_t(g)] = std::move(list);
        s.density[size_t(g)] = density;
    };
    add(G::Bare, {{1, 1.0f}}, 1.0f);
    add(G::Low, {{0, 3.0f}, {1, 1.0f}}, 1.0f);
    add(G::Medium, {{0, 2.0f}, {3, 1.0f}}, 1.0f);
    add(G::High, {{3, 2.0f}, {0, 1.0f}}, 1.0f);
    add(G::Rock, {{2, 1.0f}, {1, 2.0f}}, 0.5f);
    return s;
}

// Per model its radius, reach from its axis and bounding sphere's radius.
std::vector<renderer::ForestScatterExtent> TestScatterExtents()
{
    return {{40.0f, 0.3f, 0.4f}, {400.0f, 0.2f, 0.25f}, {320.0f, 2.0f, 3.0f}, {120.0f, 0.5f, 0.7f}};
}

// 640 m of the medium plants' ground.
renderer::ForestMaps TestMediumGround()
{
    renderer::ForestMaps maps;
    maps.size = 64;
    maps.terrainSize = 640.0f;
    const size_t texels = size_t(maps.size) * maps.size;
    maps.high.assign(texels, 0);
    maps.medium.assign(texels, 100);
    maps.low.assign(texels, 0);
    const std::vector<u8> none(texels, 0);
    maps.ClassGround(none, none);
    return maps;
}

} // namespace

// The scatter's props lie where their class of ground lists their model and has a target for it, sunk into the ground
// there by their bite (3 - 35 cm); a part of the ground made alone has the props it has in the whole, about as many as
// it is expected to.
TEST(Forest_ScatterLiesOnItsClasses)
{
    const renderer::ForestMaps maps = TestForestMaps();
    const renderer::ForestScatter scatter = TestScatter();
    const renderer::ForestScatterPlacer placer(maps, scatter, TestScatterExtents(), TestForestGround, {});
    // A target per model and class, but none for the grass on the ground of the large plants.
    std::vector<renderer::ForestScatterTargets> targets(scatter.models.size());
    for (u32 m = 0; m < targets.size(); ++m)
    {
        for (u32 c = 0; c < renderer::kForestGroundClasses; ++c)
        {
            targets[m][c] = 10 * m + c;
        }
    }
    targets[0][size_t(renderer::ForestGround::High)] = renderer::kNoScatterTarget;
    constexpr i32 kHalf = 640; // places of 0.5 m
    std::vector<renderer::ForestPlant> props;
    placer.Place(-kHalf - 5, -kHalf - 5, kHalf + 5, kHalf + 5, targets, props);
    std::array<u32, 4> perModel{};
    u32 wrong = 0;
    u32 offGround = 0;
    for (const renderer::ForestPlant& p : props)
    {
        const u8 ground = maps.ground[maps.Texel(p.x, p.z)];
        const u32 model = p.model / 10;
        const bool grassAmongTrees = model == 0 && ground == u8(renderer::ForestGround::High);
        wrong += p.model % 10 == ground && placer.Lists(ground, model) && !grassAmongTrees ? 0u : 1u;
        const float sunk = TestForestGround(p.x, p.z) - p.y;
        offGround += sunk >= 0.03f - 1e-4f && sunk <= 0.35f + 1e-4f ? 0u : 1u;
        ++perModel[model];
    }
    std::printf("  %zu props: grass %u, stones %u, boulders %u, ferns %u\n", props.size(), perModel[0], perModel[1],
                perModel[2], perModel[3]);
    EXPECT(wrong == 0 && offGround == 0);
    EXPECT(perModel[0] > 0 && perModel[1] > 0 && perModel[2] > 0 && perModel[3] > 0);

    std::vector<renderer::ForestPlant> parts;
    constexpr i32 kPart = 64;
    float expected = 0.0f;
    for (i32 z = -kHalf; z < kHalf; z += kPart)
    {
        for (i32 x = -kHalf; x < kHalf; x += kPart)
        {
            const size_t before = parts.size();
            placer.Place(x, z, x + kPart, z + kPart, targets, parts);
            const float cell = placer.Expected(x, z, x + kPart, z + kPart, targets);
            EXPECT(float(parts.size() - before) < 2.0f * cell + 100.0f);
            expected += cell;
        }
    }
    // (the slopes, up to 0.1 as 1 - n.y, keep fewer)
    EXPECT(float(parts.size()) > 0.75f * expected && float(parts.size()) < 1.05f * expected);
    SortPlants(props);
    SortPlants(parts);
    EXPECT(SamePlants(props, parts));
}

// On one class of ground the props gather in patches over the share of it the settings give, as many as the spawn
// chance a place gives where they lie.
TEST(Forest_ScatterGathersInPatches)
{
    const renderer::ForestMaps maps = TestMediumGround();
    renderer::ForestScatter scatter;
    scatter.models = {{.file = "grass.gltf", .foliage = true}};
    scatter.classes[size_t(renderer::ForestGround::Medium)] = {{0, 1.0f}};
    scatter.density[size_t(renderer::ForestGround::Medium)] = 1.0f;
    const renderer::ForestScatterSettings settings;
    const renderer::ForestScatterPlacer placer(
        maps, scatter, {{200.0f, 0.3f, 0.4f}}, [](float, float) { return 0.0f; }, settings);
    // Per 2 m box of 320 m x 320 m: its props.
    constexpr i32 kBoxes = 160;
    constexpr i32 kHalf = kBoxes * 2; // places of 0.5 m
    renderer::ForestScatterTargets target;
    target.fill(0);
    std::vector<renderer::ForestPlant> props;
    placer.Place(-kHalf, -kHalf, kHalf, kHalf, std::span(&target, 1), props);
    std::vector<u32> boxes(size_t(kBoxes) * kBoxes, 0);
    for (const renderer::ForestPlant& p : props)
    {
        ++boxes[size_t(i32(std::floor(p.z / 2.0f)) + kBoxes / 2) * kBoxes +
                size_t(i32(std::floor(p.x / 2.0f)) + kBoxes / 2)];
    }
    const double density = double(props.size()) / (4.0 * kBoxes * kBoxes);
    const double expected = settings.spawn / (settings.cell * settings.cell) * settings.patchShare;
    const double emptyShare = double(std::count(boxes.begin(), boxes.end(), 0u)) / double(boxes.size());
    std::printf("  %.2f props / m2 (%.2f expected); %.2f of 2 m boxes empty\n", density, expected, emptyShare);
    EXPECT(std::abs(density / expected - 1.0) < 0.15);
    // Spread evenly at that density, 0.07% of them would be empty; the patches' soft edges keep a few props between
    // them, so that fewer than the share they leave bare are.
    EXPECT(emptyShare > 0.2 && emptyShare < 1.0 - settings.patchShare + 0.05);
}

// A cliff's boulders lie on steep ground alone (from 1 - n.y = 0.42 on), sunk into its face; the other props never
// where 1 - n.y is over 0.45, and fewer on slopes than on level ground.
TEST(Forest_ScatterKeepsCliffsToSteepGround)
{
    const renderer::ForestMaps maps = TestMediumGround();
    renderer::ForestScatter scatter;
    scatter.models = {{.file = "boulder.gltf", .cliff = true, .scale = 3.0f}, {.file = "stone.gltf"}};
    scatter.classes[size_t(renderer::ForestGround::Medium)] = {{0, 1.0f}, {1, 1.0f}};
    scatter.density[size_t(renderer::ForestGround::Medium)] = 1.0f;
    // A cliff (68 degrees, 1 - n.y = 0.63) east of x = 20, a slope (37 degrees, 0.2) from x = -20 to 20, level ground
    // west of it.
    const auto ground = [](float x, float) {
        return x > 20.0f ? 15.0f + 2.5f * (x - 20.0f) : x > -20.0f ? 0.75f * x : -15.0f;
    };
    const renderer::ForestScatterPlacer placer(maps, scatter, {{100.0f, 2.0f, 3.0f}, {100.0f, 0.2f, 0.25f}}, ground,
                                               {});
    std::array<renderer::ForestScatterTargets, 2> targets;
    targets[0].fill(0);
    targets[1].fill(1);
    std::vector<renderer::ForestPlant> props;
    placer.Place(-200, -200, 200, 200, targets, props); // 200 m x 200 m
    u32 cliffs = 0;
    u32 cliffsOff = 0;
    u32 cliffsAbove = 0;
    u32 stonesOnCliff = 0;
    u32 level = 0;
    u32 sloped = 0;
    for (const renderer::ForestPlant& p : props)
    {
        if (p.model == 0)
        {
            ++cliffs;
            // On the cliff, or where its normal's taps 1 m around it reach the cliff (from x = 19.75 on), moved
            // 0.86 m or more into the face.
            cliffsOff += p.x > 20.5f ? 0u : 1u;
            cliffsAbove += p.y < ground(p.x, p.z) ? 0u : 1u;
        }
        else
        {
            stonesOnCliff += p.x > 21.0f ? 1u : 0u;
            level += p.x < -21.0f ? 1u : 0u;
            sloped += p.x > -19.0f && p.x < 19.0f ? 1u : 0u;
        }
    }
    const double onLevel = level / (79.0 * 200.0);
    const double onSlope = sloped / (38.0 * 200.0);
    std::printf("  %u cliff boulders; stones: %.3f / m2 on level ground, %.3f on the slope\n", cliffs, onLevel,
                onSlope);
    EXPECT(cliffs > 0 && cliffsOff == 0 && cliffsAbove == 0 && stonesOnCliff == 0);
    // The slope keeps 1 - 0.85 * 0.44 = 0.63 of them, within the noise of the patches.
    EXPECT(level > 0 && sloped > 0 && onSlope < 0.85 * onLevel);
}

// The scatter as the forest's layers: their cells hold about as many props as the layer says; those drawn for a camera
// are all there are within their reach of it, their model's radius times their ground's factor (thinned out like every
// plant), whatever layer they lie in.
TEST(Forest_ScatterLayersHoldWhatIsInReach)
{
    const renderer::ForestMaps maps = TestForestMaps();
    const renderer::ForestScatter scatter = TestScatter();
    renderer::Forest forest;
    forest.parts.resize(8);
    renderer::ForestScatterModels made;
    made.extents = TestScatterExtents();
    for (u32 m = 0; m < 4; ++m)
    {
        forest.levels.push_back({.firstPart = 2 * m, .partCount = 2});
        forest.levels.push_back({.firstPart = 2 * m, .partCount = 2});
        forest.models.push_back({.name = scatter.models[m].file.string(),
                                 .firstLevel = 2 * m,
                                 .levelCount = 2,
                                 .radius = made.extents[m].radius});
        made.forestModel.push_back(m);
    }
    const auto placer = std::make_shared<const renderer::ForestScatterPlacer>(
        maps, scatter, made.extents, TestForestGround, renderer::ForestScatterSettings{});
    renderer::ForestScatterReach reach;
    reach.scale = 0.5f;
    renderer::AddForestScatterLayers(forest, placer, made, reach);
    EXPECT(forest.layers.size() > 1);
    for (const renderer::ForestLayer& layer : forest.layers)
    {
        EXPECT(layer.x <= -320.0f && layer.x + float(layer.side) * layer.cellSize >= 320.0f);
        EXPECT(layer.cellPlants.size() == size_t(layer.side) * layer.side);
        std::vector<renderer::ForestPlant> props;
        float expected = 0.0f;
        for (u32 c = 0; c < layer.side * layer.side; ++c)
        {
            layer.place(c % layer.side, c / layer.side, props);
            expected += layer.cellPlants[c];
        }
        std::printf("  a layer of %u x %u cells of %.0f m: %zu props, %.0f expected\n", layer.side, layer.side,
                    layer.cellSize, props.size(), expected);
        EXPECT(std::abs(float(props.size()) - expected) < 0.25f * expected + 50.0f);
    }

    std::vector<renderer::ForestScatterTargets> targets(4);
    for (u32 m = 0; m < 4; ++m)
    {
        targets[m].fill(m);
    }
    std::vector<renderer::ForestPlant> all;
    placer->Place(-640, -640, 640, 640, targets, all);
    for (const float3 eye : {float3(60.0f, 20.0f, 40.0f), float3(290.0f, 160.0f, 290.0f)})
    {
        std::vector<renderer::ForestPlant> expected;
        for (const renderer::ForestPlant& p : all)
        {
            // As the model of the same levels with its reach there.
            const float radius =
                made.extents[p.model].radius * reach.classes[maps.ground[maps.Texel(p.x, p.z)]] * reach.scale;
            for (u32 m = 4; m < forest.models.size(); ++m)
            {
                const renderer::ForestModel& model = forest.models[m];
                if (model.firstLevel == 2 * p.model && std::abs(model.radius - radius) < 1e-3f)
                {
                    if (renderer::ChooseForestLevel(forest, {p.x, p.y, p.z, m}, eye) != renderer::kForestNoLevel)
                    {
                        expected.push_back(p);
                    }
                    break;
                }
            }
        }
        std::vector<renderer::ForestPlant> drawn = renderer::ForestLayerPlants(forest, eye);
        for (renderer::ForestPlant& p : drawn)
        {
            p.model = forest.models[p.model].firstLevel / 2; // (the models of a reach share their levels)
        }
        SortPlants(expected);
        SortPlants(drawn);
        std::printf("  %zu props drawn, %zu expected\n", drawn.size(), expected.size());
        EXPECT(!drawn.empty() && SamePlants(drawn, expected));
    }
}

// Placement makes the same props on every platform (integer and float arithmetic alone): its hash is held here. A
// change to the rules shows as a new hash: check it, then take it.
TEST(Forest_ScatterIsTheSameEverywhere)
{
    const renderer::ForestMaps maps = TestForestMaps();
    const renderer::ForestScatter scatter = TestScatter();
    renderer::ForestScatterSettings settings;
    settings.seed = 7;
    std::vector<renderer::ForestScatterTargets> targets(scatter.models.size());
    for (u32 m = 0; m < targets.size(); ++m)
    {
        targets[m].fill(m);
    }
    const auto place = [&]
    {
        std::vector<renderer::ForestPlant> props;
        renderer::ForestScatterPlacer(maps, scatter, TestScatterExtents(), TestForestGround, settings)
            .Place(-640, -640, 640, 640, targets, props);
        return props;
    };
    const std::vector<renderer::ForestPlant> props = place();
    const u64 hash = HashPlants(props);
    std::printf("  scatter hash 0x%016llx (%zu props)\n", static_cast<unsigned long long>(hash), props.size());
    EXPECT(hash == 0xe3ea3754a79193efull);
    settings.seed = 8;
    EXPECT(HashPlants(place()) != hash);
}

namespace
{

std::string TestBase64(const std::vector<u8>& bytes)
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

// A glTF of a quad of 1 x 1 m standing on the ground (x from -0.5 to 0.5, y up, facing +z), its material cut out by
// `image`, placed by each of `nodes` (glTF nodes without their mesh).
std::string TestScatterGltf(const std::string& nodes, const std::string& image)
{
    std::vector<u8> buffer;
    const auto put = [&](const void* data, size_t size)
    {
        const u8* p = static_cast<const u8*>(data);
        buffer.insert(buffer.end(), p, p + size);
    };
    const float positions[12] = {-0.5f, 0, 0, 0.5f, 0, 0, 0.5f, 1, 0, -0.5f, 1, 0};
    const float normals[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    const float uvs[8] = {0, 1, 1, 1, 1, 0, 0, 0};
    const u16 indices[6] = {0, 1, 2, 0, 2, 3};
    put(positions, sizeof(positions));
    put(normals, sizeof(normals));
    put(uvs, sizeof(uvs));
    put(indices, sizeof(indices));
    // The nodes, '|' between them.
    std::string list;
    std::string children;
    u32 count = 0;
    for (size_t from = 0;; ++count)
    {
        const size_t end = nodes.find('|', from);
        const std::string node = nodes.substr(from, end == std::string::npos ? std::string::npos : end - from);
        list += std::format("{}{{\"mesh\": 0{}}}", count == 0 ? "" : ", ", node.empty() ? "" : ", " + node);
        children += std::format("{}{}", count == 0 ? "" : ", ", count);
        if (end == std::string::npos)
        {
            break;
        }
        from = end + 1;
    }
    return std::format(R"({{
  "asset": {{"version": "2.0"}},
  "scene": 0,
  "scenes": [{{"nodes": [{}]}}],
  "nodes": [{}],
  "meshes": [{{"name": "Blade", "primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}},
              "indices": 3, "material": 0}}]}}],
  "materials": [{{"name": "Blade", "alphaMode": "MASK", "alphaCutoff": 0.5,
                 "pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}, "metallicFactor": 0}}}}],
  "textures": [{{"source": 0}}],
  "images": [{{"uri": "{}"}}],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-0.5, 0, 0], "max": [0.5, 1, 0]}},
    {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"}},
    {{"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"}},
    {{"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}}],
  "bufferViews": [{{"buffer": 0, "byteOffset": 0, "byteLength": 48}}, {{"buffer": 0, "byteOffset": 48, "byteLength": 48}},
                  {{"buffer": 0, "byteOffset": 96, "byteLength": 32}}, {{"buffer": 0, "byteOffset": 128, "byteLength": 12}}],
  "buffers": [{{"byteLength": 140, "uri": "data:application/octet-stream;base64,{}"}}]
}})",
                       children, list, image, TestBase64(buffer));
}

} // namespace

// The scatter's manifest: per class of ground its default variants (others left out), a model per file and scale (the
// first entry's foliage and cliff), entries without weight left out, the classes' density factors.
TEST(Forest_ScatterReadsItsManifest)
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "airender-tests" / "scatter-manifest";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "props");
    std::ofstream(dir / "props" / "scatter_manifest.json") << R"({
  "ground": {"densityMultiplier": 1.0, "variants": {
    "default": [{"path": "a.gltf", "weight": 2.0, "foliage": true, "scale": 2.0}, {"path": "b.gltf", "weight": 1.0},
                {"path": "b.gltf", "weight": 0.0}],
    "wet": [{"path": "c.gltf", "weight": 1.0}]}},
  "rock": {"densityMultiplier": 0.5, "variants": {"default": [{"path": "a.gltf", "weight": 1.0, "scale": 2.0},
                                                               {"path": "a.gltf", "weight": 1.5},
                                                               {"path": "d.gltf", "weight": 0.5, "cliff": true}]}},
  "snow": {"variants": {"default": [{"path": "c.gltf", "weight": 1.0}]}}
})";
    renderer::ForestPack pack;
    pack.folder = dir;
    pack.config = *json::Parse(R"({"scatter": "props"})");
    std::string error;
    const std::optional<renderer::ForestScatter> scatter = renderer::ReadForestScatter(pack, &error);
    EXPECT(scatter.has_value());
    if (!scatter)
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
        return;
    }
    EXPECT(scatter->models.size() == 4);
    EXPECT(scatter->models[0].file == dir / "props" / "a.gltf" && scatter->models[0].scale == 2.0f &&
           scatter->models[0].foliage);
    EXPECT(scatter->models[1].file == dir / "props" / "b.gltf" && scatter->models[1].scale == 1.0f &&
           !scatter->models[1].foliage);
    EXPECT(scatter->models[2].file == dir / "props" / "a.gltf" && scatter->models[2].scale == 1.0f);
    EXPECT(scatter->models[3].cliff && !scatter->models[0].cliff && !scatter->models[3].foliage);
    const auto& ground = scatter->classes[size_t(renderer::ForestGround::Bare)];
    const auto& rock = scatter->classes[size_t(renderer::ForestGround::Rock)];
    EXPECT(ground.size() == 2 && ground[0].model == 0 && ground[0].weight == 2.0f && ground[1].model == 1);
    EXPECT(rock.size() == 3 && rock[0].model == 0 && rock[1].model == 2 && rock[1].weight == 1.5f &&
           rock[2].model == 3);
    EXPECT(scatter->density[size_t(renderer::ForestGround::Rock)] == 0.5f);
    EXPECT(scatter->classes[size_t(renderer::ForestGround::Road)].empty());
    pack.config = *json::Parse(R"({"scatter": "nothing"})");
    EXPECT(!renderer::ReadForestScatter(pack, &error).has_value() && !error.empty());
}

// A scatter model is its file's meshes merged per material in its frame: every node's transform (mirrored and turned
// ones too, their triangles still facing as their normals) and the model's scale baked in, resting with 15% of its
// height below the ground; drawn rigid at one level within the radius its size gives; foliage looks as the pack's
// leaves; the models' textures shared where they are the same.
TEST(Forest_ScatterModelsMergeTheirFiles)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "airender-tests" / "scatter-models";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    // A 2 x 2 TGA, uncompressed BGRA from the top row: its texels opaque green.
    const u8 tga[18 + 16] = {0,    0, 2,   0, 0,   0, 0,   0, 0,   0, 0,   0, 2,   0, 2,   0, 32,
                             0x28, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255};
    std::ofstream(dir / "green.tga", std::ios::binary).write(reinterpret_cast<const char*>(tga), sizeof(tga));
    // Two quads: one where it is made, one mirrored across x, turned a quarter about +y and moved 2 m along +x.
    std::ofstream(dir / "pair.gltf") << TestScatterGltf(
        R"(|"rotation": [0, 0.70710678, 0, 0.70710678], "scale": [-1, 1, 1], "translation": [2, 0, 0])", "green.tga");
    std::ofstream(dir / "one.gltf") << TestScatterGltf("", "green.tga");
    renderer::ForestScatter scatter;
    scatter.models = {{.file = dir / "pair.gltf", .foliage = true, .scale = 2.0f},
                      {.file = dir / "one.gltf", .foliage = true},
                      {.file = dir / "missing.gltf"}};
    renderer::SceneDesc scene = airtest::BuiltinScene("cornell_box");
    const size_t sets = scene.textureSets.size();
    renderer::Forest forest;
    renderer::ForestScatterDrawing drawing;
    drawing.error = 0.0f;
    drawing.leaves = {.specular = 0.25f, .translucency = 0.4f};
    const renderer::ForestScatterModels made = renderer::AddForestScatterModels(scene, forest, scatter, drawing);
    EXPECT(forest.models.size() == 2 && made.forestModel[0] == 0 && made.forestModel[1] == 1 &&
           made.forestModel[2] == ~0u && made.extents[2].radius == 0.0f);
    EXPECT(made.triangles == 6 && made.trianglesRead == 6);
    EXPECT(scene.textureSets.size() == sets + 1);
    if (forest.models.size() != 2)
    {
        return;
    }
    const renderer::ForestModel& pair = forest.models[0];
    EXPECT(pair.levelCount == 2 && pair.boneCount == 0);
    const renderer::ForestLevel& drawn = forest.levels[pair.firstLevel + 1];
    EXPECT(drawn.partCount == 1 && drawn.distance == 0.0f && !drawn.bounds);
    EXPECT(forest.levels[pair.firstLevel].firstPart == drawn.firstPart);
    // Scaled twice: 2 m tall, from x = -1 to 4 (its copy's plane), z from -1 to 1; a reach of sqrt(4^2 + 1^2), a
    // bounding sphere of half the diagonal of 5 x 2 x 2.
    EXPECT(std::abs(pair.height - 2.0f) < 1e-5f && std::abs(pair.reach - std::sqrt(17.0f)) < 1e-4f);
    EXPECT(std::abs(made.extents[0].reach - pair.reach) < 1e-6f &&
           std::abs(made.extents[0].bound - 0.5f * std::sqrt(33.0f)) < 1e-4f);
    EXPECT(std::abs(made.extents[0].radius -
                    renderer::ForestScatterRadius(5.0f, drawing.pixels, drawing.pixelAngle, drawing.limit)) < 1e-3f);
    const renderer::ForestPart& part = forest.parts[drawn.firstPart];
    const renderer::Mesh& mesh = scene.meshes[part.mesh];
    EXPECT(mesh.vertices.size() == 8 && mesh.indices.size() == 12);
    float low = 1e30f;
    u32 facing = 0;
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3)
    {
        const hlsl::float3 a = mesh.vertices[mesh.indices[i]].position;
        const hlsl::float3 b = mesh.vertices[mesh.indices[i + 1]].position;
        const hlsl::float3 c = mesh.vertices[mesh.indices[i + 2]].position;
        const hlsl::float3 face = hlsl::normalize(hlsl::cross(b - a, c - a));
        for (size_t k = 0; k < 3; ++k)
        {
            facing += hlsl::dot(face, mesh.vertices[mesh.indices[i + k]].normal) > 0.999f ? 1u : 0u;
        }
    }
    for (const gpu::Vertex& v : mesh.vertices)
    {
        low = std::min(low, v.position.y);
    }
    EXPECT(facing == 12);
    EXPECT(std::abs(low + 0.3f) < 1e-5f);
    // The copy faces +x, at x = 4.
    u32 copy = 0;
    for (const gpu::Vertex& v : mesh.vertices)
    {
        copy += std::abs(v.position.x - 4.0f) < 1e-5f && std::abs(v.normal.x - 1.0f) < 1e-5f ? 1u : 0u;
    }
    EXPECT(copy == 4);
    const renderer::Material& look = scene.materials[part.material];
    EXPECT(look.foliage && look.alphaCutoff > 0.0f && look.specular == 0.25f && look.translucency == 0.4f);
    EXPECT(look.textures ==
           scene.materials[forest.parts[forest.levels[forest.models[1].firstLevel + 1].firstPart].material].textures);
    EXPECT(renderer::Validate(scene).empty());
}

// A plant's transform (PlantInstanceRows, which the GPU and the TLAS share): its part's under its turn about +y and its
// scale (0.8 - 1), at its place less the origin; the normals' rows the inverse transpose.
TEST(Forest_PlantRowsTurnScaleAndPlace)
{
    std::mt19937 random(5);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    float worst = 0.0f;
    for (int i = 0; i < 200; ++i)
    {
        const gpu::PlantData plant{100.0f * uniform(random), 10.0f * uniform(random), 100.0f * uniform(random), 0};
        // A rest of a random turn, shear and scale.
        float rest[3][4];
        for (auto& row : rest)
        {
            for (float& v : row)
            {
                v = uniform(random);
            }
        }
        rest[0][0] += 2.0f;
        rest[1][1] += 2.0f;
        rest[2][2] += 2.0f;
        const float3 r0(rest[0][0], rest[0][1], rest[0][2]);
        const float3 r1(rest[1][0], rest[1][1], rest[1][2]);
        const float3 r2(rest[2][0], rest[2][1], rest[2][2]);
        const float det = hlsl::dot(r0, hlsl::cross(r1, r2));
        const float3 n0 = hlsl::cross(r1, r2) / det;
        const float3 n1 = hlsl::cross(r2, r0) / det;
        const float3 n2 = hlsl::cross(r0, r1) / det;
        gpu::PlantPartData part{};
        part.rest0 = {rest[0][0], rest[0][1], rest[0][2], rest[0][3]};
        part.rest1 = {rest[1][0], rest[1][1], rest[1][2], rest[1][3]};
        part.rest2 = {rest[2][0], rest[2][1], rest[2][2], rest[2][3]};
        part.normal0 = {n0.x, n0.y, n0.z, 0.0f};
        part.normal1 = {n1.x, n1.y, n1.z, 0.0f};
        part.normal2 = {n2.x, n2.y, n2.z, 0.0f};
        const float3 origin(3.0f, -1.0f, 2.0f);
        const gpu::PlantRows rows = gpu::PlantInstanceRows(plant, part, origin);
        const u32 seed = gpu::PlantSeed(plant.x, plant.z);
        const float yaw = gpu::PlantYaw(seed);
        const float scale = gpu::PlantScale(seed);
        EXPECT(yaw >= 0.0f && yaw < 6.2832f && scale >= 0.8f && scale < 1.0f);
        const float m[3][3] = {{std::cos(yaw) * scale, 0.0f, std::sin(yaw) * scale},
                               {0.0f, scale, 0.0f},
                               {-std::sin(yaw) * scale, 0.0f, std::cos(yaw) * scale}};
        const float t[3] = {plant.x - origin.x, plant.y - origin.y, plant.z - origin.z};
        const hlsl::float4 object[3] = {rows.object0, rows.object1, rows.object2};
        const hlsl::float4 normal[3] = {rows.normal0, rows.normal1, rows.normal2};
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 4; ++c)
            {
                float expected = c == 3 ? t[r] : 0.0f;
                for (int k = 0; k < 3; ++k)
                {
                    expected += m[r][k] * rest[k][c];
                }
                const float got = c == 0 ? object[r].x : c == 1 ? object[r].y : c == 2 ? object[r].z : object[r].w;
                worst = std::max(worst, std::abs(got - expected));
            }
            // The normal matrix N = M^-T: N^T M = I.
            for (int c = 0; c < 3; ++c)
            {
                float product = 0.0f;
                for (int k = 0; k < 3; ++k)
                {
                    const float n = r == 0   ? (k == 0   ? normal[0].x
                                                : k == 1 ? normal[1].x
                                                         : normal[2].x)
                                    : r == 1 ? (k == 0   ? normal[0].y
                                                : k == 1 ? normal[1].y
                                                         : normal[2].y)
                                             : (k == 0   ? normal[0].z
                                                : k == 1 ? normal[1].z
                                                         : normal[2].z);
                    const float o = c == 0 ? object[k].x : c == 1 ? object[k].y : object[k].z;
                    product += n * o;
                }
                worst = std::max(worst, std::abs(product - (r == c ? 1.0f : 0.0f)));
            }
        }
        // The CPU's plant transform is the same with the part at rest.
        float transform[3][4];
        renderer::ForestPlantTransform({plant.x, plant.y, plant.z, 0}, transform);
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                worst = std::max(worst, std::abs(transform[r][c] - m[r][c]));
            }
        }
        worst = std::max(worst, std::abs(transform[0][3] - plant.x) + std::abs(transform[2][3] - plant.z));
    }
    EXPECT(worst < 2e-4f);
}

namespace
{

// Whether the graph's text (RenderGraph::DumpText) has a live pass of that name.
bool ForestHasPass(const std::string& graph, std::string_view name)
{
    size_t at = 0;
    const std::string needle = "] " + std::string(name) + " (";
    while ((at = graph.find(needle, at)) != std::string::npos)
    {
        const size_t end = graph.find('\n', at);
        if (graph.substr(at, end - at).find("CULLED") == std::string::npos)
        {
            return true;
        }
        at = end;
    }
    return false;
}

} // namespace

// A plant's level for a camera (the GPU's Forest.Select does the same): its model's last level whose distance, times
// the plant's scale, its centre lies beyond; the first level only within the forest's full detail, unless the next is
// the bounds; none beyond its model's radius.
TEST(Forest_ChoosesLevelsByDistance)
{
    renderer::Forest forest;
    forest.parts.resize(8);
    forest.levels = {{.firstPart = 0, .partCount = 3},
                     {.firstPart = 3, .partCount = 2, .distance = 10.0f},
                     {.firstPart = 5, .partCount = 1, .distance = 40.0f},
                     {.firstPart = 6, .partCount = 1, .distance = 120.0f, .bounds = true},
                     {.firstPart = 0, .partCount = 3}, // a model whose next level is far
                     {.firstPart = 3, .partCount = 2, .distance = 60.0f},
                     {.firstPart = 0, .partCount = 3}, // a model whose next level is its bounds
                     {.firstPart = 7, .partCount = 1, .distance = 50.0f, .bounds = true}};
    forest.models = {{.name = "Tree", .firstLevel = 0, .levelCount = 4, .radius = 300.0f, .height = 8.0f},
                     {.name = "Far", .firstLevel = 4, .levelCount = 2, .height = 2.0f},
                     {.name = "Bush", .firstLevel = 6, .levelCount = 2, .height = 1.0f}};
    forest.fullDetail = 15.0f;
    for (u32 m = 0; m < 3; ++m)
    {
        const renderer::ForestPlant plant{12.0f + float(m), 3.0f, -7.0f, m};
        const float scale = gpu::PlantScale(gpu::PlantSeed(plant.x, plant.z));
        EXPECT(scale > 0.5f && scale < 1.4f);
        const float height = forest.models[m].height;
        const float3 centre(plant.x, plant.y + 0.5f * height * scale, plant.z);
        const auto level = [&](float d)
        { return renderer::ChooseForestLevel(forest, plant, centre + float3(0, 0, d)); };
        const u32 first = forest.models[m].firstLevel;
        if (m == 0)
        {
            EXPECT(level(5.0f * scale) == first);
            EXPECT(level(20.0f * scale) == first + 1);
            EXPECT(level(60.0f * scale) == first + 2);
            EXPECT(level(200.0f * scale) == first + 3);
            EXPECT(level(301.0f) == renderer::kForestNoLevel);
        }
        else if (m == 1)
        {
            EXPECT(level(10.0f) == first);
            EXPECT(level(20.0f) == first + 1); // beyond full detail: the next level, however far it is drawn from
            EXPECT(level(100.0f * scale) == first + 1);
            EXPECT(level(1.0e5f) == first + 1); // (an infinite radius)
        }
        else
        {
            EXPECT(level(20.0f) == first); // the next level is the bounds: full detail until it
            EXPECT(level(60.0f * scale) == first + 1);
        }
    }
    // The instances: a plant's parts at its level, plant by plant.
    forest.plants = {{0.0f, 0.0f, 0.0f, 0}, {1000.0f, 0.0f, 0.0f, 0}, {2.0f, 0.0f, 0.0f, 2}};
    const std::vector<renderer::ForestInstance> instances = renderer::ChooseForestInstances(forest, {0.0f, 1.0f, 3.0f});
    EXPECT(instances.size() == 6);
    EXPECT(instances[0].plant == 0 && instances[0].part == 0 && instances[2].part == 2);
    EXPECT(instances[3].plant == 2 && instances[3].part == 0 && instances[5].part == 2);
}

// Where a forest's plants and instances go (ForestLayout.h): every plant once, those of a cell one after another;
// whatever the camera no partition is asked to hold more than it can (crowded cells split into strips), and the
// instances to have room for are what the densest place takes, wherever the scene's camera starts.
TEST(Forest_LayoutHoldsWhereverTheCameraGoes)
{
    renderer::Forest forest;
    forest.parts.resize(1100);
    forest.levels = {{.firstPart = 0, .partCount = 900},
                     {.firstPart = 900, .partCount = 120, .distance = 50.0f},
                     {.firstPart = 1020, .partCount = 30, .distance = 100.0f},
                     {.firstPart = 1050, .partCount = 2, .distance = 200.0f, .bounds = true},
                     {.firstPart = 1052, .partCount = 40},
                     {.firstPart = 1092, .partCount = 1, .distance = 40.0f, .bounds = true}};
    forest.models = {{.name = "Tree", .firstLevel = 0, .levelCount = 4, .height = 6.0f},
                     {.name = "Shrub", .firstLevel = 4, .levelCount = 2, .radius = 120.0f, .height = 1.0f}};
    // A tree and a shrub every 100 square metres of 600 m x 600 m, and a thicket of a tree every 2 square metres.
    std::mt19937 random(7);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (u32 i = 0; i < 7200; ++i)
    {
        forest.plants.push_back({600.0f * unit(random) - 200.0f, 0.0f, 600.0f * unit(random) - 300.0f, i % 2});
    }
    const hlsl::float2 thicket{283.0f, -107.0f};
    for (u32 i = 0; i < 800; ++i)
    {
        forest.plants.push_back(
            {thicket.x + 40.0f * (unit(random) - 0.5f), 0.0f, thicket.y + 40.0f * (unit(random) - 0.5f), 0});
    }
    const renderer::ForestLayout layout = renderer::LayOutForest(forest);
    std::vector<u32> seen(forest.plants.size(), 0);
    for (u32 c = 0; c < layout.cellSide * layout.cellSide; ++c)
    {
        for (u32 i = 0; i < layout.ranges[2 * c + 1]; ++i)
        {
            const u32 p = layout.order[layout.ranges[2 * c] + i];
            ++seen[p];
            const u32 x = u32((forest.plants[p].x - layout.x) / layout.cellSize);
            const u32 z = u32((forest.plants[p].z - layout.z) / layout.cellSize);
            EXPECT(z * layout.cellSide + x == c);
        }
    }
    EXPECT(std::all_of(seen.begin(), seen.end(), [](u32 n) { return n == 1; }));
    EXPECT(layout.splitCells > 0 && layout.splitCells < 16);
    EXPECT(layout.partitions > layout.cellPartitions.size() && layout.fullest <= renderer::kForestMaxLevelParts);

    u64 most = 0;
    for (u32 camera = 0; camera < 300; ++camera)
    {
        // Anywhere, every third in and about the thicket.
        const bool near = camera % 3 == 0;
        const float3 eye = {near ? thicket.x + 120.0f * (unit(random) - 0.5f) : 700.0f * unit(random) - 250.0f, 3.0f,
                            near ? thicket.y + 120.0f * (unit(random) - 0.5f) : 700.0f * unit(random) - 350.0f};
        std::vector<u32> held(layout.partitions, 0);
        u64 parts = 0;
        for (const renderer::ForestPlant& plant : forest.plants)
        {
            const u32 index = renderer::ChooseForestLevel(forest, plant, eye);
            if (index == renderer::kForestNoLevel)
            {
                continue;
            }
            const renderer::ForestLevel& level = forest.levels[index];
            parts += level.partCount;
            const u32 band = renderer::ForestLevelBand(level, index == forest.models[plant.model].firstLevel);
            if (band > 0)
            {
                held[layout.Partition(band, plant.x, plant.z)] += level.partCount;
            }
        }
        EXPECT(*std::max_element(held.begin(), held.end()) <= layout.fullest);
        most = std::max(most, parts);
    }
    EXPECT(double(layout.mostParts) > 0.92 * double(most) && double(layout.mostParts) < 1.15 * double(most));

    // Nothing crowded: a partition a cell.
    forest.plants.resize(7200);
    const renderer::ForestLayout sparse = renderer::LayOutForest(forest);
    EXPECT(sparse.splitCells == 0 && sparse.partitions == sparse.cellPartitions.size());
    EXPECT(sparse.mostParts < layout.mostParts);
    // No plants at all.
    forest.plants.clear();
    const renderer::ForestLayout empty = renderer::LayOutForest(forest);
    EXPECT(empty.mostParts == 0 && empty.order.empty() && empty.partitions == empty.cellPartitions.size());
}

// Plants thin out over the last fifth of their model's radius: all of them within 0.8 of it, 1 - t^2 of them at t of
// the way from there to it, none beyond.
TEST(Forest_PlantsThinOutTowardsTheirRadius)
{
    renderer::Forest forest;
    forest.parts.resize(1);
    forest.levels = {{.firstPart = 0, .partCount = 1}};
    forest.models = {{.name = "Fern", .firstLevel = 0, .levelCount = 1, .radius = 100.0f}};
    std::mt19937 random(3);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::array<u32, 12> drawn{}; // by tenths of the radius
    std::array<u32, 12> all{};
    for (u32 i = 0; i < 200000; ++i)
    {
        const renderer::ForestPlant plant{240.0f * unit(random) - 120.0f, 0.0f, 240.0f * unit(random) - 120.0f, 0};
        const u32 ring = u32(std::sqrt(plant.x * plant.x + plant.z * plant.z) / 10.0f);
        if (ring < all.size())
        {
            ++all[ring];
            drawn[ring] += renderer::ChooseForestLevel(forest, plant, {}) != renderer::kForestNoLevel ? 1u : 0u;
        }
    }
    for (u32 ring = 0; ring < 8; ++ring)
    {
        EXPECT(drawn[ring] == all[ring]);
    }
    // By area: from t = 0 to 0.5 0.91 of them, from 0.5 to 1 0.40.
    EXPECT(std::abs(double(drawn[8]) / all[8] - 0.91) < 0.03 && std::abs(double(drawn[9]) / all[9] - 0.40) < 0.03);
    EXPECT(drawn[10] == 0 && drawn[11] == 0);
}

namespace
{

// Layers over 1 km x 1 km: a dense one of small plants near the camera, one of others further out, each cell's plants
// from numbers of its own.
renderer::Forest LayeredForest()
{
    renderer::Forest forest;
    forest.parts.resize(3);
    forest.levels = {{.firstPart = 0, .partCount = 1}, {.firstPart = 1, .partCount = 2, .distance = 20.0f}};
    forest.models = {{.name = "Moss", .firstLevel = 0, .levelCount = 2, .radius = 40.0f, .height = 0.2f},
                     {.name = "Clover", .firstLevel = 0, .levelCount = 2, .radius = 25.0f, .height = 0.1f},
                     {.name = "Stone", .firstLevel = 0, .levelCount = 1, .radius = 150.0f, .height = 0.4f}};
    const auto layer = [](const std::vector<u32>& models, float cellSize, u32 most, u32 seed)
    {
        const u32 side = u32(std::ceil(1000.0f / cellSize));
        // (some cells hold none)
        const auto count = [=](std::mt19937& random) { return u32(random() % (most + 1)); };
        renderer::ForestLayer out{.models = models, .x = -500.0f, .z = -500.0f, .cellSize = cellSize, .side = side};
        for (u32 c = 0; c < side * side; ++c)
        {
            std::mt19937 random(seed + c);
            out.cellPlants.push_back(float(count(random)));
        }
        out.place = [=](u32 x, u32 z, std::vector<renderer::ForestPlant>& plants)
        {
            std::mt19937 random(seed + z * side + x);
            std::uniform_real_distribution<float> unit(0.0f, 0.999f);
            for (u32 i = count(random); i > 0; --i)
            {
                const float px = -500.0f + (float(x) + unit(random)) * cellSize;
                const float pz = -500.0f + (float(z) + unit(random)) * cellSize;
                plants.push_back({px, 0.0f, pz, models[random() % models.size()]});
            }
        };
        return out;
    };
    forest.layers = {layer({0, 1}, 16.0f, 1300, 11), layer({2}, 40.0f, 700, 77777)};
    return forest;
}

} // namespace

// The room for the layers' plants (ForestLayout::layerParts): what those a camera draws take, wherever it stands.
TEST(Forest_LayoutHoldsTheLayers)
{
    const renderer::Forest forest = LayeredForest();
    const renderer::ForestLayout layout = renderer::LayOutForest(forest);
    EXPECT(layout.order.empty() && layout.mostParts == 0 && layout.layerChunks == renderer::ForestNearChunks(forest));
    std::mt19937 random(9);
    std::uniform_real_distribution<float> unit(-450.0f, 450.0f);
    u64 most = 0;
    for (u32 camera = 0; camera < 100; ++camera)
    {
        const float3 eye(unit(random), 1.0f, unit(random));
        u64 parts = 0;
        for (const renderer::ForestPlant& p : renderer::ForestLayerPlants(forest, eye))
        {
            parts += forest.levels[renderer::ChooseForestLevel(forest, p, eye)].partCount;
        }
        most = std::max(most, parts);
    }
    std::printf("  %llu parts at most, room for %llu\n", static_cast<unsigned long long>(most),
                static_cast<unsigned long long>(layout.layerParts));
    EXPECT(double(layout.layerParts) > 0.9 * double(most) && double(layout.layerParts) < 1.4 * double(most));
    EXPECT(layout.mostFullDetail > 0);
}

// The layers' plants about a camera (ForestNear.h) as the GPU's tables get them: walking, flying and cutting, every
// plant the camera draws is there in the same Move, once; a chunk is written once a Move and takes other plants only
// once the GPU, some frames later, draws none of its own any more; there are enough chunks; the same path makes the
// same changes, however fast its tasks run.
TEST(Forest_NearPlantsAreThereBeforeTheyAreDrawn)
{
    const renderer::Forest forest = LayeredForest();
    const u32 chunks = renderer::ForestNearChunks(forest);
    std::vector<float3> path;
    std::mt19937 random(5);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    float3 eye(-520.0f, 2.0f, 30.0f);
    path.push_back(eye);
    for (const float step : {0.0f, 0.1f, 1.5f, 12.0f, 60.0f, 0.0f})
    {
        const float turn = 6.28f * unit(random);
        for (u32 i = 0; i < 25; ++i)
        {
            const float angle = turn + 0.05f * float(i);
            eye = {std::clamp(eye.x + step * std::cos(angle), -560.0f, 560.0f), 2.0f,
                   std::clamp(eye.z + step * std::sin(angle), -560.0f, 560.0f)};
            path.push_back(eye);
        }
        eye = {900.0f * unit(random) - 450.0f, 2.0f, 900.0f * unit(random) - 450.0f}; // a cut
        path.push_back(eye);
    }
    struct Change
    {
        u32 chunk = 0;
        std::vector<renderer::ForestPlant> plants;
    };
    std::vector<std::vector<Change>> first;
    for (u32 run = 0; run < 2; ++run)
    {
        renderer::ForestNearPlants near(forest, chunks);
        std::vector<std::vector<renderer::ForestPlant>> table(chunks);
        // The GPU's side: per chunk its plants at a level, gone two frames after their chunk was given up; read back
        // three frames later.
        std::vector<u32> drawn(chunks, 0);
        std::vector<size_t> goneAt(chunks, 0);
        std::vector<std::vector<u32>> readbacks;
        u32 twice = 0;
        u32 reused = 0;
        u32 missing = 0;
        u32 doubled = 0;
        u32 tooMany = 0;
        u32 waiting = 0;
        u32 leastFree = chunks;
        u32 most = 0;
        for (size_t at = 0; at < path.size(); ++at)
        {
            if (at >= 3)
            {
                near.TakeBack(at - 2, readbacks[at - 3]); // (Moves count from 1)
            }
            std::vector<Change> changes;
            std::set<u32> written;
            for (const renderer::ForestNearPlants::Change& c : near.Move(path[at]))
            {
                twice += written.insert(c.chunk).second ? 0u : 1u;
                reused += !c.plants.empty() && drawn[c.chunk] > 0 ? 1u : 0u;
                tooMany += c.plants.size() <= renderer::kForestChunkPlants ? 0u : 1u;
                changes.push_back({c.chunk, {c.plants.begin(), c.plants.end()}});
            }
            for (const Change& c : changes)
            {
                table[c.chunk] = c.plants;
                drawn[c.chunk] = c.plants.empty() ? drawn[c.chunk] : u32(c.plants.size());
                goneAt[c.chunk] = c.plants.empty() ? at + 2 : 0;
            }
            for (u32 chunk = 0; chunk < chunks; ++chunk)
            {
                drawn[chunk] = goneAt[chunk] != 0 && at >= goneAt[chunk] ? 0 : drawn[chunk];
            }
            readbacks.push_back(drawn);
            waiting += near.Waiting();
            leastFree = std::min(leastFree, near.FreeChunks());
            if (run == 1)
            {
                EXPECT(changes.size() == first[at].size());
                for (size_t i = 0; i < std::min(changes.size(), first[at].size()); ++i)
                {
                    EXPECT(changes[i].chunk == first[at][i].chunk &&
                           SamePlants(changes[i].plants, first[at][i].plants));
                }
                continue;
            }
            std::vector<renderer::ForestPlant> held;
            for (const std::vector<renderer::ForestPlant>& plants : table)
            {
                held.insert(held.end(), plants.begin(), plants.end());
            }
            EXPECT(held.size() == near.Plants());
            SortPlants(held);
            const auto less = [](const renderer::ForestPlant& a, const renderer::ForestPlant& b)
            { return std::tie(a.x, a.z, a.y, a.model) < std::tie(b.x, b.z, b.y, b.model); };
            for (size_t i = 1; i < held.size(); ++i)
            {
                doubled += less(held[i - 1], held[i]) ? 0u : 1u;
            }
            const std::vector<renderer::ForestPlant> wanted = renderer::ForestLayerPlants(forest, path[at]);
            for (const renderer::ForestPlant& p : wanted)
            {
                missing += std::binary_search(held.begin(), held.end(), p, less) ? 0u : 1u;
            }
            most = std::max(most, u32(wanted.size()));
            first.push_back(std::move(changes));
        }
        EXPECT(twice == 0 && reused == 0 && missing == 0 && doubled == 0 && tooMany == 0 && waiting == 0);
        if (run == 0)
        {
            std::printf("  %zu moves, up to %u plants drawn; at least %u of %u chunks free\n", path.size(), most,
                        leastFree, chunks);
            EXPECT(most > 10000);
        }
    }

    // Too few chunks: cells wait for them, and take them once the camera left others and the GPU draws these no more.
    const u32 count = chunks / 8;
    renderer::ForestNearPlants few(forest, count);
    const std::vector<u32> none(count, 0);
    const std::vector<u32> all(count, 9);
    few.Move({100.0f, 2.0f, 100.0f});
    EXPECT(few.Waiting() > 0 && few.Plants() > 0);
    few.Move({-9000.0f, 2.0f, 0.0f});
    EXPECT(few.Waiting() == 0 && few.Plants() == 0 && few.FreeChunks() < count); // (some given up, not free yet)
    few.TakeBack(1, none); // (what it drew before the camera left)
    few.TakeBack(2, all);
    EXPECT(few.FreeChunks() < count);
    few.TakeBack(3, none);
    EXPECT(few.FreeChunks() == count);
}

// A scene's forest: validated, its parts' meshes baked like the instances' (micromaps), traced without errors.
TEST(Forest_SceneDrawsItsPlants)
{
    renderer::SceneDesc desc = ForestScene();
    EXPECT(renderer::Validate(desc).empty());
    {
        renderer::SceneDesc wrong = desc;
        auto forest = std::make_shared<renderer::Forest>(*wrong.forest);
        forest->plants.push_back({0.0f, 0.0f, 0.0f, 99});
        wrong.forest = forest;
        EXPECT(!renderer::Validate(wrong).empty());
        forest = std::make_shared<renderer::Forest>(*desc.forest);
        forest->models[0].levelCount = 0;
        wrong.forest = forest;
        EXPECT(!renderer::Validate(wrong).empty());
        wrong.forest = desc.forest;
        wrong.dynamics.ballCount = 1;
        EXPECT(!renderer::Validate(wrong).empty());
    }
    // The cards of PlantCardScene drawn by a forest alone still get their micromaps.
    renderer::SceneDesc cards = PlantCardScene();
    auto forest = std::make_shared<renderer::Forest>();
    forest->parts = {{.mesh = 0, .material = 0}};
    forest->levels = {{.firstPart = 0, .partCount = 1}};
    forest->models = {{.name = "Cards", .firstLevel = 0, .levelCount = 1}};
    forest->plants = {{0.0f, 0.0f, 0.0f, 0}};
    cards.forest = forest;
    cards.instances.clear();
    EXPECT(renderer::Validate(cards).empty());
    const renderer::OpacityMicromaps baked = renderer::BakeOpacityMicromaps(cards);
    EXPECT(baked.indices.size() == 1 && baked.indices[0].size() == cards.plantCards[0]->Triangles() + 1);

    // Kept on the GPU (the Null device has a partitioned TLAS): its passes every frame, the camera still or moving.
    Headless h({"raytracing", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.camera = h.scene->Desc().camera;
    const std::optional<renderer::ForestStats> stats = h.scene->GetForestStats();
    EXPECT(stats && stats->plants == 6 && stats->live == 3 * 1 + 3 * 3 && stats->capacity >= stats->live);
    for (int frame = 0; frame < 6; ++frame)
    {
        if (frame > 0)
        {
            h.camera.position += float3(0.0f, 0.0f, 20.0f);
        }
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        for (std::string_view pass : {"Forest.Begin", "Forest.Cells", "Forest.Select", "Forest.Allocate",
                                      "Forest.Collect", "Forest.Finish", "Forest.BuildTlas", "Forest.Stats"})
        {
            EXPECT(ForestHasPass(result.graphText, pass));
        }
    }
    EXPECT(h.scene->GetForestStats()->frame > 0); // read back
    // A still camera: once a frame since it stopped changed nothing (read back framesInFlight + 1 frames later), the
    // passes stand aside. The last frame that moved does not decide it: it may have left levels to change later.
    bool skipped = false;
    u32 ran = 0;
    for (int frame = 0; frame < 8; ++frame)
    {
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        skipped = skipped || !ForestHasPass(result.graphText, "Forest.Select");
        ran += skipped ? 0u : 1u;
    }
    EXPECT(skipped && ran == rhi::DeviceDesc{}.framesInFlight + 1);
}

// The forest's TLAS stays as it was loaded where the driver refuses one of the pipelines that write into it.
TEST(Forest_RefusedPipelines)
{
    const std::vector<const char*> gone = {"BuildPartitionedTlas"};
    airtest::refused::Check({.scene = [] { return ForestScene(); },
                             .settings = {{"raytracing.accumulate", "0"}},
                             .refusals = {{"Forest.Begin", gone},
                                          {"Forest.Cells", gone},
                                          {"Forest.Select", gone},
                                          {"Forest.Allocate", gone},
                                          {"Forest.Collect", gone},
                                          {"Forest.Finish", gone}}});
}

// A forest whose undergrowth is a layer: its plants go to the GPU as the camera moves (Forest.Stream), and are drawn
// with the others.
TEST(Forest_LayersFollowTheCamera)
{
    renderer::SceneDesc desc = ForestScene();
    auto forest = std::make_shared<renderer::Forest>(*desc.forest);
    const u32 plants = u32(forest->plants.size());
    forest->models.push_back(forest->models[0]);
    forest->models.back().radius = 30.0f;
    // A plant every 4 square metres of 400 m x 400 m.
    forest->layers.push_back({.models = {u32(forest->models.size()) - 1},
                              .x = -200.0f,
                              .z = -200.0f,
                              .cellSize = 16.0f,
                              .side = 25,
                              .cellPlants = std::vector<float>(25 * 25, 64.0f),
                              .place = [model = u32(forest->models.size()) - 1](u32 x, u32 z, auto& out)
                              {
                                  for (u32 i = 0; i < 64; ++i)
                                  {
                                      const u32 column = i % 8;
                                      const u32 row = i / 8;
                                      out.push_back({-200.0f + 16.0f * float(x) + 2.0f * float(column) + 1.0f, 0.0f,
                                                     -200.0f + 16.0f * float(z) + 2.0f * float(row) + 1.0f, model});
                                  }
                              }});
    const std::vector<renderer::ForestPlant> near = renderer::ForestLayerPlants(*forest, desc.camera.position);
    EXPECT(near.size() > 600 && near.size() < 707); // of a disc of 30 m's, thinned out
    forest->plants.insert(forest->plants.end(), near.begin(), near.end());
    forest->layerPlants = u32(near.size());
    desc.forest = forest;
    EXPECT(renderer::Validate(desc).empty());
    {
        renderer::SceneDesc wrong = desc;
        auto broken = std::make_shared<renderer::Forest>(*forest);
        broken->layers[0].models[0] = 99;
        wrong.forest = broken;
        EXPECT(!renderer::Validate(wrong).empty());
        broken = std::make_shared<renderer::Forest>(*forest);
        broken->layerPlants = u32(broken->plants.size()) + 1;
        wrong.forest = broken;
        EXPECT(!renderer::Validate(wrong).empty());
    }
    Headless h({"raytracing", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.camera = h.scene->Desc().camera;
    const renderer::ForestStats start = *h.scene->GetForestStats();
    EXPECT(start.plants == plants && start.nearPlants >= near.size() && start.nearPlants % 64 == 0);
    EXPECT(start.live > near.size() && start.capacity > start.live);
    u32 streamed = 0;
    for (int frame = 0; frame < 30; ++frame)
    {
        // Still, then walking, then a cut, then still: the cells about the new place come some frames later.
        h.camera.position += frame < 2    ? float3(0.0f, 0.0f, 0.0f)
                             : frame < 14 ? float3(3.0f, 0.0f, 0.0f)
                             : frame < 15 ? float3(-90.0f, 0.0f, 60.0f)
                                          : float3(0.0f, 0.0f, 0.0f);
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const bool pass = ForestHasPass(result.graphText, "Forest.Stream");
        EXPECT(pass == (h.scene->GetForestStats()->nearChunks > 0));
        EXPECT(frame != 14 || pass);
        EXPECT(frame < 26 || !pass);
        streamed += pass ? 1u : 0u;
    }
    EXPECT(streamed > 4);
    EXPECT(!ForestHasPass(h.Frame().graphText, "Forest.Select")); // settled again
}

// Without a partitioned TLAS the levels chosen for the scene's camera are drawn, in a TLAS built once.
TEST(Forest_WithoutPartitionedTlasDrawsTheCamerasLevels)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null, .clusteredGeometry = false});
    TaskSystem tasks(2);
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    auto scene = std::make_unique<renderer::Scene>(*device, ForestScene());
    EXPECT(!scene->GetForestStats());
    auto runner = std::make_unique<renderer::FrameRunner>(
        *device, tasks, renderer::FrameRunnerDesc{.width = 64, .height = 32, .captureGraph = true});
    EXPECT(runner->AddFeature("raytracing", registry.Create("raytracing")));
    for (int frame = 0; frame < 2; ++frame)
    {
        scene->Update();
        const renderer::FrameResult result = runner->RenderFrame(scene->Get(), scene->Desc().camera);
        EXPECT(result.validationErrors.empty());
        EXPECT(!ForestHasPass(result.graphText, "Forest.Select"));
    }
    runner.reset();
    scene.reset();
    device->WaitIdle();
}

// A forest on a terrain: the forest runs the terrain's passes, then builds the TLAS (the terrain's instance in it).
TEST(Forest_OnTerrainRunsTheTerrainsPasses)
{
    renderer::SceneDesc desc = *scenes::MakeBuiltinScene("terrain_patch");
    renderer::SceneDesc trees = ForestScene();
    const u32 meshBase = u32(desc.meshes.size());
    const u32 materialBase = u32(desc.materials.size());
    for (renderer::Mesh& mesh : trees.meshes)
    {
        desc.meshes.push_back(std::move(mesh));
    }
    for (renderer::Material& material : trees.materials)
    {
        desc.materials.push_back(std::move(material));
    }
    auto forest = std::make_shared<renderer::Forest>(*trees.forest);
    for (renderer::ForestPart& part : forest->parts)
    {
        part.mesh += meshBase;
        part.material += materialBase;
    }
    const float3 eye = desc.camera.position;
    for (renderer::ForestPlant& plant : forest->plants)
    {
        plant.x += eye.x;
        plant.z += eye.z;
        plant.y = desc.terrain->HeightAt(plant.x, plant.z);
    }
    desc.forest = forest;
    EXPECT(renderer::Validate(desc).empty());
    Headless h({"raytracing"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.camera = h.scene->Desc().camera;
    bool terrain = false;
    for (int frame = 0; frame < 3; ++frame)
    {
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(ForestHasPass(result.graphText, "Forest.BuildTlas"));
        terrain = terrain || ForestHasPass(result.graphText, "Terrain.Vertices");
    }
    EXPECT(terrain);
}

namespace
{

// A plant of three bones in a chain, a trunk, a branch and a twig, a part on each: at full detail every bone moves, at
// its second level the twig's group merged into the branch's (the twig's part moves with the branch).
renderer::Forest WindForest()
{
    renderer::Forest forest;
    forest.bones = {{.parent = ~0u,
                     .joint = {0.0f, 0.0f, 0.0f},
                     .direction = {0.0f, 1.0f, 0.0f},
                     .maxAngle = 0.02f,
                     .frequency = 0.4f},
                    {.parent = 0,
                     .joint = {0.0f, 3.0f, 0.0f},
                     .direction = hlsl::normalize(float3(1.0f, 1.0f, 0.0f)),
                     .maxAngle = 0.08f,
                     .frequency = 0.9f},
                    {.parent = 1,
                     .joint = {1.5f, 4.5f, 0.0f},
                     .direction = {0.0f, 0.0f, 1.0f},
                     .maxAngle = 0.3f,
                     .frequency = 1.7f}};
    forest.parts.resize(7);
    for (u32 i = 0; i < 3; ++i)
    {
        forest.parts[i].bone = i;
        forest.parts[3 + i].bone = i == 2 ? 1u : i;
    }
    forest.parts[6].bone = ~0u; // its bounds: at rest
    forest.boneParents = {~0u, 0, 1};
    forest.levels = {{.firstPart = 0, .partCount = 3},
                     {.firstPart = 3, .partCount = 3, .distance = 30.0f, .firstParent = 0},
                     {.firstPart = 6, .partCount = 1, .distance = 200.0f, .bounds = true}};
    forest.models = {
        {.name = "Tree", .firstLevel = 0, .levelCount = 3, .height = 6.0f, .firstBone = 0, .boneCount = 3}};
    forest.plants = {{10.0f, 2.0f, -5.0f, 0}};
    return forest;
}

float3 PosePoint(const gpu::PlantPose& p, float3 x)
{
    return {p.row0.x * x.x + p.row0.y * x.y + p.row0.z * x.z + p.row0.w,
            p.row1.x * x.x + p.row1.y * x.y + p.row1.z * x.z + p.row1.w,
            p.row2.x * x.x + p.row2.y * x.y + p.row2.z * x.z + p.row2.w};
}

// How far a pose's 3x3 is from a rotation (its rows orthonormal, its determinant 1).
float PoseSkew(const gpu::PlantPose& p)
{
    const float3 r[3] = {
        {p.row0.x, p.row0.y, p.row0.z}, {p.row1.x, p.row1.y, p.row1.z}, {p.row2.x, p.row2.y, p.row2.z}};
    float skew = std::abs(hlsl::dot(r[0], hlsl::cross(r[1], r[2])) - 1.0f);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            skew = std::max(skew, std::abs(hlsl::dot(r[i], r[j]) - (i == j ? 1.0f : 0.0f)));
        }
    }
    return skew;
}

bool SamePose(const gpu::PlantPose& a, const gpu::PlantPose& b)
{
    return SameBits(a, b);
}

} // namespace

// A bone's turn in the wind (ForestShared.h): a rotation about its joint, never beyond its largest angle, none in calm
// air or for a bone along the wind; on the mean it bends the bone downwind, more in a stronger wind.
TEST(Forest_WindTurnsABoneAboutItsJoint)
{
    gpu::PlantBoneData bone{};
    bone.joint = {0.5f, 2.0f, -1.0f};
    bone.direction = {0.0f, 1.0f, 0.0f};
    bone.maxAngle = 0.25f;
    bone.frequency = 1.0f;
    bone.sideFrequency = 1.37f;
    const float3 tip = bone.joint + bone.direction * 2.0f;
    const hlsl::float2 wind(0.6f, 0.8f);
    EXPECT(SamePose(gpu::PlantBonePose(bone, 3, 77, wind, 0.0f, 1.0f), gpu::PlantPoseIdentity()));
    EXPECT(
        SamePose(gpu::PlantBonePose(bone, 3, 77, wind, 1.0f, 1.0f), gpu::PlantBonePose(bone, 3, 77, wind, 1.0f, 1.0f)));
    float meanLight = 0.0f;
    float meanStrong = 0.0f;
    for (int i = 0; i < 200; ++i)
    {
        const float time = 0.05f * float(i);
        for (float load : {0.4f, 1.0f, 3.0f})
        {
            const gpu::PlantPose p = gpu::PlantBonePose(bone, 3, 77, wind, load, time);
            EXPECT(PoseSkew(p) < 1e-5f);
            EXPECT(hlsl::length(PosePoint(p, bone.joint) - bone.joint) < 1e-5f);
            const float3 moved = PosePoint(p, tip);
            const float angle =
                std::acos(std::clamp(hlsl::dot(moved - bone.joint, bone.direction) / 2.0f, -1.0f, 1.0f));
            EXPECT(angle <= bone.maxAngle + 1e-3f);
            const float downwind = hlsl::dot(moved - tip, float3(wind.x, 0.0f, wind.y));
            meanLight += load == 0.4f ? downwind / 200.0f : 0.0f;
            meanStrong += load == 1.0f ? downwind / 200.0f : 0.0f;
        }
    }
    EXPECT(meanLight > 0.0f && meanStrong > 2.0f * meanLight);
    // Along the wind: no turn to make.
    gpu::PlantBoneData along = bone;
    along.direction = {0.6f, 0.0f, 0.8f};
    EXPECT(SamePose(gpu::PlantBonePose(along, 3, 77, wind, 1.0f, 0.3f), gpu::PlantPoseIdentity()));
}

// A part's pose in the wind (ForestPartPose, as the GPU's PlantPartPose): its bone's turn under every moving bone's
// above it, so that a twig's joint moves with the branch it grows from; at a level whose groups merged the twig into
// the branch it moves as the branch; none for a part at rest or in calm air. The wind of a frame holds the frame
// before's (motion vectors) and wraps its time without a jump.
TEST(Forest_WindPosesPartsAlongTheirBones)
{
    const renderer::Forest forest = WindForest();
    const renderer::ForestPlant& plant = forest.plants[0];
    const renderer::Wind calmAir{};
    const gpu::PlantWindFrame calm = renderer::MakePlantWindFrame(calmAir, renderer::WindClock{}, 3.0, nullptr);
    for (u32 part = 0; part < forest.parts.size(); ++part)
    {
        EXPECT(SamePose(renderer::ForestPartPose(forest, plant, part, calm, false), gpu::PlantPoseIdentity()));
    }
    const renderer::Wind wind{.speed = 10.0f, .heading = 30.0f};
    renderer::WindClock clock;
    clock.Advance(wind, 2.0);
    const gpu::PlantWindFrame frame = renderer::MakePlantWindFrame(wind, clock, 2.0, nullptr);
    EXPECT(frame.strength > 0.8f && frame.strength < 0.85f && std::abs(frame.direction.x - 0.866f) < 1e-3f);
    EXPECT(frame.previousTime == frame.time && frame.previousStrength == frame.strength);
    float moved = 0.0f;
    for (int i = 0; i < 40; ++i)
    {
        renderer::WindClock c = clock;
        c.Advance(wind, 0.1 * i);
        const gpu::PlantWindFrame f = renderer::MakePlantWindFrame(wind, c, 2.0 + 0.1 * i, nullptr);
        gpu::PlantPose pose[6];
        for (u32 part = 0; part < 6; ++part)
        {
            pose[part] = renderer::ForestPartPose(forest, plant, part, f, false);
            EXPECT(PoseSkew(pose[part]) < 1e-5f);
        }
        // The trunk turns about its foot; a bone's joint moves with the bone above it.
        EXPECT(hlsl::length(PosePoint(pose[0], forest.bones[0].joint) - forest.bones[0].joint) < 1e-5f);
        EXPECT(hlsl::length(PosePoint(pose[1], forest.bones[1].joint) - PosePoint(pose[0], forest.bones[1].joint)) <
               1e-5f);
        EXPECT(hlsl::length(PosePoint(pose[2], forest.bones[2].joint) - PosePoint(pose[1], forest.bones[2].joint)) <
               1e-5f);
        // At the second level the trunk and branch move as at full detail, the twig as its branch.
        EXPECT(SamePose(pose[3], pose[0]) && SamePose(pose[4], pose[1]) && SamePose(pose[5], pose[1]));
        EXPECT(SamePose(renderer::ForestPartPose(forest, plant, 6, f, false), gpu::PlantPoseIdentity()));
        const float3 tip = forest.bones[2].joint + forest.bones[2].direction;
        moved = std::max(moved, hlsl::length(PosePoint(pose[2], tip) - tip));
    }
    EXPECT(moved > 0.05f && moved < 1.0f);

    // The frame after holds this one's wind as its previous; the time wraps with every bone's sway.
    renderer::WindClock next = clock;
    next.Advance(wind, 1.0 / 60.0);
    const gpu::PlantWindFrame after = renderer::MakePlantWindFrame(wind, next, 2.0 + 1.0 / 60.0, &frame);
    const gpu::PlantWindFrame wrapped =
        renderer::MakePlantWindFrame(wind, clock, 2.0 + double(gpu::kPlantWindPeriod), nullptr);
    EXPECT(wrapped.time == frame.time);
    for (u32 part = 0; part < 6; ++part)
    {
        EXPECT(SamePose(renderer::ForestPartPose(forest, plant, part, after, true),
                        renderer::ForestPartPose(forest, plant, part, frame, false)));
        EXPECT(!SamePose(renderer::ForestPartPose(forest, plant, part, after, false),
                         renderer::ForestPartPose(forest, plant, part, frame, false)));
    }
    // A bone's frequencies are whole cycles of the period (MakeForestMotionTables quantizes them): a pose an exact
    // period later is the same.
    gpu::PlantBoneData bone{};
    bone.direction = {0.0f, 1.0f, 0.0f};
    bone.maxAngle = 0.2f;
    bone.frequency = 230.0f / gpu::kPlantWindPeriod;
    bone.sideFrequency = 315.0f / gpu::kPlantWindPeriod;
    const gpu::PlantPose a = gpu::PlantBonePose(bone, 1, 5, hlsl::float2(1.0f, 0.0f), 1.0f, 0.1f);
    const gpu::PlantPose b =
        gpu::PlantBonePose(bone, 1, 5, hlsl::float2(1.0f, 0.0f), 1.0f, 0.1f + gpu::kPlantWindPeriod);
    EXPECT(std::abs(a.row0.y - b.row0.y) < 1e-3f && std::abs(a.row2.y - b.row2.y) < 1e-3f);
}

// The wind moves a plant only while its bounds' sphere is in the view (widened: MakePlantWindView), this frame's for
// its pose and the frame before's for its previous one (motion vectors); out of it the plant rests. With no view given
// the wind reaches everywhere.
TEST(Forest_WindMovesOnlyPlantsInView)
{
    const renderer::Forest forest = WindForest();
    const renderer::ForestPlant& plant = forest.plants[0]; // at (10, 2, -5), 6 m tall
    // Its sphere: about the middle of its height, wide enough for its height, its reach and its sway.
    const u32 sphere = renderer::ForestPlantSphere(forest.models[0]);
    EXPECT((sphere & 0xFFFFu) == 300u);
    EXPECT(float(sphere >> 16u) * 0.01f >= std::sqrt(3.0f * 3.0f + 6.0f * 6.0f) + 0.6f - 1e-3f);

    // A camera 30 m from it, looking at it, and the same camera turned away.
    renderer::Camera looking;
    looking.position = {-20.0f, 5.0f, -5.0f};
    looking.yaw = -0.5f * std::numbers::pi_v<float>; // (Camera::Forward: -z at yaw 0, +x at -90 degrees)
    EXPECT(hlsl::dot(looking.Forward(), float3(1.0f, 0.0f, 0.0f)) > 0.999f);
    renderer::Camera away = looking;
    away.yaw += std::numbers::pi_v<float>;
    const float3 offset(0.0f, 0.0f, 0.0f);
    const std::array<hlsl::float4, 4> in = renderer::MakePlantWindView(looking, 16.0f / 9.0f, offset, 0.2f);
    const std::array<hlsl::float4, 4> out = renderer::MakePlantWindView(away, 16.0f / 9.0f, offset, 0.2f);
    const auto inside = [](const std::array<hlsl::float4, 4>& planes, float3 p)
    {
        bool all = true;
        for (const hlsl::float4& q : planes)
        {
            all = all && hlsl::dot(float3(q.x, q.y, q.z), p) + q.w >= 0.0f;
        }
        return all;
    };
    EXPECT(inside(in, looking.position + looking.Forward() * 10.0f));
    EXPECT(!inside(in, looking.position - looking.Forward() * 10.0f));
    // The horizontal half-angle widened by the margin: just within it inside, just beyond it outside.
    const float half = std::atan(std::tan(0.5f * looking.verticalFov) * 16.0f / 9.0f);
    for (float extra : {0.15f, 0.25f})
    {
        const float a = half + extra;
        const float3 side = looking.Forward() * std::cos(a) + looking.Right() * std::sin(a);
        EXPECT(inside(in, looking.position + side * 50.0f) == (extra < 0.2f));
    }

    const renderer::Wind wind{.speed = 10.0f, .heading = 30.0f};
    renderer::WindClock clock;
    clock.Advance(wind, 2.0);
    const gpu::PlantWindFrame seen = renderer::MakePlantWindFrame(wind, clock, 2.0, nullptr, &in);
    const gpu::PlantWindFrame unseen = renderer::MakePlantWindFrame(wind, clock, 2.0, nullptr, &out);
    const gpu::PlantWindFrame everywhere = renderer::MakePlantWindFrame(wind, clock, 2.0, nullptr);
    renderer::WindClock next = clock;
    next.Advance(wind, 1.0 / 60.0);
    const gpu::PlantWindFrame turned = renderer::MakePlantWindFrame(wind, next, 2.0 + 1.0 / 60.0, &seen, &out);
    for (u32 part = 0; part < 3; ++part)
    {
        const gpu::PlantPose posed = renderer::ForestPartPose(forest, plant, part, seen, false);
        EXPECT(!SamePose(posed, gpu::PlantPoseIdentity()));
        EXPECT(SamePose(posed, renderer::ForestPartPose(forest, plant, part, everywhere, false)));
        EXPECT(SamePose(renderer::ForestPartPose(forest, plant, part, unseen, false), gpu::PlantPoseIdentity()));
        // The camera turned away: at rest now, its pose before as it was (the frame before's view).
        EXPECT(SamePose(renderer::ForestPartPose(forest, plant, part, turned, false), gpu::PlantPoseIdentity()));
        EXPECT(SamePose(renderer::ForestPartPose(forest, plant, part, turned, true), posed));
    }
}

// The wind's bones are validated: their parents within the model, chains no deeper than the GPU walks, the levels'
// moving parents and the parts' bones within it.
TEST(Forest_WindBonesAreValidated)
{
    renderer::SceneDesc desc = ForestScene();
    auto forest = std::make_shared<renderer::Forest>(*desc.forest);
    const renderer::Forest wind = WindForest();
    forest->bones = wind.bones;
    forest->boneParents = wind.boneParents;
    forest->models[1].firstBone = 0;
    forest->models[1].boneCount = 3;
    forest->parts[1].bone = 0;
    forest->parts[2].bone = 1;
    forest->parts[3].bone = 2;
    desc.forest = forest;
    EXPECT(renderer::Validate(desc).empty());
    const auto broken = [&](const std::function<void(renderer::Forest&)>& change)
    {
        renderer::SceneDesc wrong = desc;
        auto f = std::make_shared<renderer::Forest>(*forest);
        change(*f);
        wrong.forest = f;
        return !renderer::Validate(wrong).empty();
    };
    EXPECT(broken([](renderer::Forest& f) { f.bones[2].parent = 7; }));
    EXPECT(broken([](renderer::Forest& f) { f.bones[0].parent = 2; })); // a cycle
    EXPECT(broken([](renderer::Forest& f) { f.parts[3].bone = 3; }));
    EXPECT(broken([](renderer::Forest& f) { f.models[1].boneCount = 4; }));
    EXPECT(broken(
        [](renderer::Forest& f)
        {
            f.levels[1].firstParent = 0;
            f.boneParents[1] = 5;
        }));
    EXPECT(broken(
        [](renderer::Forest& f)
        {
            // A chain one bone deeper than the GPU walks.
            f.bones.clear();
            for (u32 b = 0; b <= gpu::kPlantMaxChain; ++b)
            {
                f.bones.push_back({.parent = b == 0 ? ~0u : b - 1, .direction = {0.0f, 1.0f, 0.0f}});
            }
            f.models[1].boneCount = u32(f.bones.size());
        }));
}

// The wind on the GPU: while it blows the forest's passes run every frame, a still camera's too (the levels that move
// are written every frame), and in calm air they stand aside again.
TEST(Forest_WindKeepsThePassesRunning)
{
    renderer::SceneDesc desc = ForestScene();
    auto forest = std::make_shared<renderer::Forest>(*desc.forest);
    const renderer::Forest wind = WindForest();
    forest->bones = wind.bones;
    forest->boneParents = wind.boneParents;
    forest->models[1].firstBone = 0;
    forest->models[1].boneCount = 3;
    forest->parts[1].bone = 0;
    forest->parts[2].bone = 1;
    forest->parts[3].bone = 2;
    desc.forest = forest;
    desc.dynamics.wind = {.speed = 6.0f, .heading = 90.0f};
    Headless h({"raytracing", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.scene->SetTimeStep(1.0f / 60.0f);
    h.camera = h.scene->Desc().camera;
    for (int frame = 0; frame < 10; ++frame)
    {
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(ForestHasPass(result.graphText, "Forest.Collect") &&
               ForestHasPass(result.graphText, "Forest.BuildTlas"));
        EXPECT(ForestHasPass(result.graphText, "Upload forest_test.ForestWind"));
    }
    h.scene->SetWind({});
    bool skipped = false;
    for (int frame = 0; frame < 10; ++frame)
    {
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        skipped = skipped || !ForestHasPass(result.graphText, "Forest.Collect");
    }
    EXPECT(skipped);
}
