#include "air/renderer/PlantLod.h"

#include "air/core/Assert.h"
#include "air/core/TaskSystem.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <iterator>
#include <map>
#include <numeric>
#include <queue>
#include <span>

#if AIR_WITH_MESHOPTIMIZER
#include "meshoptimizer.h"
#endif

namespace air::renderer
{
namespace
{

using hlsl::float2;
using hlsl::float3;

float Distance(float3 a, float3 b)
{
    return hlsl::length(a - b);
}

// The distance from p to the segment [a, b].
float SegmentDistance(float3 p, float3 a, float3 b)
{
    const float3 ab = b - a;
    const float l2 = hlsl::dot(ab, ab);
    const float t = l2 > 0.0f ? std::clamp(hlsl::dot(p - a, ab) / l2, 0.0f, 1.0f) : 0.0f;
    return hlsl::length(p - (a + ab * t));
}

float TriangleArea(float3 a, float3 b, float3 c)
{
    return 0.5f * hlsl::length(hlsl::cross(b - a, c - a));
}

// A template's bounding sphere (about its bounds' centre) and area.
struct TemplateExtent
{
    float3 center{};
    float radius = 0.0f;
    float area = 0.0f;
};

TemplateExtent MeasureTemplate(const PlantTemplate& t)
{
    TemplateExtent e;
    if (t.positions.empty())
    {
        return e;
    }
    float3 lo = t.positions[0];
    float3 hi = lo;
    for (const float3& p : t.positions)
    {
        lo = hlsl::min(lo, p);
        hi = hlsl::max(hi, p);
    }
    e.center = (lo + hi) * 0.5f;
    for (const float3& p : t.positions)
    {
        e.radius = std::max(e.radius, Distance(p, e.center));
    }
    for (size_t i = 0; i + 2 < t.indices.size(); i += 3)
    {
        e.area += TriangleArea(t.positions[t.indices[i]], t.positions[t.indices[i + 1]], t.positions[t.indices[i + 2]]);
    }
    return e;
}

} // namespace

std::vector<PlantBoneMotion> AnalyzePlantBones(const PlantModel& model)
{
    const size_t count = model.bones.size();
    std::vector<PlantBoneMotion> motion(count);
    std::vector<std::vector<float>> distances(count); // of each bone's branch vertices from its axis
    for (size_t b = 0; b < count; ++b)
    {
        const PlantBone& bone = model.bones[b];
        motion[b].length = Distance(bone.start, bone.end);
        motion[b].depth = bone.parent == kNoBone ? 0u : motion[bone.parent].depth + 1u;
    }
    for (const PlantBranch& branch : model.branches)
    {
        const PlantBone& bone = model.bones[branch.bone];
        PlantBoneMotion& m = motion[branch.bone];
        for (const float3& p : branch.positions)
        {
            distances[branch.bone].push_back(SegmentDistance(p, bone.start, bone.end));
            m.reach = std::max(m.reach, Distance(p, bone.start));
        }
        for (size_t i = 0; i + 2 < branch.indices.size(); i += 3)
        {
            m.mass += TriangleArea(branch.positions[branch.indices[i]], branch.positions[branch.indices[i + 1]],
                                   branch.positions[branch.indices[i + 2]]);
        }
    }
    std::vector<TemplateExtent> templates;
    templates.reserve(model.templates.size());
    for (const PlantTemplate& t : model.templates)
    {
        templates.push_back(MeasureTemplate(t));
    }
    for (const PlantTwig& twig : model.twigs)
    {
        const TemplateExtent& e = templates[twig.templ];
        PlantBoneMotion& m = motion[twig.bone];
        const float3 center = PlaceTwigPoint(twig, e.center);
        m.reach = std::max(m.reach, Distance(center, model.bones[twig.bone].start) + e.radius * twig.scale);
        m.mass += e.area * twig.scale * twig.scale;
    }
    // Radii: the median distance of a bone's branch vertices from its axis; a bone without branches (a twig's) is a
    // fiftieth of its length, at most its parent's.
    for (size_t b = 0; b < count; ++b)
    {
        std::vector<float>& d = distances[b];
        float r = motion[b].length / 50.0f;
        if (!d.empty())
        {
            std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
            r = d[d.size() / 2];
        }
        else if (model.bones[b].parent != kNoBone)
        {
            r = std::min(r, motion[model.bones[b].parent].radius);
        }
        motion[b].radius = std::max(r, 1e-3f);
    }
    // Descendants' reach and mass, children (after their parents) first.
    for (size_t b = count; b-- > 0;)
    {
        motion[b].reach = std::max(motion[b].reach, motion[b].length);
        const u32 parent = model.bones[b].parent;
        if (parent != kNoBone)
        {
            motion[parent].reach = std::max(
                motion[parent].reach, Distance(model.bones[b].start, model.bones[parent].start) + motion[b].reach);
            motion[parent].mass += motion[b].mass;
        }
    }
    // Limbs: the child that continues a bone starts at its end (within a twentieth of its length) and turns from it by
    // less than 45 degrees, the straightest of those; bones come after their parents.
    std::vector<u32> next(count, kNoBone);
    std::vector<float> straightness(count, 0.0f);
    for (size_t b = 0; b < count; ++b)
    {
        const u32 parent = model.bones[b].parent;
        if (parent == kNoBone || motion[b].length <= 0.0f || motion[parent].length <= 0.0f)
        {
            continue;
        }
        const PlantBone& p = model.bones[parent];
        const PlantBone& c = model.bones[b];
        const float along = hlsl::dot(p.end - p.start, c.end - c.start) / (motion[parent].length * motion[b].length);
        if (Distance(c.start, p.end) <= 0.05f * motion[parent].length + 0.01f && along > 0.7071f &&
            along > straightness[parent])
        {
            next[parent] = u32(b);
            straightness[parent] = along;
        }
    }
    std::vector<float> limbLength(count, 0.0f);
    for (size_t b = 0; b < count; ++b)
    {
        const u32 parent = model.bones[b].parent;
        motion[b].limb = parent != kNoBone && next[parent] == b ? motion[parent].limb : u32(b);
        limbLength[motion[b].limb] += motion[b].length;
    }
    // A slender limb bends further (a cantilever's angle under its load grows with its length over its thickness) and
    // sways slower (its natural frequency goes as its thickness over its length squared): a trunk of 20 m and 40 cm
    // turns some 4 degrees in the strongest wind (a root a third of what a branch of its proportions would) and sways
    // at 0.4 Hz, a branch of 3 m and 5 cm 16 degrees at 0.9 Hz. A twig (a bone without wood of its own: its thickness
    // is a guess) turns a third of what a branch would: its leaves flutter. Stiffer, the crowns hardly moved in a
    // breeze of 5 m/s; more compliant twigs, at the levels' motion errors, split the first levels into four times the
    // groups.
    constexpr float kLimbBend = 0.1f;  // radians, a branch of slenderness 30 in the strongest wind
    constexpr float kTwigBend = 0.03f; // a twig's
    for (size_t b = 0; b < count; ++b)
    {
        PlantBoneMotion& m = motion[b];
        const u32 first = m.limb;
        const float length = std::max(limbLength[first], 1e-4f);
        const float radius = motion[first].radius;
        const float slender = length / radius;
        const float bend = distances[first].empty() ? kTwigBend : kLimbBend;
        const float angle =
            bend * std::pow(slender / 30.0f, 1.5f) * (model.bones[first].parent == kNoBone ? 0.3f : 1.0f);
        m.maxAngle = std::clamp(std::min(angle, 0.35f) * m.length / length, 0.001f, 0.35f);
        const float stiffness = radius / (length * length);
        m.frequency = std::clamp(0.3f * std::sqrt(stiffness / 6.25e-4f), 0.15f, 2.5f);
    }
    return motion;
}

std::vector<u32> PlantMergeSchedule::GroupRoots(const PlantModel& model, float arc) const
{
    // Union-find over the bones, each set named by its root bone; a plant root's group joins the first root's.
    std::vector<u32> root(model.bones.size());
    for (u32 b = 0; b < root.size(); ++b)
    {
        root[b] = b;
    }
    auto find = [&](u32 b)
    {
        while (root[b] != b)
        {
            root[b] = root[root[b]];
            b = root[b];
        }
        return b;
    };
    for (size_t i = 0; i < bones.size() && arcs[i] <= arc; ++i)
    {
        const u32 parent = model.bones[bones[i]].parent;
        root[find(bones[i])] = find(parent == kNoBone ? 0u : parent);
    }
    std::vector<u32> out(root.size());
    for (u32 b = 0; b < out.size(); ++b)
    {
        out[b] = find(b);
    }
    return out;
}

PlantMergeSchedule MakePlantMergeSchedule(const PlantModel& model, const std::vector<PlantBoneMotion>& motion)
{
    PlantMergeSchedule schedule;
    const u32 count = u32(model.bones.size());
    if (count <= 1)
    {
        return schedule;
    }
    // Per bone, its chain's frozen arc: the sum, over the merged bones from it up to its group's root, of each one's
    // largest angle times its reach (which holds its descendants' points); a group's arc is its members' largest. A
    // group's merge into its parent's (a plant root's into the first root's) freezes its root too: its points then miss
    // their arc so far, the root's angle over its reach and the chain's arc at the bone it hangs from. Arcs only grow,
    // so the cheapest merge is found lazily: a candidate's cost is computed again when it comes up, and it goes back
    // if it grew.
    std::vector<float> chain(count, 0.0f);
    std::vector<float> arc(count, 0.0f);
    std::vector<u32> group(count);
    std::vector<std::vector<u32>> members(count);
    for (u32 b = 0; b < count; ++b)
    {
        group[b] = b;
        members[b] = {b};
    }
    auto hangsFrom = [&](u32 b) { return model.bones[b].parent == kNoBone ? 0u : model.bones[b].parent; };
    // What a group's merge adds to its members' chains. Another plant root's group then turns with the first root,
    // about its joint: that motion, which its points did not have, counts too.
    auto added = [&](u32 b)
    {
        float frozen = motion[b].maxAngle * motion[b].reach + chain[hangsFrom(b)];
        if (model.bones[b].parent == kNoBone)
        {
            frozen += motion[0].maxAngle * (Distance(model.bones[b].start, model.bones[0].start) + motion[b].reach);
        }
        return frozen;
    };
    auto cost = [&](u32 b) { return arc[b] + added(b); };
    struct Candidate
    {
        float cost;
        u32 bone;
        bool operator<(const Candidate& o) const { return cost > o.cost || (cost == o.cost && bone > o.bone); }
    };
    std::priority_queue<Candidate> queue;
    for (u32 b = 1; b < count; ++b)
    {
        queue.push({cost(b), b});
    }
    float running = 0.0f;
    while (!queue.empty())
    {
        const Candidate c = queue.top();
        queue.pop();
        const float now = cost(c.bone);
        if (now > c.cost)
        {
            queue.push({now, c.bone});
            continue;
        }
        const u32 into = group[hangsFrom(c.bone)];
        const float delta = added(c.bone);
        for (u32 m : members[c.bone])
        {
            chain[m] += delta;
            group[m] = into;
        }
        arc[into] = std::max(arc[into], now);
        std::vector<u32>& to = members[into];
        std::vector<u32>& from = members[c.bone];
        if (from.size() > to.size())
        {
            std::swap(from, to);
        }
        to.insert(to.end(), from.begin(), from.end());
        from = {};
        running = std::max(running, now);
        schedule.bones.push_back(c.bone);
        schedule.arcs.push_back(running);
    }
    schedule.frozenArc = running;
    return schedule;
}

float PlantLodErrors::PixelDistance(float pixels) const
{
    return viewportHeight / (2.0f * std::tan(0.5f * verticalFov) * pixels);
}

float PlantLodErrors::MotionErrorFor(float error) const
{
    return error * motionPixels / geometryPixels;
}

namespace
{

// Triangles with smooth normals and texture coordinates (the renderer's), and a material each.
struct Geometry
{
    std::vector<float3> positions;
    std::vector<float3> normals;
    std::vector<float2> uvs;
    std::vector<u32> indices;
    std::vector<u8> materials; // per triangle

    PlantCardSource Source() const { return {positions, normals, uvs, indices, materials}; }
    void Append(std::span<const float3> p, std::span<const float3> n, std::span<const float2> uv,
                std::span<const u32> idx, u32 material)
    {
        const u32 base = u32(positions.size());
        positions.insert(positions.end(), p.begin(), p.end());
        normals.insert(normals.end(), n.begin(), n.end());
        for (const float2& t : uv)
        {
            uvs.push_back(PlantTextureUv(t));
        }
        for (u32 i : idx)
        {
            indices.push_back(base + i);
        }
        materials.resize(indices.size() / 3, u8(material));
    }
};

// Triangles welded by position and simplified until the error (metres) would grow beyond `error`, pieces smaller than
// it pruned; the welded vertices keep the attributes of the first of theirs. Borders move too (a bone's branches end in
// joints to others', which part by at most the error). Called per bone: one call over a group's bones, separate tubes,
// kept 1.6 times as many triangles. Without the simplifier, as they are.
Geometry Simplify(const Geometry& in, float error)
{
#if AIR_WITH_MESHOPTIMIZER
    if (error <= 0.0f || in.indices.size() < 3 * 8)
    {
        return in;
    }
    std::vector<u32> shadow(in.indices.size());
    meshopt_generateShadowIndexBuffer(shadow.data(), in.indices.data(), in.indices.size(), in.positions.data(),
                                      in.positions.size(), sizeof(float3), sizeof(float3));
    std::vector<u32> kept(shadow.size());
    float reached = 0.0f;
    kept.resize(meshopt_simplify(kept.data(), shadow.data(), shadow.size(), &in.positions[0].x, in.positions.size(),
                                 sizeof(float3), 3, error, meshopt_SimplifyErrorAbsolute | meshopt_SimplifyPrune,
                                 &reached));
    Geometry out;
    std::vector<u32> remap(in.positions.size(), ~0u);
    for (u32 i : kept)
    {
        if (remap[i] == ~0u)
        {
            remap[i] = u32(out.positions.size());
            out.positions.push_back(in.positions[i]);
            out.normals.push_back(in.normals[i]);
            out.uvs.push_back(in.uvs[i]);
        }
        out.indices.push_back(remap[i]);
    }
    out.materials.assign(out.indices.size() / 3, in.materials.empty() ? u8(0) : in.materials[0]);
    return out;
#else
    (void)error;
    return in;
#endif
}

// A level's parts as they are gathered: per (group, material), each where it was made while more are added.
class PartSet
{
public:
    PlantLodPart& At(u32 group, u32 material)
    {
        const auto [it, added] = mIndex.try_emplace({group, material}, u32(mParts.size()));
        if (added)
        {
            mParts.push_back({.group = group, .material = material});
        }
        return mParts[it->second];
    }
    std::vector<PlantLodPart> Take()
    {
        std::vector<PlantLodPart> parts(std::make_move_iterator(mParts.begin()), std::make_move_iterator(mParts.end()));
        mParts.clear();
        mIndex.clear();
        return parts;
    }

private:
    std::map<std::pair<u32, u32>, u32> mIndex;
    std::deque<PlantLodPart> mParts;
};

void AddCardTriangle(PlantLodPart& part, u32 card, const float3 p[3])
{
    float3 n = hlsl::cross(p[1] - p[0], p[2] - p[0]);
    const float l = hlsl::length(n);
    n = l > 0.0f ? n * (1.0f / l) : float3(0.0f, 1.0f, 0.0f);
    const u32 base = u32(part.vertices.size());
    for (u32 c = 0; c < 3; ++c)
    {
        part.vertices.push_back({p[c], float(card), n, gpu::kPlantCardMarker});
        part.indices.push_back(base + c);
    }
    ++part.cardTriangles;
}

void AddTriangles(PlantLodPart& part, const Geometry& g, std::span<const u32> triangles)
{
    std::map<u32, u32> remap;
    for (u32 t : triangles)
    {
        for (u32 c = 0; c < 3; ++c)
        {
            const u32 i = g.indices[t * 3 + c];
            const auto [it, added] = remap.try_emplace(i, u32(part.vertices.size()));
            if (added)
            {
                part.vertices.push_back({g.positions[i], g.uvs[i].x, g.normals[i], g.uvs[i].y});
            }
            part.indices.push_back(it->second);
        }
    }
}

// A template's cards at a level and where they lie in its material's table.
struct TemplateLevel
{
    PlantCards cards;
    u32 first = 0;
    i32 sameAs = -1; // an earlier level whose cards came out the same
};

bool SameCards(const PlantCards& a, const PlantCards& b)
{
    return a.positions.size() == b.positions.size() && a.keptTriangles == b.keptTriangles &&
           std::equal(a.positions.begin(), a.positions.end(), b.positions.begin(),
                      [](float3 x, float3 y) { return x.x == y.x && x.y == y.y && x.z == y.z; });
}

} // namespace

u64 PlantLodLevel::Triangles() const
{
    u64 n = 0;
    for (const PlantLodPart& p : parts)
    {
        n += p.indices.size() / 3;
    }
    return n;
}

u64 PlantLodLevel::CardTriangles() const
{
    u64 n = 0;
    for (const PlantLodPart& p : parts)
    {
        n += p.cardTriangles;
    }
    return n;
}

PlantLods MakePlantLods(const PlantModel& model, const PlantLodSettings& settings)
{
    PlantLods lods;
    lods.motion = AnalyzePlantBones(model);
    lods.schedule = MakePlantMergeSchedule(model, lods.motion);
    lods.height = model.boundsMax.y - model.boundsMin.y;
    AIR_CHECK(model.materials.size() <= 15, "plant '{}': {} materials, cards name at most 15", model.name,
              model.materials.size());
    TaskSystem& tasks = TaskSystem::Current();
    const PlantLodErrors& e = settings.errors;

    // Which levels: those that start before the bounds cards (from where the plant is farPixels tall, and its frozen
    // motion no longer shows).
    const float boundsDistance = std::max(lods.height * e.PixelDistance(settings.farPixels),
                                          lods.schedule.frozenArc * e.PixelDistance(e.motionPixels));
    std::vector<float> errors;
    for (u32 k = 0; k < settings.levels; ++k)
    {
        const float error = settings.firstError * float(1u << k);
        if (error * e.PixelDistance(e.geometryPixels) >= boundsDistance)
        {
            break;
        }
        errors.push_back(error);
    }
    const u32 levelCount = u32(errors.size());

    // The templates' cards at every level, in parallel, the same ones shared.
    PlantCardSettings cardSettings;
    cardSettings.level = settings.micromapLevel;
    cardSettings.fragmentLevel = settings.fragmentLevel;
    std::vector<Geometry> templates(model.templates.size());
    for (size_t t = 0; t < model.templates.size(); ++t)
    {
        const PlantTemplate& tp = model.templates[t];
        templates[t].Append(tp.positions, tp.normals, tp.uvs, tp.indices, tp.material);
    }
    std::vector<std::vector<TemplateLevel>> templateLevels(model.templates.size(),
                                                           std::vector<TemplateLevel>(levelCount));
    tasks.ParallelFor(u32(model.templates.size() * levelCount),
                      [&](u32 job)
                      {
                          const u32 t = job / levelCount;
                          const u32 k = job % levelCount;
                          PlantCardSettings s = cardSettings;
                          s.boxSize = errors[k] * settings.ommScale;
                          templateLevels[t][k].cards = MakePlantCards(templates[t].Source(), s);
                      });
    for (size_t t = 0; t < model.templates.size(); ++t)
    {
        PlantCards& table = lods.cards;
        for (u32 k = 0; k < levelCount; ++k)
        {
            TemplateLevel& level = templateLevels[t][k];
            if (k > 0 && SameCards(level.cards, templateLevels[t][k - 1].cards))
            {
                level.first = templateLevels[t][k - 1].first;
                level.sameAs = i32(k - 1);
                continue;
            }
            level.first = table.Triangles();
            AppendPlantCards(table, level.cards);
        }
    }

    // The branches by bone and material, and each bone's simplified at every level where it is thick enough.
    std::map<std::pair<u32, u32>, Geometry> branches;
    for (const PlantBranch& b : model.branches)
    {
        branches[{b.bone, b.material}].Append(b.positions, b.normals, b.uvs, b.indices, b.material);
    }
    std::vector<const std::pair<const std::pair<u32, u32>, Geometry>*> branchList;
    branchList.reserve(branches.size());
    for (const auto& entry : branches)
    {
        branchList.push_back(&entry);
    }
    std::vector<std::vector<Geometry>> simplified(branchList.size(), std::vector<Geometry>(levelCount));
    tasks.ParallelFor(u32(branchList.size() * levelCount),
                      [&](u32 job)
                      {
                          const u32 b = job / levelCount;
                          const u32 k = job % levelCount;
                          if (lods.motion[branchList[b]->first.first].radius >= errors[k])
                          {
                              simplified[b][k] = Simplify(branchList[b]->second, errors[k]);
                          }
                      });

    for (u32 k = 0; k < levelCount; ++k)
    {
        PlantLodLevel level;
        level.error = errors[k];
        level.arc = e.MotionErrorFor(errors[k]);
        level.distance =
            std::max(level.error * e.PixelDistance(e.geometryPixels), level.arc * e.PixelDistance(e.motionPixels));
        const std::vector<u32> roots = lods.schedule.GroupRoots(model, level.arc);
        std::vector<u32> groupOf(model.bones.size(), ~0u);
        for (u32 b = 0; b < model.bones.size(); ++b)
        {
            if (roots[b] == b)
            {
                groupOf[b] = u32(level.groupRoots.size());
                level.groupRoots.push_back(b);
            }
        }
        for (u32 b = 0; b < model.bones.size(); ++b)
        {
            groupOf[b] = groupOf[roots[b]];
        }
        PartSet parts;
        // Twigs: their template's cards and kept triangles, placed.
        for (const PlantTwig& twig : model.twigs)
        {
            const TemplateLevel& tl = templateLevels[twig.templ][k];
            const PlantCards& cards = tl.sameAs >= 0 ? templateLevels[twig.templ][u32(tl.sameAs)].cards : tl.cards;
            const u32 material = model.templates[twig.templ].material;
            PlantLodPart& cardPart = parts.At(groupOf[twig.bone], kPlantCardPart);
            for (u32 c = 0; c < cards.Triangles(); ++c)
            {
                const float3 p[3] = {PlaceTwigPoint(twig, cards.positions[c * 3]),
                                     PlaceTwigPoint(twig, cards.positions[c * 3 + 1]),
                                     PlaceTwigPoint(twig, cards.positions[c * 3 + 2])};
                AddCardTriangle(cardPart, tl.first + c, p);
            }
            if (!cards.keptTriangles.empty())
            {
                const Geometry& g = templates[twig.templ];
                Geometry placed;
                placed.positions.reserve(g.positions.size());
                for (size_t i = 0; i < g.positions.size(); ++i)
                {
                    placed.positions.push_back(PlaceTwigPoint(twig, g.positions[i]));
                    placed.normals.push_back(PlaceTwigNormal(twig, g.normals[i]));
                }
                placed.uvs = g.uvs;
                placed.indices = g.indices;
                AddTriangles(parts.At(groupOf[twig.bone], material), placed, cards.keptTriangles);
            }
        }
        // Branches: thick ones simplified, thin ones gathered per group into cards of their own.
        std::map<u32, Geometry> thin;
        for (size_t b = 0; b < branchList.size(); ++b)
        {
            const auto& [key, geometry] = *branchList[b];
            const u32 group = groupOf[key.first];
            if (lods.motion[key.first].radius >= errors[k])
            {
                const Geometry& g = simplified[b][k];
                std::vector<u32> all(g.indices.size() / 3);
                std::iota(all.begin(), all.end(), 0u);
                AddTriangles(parts.At(group, key.second), g, all);
                continue;
            }
            Geometry& t = thin[group];
            const u32 base = u32(t.positions.size());
            t.positions.insert(t.positions.end(), geometry.positions.begin(), geometry.positions.end());
            t.normals.insert(t.normals.end(), geometry.normals.begin(), geometry.normals.end());
            t.uvs.insert(t.uvs.end(), geometry.uvs.begin(), geometry.uvs.end());
            for (u32 i : geometry.indices)
            {
                t.indices.push_back(base + i);
            }
            t.materials.insert(t.materials.end(), geometry.materials.begin(), geometry.materials.end());
        }
        std::vector<std::pair<u32, const Geometry*>> thinList;
        thinList.reserve(thin.size());
        for (const auto& [group, g] : thin)
        {
            thinList.emplace_back(group, &g);
        }
        std::vector<PlantCards> thinCards(thinList.size());
        tasks.ParallelFor(u32(thinList.size()),
                          [&](u32 i)
                          {
                              PlantCardSettings s = cardSettings;
                              s.boxSize = errors[k] * settings.ommScale;
                              thinCards[i] = MakePlantCards(thinList[i].second->Source(), s);
                          });
        for (size_t i = 0; i < thinList.size(); ++i)
        {
            const auto [group, g] = thinList[i];
            const PlantCards& cards = thinCards[i];
            const u32 first = lods.cards.Triangles();
            AppendPlantCards(lods.cards, cards);
            PlantLodPart& part = parts.At(group, kPlantCardPart);
            for (u32 c = 0; c < cards.Triangles(); ++c)
            {
                AddCardTriangle(part, first + c, &cards.positions[c * 3]);
            }
            for (u32 t : cards.keptTriangles)
            {
                AddTriangles(parts.At(group, g->materials[t]), *g, std::span<const u32>(&t, 1));
            }
        }
        level.parts = parts.Take();
        lods.levels.push_back(std::move(level));
    }

    // The bounds cards: the whole plant, rigid.
    {
        PlantLodLevel level;
        level.bounds = true;
        level.error = 0.5f * std::max({model.boundsMax.x - model.boundsMin.x, model.boundsMax.y - model.boundsMin.y,
                                       model.boundsMax.z - model.boundsMin.z});
        level.arc = lods.schedule.frozenArc;
        level.distance = boundsDistance;
        level.groupRoots = {0};
        PlantCardSettings boundsSettings = cardSettings;
        boundsSettings.fragmentLevel =
            std::clamp(u32(std::ceil(std::log2(std::max(settings.farPixels, 1.0f)))), settings.fragmentLevel, 6u);
        boundsSettings.level = std::min(boundsSettings.fragmentLevel + 2u, 8u);
        const PlantCards cards = MakePlantBoundsCards(
            model.boundsMin, model.boundsMax, boundsSettings,
            [&](const PlantTriangleSink& sink)
            {
                for (const PlantBranch& b : model.branches)
                {
                    for (size_t i = 0; i + 2 < b.indices.size(); i += 3)
                    {
                        float3 p[3];
                        float3 n[3];
                        float2 uv[3];
                        for (u32 c = 0; c < 3; ++c)
                        {
                            p[c] = b.positions[b.indices[i + c]];
                            n[c] = b.normals[b.indices[i + c]];
                            uv[c] = PlantTextureUv(b.uvs[b.indices[i + c]]);
                        }
                        sink(p, n, uv, b.material);
                    }
                }
                for (const PlantTwig& twig : model.twigs)
                {
                    const PlantTemplate& t = model.templates[twig.templ];
                    for (size_t i = 0; i + 2 < t.indices.size(); i += 3)
                    {
                        float3 p[3];
                        float3 n[3];
                        float2 uv[3];
                        for (u32 c = 0; c < 3; ++c)
                        {
                            p[c] = PlaceTwigPoint(twig, t.positions[t.indices[i + c]]);
                            n[c] = PlaceTwigNormal(twig, t.normals[t.indices[i + c]]);
                            uv[c] = PlantTextureUv(t.uvs[t.indices[i + c]]);
                        }
                        sink(p, n, uv, t.material);
                    }
                }
            },
            settings.boundsCards);
        const u32 first = lods.cards.Triangles();
        AppendPlantCards(lods.cards, cards);
        PlantLodPart part{.group = 0, .material = kPlantCardPart};
        for (u32 c = 0; c < cards.Triangles(); ++c)
        {
            AddCardTriangle(part, first + c, &cards.positions[c * 3]);
        }
        level.parts.push_back(std::move(part));
        lods.levels.push_back(std::move(level));
    }
    return lods;
}

} // namespace air::renderer
