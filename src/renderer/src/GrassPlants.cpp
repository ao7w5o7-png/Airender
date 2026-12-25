#include "air/renderer/GrassPlants.h"

#include "air/renderer/Transfer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace air::pt
{

using hlsl::cross;
using hlsl::dot;
using hlsl::float3;
using hlsl::length;
using hlsl::lerp;
using hlsl::normalize;

namespace
{

constexpr float kPi = 3.14159265f;

// A small generator of its own: the same plants every run (compilers that order the draws among a call's arguments
// differently make others of the same kind).
class Random
{
public:
    explicit Random(u32 seed) : mState(seed * 0x9E3779B9u + 0x7F4A7C15u) {}

    float Next() // 0 - 1
    {
        mState = mState * 747796405u + 2891336453u;
        const u32 word = ((mState >> ((mState >> 28u) + 4u)) ^ mState) * 277803737u;
        return float(((word >> 22u) ^ word) >> 8u) * (1.0f / 16777216.0f);
    }
    float Between(float low, float high) { return low + (high - low) * Next(); }

private:
    u32 mState;
};

u32 HalfPair(float low, float high)
{
    return u32(renderer::FloatToHalf(low)) | (u32(renderer::FloatToHalf(high)) << 16);
}

u32 Unorm8(float value)
{
    return u32(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
}

u32 OctEncode8(float3 n)
{
    const float sum = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    float x = n.x / sum;
    float z = n.z / sum;
    if (n.y < 0.0f)
    {
        const float turned = (1.0f - std::abs(z)) * (x >= 0.0f ? 1.0f : -1.0f);
        z = (1.0f - std::abs(x)) * (z >= 0.0f ? 1.0f : -1.0f);
        x = turned;
    }
    return Unorm8(0.5f * x + 0.5f) | (Unorm8(0.5f * z + 0.5f) << 8);
}

// Rotates v about the unit axis k.
float3 Rotate(float3 v, float3 k, float angle)
{
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0f - c));
}

float3 AnyAcross(float3 d)
{
    const float3 other = std::abs(d.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    return normalize(cross(d, other));
}

// A direction `angle` radians off d, `turn` radians about it.
float3 Off(float3 d, float angle, float turn)
{
    const float3 a = AnyAcross(d);
    const float3 b = cross(d, a);
    return normalize(d * std::cos(angle) + (a * std::cos(turn) + b * std::sin(turn)) * std::sin(angle));
}

struct Look
{
    float3 color;
    float translucency = 0.0f;
    float open = 1.0f;
};

// A template being made: its quads with the place each takes in the order.
class PlantBuilder
{
public:
    PlantBuilder(u32 seed, float3 fresh, float3 dry) : random(seed), green(fresh), straw(dry) {}

    Random random;
    float3 green; // stems and leaves take the sward's colours
    float3 straw;

    // A length of stem from a to b, `ra` and `rb` its radii.
    void Stem(float order, float3 a, float3 b, float ra, float rb, const Look& look)
    {
        if (rb > ra) // a strip narrows from its base
        {
            std::swap(a, b);
            std::swap(ra, rb);
        }
        Add(order, a, b - a, AnyAcross(normalize(b - a)) * ra, rb / std::max(ra, 1e-6f), gpu::kGrassQuadStem, look,
            float3(a.x, 0.02f, a.z));
        mHeight = std::max({mHeight, a.y, b.y});
    }

    // A flat length of leaf, `half` metres either side of its rib at a and half * taper at b; `leaf`: of a broad leaf
    // (GrassPlantQuad::leaf).
    void Strip(float order, float3 a, float3 b, float3 across, float half, float taper, const Look& look, u32 leaf = 0)
    {
        const float3 facing = cross(across, b - a); // up, also of one laid from the tip back
        Add(order, a, b - a, across * half, taper, gpu::kGrassQuadStrip, look, facing.y < 0.0f ? -facing : facing);
        mParts.back().leaf = leaf;
    }

    // A leaf from `base` along `axis`, `half` metres wide either side at `widest` of its length.
    void Leaf(float order, float3 base, float3 axis, float3 across, float half, float widest, const Look& look,
              float3 facing)
    {
        Add(order, base, axis, across * half, widest, 0, look, facing);
        mLeafArea += length(axis) * half;
    }

    void Petal(float order, float3 base, float3 axis, float3 across, float half, float widest, const Look& look,
               float3 facing)
    {
        Add(order, base, axis, across * half, widest, gpu::kGrassQuadPetal, look, facing);
    }

    // A narrow leaf in `segments` strips that rises along `direction` and arches over.
    void Ribbon(float order, float3 base, float3 direction, float size, float half, float droop, u32 segments,
                const Look& look)
    {
        float3 p = base;
        float3 d = direction;
        const float3 across = normalize(cross(direction, float3(0.0f, 1.0f, 0.0f)) + float3(1e-5f, 0.0f, 0.0f));
        for (u32 i = 0; i < segments; ++i)
        {
            const float t0 = float(i) / float(segments);
            const float t1 = float(i + 1) / float(segments);
            const auto width = [&](float t) { return half * std::sqrt(std::max(1.0f - t * t, 0.0f)) + 0.02f * half; };
            const float3 next = p + d * (size / float(segments));
            Strip(order, p, next, across, width(t0), width(t1) / width(t0), look);
            p = next;
            d = normalize(d + float3(0.0f, -droop / float(segments), 0.0f));
        }
        mHeight = std::max(mHeight, p.y);
    }

    // What of the plant stands above `sward` metres: its area, one side of it, and its mean albedo. A stem turns to
    // every eye, which counts it twice against a leaf of its size.
    float Above(float sward, float3& color) const
    {
        float area = 0.0f;
        float3 sum = {0.0f, 0.0f, 0.0f};
        for (const Part& part : mParts)
        {
            if (part.base.y + 0.5f * part.axis.y <= sward)
            {
                continue;
            }
            float own = length(part.axis) * length(part.side);
            own *= (part.flags & (gpu::kGrassQuadStem | gpu::kGrassQuadStrip)) != 0u ? 1.0f + part.shape : 1.0f;
            own *= (part.flags & gpu::kGrassQuadStem) != 0u ? 2.0f : 1.0f;
            area += own;
            sum = sum + part.look.color * own;
        }
        color = area > 0.0f ? sum * (1.0f / area) : sum;
        return area;
    }

    // The quads that hold the plant up (Mixed's come after them).
    u32 Structure() const
    {
        return u32(std::count_if(mParts.begin(), mParts.end(), [](const Part& p) { return p.order < 0.9f; }));
    }

    // Closes the template: its quads in order after `out`'s, and what the shaders know of its shape. `crown`: its
    // leaves shade each other as an ellipsoid of them.
    gpu::GrassPlantTemplate Finish(bool crown, std::vector<gpu::GrassPlantQuad>& out)
    {
        std::stable_sort(mParts.begin(), mParts.end(), [](const Part& a, const Part& b) { return a.order < b.order; });
        gpu::GrassPlantTemplate t{};
        t.firstQuad = u32(out.size());
        t.quads = std::min(u32(mParts.size()), gpu::kGrassMaxPlantQuads);
        float reach = 0.0f;
        float top = mHeight;
        for (const Part& part : mParts)
        {
            const float3 end = part.base + part.axis;
            reach = std::max({reach, std::sqrt(part.base.x * part.base.x + part.base.z * part.base.z),
                              std::sqrt(end.x * end.x + end.z * end.z) + length(part.side)});
            top = std::max({top, part.base.y, end.y});
        }
        t.height = std::max(top, 0.01f);
        t.reach = reach;
        t.crownMiddle = 0.5f * t.height;
        t.crownHalf = 0.5f * t.height;
        t.crownRadius = std::max(reach, 0.01f);
        t.opacity = 0.0f;
        if (crown)
        {
            // The ellipsoid that holds nine tenths of the leaves, evenly full of them.
            std::vector<float> heights;
            std::vector<float> radii;
            for (const Part& part : mParts)
            {
                if ((part.flags & (gpu::kGrassQuadStem | gpu::kGrassQuadStrip)) == 0u)
                {
                    heights.push_back(part.base.y);
                    radii.push_back(std::sqrt(part.base.x * part.base.x + part.base.z * part.base.z));
                }
            }
            std::sort(heights.begin(), heights.end());
            std::sort(radii.begin(), radii.end());
            if (!heights.empty())
            {
                const float low = heights[heights.size() / 25];
                const float high = heights[heights.size() - 1 - heights.size() / 50];
                t.crownMiddle = 0.5f * (low + high);
                t.crownHalf = std::max(0.5f * (high - low) * 1.12f, 0.02f);
                t.crownRadius = std::max(radii[radii.size() * 9 / 10] * 1.15f, 0.02f);
                const float volume = 4.0f / 3.0f * kPi * t.crownHalf * t.crownRadius * t.crownRadius;
                t.opacity = 0.5f * mLeafArea / volume;
            }
        }
        for (Part& part : mParts)
        {
            if (out.size() - t.firstQuad >= t.quads)
            {
                break;
            }
            if (crown)
            {
                // How open to the sky a leaf hangs: by how near it is to the crown's outside, and to its top.
                const float3 q = {part.base.x / t.crownRadius, (part.base.y - t.crownMiddle) / t.crownHalf,
                                  part.base.z / t.crownRadius};
                const float outside = std::clamp(length(q), 0.0f, 1.0f);
                part.look.open *=
                    lerp(0.22f, 1.0f, outside * outside) * lerp(0.6f, 1.0f, 0.5f + 0.5f * std::clamp(q.y, -1.0f, 1.0f));
                part.facing = float3(q.x, q.y + 0.35f, q.z);
            }
            out.push_back(Pack(part));
        }
        return t;
    }

private:
    struct Part
    {
        float order = 0.0f;
        float3 base;
        float3 axis;
        float3 side;
        float shape = 0.0f;
        u32 flags = 0;
        Look look;
        float3 facing;
        float phase = 0.0f;
        u32 leaf = 0;
    };

    void Add(float order, float3 base, float3 axis, float3 side, float shape, u32 flags, const Look& look,
             float3 facing)
    {
        mParts.push_back({order, base, axis, side, shape, flags, look, facing, random.Next()});
    }

    static gpu::GrassPlantQuad Pack(const Part& part)
    {
        gpu::GrassPlantQuad q{};
        q.base0 = HalfPair(part.base.x, part.base.y);
        q.base1 = HalfPair(part.base.z, part.axis.x);
        q.axis = HalfPair(part.axis.y, part.axis.z);
        q.side0 = HalfPair(part.side.x, part.side.y);
        q.side1 = u32(renderer::FloatToHalf(part.side.z)) | (Unorm8(part.shape) << 16) | (part.flags << 24);
        q.color = Unorm8(std::sqrt(std::max(part.look.color.x, 0.0f))) |
                  (Unorm8(std::sqrt(std::max(part.look.color.y, 0.0f))) << 8) |
                  (Unorm8(std::sqrt(std::max(part.look.color.z, 0.0f))) << 16) | (Unorm8(part.look.translucency) << 24);
        const float3 facing = length(part.facing) > 1e-6f ? normalize(part.facing) : float3(0.0f, 1.0f, 0.0f);
        q.normal = OctEncode8(facing) | (Unorm8(part.look.open) << 16) | (Unorm8(part.phase) << 24);
        q.leaf = part.leaf;
        return q;
    }

    std::vector<Part> mParts;
    float mHeight = 0.0f;
    float mLeafArea = 0.0f;
};

// The orders of a template's parts: what holds it up first, then the rest mixed evenly.
constexpr float kFirst = 0.0f;
float Mixed(Random& random)
{
    return 1.0f + random.Next();
}

float3 Vary(Random& random, float3 color, float light, float warm)
{
    const float l = 1.0f + light * (random.Next() - 0.5f);
    const float w = warm * (random.Next() - 0.5f);
    return {color.x * l * (1.0f + w), color.y * l, color.z * l * (1.0f - w)};
}

// A flowering stem from `base`, `size` metres long, leaning out by `lean` radians towards `heading` and bending over;
// its points and directions at `count` + 1 even steps.
struct Culm
{
    std::vector<float3> points;
    std::vector<float3> directions;
};

Culm GrowCulm(PlantBuilder& b, float3 base, float size, float heading, float lean, float bend, u32 count, float radius,
              const Look& look)
{
    Culm c;
    float3 p = base;
    float3 d = Off({0.0f, 1.0f, 0.0f}, lean, heading);
    const float3 out = normalize(float3(d.x, 0.0f, d.z) + float3(1e-5f, 0.0f, 0.0f));
    c.points.push_back(p);
    c.directions.push_back(d);
    for (u32 i = 0; i < count; ++i)
    {
        const float t = float(i + 1) / float(count);
        const float3 next = p + d * (size / float(count));
        const float r0 = radius * lerp(1.0f, 0.35f, float(i) / float(count));
        const float r1 = radius * lerp(1.0f, 0.35f, t);
        b.Stem(kFirst + 0.01f * float(i), p, next, r0, r1, look);
        p = next;
        d = normalize(d + out * (bend * t / float(count)) + float3(0.0f, -0.35f * bend * t / float(count), 0.0f));
        c.points.push_back(p);
        c.directions.push_back(d);
    }
    return c;
}

float3 At(const std::vector<float3>& points, float t)
{
    const float x = std::clamp(t, 0.0f, 1.0f) * float(points.size() - 1);
    const size_t i = std::min(size_t(x), points.size() - 2);
    return lerp(points[i], points[i + 1], x - float(i));
}

// The turn (Off's about the upright) that leans towards a plant's +x, the side its heads nod to (kGrassPlantLee).
constexpr float kLee = -0.5f * kPi;

// Oat grasses: culms that nod over at their tops, long spikelets hanging from thin branches on that side.
void MakePanicle(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const float s = height / 0.75f; // the details' scale: a plant of 0.75 m
    const u32 culms = 3 + u32(r.Next() * 3.0f);
    for (u32 i = 0; i < culms; ++i)
    {
        const float baseX = 0.03f * s * r.Between(-1.0f, 1.0f);
        const float baseZ = 0.03f * s * r.Between(-1.0f, 1.0f);
        const float size = height * r.Between(0.75f, 1.14f);
        const float heading = kLee + r.Between(-0.9f, 0.9f);
        const float lean = r.Between(0.04f, 0.3f);
        const Look stem{lerp(b.green, b.straw, r.Between(0.2f, 0.85f)), 0.0f, 1.0f};
        const Culm c =
            GrowCulm(b, {baseX, 0.0f, baseZ}, size, heading, lean, r.Between(0.7f, 1.9f), 5, 0.0007f * s, stem);
        const float3 tip = c.directions.back();
        const float3 lee = normalize(float3(tip.x, 0.0f, tip.z) + float3(1e-5f, 0.0f, 0.0f));
        const float3 beside = {-lee.z, 0.0f, lee.x};
        const float from = r.Between(0.58f, 0.7f);
        const u32 nodes = 10;
        for (u32 w = 0; w < nodes; ++w)
        {
            const float u = float(w) / float(nodes - 1);
            const float3 p = At(c.points, lerp(from, 1.0f, u));
            const float3 d = normalize(At(c.directions, lerp(from, 1.0f, u)));
            const u32 branches = w + 1 < nodes ? 1 + u32(r.Next() * 2.3f) : 1;
            for (u32 k = 0; k < branches; ++k)
            {
                const float branch = s * lerp(0.062f, 0.012f, u) * r.Between(0.45f, 1.3f);
                const float along = r.Between(0.45f, 1.1f);
                const float aside = r.Between(0.15f, 0.8f);
                const float3 out = normalize(d * along + lee * aside + beside * r.Between(-0.55f, 0.55f));
                const float3 end = p + out * branch;
                b.Stem(Mixed(r), p, end, 0.0002f * s, 0.00013f * s, stem);
                const u32 spikelets = 1 + u32(r.Next() * 2.4f);
                for (u32 j = 0; j < spikelets; ++j)
                {
                    const float3 at = lerp(end, p, 0.3f * float(j) * r.Between(0.6f, 1.2f));
                    const float down = r.Between(0.25f, 0.95f);
                    const float3 hangs =
                        normalize(out + lee * 0.25f + beside * r.Between(-0.3f, 0.3f) - float3(0.0f, down, 0.0f));
                    const Look look{Vary(r, color, 0.6f, 0.3f), 0.5f, 1.0f};
                    const float grain = 0.0325f * s * r.Between(0.7f, 1.3f);
                    b.Leaf(Mixed(r), at, hangs * grain, AnyAcross(hangs), 0.0021f * s, 0.32f, look, out);
                }
            }
        }
        if (r.Next() < 0.6f) // a leaf on the stem
        {
            const float t = r.Between(0.12f, 0.5f);
            const float3 d = Off(normalize(At(c.directions, t)), r.Between(0.35f, 0.7f), r.Between(0.0f, 2.0f * kPi));
            b.Ribbon(1.0f, At(c.points, t), d, 0.2f * s * r.Between(0.7f, 1.2f), 0.0022f * s, r.Between(0.6f, 1.6f), 4,
                     {Vary(r, lerp(b.green, b.straw, 0.3f), 0.5f, 0.3f), 0.7f, 1.0f});
        }
    }
}

void MakeSpike(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const float s = height / 0.7f;
    const u32 culms = 3 + u32(r.Next() * 3.0f);
    for (u32 i = 0; i < culms; ++i)
    {
        const float heading = r.Between(0.0f, 2.0f * kPi);
        const float3 base = {0.025f * s * std::cos(heading), 0.0f, 0.025f * s * std::sin(heading)};
        const float size = height * r.Between(0.7f, 1.05f);
        const Look stem{lerp(b.green, b.straw, r.Between(0.1f, 0.7f)), 0.0f, 1.0f};
        const Culm c =
            GrowCulm(b, base, size, heading, r.Between(0.02f, 0.24f), r.Between(0.15f, 0.9f), 5, 0.0011f * s, stem);
        const float from = 1.0f - r.Between(0.1f, 0.17f);
        const float3 tone = Vary(r, color, 0.4f, 0.3f);
        const u32 spikelets = 44;
        for (u32 k = 0; k < spikelets; ++k)
        {
            const float u = (float(k) + 0.5f) / float(spikelets);
            const float t = lerp(from, 1.0f, u);
            const float3 d = normalize(At(c.directions, t));
            const float3 out = Off(d, 1.35f, 2.39996f * float(k));
            const float body = 0.0036f * s * std::sqrt(std::max(std::sin(kPi * (0.06f + 0.9f * u)), 0.0f));
            const float3 along = normalize(d + out * 0.75f);
            const Look look{Vary(r, tone, 0.5f, 0.2f), 0.55f, 0.9f};
            b.Leaf(Mixed(r), At(c.points, t) + out * (0.4f * body), along * (0.0125f * s * r.Between(0.8f, 1.25f)),
                   normalize(cross(along, out)), 0.0012f * s, 0.3f, look, out);
        }
        for (u32 k = 0; k < 2; ++k)
        {
            const float t = r.Between(0.1f, 0.45f);
            const float3 d = Off(normalize(At(c.directions, t)), r.Between(0.3f, 0.7f), r.Between(0.0f, 2.0f * kPi));
            b.Ribbon(1.0f, At(c.points, t), d, 0.18f * s * r.Between(0.7f, 1.2f), 0.0028f * s, r.Between(0.6f, 1.5f), 4,
                     {Vary(r, b.green, 0.5f, 0.3f), 0.8f, 1.0f});
        }
    }
}

void MakeFeather(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const float s = height / 0.6f;
    // A dense tuft of wiry leaves.
    for (u32 i = 0; i < 26; ++i)
    {
        const float heading = r.Between(0.0f, 2.0f * kPi);
        const float3 base = {0.03f * s * r.Next() * std::cos(heading), 0.0f, 0.03f * s * r.Next() * std::sin(heading)};
        b.Ribbon(i < 8 ? 0.5f : Mixed(r), base, Off({0.0f, 1.0f, 0.0f}, r.Between(0.1f, 0.65f), heading),
                 height * r.Between(0.4f, 0.75f), 0.0011f * s, r.Between(0.5f, 1.3f), 4,
                 {Vary(r, lerp(b.green, b.straw, r.Between(0.2f, 0.8f)), 0.5f, 0.2f), 0.6f, 0.8f});
    }
    // Its stems, each with a few awns that bend over and stream away.
    const u32 culms = 7 + u32(r.Next() * 4.0f);
    for (u32 i = 0; i < culms; ++i)
    {
        const float heading = r.Between(0.0f, 2.0f * kPi);
        const float3 base = {0.02f * s * std::cos(heading), 0.0f, 0.02f * s * std::sin(heading)};
        const float size = height * r.Between(0.6f, 0.85f);
        const Look stem{lerp(b.green, b.straw, r.Between(0.3f, 0.8f)), 0.0f, 1.0f};
        const Culm c =
            GrowCulm(b, base, size, heading, r.Between(0.04f, 0.32f), r.Between(0.1f, 0.4f), 4, 0.0009f * s, stem);
        const u32 awns = 4 + u32(r.Next() * 3.0f);
        for (u32 k = 0; k < awns; ++k)
        {
            float3 p = At(c.points, r.Between(0.86f, 1.0f));
            float3 d = Off(normalize(c.directions.back()), r.Between(0.1f, 0.45f), r.Between(0.0f, 2.0f * kPi));
            const float awn = s * r.Between(0.2f, 0.32f);
            const u32 parts = 6;
            const float order = k < 2 ? 0.6f : Mixed(r);
            const Look look{Vary(r, color, 0.3f, 0.12f), 0.85f, 1.0f};
            for (u32 j = 0; j < parts; ++j)
            {
                // Bare where it leaves the grain, feathered beyond, thinning out at its tip.
                const auto half = [&](float t)
                { return s * 0.0021f * std::sin(kPi * std::pow(t, 0.75f)) + s * 0.00022f; };
                const float3 next = p + d * (awn / float(parts));
                const float t0 = float(j) / float(parts);
                const float t1 = float(j + 1) / float(parts);
                b.Stem(order, p, next, half(t0), half(t1), look);
                p = next;
                d = normalize(d + float3(0.0f, -0.24f, 0.0f) + Off(d, 1.57f, r.Between(0.0f, 2.0f * kPi)) * 0.07f);
            }
        }
    }
}

// A flower's petals about its middle, facing `up`: `count` of them, `size` metres long.
void Rays(PlantBuilder& b, float3 middle, float3 up, u32 count, float inner, float size, float half, float widest,
          float raise, float3 color, float translucency, float order)
{
    Random& r = b.random;
    const float turn = r.Between(0.0f, 2.0f * kPi);
    for (u32 i = 0; i < count; ++i)
    {
        const float angle = turn + 2.0f * kPi * (float(i) + r.Between(-0.15f, 0.15f)) / float(count);
        const float3 out = Off(up, 0.5f * kPi - raise + r.Between(-0.12f, 0.12f), angle);
        const float3 across = normalize(cross(up, out));
        b.Petal(order + (i % 2 == 0 ? 0.0f : 0.02f), middle + out * inner, out * (size * r.Between(0.88f, 1.1f)),
                across, half, widest, {Vary(r, color, 0.16f, 0.05f), translucency, 1.0f}, up);
    }
}

void MakeDaisy(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const float s = height / 0.4f;
    const u32 stems = 1 + u32(r.Next() * 3.0f);
    for (u32 i = 0; i < stems; ++i)
    {
        const float heading = r.Between(0.0f, 2.0f * kPi);
        const float3 base = {0.015f * s * std::cos(heading), 0.0f, 0.015f * s * std::sin(heading)};
        const Look stem{Vary(r, b.green, 0.3f, 0.2f), 0.0f, 1.0f};
        const Culm c = GrowCulm(b, base, height * r.Between(0.65f, 1.05f), heading, r.Between(0.03f, 0.3f),
                                r.Between(0.0f, 0.4f), 5, 0.0013f * s, stem);
        const float3 up = normalize(c.directions.back() + float3(r.Between(-0.9f, 0.9f), 0.1f, r.Between(-0.9f, 0.9f)));
        const float3 head = c.points.back();
        const float size = s * r.Between(0.85f, 1.15f);
        Rays(b, head, up, 13, 0.0045f * size, 0.0185f * size, 0.0037f * size, 0.62f, 0.12f, color, 0.55f, 0.3f);
        Rays(b, head + up * (0.0022f * size), up, 7, 0.0f, 0.0062f * size, 0.0028f * size, 0.6f, 0.1f,
             {0.62f, 0.38f, 0.02f}, 0.2f, 0.2f);
        Rays(b, head + up * (0.0036f * size), up, 5, 0.0f, 0.004f * size, 0.0022f * size, 0.6f, 0.05f,
             {0.72f, 0.47f, 0.03f}, 0.2f, 0.25f);
        for (u32 k = 0; k < 5; ++k)
        {
            const float t = r.Between(0.02f, 0.6f);
            const float3 d = Off(normalize(At(c.directions, t)), r.Between(0.5f, 1.1f), r.Between(0.0f, 2.0f * kPi));
            const float3 across = normalize(cross(d, float3(0.0f, 1.0f, 0.0f)) + float3(1e-5f, 0.0f, 0.0f));
            b.Leaf(Mixed(r), At(c.points, t), d * (0.04f * s * r.Between(0.6f, 1.2f)), across, 0.005f * s, 0.65f,
                   {Vary(r, b.green * 0.85f, 0.4f, 0.2f), 0.6f, 0.85f}, {0.0f, 1.0f, 0.0f});
        }
    }
}

void MakeButtercup(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const float s = height / 0.4f;
    const float heading = r.Between(0.0f, 2.0f * kPi);
    const Look stem{Vary(r, b.green, 0.3f, 0.2f), 0.0f, 1.0f};
    const Culm c = GrowCulm(b, {}, 0.62f * height, heading, r.Between(0.02f, 0.2f), 0.2f, 4, 0.0012f * s, stem);
    const u32 flowers = 4 + u32(r.Next() * 4.0f);
    for (u32 i = 0; i < flowers; ++i)
    {
        const float t = i == 0 ? 1.0f : r.Between(0.45f, 1.0f);
        const float3 from = At(c.points, t);
        const float3 d =
            Off(normalize(At(c.directions, t)), i == 0 ? 0.1f : r.Between(0.3f, 0.75f), r.Between(0.0f, 2.0f * kPi));
        const float branch = height * r.Between(0.2f, 0.42f);
        const float3 bend = from + d * (0.5f * branch);
        const float3 head = bend + normalize(d + float3(0.0f, 0.8f, 0.0f)) * (0.5f * branch);
        b.Stem(0.1f, from, bend, 0.0007f * s, 0.0006f * s, stem);
        b.Stem(0.1f, bend, head, 0.0006f * s, 0.0005f * s, stem);
        const float3 up = normalize(float3(r.Between(-0.5f, 0.5f), 1.0f, r.Between(-0.5f, 0.5f)));
        const float size = s * r.Between(0.8f, 1.15f);
        Rays(b, head, up, 5, 0.001f * size, 0.0115f * size, 0.0052f * size, 0.62f, r.Between(0.25f, 0.7f), color, 0.5f,
             0.3f);
        Rays(b, head + up * (0.0012f * size), up, 5, 0.0f, 0.0035f * size, 0.0014f * size, 0.6f, 0.5f,
             {0.5f, 0.38f, 0.02f}, 0.2f, 0.4f);
    }
    for (u32 k = 0; k < 12; ++k)
    {
        const float t = r.Between(0.0f, 0.7f);
        const float3 d = Off({0.0f, 1.0f, 0.0f}, r.Between(0.7f, 1.35f), r.Between(0.0f, 2.0f * kPi));
        const float3 across = normalize(cross(d, float3(0.0f, 1.0f, 0.0f)));
        b.Leaf(Mixed(r), At(c.points, t), d * (0.045f * s * r.Between(0.6f, 1.2f)), across, 0.009f * s, 0.6f,
               {Vary(r, b.green * 0.85f, 0.4f, 0.2f), 0.6f, 0.8f}, {0.0f, 1.0f, 0.0f});
    }
}

void MakeSage(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const float s = height / 0.55f;
    const u32 stems = 2 + u32(r.Next() * 4.0f);
    for (u32 i = 0; i < stems; ++i)
    {
        const float heading = r.Between(0.0f, 2.0f * kPi);
        const float3 base = {0.03f * s * std::cos(heading), 0.0f, 0.03f * s * std::sin(heading)};
        const Look stem{lerp(b.green, float3(0.1f, 0.06f, 0.1f), r.Between(0.2f, 0.7f)), 0.0f, 1.0f};
        const Culm c = GrowCulm(b, base, height * r.Between(0.7f, 1.08f), heading, r.Between(0.03f, 0.22f),
                                r.Between(0.0f, 0.3f), 6, 0.0016f * s, stem);
        const float from = r.Between(0.45f, 0.58f);
        const float3 tone = Vary(r, color, 0.3f, 0.25f);
        const u32 whorls = 15;
        for (u32 w = 0; w < whorls; ++w)
        {
            const float u = float(w) / float(whorls - 1);
            const float t = lerp(from, 1.0f, u);
            const float3 p = At(c.points, t);
            const float3 d = normalize(At(c.directions, t));
            const u32 flowers = w + 2 < whorls ? 5 : 3;
            for (u32 k = 0; k < flowers; ++k)
            {
                const float3 out =
                    Off(d, r.Between(0.75f, 1.25f),
                        2.0f * kPi * (float(k) + 0.5f * float(w % 2) + r.Between(-0.2f, 0.2f)) / float(flowers));
                const float size = s * 0.0125f * lerp(1.1f, 0.45f, u) * r.Between(0.8f, 1.2f);
                const float3 across = normalize(cross(out, d));
                const float3 at = p + d * (height * 0.03f * r.Between(-0.6f, 0.6f)); // its whorl's, not all in a ring
                b.Petal(Mixed(r), at, out * size, across, 0.42f * size, 0.65f,
                        {Vary(r, tone, 0.45f, 0.2f), 0.6f, lerp(0.75f, 1.0f, u)}, normalize(out + d * 0.6f));
            }
        }
        for (u32 k = 0; k < 8; ++k)
        {
            const u32 pair = k / 2;
            const float t = 0.5f * (float(pair) + 0.4f) / 4.0f;
            const float3 d = Off(normalize(At(c.directions, t)), r.Between(0.8f, 1.2f),
                                 kPi * float(k % 2) + 1.57f * float(pair % 2) + r.Between(-0.2f, 0.2f));
            const float3 across = normalize(cross(d, float3(0.0f, 1.0f, 0.0f)) + float3(1e-5f, 0.0f, 0.0f));
            b.Leaf(Mixed(r), At(c.points, t), d * (0.055f * s * r.Between(0.7f, 1.15f)), across, 0.0095f * s, 0.4f,
                   {Vary(r, b.green * 0.85f, 0.4f, 0.2f), 0.5f, 0.85f}, {0.0f, 1.0f, 0.0f});
        }
    }
}

void MakeHerb(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const u32 leaves = 8 + u32(r.Next() * 6.0f);
    for (u32 i = 0; i < leaves; ++i)
    {
        const float heading = 2.39996f * float(i) + r.Between(-0.3f, 0.3f);
        const float rise = r.Between(0.35f, 1.15f);
        const float size = height * r.Between(0.85f, 1.35f);
        const Look look{Vary(r, color, 0.45f, 0.3f), 0.6f, lerp(1.0f, 0.7f, rise / 1.15f)};
        float3 d = Off({0.0f, 1.0f, 0.0f}, rise, heading);
        const float3 across = normalize(cross(d, float3(0.0f, 1.0f, 0.0f)));
        constexpr u32 kParts = 7;
        // Where a leaf comes down it lies on the ground, 2 cm over the root, also the smallest plant's (scale 0.45).
        constexpr float kLies = 0.045f;
        std::array<float3, kParts + 1> points{};
        std::array<float3, kParts> ways{};
        for (u32 k = 0; k < kParts; ++k)
        {
            points[k + 1] = points[k] + d * (size / float(kParts));
            points[k + 1].y = std::max(points[k + 1].y, kLies);
            ways[k] = normalize(points[k + 1] - points[k]);
            d = normalize(d + float3(0.0f, -0.22f, 0.0f));
        }
        const auto half = [&](float t)
        {
            return size * (0.018f * (1.0f - t) + 0.002f +
                           0.17f * std::pow(std::max(std::sin(kPi * std::pow(t, 0.8f)), 0.0f), 0.9f));
        };
        const u32 own = 1 + u32(r.Next() * 254.0f);
        const float order = i < 5 ? 0.2f : Mixed(r);
        for (u32 k = 0; k < kParts; ++k)
        {
            const float t0 = float(k) / float(kParts);
            const float t1 = float(k + 1) / float(kParts);
            // From the middle of one bend to the middle of the next: down, or up where it comes to lie.
            const float3 from = ways[k > 0 ? k - 1 : k];
            const float3 to = ways[k + 1 < kParts ? k + 1 : k];
            const float turn =
                0.5f * std::acos(std::clamp(dot(from, to), -1.0f, 1.0f)) * (to.y > from.y ? -1.0f : 1.0f);
            const u32 bend = u32(std::lround(128.0f + 127.0f * std::clamp(turn / gpu::kGrassLeafBend, -1.0f, 1.0f)));
            // Wider pieces first keep the taper under one: a strip narrows from its base.
            const float w0 = half(t0);
            const float w1 = half(t1);
            if (w1 > w0)
            {
                b.Strip(order, points[k + 1], points[k], across, w1, w0 / w1, look,
                        Unorm8(t1) | (Unorm8(t0) << 8) | (bend << 16) | (own << 24));
            }
            else
            {
                b.Strip(order, points[k], points[k + 1], across, w0, w1 / w0, look,
                        Unorm8(t0) | (Unorm8(t1) << 8) | (bend << 16) | (own << 24));
            }
        }
    }
}

void MakeShrub(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const float leaf = 0.024f + 0.008f * height;
    const float3 bark = {0.13f, 0.10f, 0.075f};
    const auto twigLeaves = [&](float3 a, float3 e, float along)
    {
        const float3 d = normalize(e - a);
        const u32 count = std::max(u32(length(e - a) / (0.42f * leaf)), 3u);
        for (u32 i = 0; i < count; ++i)
        {
            const float t = (float(i) + r.Between(0.2f, 0.8f)) / float(count);
            const float3 out = Off(d, r.Between(0.5f, 1.25f), 2.39996f * float(i) + r.Between(-0.5f, 0.5f));
            // Leaves turn their faces up to the light.
            const float3 axis = normalize(out + float3(0.0f, r.Between(-0.25f, 0.45f), 0.0f));
            float3 across = cross(axis, float3(r.Between(-0.55f, 0.55f), 1.0f, r.Between(-0.55f, 0.55f)));
            across = length(across) > 1e-4f ? normalize(across) : AnyAcross(axis);
            const float size = leaf * r.Between(0.6f, 1.2f);
            // Young leaves at the twigs' ends are lighter and yellower.
            const float young = along * t * r.Next();
            const float3 tone = lerp(color, float3(color.x * 1.7f, color.y * 1.45f, color.z * 1.0f), 0.8f * young);
            const float3 worn = r.Next() < 0.025f ? float3(0.24f, 0.15f, 0.05f) : tone;
            b.Leaf(Mixed(r), lerp(a, e, t), axis * size, across, 0.3f * size, 0.45f,
                   {Vary(r, worn, 0.5f, 0.3f), 0.65f, 1.0f}, out);
        }
    };
    const u32 stems = 9 + u32(r.Next() * 5.0f);
    for (u32 i = 0; i < stems; ++i)
    {
        const float heading = 2.0f * kPi * (float(i) + r.Between(-0.35f, 0.35f)) / float(stems);
        const float lean = r.Between(0.08f, 0.95f);
        const float size = height * r.Between(0.62f, 1.02f) * lerp(1.0f, 0.86f, lean);
        const u32 parts = 6;
        float3 p = {0.05f * height * std::cos(heading), 0.0f, 0.05f * height * std::sin(heading)};
        float3 d = Off({0.0f, 1.0f, 0.0f}, lean, heading);
        std::vector<float3> points = {p};
        std::vector<float3> directions = {d};
        const float radius = 0.0052f * height;
        for (u32 k = 0; k < parts; ++k)
        {
            const float3 next = p + d * (size / float(parts));
            b.Stem(kFirst + 0.02f * float(k), p, next, radius * lerp(1.0f, 0.3f, float(k) / float(parts)),
                   radius * lerp(1.0f, 0.3f, float(k + 1) / float(parts)), {Vary(r, bark, 0.3f, 0.2f), 0.0f, 0.6f});
            p = next;
            d = normalize(d + float3(r.Between(-0.22f, 0.22f), r.Between(-0.02f, 0.2f), r.Between(-0.22f, 0.22f)));
            points.push_back(p);
            directions.push_back(d);
        }
        const u32 branches = 9;
        for (u32 k = 0; k < branches; ++k)
        {
            const float t = lerp(0.22f, 1.0f, (float(k) + r.Next()) / float(branches));
            const float3 from = At(points, t);
            const float3 out = Off(normalize(At(directions, t)), r.Between(0.4f, 0.95f), 2.39996f * float(k) + heading);
            const float branch = height * r.Between(0.16f, 0.32f) * lerp(1.1f, 0.6f, t);
            const float3 bend = from + out * (0.5f * branch);
            const float3 turned =
                normalize(out + float3(r.Between(-0.3f, 0.3f), r.Between(0.05f, 0.45f), r.Between(-0.3f, 0.3f)));
            const float3 end = bend + turned * (0.5f * branch);
            // The wood comes late in the order: from afar the crown hides it.
            const float order = 1.6f + 0.4f * r.Next();
            const Look wood{Vary(r, lerp(bark, b.green, 0.3f), 0.3f, 0.2f), 0.0f, 0.7f};
            b.Stem(order, from, bend, 0.35f * radius, 0.28f * radius, wood);
            b.Stem(order, bend, end, 0.28f * radius, 0.18f * radius, wood);
            twigLeaves(bend, end, 0.7f);
            const u32 twigs = 6;
            for (u32 j = 0; j < twigs; ++j)
            {
                const float3 at = lerp(from, end, r.Between(0.3f, 1.0f));
                const float3 way = Off(turned, r.Between(0.35f, 1.0f), 2.39996f * float(j) + float(k));
                const float3 tip = at + way * (height * r.Between(0.07f, 0.16f));
                b.Stem(1.5f + 0.5f * r.Next(), at, tip, 0.16f * radius, 0.1f * radius, wood);
                twigLeaves(at, tip, 1.0f);
            }
        }
    }
}

// Bedstraws and their like: stems whose upper half branches, the shorter the higher, into a cone of heads of flowers
// too small to tell apart.
void MakeSpray(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const float s = height / 0.6f;
    const u32 stems = 2 + u32(r.Next() * 3.0f);
    for (u32 i = 0; i < stems; ++i)
    {
        const float heading = r.Between(0.0f, 2.0f * kPi);
        const float3 base = {0.03f * s * std::cos(heading), 0.0f, 0.03f * s * std::sin(heading)};
        const float size = height * r.Between(0.7f, 1.0f);
        const float lean = r.Between(0.02f, 0.22f);
        const Look stem{lerp(b.green, color, r.Between(0.05f, 0.35f)), 0.0f, 0.9f};
        const Culm c = GrowCulm(b, base, size, heading, lean, r.Between(0.0f, 0.4f), 5, 0.0011f * s, stem);
        const float3 tone = Vary(r, color, 0.3f, 0.2f);
        const u32 branches = 18;
        for (u32 k = 0; k < branches; ++k)
        {
            const float u = (float(k) + r.Next()) / float(branches);
            const float t = lerp(0.45f, 1.0f, u);
            const float3 from = At(c.points, t);
            const float3 way =
                Off(normalize(At(c.directions, t)), r.Between(0.5f, 1.05f), 2.39996f * float(k) + heading);
            const float branch = s * lerp(0.115f, 0.025f, u) * r.Between(0.6f, 1.2f);
            const float3 end = from + normalize(way + float3(0.0f, 0.35f, 0.0f)) * branch;
            b.Stem(Mixed(r), from, end, 0.0004f * s, 0.00025f * s, stem);
            for (u32 j = 0; j < 44; ++j)
            {
                // Four heads to a branch, close by it, eleven flowers in each.
                const u32 head = j / 11;
                const float3 middle = lerp(end, from, 0.24f * float(head));
                const float3 off = Off({0.0f, 1.0f, 0.0f}, r.Between(0.0f, 2.2f), r.Between(0.0f, 2.0f * kPi));
                const float3 at = middle + off * (0.019f * r.Between(0.3f, 1.0f));
                const float3 up = normalize(off + float3(0.0f, r.Between(0.4f, 1.6f), 0.0f));
                const float3 axis = Rotate(AnyAcross(up), up, r.Between(0.0f, 2.0f * kPi));
                // As small on a tall plant as on a low one; buds and small leaves among them.
                const float flower = 0.0075f * r.Between(0.6f, 1.35f);
                const float3 own = r.Next() < 0.3f ? b.green * 1.3f : tone;
                b.Petal(Mixed(r), at - axis * (0.5f * flower), axis * flower, cross(up, axis), 0.45f * flower, 0.5f,
                        {Vary(r, own, 0.7f, 0.25f), 0.85f, r.Between(0.55f, 1.0f)}, up);
            }
        }
        for (u32 k = 0; k < 10; ++k)
        {
            const float t = r.Between(0.04f, 0.6f);
            const float3 d = Off(normalize(At(c.directions, t)), r.Between(0.7f, 1.3f), r.Between(0.0f, 2.0f * kPi));
            const float3 across = normalize(cross(d, float3(0.0f, 1.0f, 0.0f)) + float3(1e-5f, 0.0f, 0.0f));
            b.Leaf(Mixed(r), At(c.points, t), d * (0.03f * s * r.Between(0.6f, 1.2f)), across, 0.0022f * s, 0.5f,
                   {Vary(r, b.green * 0.85f, 0.4f, 0.2f), 0.6f, 0.8f}, {0.0f, 1.0f, 0.0f});
        }
    }
}

// A bunch of stiff leaves, the outer ones leaning out furthest.
void MakeTuft(PlantBuilder& b, float height, float3 color)
{
    Random& r = b.random;
    const float s = height / 0.3f;
    const u32 leaves = 34 + u32(r.Next() * 14.0f);
    for (u32 i = 0; i < leaves; ++i)
    {
        const float outer = std::sqrt((float(i) + 0.5f) / float(leaves));
        const float heading = 2.39996f * float(i) + r.Between(-0.4f, 0.4f);
        const float3 d = Off({0.0f, 1.0f, 0.0f}, 0.05f + outer * r.Between(0.65f, 1.1f), heading);
        const float3 base = normalize(float3(d.x, 0.0f, d.z)) * (0.022f * s * outer);
        const float size = height * r.Between(0.65f, 1.1f);
        const Look look{Vary(r, color, 0.5f, 0.2f), 0.6f, lerp(0.7f, 1.0f, outer)};
        b.Ribbon(i % 6 == 0 ? 0.5f : Mixed(r), base, d, size, 0.0016f * s, r.Between(0.05f, 0.4f), 3, look);
    }
}

// How a form is laid out over the ground and drawn from afar.
struct FormTraits
{
    float3 color;
    u32 variants;
    float distance;     // metres around the camera a plant a metre high is drawn to on a flat look
    float fullDistance; // metres: all quads within, for one a metre high
    float simplifying;
    float thinning;
    float minScale;
    float maxScale;
    float sway;
    float flutter;
    float tintSpread;
    u32 flags;
};

constexpr u32 kNods = gpu::kGrassPlantLee;
constexpr u32 kShades = gpu::kGrassPlantShades;

const FormTraits kForms[size_t(renderer::GroundPlantForm::Count)] = {
    // Panicle, Spike, Feather, Daisy, Buttercup
    {{0.30f, 0.21f, 0.13f}, 4, 60.0f, 4.5f, 1.1f, 0.7f, 0.75f, 1.2f, 0.055f, 0.10f, 0.35f, kNods},
    {{0.27f, 0.25f, 0.12f}, 4, 60.0f, 4.5f, 1.1f, 0.7f, 0.75f, 1.2f, 0.050f, 0.06f, 0.35f, 0},
    {{0.54f, 0.50f, 0.40f}, 4, 90.0f, 5.0f, 1.1f, 0.7f, 0.75f, 1.2f, 0.075f, 0.0f, 0.2f, 0},
    {{0.80f, 0.80f, 0.76f}, 4, 70.0f, 5.0f, 1.1f, 0.6f, 0.7f, 1.2f, 0.040f, 0.0f, 0.08f, 0},
    {{0.75f, 0.50f, 0.015f}, 4, 70.0f, 5.0f, 1.1f, 0.6f, 0.7f, 1.2f, 0.045f, 0.0f, 0.1f, 0},
    // Sage, Herb, Shrub, Spray, Tuft
    {{0.19f, 0.09f, 0.40f}, 4, 80.0f, 5.0f, 1.1f, 0.6f, 0.7f, 1.2f, 0.035f, 0.05f, 0.25f, 0},
    {{0.055f, 0.105f, 0.028f}, 4, 45.0f, 5.0f, 1.1f, 0.7f, 0.6f, 1.3f, 0.010f, 0.0f, 0.4f, 0},
    {{0.092f, 0.130f, 0.047f}, 4, 600.0f, 6.5f, 1.55f, 0.0f, 0.55f, 1.45f, 0.012f, 0.22f, 0.45f, kShades},
    {{0.38f, 0.38f, 0.055f}, 4, 90.0f, 4.5f, 1.2f, 0.6f, 0.7f, 1.25f, 0.045f, 0.05f, 0.3f, 0},
    {{0.32f, 0.25f, 0.115f}, 4, 50.0f, 4.5f, 1.1f, 0.7f, 0.6f, 1.3f, 0.030f, 0.0f, 0.35f, 0},
};

float PowerOfTwo(float value)
{
    return std::exp2(std::round(std::log2(std::max(value, 1e-3f))));
}

} // namespace

GrassPlantSet MakeGrassPlants(const renderer::GroundCover& cover)
{
    GrassPlantSet set;
    float shown = 0.0f; // of all layers' plants above the sward, per square metre
    float full = 0.0f;
    float thinning = 0.0f;
    float radius = 0.0f;
    float tall = 0.0f;
    for (size_t i = 0; i < cover.plants.size() && set.layers.size() < gpu::kGrassMaxPlantLayers; ++i)
    {
        const renderer::GroundPlant& plant = cover.plants[i];
        if (plant.form >= renderer::GroundPlantForm::Count || !(plant.density > 0.0f) || !(plant.height > 0.0f))
        {
            continue;
        }
        const FormTraits& form = kForms[size_t(plant.form)];
        const float3 color = plant.color.x >= 0.0f ? plant.color : form.color;
        gpu::GrassPlantLayer l{};
        // Cells of a power of two metres that hold some sixteen places each.
        l.cell = std::clamp(PowerOfTwo(std::sqrt(16.0f / plant.density)), 0.5f, 64.0f);
        const float wanted = plant.density * l.cell * l.cell;
        l.places = std::clamp(u32(std::ceil(wanted / 0.8f)), 1u, gpu::kGrassMaxCellPlants);
        l.share = std::min(wanted / float(l.places), 1.0f);
        // On a flat look they are drawn half as far (GrassPlantRadius), but for shrubs.
        const float aboveAll = (form.flags & kShades) != 0u ? 1.0f : 2.0f;
        l.radius = aboveAll * (plant.distance > 0.0f ? plant.distance : form.distance * std::sqrt(plant.height));
        l.fullDistance = form.fullDistance * std::sqrt(plant.height);
        l.thinning = form.thinning;
        l.simplifying = form.simplifying;
        l.patchSize = std::clamp(PowerOfTwo(plant.patchSize), 1.0f, 256.0f);
        // The patches' field (GrassPlantAt) is a sum of two noises, about 0.5 with a spread of some 0.17: where it lies
        // above the edge the plants stand.
        const float covered = std::clamp(plant.patchShare, 0.0f, 1.0f);
        l.patchShare = covered >= 1.0f ? -1.0f : 0.5f + 0.17f * 1.7f * (1.0f - 2.0f * covered);
        l.minScale = form.minScale;
        l.maxScale = form.maxScale;
        l.sway = form.sway;
        l.flutter = form.flutter;
        l.tintSpread = form.tintSpread;
        l.flags = form.flags;
        l.side = 2u * u32(std::ceil(l.radius / l.cell)) + 1u;
        l.firstCell = set.cells;
        set.cells += l.side * l.side;
        l.firstTemplate = u32(set.templates.size());
        l.templates = form.variants;
        const bool shrub = plant.form == renderer::GroundPlantForm::Shrub;
        u32 least = 0;
        float3 headColor = {0.0f, 0.0f, 0.0f};
        float headArea = 0.0f;
        for (u32 v = 0; v < form.variants; ++v)
        {
            PlantBuilder b(u32(i) * 131u + v * 17u + u32(plant.form) * 1009u + 1u, cover.fresh, cover.dry);
            switch (plant.form)
            {
            case renderer::GroundPlantForm::Panicle: MakePanicle(b, plant.height, color); break;
            case renderer::GroundPlantForm::Spike: MakeSpike(b, plant.height, color); break;
            case renderer::GroundPlantForm::Feather: MakeFeather(b, plant.height, color); break;
            case renderer::GroundPlantForm::Daisy: MakeDaisy(b, plant.height, color); break;
            case renderer::GroundPlantForm::Buttercup: MakeButtercup(b, plant.height, color); break;
            case renderer::GroundPlantForm::Sage: MakeSage(b, plant.height, color); break;
            case renderer::GroundPlantForm::Herb: MakeHerb(b, plant.height, color); break;
            case renderer::GroundPlantForm::Spray: MakeSpray(b, plant.height, color); break;
            case renderer::GroundPlantForm::Tuft: MakeTuft(b, plant.height, color); break;
            default: MakeShrub(b, plant.height, color); break;
            }
            least = std::max(least, b.Structure());
            float3 above = {0.0f, 0.0f, 0.0f};
            const float area = b.Above(shrub ? 0.0f : 0.9f * cover.height, above);
            headColor = headColor + above * area;
            headArea += area;
            set.templates.push_back(b.Finish(shrub, set.quads));
        }
        l.leastQuads = float(least + (shrub ? gpu::kGrassLeastShrubQuads : gpu::kGrassLeastQuads));
        l.headColor = headColor * (1.0f / std::max(headArea, 1e-9f));
        if (headArea > 0.0f && !shrub) // drawn as far as it shows
        {
            // Of a mean plant: its scale runs evenly from the least to the most, a little less where its patches end.
            const float scale =
                0.85f *
                (form.minScale * form.minScale + form.minScale * form.maxScale + form.maxScale * form.maxScale) / 3.0f;
            l.headArea = headArea / float(form.variants) * scale;
            const float weight = l.headArea * wanted / (l.cell * l.cell);
            shown += weight;
            full += weight * l.fullDistance;
            thinning += weight * l.thinning;
            radius += weight * l.radius;
            tall += weight * plant.height * 0.5f * (form.minScale + form.maxScale);
        }
        set.layers.push_back(l);
    }
    if (shown > 0.0f)
    {
        set.headsFull = full / shown;
        set.headsThinning = thinning / shown;
        set.headsRadius = radius / shown;
        set.headsHeight = tall / shown;
    }
    return set;
}

} // namespace air::pt
