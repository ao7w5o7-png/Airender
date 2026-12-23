// Opacity micromaps of cut out meshes and clusters (OpacityMicromaps.h): baked on the CPU from the alpha of their
// textures, written to the GPU and built before the BLAS and CLAS that link them.

#include "air/renderer/OpacityMicromaps.h"
#include "air/renderer/Forest.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/PlantCards.h"
#include "air/renderer/UploadQueue.h"
#include "air/renderer/detail/ParallelFor.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <unordered_map>

namespace air::renderer
{

namespace
{

using hlsl::float2;

// The space-filling curve's index -> discrete barycentrics, as the API defines them.
u32 ExtractEvenBits(u32 x)
{
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0f0f0f0fu;
    x = (x | (x >> 4)) & 0x00ff00ffu;
    x = (x | (x >> 8)) & 0x0000ffffu;
    return x;
}

u32 PrefixEor(u32 x)
{
    x ^= x >> 1;
    x ^= x >> 2;
    x ^= x >> 4;
    x ^= x >> 8;
    return x;
}

void DiscreteBarycentrics(u32 index, u32& u, u32& v, u32& w)
{
    const u32 b0 = ExtractEvenBits(index);
    const u32 b1 = ExtractEvenBits(index >> 1);
    const u32 fx = PrefixEor(b0);
    const u32 fy = PrefixEor(b0 & ~b1);
    const u32 t = fy ^ b1;
    u = (fx & ~t) | (b0 & ~t) | (~b0 & ~fx & t);
    v = fy ^ b0;
    w = (~fx & ~t) | (b0 & ~t) | (~b0 & fx & t);
}

// A texture's alpha, and its least and greatest over blocks of 2^k x 2^k texels (level k), for conservative ranges.
class AlphaRanges
{
public:
    explicit AlphaRanges(const MaterialTextures& t)
    {
        Level base{t.width, t.height, std::vector<u8>(t.color.size()), {}};
        for (size_t i = 0; i < t.color.size(); ++i)
        {
            base.lo[i] = u8(t.color[i] >> 24); // RGBA8, red in the low byte
        }
        base.hi = base.lo;
        mLevels.push_back(std::move(base));
        while (mLevels.back().width > 1 || mLevels.back().height > 1)
        {
            const Level& fine = mLevels.back();
            Level coarse{(fine.width + 1) / 2, (fine.height + 1) / 2, {}, {}};
            coarse.lo.resize(size_t(coarse.width) * coarse.height);
            coarse.hi.resize(coarse.lo.size());
            for (u32 y = 0; y < coarse.height; ++y)
            {
                for (u32 x = 0; x < coarse.width; ++x)
                {
                    u8 lo = 255;
                    u8 hi = 0;
                    for (u32 k = 0; k < 4; ++k)
                    {
                        const u32 fx = 2 * x + (k & 1);
                        const u32 fy = 2 * y + (k >> 1);
                        if (fx < fine.width && fy < fine.height)
                        {
                            lo = std::min(lo, fine.lo[size_t(fy) * fine.width + fx]);
                            hi = std::max(hi, fine.hi[size_t(fy) * fine.width + fx]);
                        }
                    }
                    coarse.lo[size_t(y) * coarse.width + x] = lo;
                    coarse.hi[size_t(y) * coarse.width + x] = hi;
                }
            }
            mLevels.push_back(std::move(coarse));
        }
    }

    // The least and greatest alpha bilinear filtering returns over [x0, x1] x [y0, y1] in texel-centre coordinates
    // (texel i's centre at i, repeating): of the texels around every point there, a little wider for the GPU's
    // rounding.
    void Range(float x0, float x1, float y0, float y1, u8& lo, u8& hi) const
    {
        constexpr float kMargin = 0.05f;
        const i64 tx0 = i64(std::floor(x0 - kMargin));
        const i64 tx1 = i64(std::floor(x1 + kMargin)) + 1;
        const i64 ty0 = i64(std::floor(y0 - kMargin));
        const i64 ty1 = i64(std::floor(y1 + kMargin)) + 1;
        Run xs[2];
        Run ys[2];
        const int nx = Runs(tx0, tx1, mLevels[0].width, xs);
        const int ny = Runs(ty0, ty1, mLevels[0].height, ys);
        lo = 255;
        hi = 0;
        for (int i = 0; i < nx; ++i)
        {
            for (int j = 0; j < ny; ++j)
            {
                Rect(xs[i], ys[j], lo, hi);
            }
        }
    }

private:
    struct Level
    {
        u32 width = 0;
        u32 height = 0;
        std::vector<u8> lo;
        std::vector<u8> hi;
    };
    struct Run
    {
        i64 first = 0;
        i64 last = 0;
    };

    // [a, b] repeating over `size` texels as at most two runs inside them.
    static int Runs(i64 a, i64 b, i64 size, Run (&out)[2])
    {
        if (b - a + 1 >= size)
        {
            out[0] = {0, size - 1};
            return 1;
        }
        const i64 start = ((a % size) + size) % size;
        const i64 end = start + (b - a);
        if (end < size)
        {
            out[0] = {start, end};
            return 1;
        }
        out[0] = {start, size - 1};
        out[1] = {0, end - size};
        return 2;
    }

    // Over texels inside the texture: the finest level at which the rectangle spans at most 4 x 4 blocks.
    void Rect(const Run& x, const Run& y, u8& lo, u8& hi) const
    {
        size_t k = 0;
        while (k + 1 < mLevels.size() && ((x.last >> k) - (x.first >> k) >= 4 || (y.last >> k) - (y.first >> k) >= 4))
        {
            ++k;
        }
        const Level& l = mLevels[k];
        for (i64 by = y.first >> k; by <= (y.last >> k); ++by)
        {
            for (i64 bx = x.first >> k; bx <= (x.last >> k); ++bx)
            {
                const size_t i = size_t(by) * l.width + size_t(bx);
                lo = std::min(lo, l.lo[i]);
                hi = std::max(hi, l.hi[i]);
            }
        }
    }

    std::vector<Level> mLevels; // level 0: lo == hi == alpha
};

// What decides a triangle's states besides its texture coordinates.
struct Cutout
{
    u32 set = kNoTextures;
    float cutoff = 0.0f;
    float uvScale = 1.0f;
    bool operator==(const Cutout&) const = default;
};

// A micromap to bake: a triangle's corners in texel-centre coordinates of its cutout's texture, and how far (texels)
// its micro-triangles' boxes are widened (triangles that share its bake lie within that of it).
struct Job
{
    u32 cutout = 0;
    u32 level = 0;
    float2 p[3];
    float margin = 0.0f;
};

struct JobKey
{
    u32 words[7] = {}; // the cutout, the corners' bits
    bool operator==(const JobKey&) const = default;
};

struct JobKeyHash
{
    size_t operator()(const JobKey& k) const
    {
        u64 h = 1469598103934665603ull;
        for (u32 w : k.words)
        {
            h = (h ^ w) * 1099511628211ull;
        }
        return size_t(h);
    }
};

struct Baked
{
    std::vector<u8> states; // two bits each, the first in the low bits of the first byte
    i32 special = 0;        // a kOpacityMicromapFully* where every micro-triangle has one state, else 0
    std::array<u64, 4> counts = {};
};

// The alpha test cuts out where the filtered alpha (bytes / 255, between the texels') is below the cutoff; a margin for
// the filter's rounding. Unknown micro-triangles lean the way their range's middle does (what 2-state rays take).
u32 StateOf(u8 lo, u8 hi, float cutoff)
{
    constexpr float kMargin = 1e-3f;
    const float low = float(lo) / 255.0f;
    const float high = float(hi) / 255.0f;
    if (low >= cutoff + kMargin)
    {
        return rhi::kOpacityMicromapOpaque;
    }
    if (high < cutoff - kMargin)
    {
        return rhi::kOpacityMicromapTransparent;
    }
    return 0.5f * (low + high) >= cutoff ? rhi::kOpacityMicromapUnknownOpaque : rhi::kOpacityMicromapUnknownTransparent;
}

i32 SpecialIndex(u32 state)
{
    switch (state)
    {
    case rhi::kOpacityMicromapTransparent: return rhi::kOpacityMicromapFullyTransparent;
    case rhi::kOpacityMicromapOpaque: return rhi::kOpacityMicromapFullyOpaque;
    case rhi::kOpacityMicromapUnknownTransparent: return rhi::kOpacityMicromapFullyUnknownTransparent;
    default: return rhi::kOpacityMicromapFullyUnknownOpaque;
    }
}

u64 MicromapBytes(u32 level)
{
    return std::max<u64>(1, (2ull << (2 * level)) / 8);
}

Baked Bake(const Job& job, const AlphaRanges& ranges, float cutoff)
{
    Baked out;
    auto range = [&](const float2(&q)[3])
    {
        u8 lo = 255;
        u8 hi = 0;
        ranges.Range(std::min({q[0].x, q[1].x, q[2].x}) - job.margin, std::max({q[0].x, q[1].x, q[2].x}) + job.margin,
                     std::min({q[0].y, q[1].y, q[2].y}) - job.margin, std::max({q[0].y, q[1].y, q[2].y}) + job.margin,
                     lo, hi);
        return StateOf(lo, hi, cutoff);
    };
    // The whole triangle first: one state throughout needs no micromap.
    const u32 whole = range(job.p);
    if (whole == rhi::kOpacityMicromapOpaque || whole == rhi::kOpacityMicromapTransparent || job.level == 0)
    {
        out.special = SpecialIndex(whole);
        return out;
    }
    const u32 count = 1u << (2 * job.level);
    out.states.assign(size_t(MicromapBytes(job.level)), 0);
    const float2 e1 = {job.p[1].x - job.p[0].x, job.p[1].y - job.p[0].y};
    const float2 e2 = {job.p[2].x - job.p[0].x, job.p[2].y - job.p[0].y};
    for (u32 i = 0; i < count; ++i)
    {
        const std::array<float2, 3> c = OpacityMicroTriangle(i, job.level);
        float2 q[3];
        for (int k = 0; k < 3; ++k)
        {
            q[k] = {job.p[0].x + e1.x * c[k].x + e2.x * c[k].y, job.p[0].y + e1.y * c[k].x + e2.y * c[k].y};
        }
        const u32 state = range(q);
        out.states[i >> 2] |= u8(state << ((i & 3) * 2));
        ++out.counts[state];
    }
    for (u32 state = 0; state < 4; ++state)
    {
        if (out.counts[state] == count)
        {
            out.special = SpecialIndex(state);
            out.states.clear();
        }
    }
    return out;
}

u64 HashStates(std::span<const u8> states, u32 level)
{
    u64 h = 1469598103934665603ull ^ level;
    for (u8 b : states)
    {
        h = (h ^ b) * 1099511628211ull;
    }
    return h;
}

// A bake needs the full alpha channel used by the cutout test.
bool Bakeable(const SceneDesc& desc, const Material& m)
{
    if (!m.IsCutout() || m.plantCards != kNoPlantCards || m.textures >= desc.textureSets.size())
    {
        return false;
    }
    const MaterialTextures& set = desc.textureSets[m.textures];
    return set.width > 0 && set.height > 0 && set.color.size() == size_t(set.width) * set.height;
}

u32 CutoutIndex(std::vector<Cutout>& cutouts, const Material& m)
{
    const Cutout cutout{m.textures, m.alphaCutoff, m.uvScale};
    const u32 index = u32(std::ranges::find(cutouts, cutout) - cutouts.begin());
    if (index == cutouts.size())
    {
        cutouts.push_back(cutout);
    }
    return index;
}

// The level that makes a triangle's micro-triangles about texelsPerMicroTriangle texels.
u32 JobLevel(const Job& job, const OpacityMicromapSettings& settings)
{
    const float area = 0.5f * std::abs((job.p[1].x - job.p[0].x) * (job.p[2].y - job.p[0].y) -
                                       (job.p[2].x - job.p[0].x) * (job.p[1].y - job.p[0].y));
    u32 level = 0;
    while (level < settings.maxLevel && area > settings.texelsPerMicroTriangle * float(1ull << (2 * level)))
    {
        ++level;
    }
    return level;
}

// Bakes the jobs, every level lowered until the states fit the budget, and stores each distinct micromap once in `out`
// (data, descs, microTriangles): each job's index into out.descs, or its special index.
std::vector<i32> BakeJobs(const SceneDesc& desc, const OpacityMicromapSettings& settings,
                          std::span<const Cutout> cutouts, std::vector<Job>& jobs, OpacityMicromaps& out)
{
    for (u32 maxLevel = settings.maxLevel; maxLevel > 0; --maxLevel)
    {
        u64 bytes = 0;
        for (const Job& job : jobs)
        {
            bytes += MicromapBytes(std::min(job.level, maxLevel));
        }
        if (bytes <= settings.maxBytes)
        {
            for (Job& job : jobs)
            {
                job.level = std::min(job.level, maxLevel);
            }
            break;
        }
        if (maxLevel == 1)
        {
            for (Job& job : jobs)
            {
                job.level = 0;
            }
        }
    }
    std::vector<std::unique_ptr<AlphaRanges>> ranges(desc.textureSets.size());
    {
        std::vector<u32> sets;
        for (const Cutout& c : cutouts)
        {
            if (std::ranges::find(sets, c.set) == sets.end())
            {
                sets.push_back(c.set);
            }
        }
        detail::ParallelFor(
            int(sets.size()),
            [&](int i) { ranges[sets[size_t(i)]] = std::make_unique<AlphaRanges>(desc.textureSets[sets[size_t(i)]]); });
    }
    std::vector<Baked> baked(jobs.size());
    detail::ParallelFor(int(jobs.size()),
                        [&](int i)
                        {
                            const Job& job = jobs[size_t(i)];
                            const Cutout& c = cutouts[job.cutout];
                            baked[size_t(i)] = Bake(job, *ranges[c.set], c.cutoff);
                        });
    std::vector<i32> jobIndex(jobs.size());
    std::unordered_map<u64, std::vector<i32>> byContent;
    for (size_t j = 0; j < jobs.size(); ++j)
    {
        Baked& b = baked[j];
        if (b.special != 0)
        {
            jobIndex[j] = b.special;
            continue;
        }
        const u32 level = jobs[j].level;
        std::vector<i32>& same = byContent[HashStates(b.states, level)];
        i32 found = -1;
        for (i32 c : same)
        {
            const rhi::OpacityMicromapDesc& d = out.descs[size_t(c)];
            if (d.level == level && std::memcmp(out.data.data() + d.byteOffset, b.states.data(), b.states.size()) == 0)
            {
                found = c;
                break;
            }
        }
        if (found < 0)
        {
            found = i32(out.descs.size());
            out.descs.push_back({u32(out.data.size()), u16(level), u16(rhi::OpacityMicromapFormat::FourState)});
            out.data.insert(out.data.end(), b.states.begin(), b.states.end());
            same.push_back(found);
            for (size_t s = 0; s < 4; ++s)
            {
                out.microTriangles[s] += b.counts[s];
            }
        }
        jobIndex[j] = found;
        b.states = {};
    }
    return jobIndex;
}

// An array holds at least one micromap, even where every triangle takes a special index; and its histogram of levels.
void FinishMicromaps(OpacityMicromaps& out)
{
    if (out.descs.empty())
    {
        out.descs.push_back({0, 0, u16(rhi::OpacityMicromapFormat::FourState)});
        out.data.push_back(u8(rhi::kOpacityMicromapUnknownOpaque));
    }
    std::array<u32, rhi::kOpacityMicromapMaxLevel + 1> perLevel = {};
    for (const rhi::OpacityMicromapDesc& d : out.descs)
    {
        ++perLevel[d.level];
    }
    for (u32 level = 0; level < perLevel.size(); ++level)
    {
        if (perLevel[level] > 0)
        {
            out.usage.push_back({perLevel[level], level, rhi::OpacityMicromapFormat::FourState});
        }
    }
}

// The array of `baked`'s micromaps and the buffers it and the builds linking it read, written through `uploads`.
struct MicromapBuffers
{
    rhi::AccelStructHandle array;
    rhi::BufferHandle data;
    rhi::BufferHandle descs;
    rhi::BufferHandle indices;
};

MicromapBuffers UploadMicromaps(rhi::Device& device, UploadQueue& uploads, const std::string& name,
                                const OpacityMicromaps& baked, std::span<const i32> indices)
{
    auto upload = [&](std::span<const u8> bytes, const char* kind)
    {
        const rhi::BufferHandle buffer =
            device.CreateBuffer({.size = std::max<u64>(bytes.size(), 16),
                                 .usage = rhi::BufferUsage::AccelStructBuildInput | rhi::BufferUsage::ShaderResource |
                                          rhi::BufferUsage::CopyDst,
                                 .memory = rhi::MemoryLocation::DeviceLocal,
                                 .debugName = std::format("{}.OpacityMicromap{}", name, kind)});
        AIR_CHECK(buffer.IsValid(), "out of device memory uploading the opacity micromaps of '{}'", name);
        uploads.WriteBuffer(buffer, 0, bytes);
        return buffer;
    };
    MicromapBuffers b;
    b.data = upload(baked.data, "Data");
    b.descs =
        upload({reinterpret_cast<const u8*>(baked.descs.data()), baked.descs.size() * sizeof(rhi::OpacityMicromapDesc)},
               "Descs");
    b.indices = upload({reinterpret_cast<const u8*>(indices.data()), indices.size() * sizeof(i32)}, "Indices");
    b.array = device.CreateOpacityMicromapArray({.data = b.data,
                                                 .dataBytes = baked.data.size(),
                                                 .descs = b.descs,
                                                 .count = u32(baked.descs.size()),
                                                 .usage = baked.usage,
                                                 .debugName = name + ".OpacityMicromaps"});
    return b;
}

void LogMicromaps(const std::string& name, const OpacityMicromaps& baked, double bakeMs)
{
    const double micro = double(std::max<u64>(1, baked.microTriangles[0] + baked.microTriangles[1] +
                                                     baked.microTriangles[2] + baked.microTriangles[3]));
    AIR_LOG(Info, "Scene",
            "'{}': opacity micromaps over {} cut out triangles ({:.0f}% wholly opaque, {:.0f}% wholly transparent), {} "
            "micromaps in {:.1f} MiB, their micro-triangles {:.0f}% opaque, {:.0f}% transparent, {:.0f}% left to the "
            "alpha test, baked in {:.0f} ms",
            name, baked.triangles, 100.0 * double(baked.opaqueTriangles) / double(baked.triangles),
            100.0 * double(baked.transparentTriangles) / double(baked.triangles), baked.descs.size(),
            double(baked.data.size()) / double(1 << 20),
            100.0 * double(baked.microTriangles[rhi::kOpacityMicromapOpaque]) / micro,
            100.0 * double(baked.microTriangles[rhi::kOpacityMicromapTransparent]) / micro,
            100.0 *
                double(baked.microTriangles[rhi::kOpacityMicromapUnknownOpaque] +
                       baked.microTriangles[rhi::kOpacityMicromapUnknownTransparent]) /
                micro,
            bakeMs);
}

} // namespace

std::array<float2, 3> OpacityMicroTriangle(u32 index, u32 level)
{
    if (level == 0)
    {
        return {float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f)};
    }
    u32 iu = 0;
    u32 iv = 0;
    u32 iw = 0;
    DiscreteBarycentrics(index, iu, iv, iw);
    const u32 mask = (1u << level) - 1;
    iu &= mask;
    iv &= mask;
    iw &= mask;
    const bool upright = ((iu ^ iv ^ iw) & 1u) != 0;
    if (!upright)
    {
        iu += 1;
        iv += 1;
    }
    const float scale = 1.0f / float(1u << level);
    const float d = upright ? scale : -scale;
    const float u = float(iu) * scale;
    const float v = float(iv) * scale;
    return {float2(u, v), float2(u + d, v), float2(u, v + d)};
}

namespace
{

// Every mesh a scene draws and the material it draws it with: its instances', then its forest's parts'.
template <typename F> void ForEachMeshUse(const SceneDesc& desc, F&& use)
{
    for (const Instance& in : desc.instances)
    {
        use(in.mesh, in.material);
    }
    if (desc.forest)
    {
        for (const ForestPart& part : desc.forest->parts)
        {
            use(part.mesh, part.material);
        }
    }
}

// Plant cards' micromaps (PlantCards.h, docs/architecture.md §8.42): every card triangle of a table that a mesh links,
// once, as the cards' bake made it (opaque or transparent); the mesh's card triangles (gpu::kPlantCardMarker) link
// theirs, its other triangles are opaque (unknown in a cut out material: the any-hit shader tests their alpha). A
// mesh's instances must all draw it with one table.
void AddPlantCardMicromaps(const SceneDesc& desc, OpacityMicromaps& out)
{
    constexpr u32 kUnset = ~0u;
    constexpr u32 kMixed = ~0u - 1;
    std::vector<u32> meshCards(desc.meshes.size(), kUnset);
    std::vector<bool> meshCutout(desc.meshes.size(), false);
    ForEachMeshUse(desc,
                   [&](u32 mesh, u32 materialIndex)
                   {
                       if (mesh >= desc.meshes.size() || materialIndex >= desc.materials.size())
                       {
                           return;
                       }
                       const Material& material = desc.materials[materialIndex];
                       const u32 table = material.plantCards;
                       u32& m = meshCards[mesh];
                       m = table >= desc.plantCards.size() ? kMixed : (m == kUnset || m == table ? table : kMixed);
                       meshCutout[mesh] = meshCutout[mesh] || material.IsCutout();
                   });
    std::vector<i32> base(desc.plantCards.size(), -1);
    for (size_t m = 0; m < desc.meshes.size(); ++m)
    {
        const u32 table = meshCards[m];
        if (table >= kMixed || !out.indices[m].empty())
        {
            continue;
        }
        const PlantCards& cards = *desc.plantCards[table];
        if (base[table] < 0)
        {
            base[table] = i32(out.descs.size());
            for (u32 t = 0; t < cards.Triangles(); ++t)
            {
                const u32 micro = 1u << (2u * cards.levels[t]);
                out.descs.push_back(
                    {u32(out.data.size()), u16(cards.levels[t]), u16(rhi::OpacityMicromapFormat::FourState)});
                const size_t at = out.data.size();
                out.data.resize(at + (micro + 3) / 4, 0);
                for (u32 i = 0; i < micro; ++i)
                {
                    const u32 state =
                        cards.Opaque(t, i) ? rhi::kOpacityMicromapOpaque : rhi::kOpacityMicromapTransparent;
                    out.data[at + i / 4] |= u8(state << ((i & 3u) * 2u));
                    ++out.microTriangles[state];
                }
            }
        }
        const Mesh& mesh = desc.meshes[m];
        std::vector<i32>& indices = out.indices[m];
        indices.resize(mesh.indices.size() / 3);
        for (size_t tri = 0; tri < indices.size(); ++tri)
        {
            const gpu::Vertex& v = mesh.vertices[mesh.indices[tri * 3]];
            const u32 card = v.v == gpu::kPlantCardMarker ? u32(v.u) : kUnset;
            const i32 plain =
                meshCutout[m] ? rhi::kOpacityMicromapFullyUnknownOpaque : rhi::kOpacityMicromapFullyOpaque;
            indices[tri] = card < cards.Triangles() ? base[table] + i32(card) : plain;
            out.opaqueTriangles += indices[tri] == rhi::kOpacityMicromapFullyOpaque ? 1u : 0u;
        }
        out.triangles += indices.size();
    }
}

} // namespace

OpacityMicromaps BakeOpacityMicromaps(const SceneDesc& desc, const OpacityMicromapSettings& settings)
{
    OpacityMicromaps out;
    out.indices.resize(desc.meshes.size());
    out.materials.assign(desc.materials.size(), false);

    // Each mesh's material, if all its instances cut out alike.
    constexpr u32 kUnset = ~0u;
    constexpr u32 kMixed = ~0u - 1;
    std::vector<u32> meshMaterial(desc.meshes.size(), kUnset);
    ForEachMeshUse(desc,
                   [&](u32 mesh, u32 materialIndex)
                   {
                       if (mesh >= desc.meshes.size() || materialIndex >= desc.materials.size())
                       {
                           return;
                       }
                       u32& m = meshMaterial[mesh];
                       const Material& material = desc.materials[materialIndex];
                       if (!Bakeable(desc, material))
                       {
                           m = kMixed;
                       }
                       else if (m == kUnset)
                       {
                           m = materialIndex;
                       }
                       else if (m != kMixed)
                       {
                           const Material& other = desc.materials[m];
                           if (other.textures != material.textures || other.alphaCutoff != material.alphaCutoff ||
                               other.uvScale != material.uvScale)
                           {
                               m = kMixed;
                           }
                       }
                   });

    // The micromaps to bake, one per distinct triangle of a cutout; the textures' alpha ranges.
    std::vector<Cutout> cutouts;
    std::vector<Job> jobs;
    std::unordered_map<JobKey, u32, JobKeyHash> jobOf;
    std::vector<std::vector<u32>> triangleJobs(desc.meshes.size());
    constexpr u32 kSpecialUnknown = ~0u; // a triangle whose coordinates the GPU's rounding may not follow
    for (size_t m = 0; m < desc.meshes.size(); ++m)
    {
        const Mesh& mesh = desc.meshes[m];
        if (meshMaterial[m] >= kMixed || mesh.indices.size() < 3)
        {
            continue;
        }
        const u32 cutoutIndex = CutoutIndex(cutouts, desc.materials[meshMaterial[m]]);
        const Cutout cutout = cutouts[cutoutIndex];
        const MaterialTextures& t = desc.textureSets[cutout.set];
        std::vector<u32>& triangles = triangleJobs[m];
        triangles.resize(mesh.indices.size() / 3);
        for (size_t tri = 0; tri < triangles.size(); ++tri)
        {
            Job job;
            job.cutout = cutoutIndex;
            JobKey key;
            key.words[0] = cutoutIndex;
            bool valid = true;
            for (int k = 0; k < 3; ++k)
            {
                const u32 index = mesh.indices[tri * 3 + size_t(k)];
                AIR_CHECK(index < mesh.vertices.size(), "mesh '{}': index {} out of range", mesh.name, index);
                const gpu::Vertex& v = mesh.vertices[index];
                job.p[k] = {v.u * cutout.uvScale * float(t.width) - 0.5f,
                            v.v * cutout.uvScale * float(t.height) - 0.5f};
                valid = valid && std::isfinite(job.p[k].x) && std::isfinite(job.p[k].y) &&
                        std::abs(job.p[k].x) < 1e6f && std::abs(job.p[k].y) < 1e6f;
                key.words[1 + 2 * k] = std::bit_cast<u32>(v.u);
                key.words[2 + 2 * k] = std::bit_cast<u32>(v.v);
            }
            if (!valid)
            {
                triangles[tri] = kSpecialUnknown;
                continue;
            }
            const auto [it, inserted] = jobOf.try_emplace(key, u32(jobs.size()));
            if (inserted)
            {
                job.level = JobLevel(job, settings);
                jobs.push_back(job);
            }
            triangles[tri] = it->second;
        }
    }
    if (!jobs.empty())
    {
        const std::vector<i32> jobIndex = BakeJobs(desc, settings, cutouts, jobs, out);
        for (size_t m = 0; m < desc.meshes.size(); ++m)
        {
            if (triangleJobs[m].empty())
            {
                continue;
            }
            std::vector<i32>& indices = out.indices[m];
            indices.reserve(triangleJobs[m].size());
            for (u32 job : triangleJobs[m])
            {
                const i32 index = job == kSpecialUnknown ? rhi::kOpacityMicromapFullyUnknownOpaque : jobIndex[job];
                indices.push_back(index);
                out.opaqueTriangles += index == rhi::kOpacityMicromapFullyOpaque ? 1 : 0;
                out.transparentTriangles += index == rhi::kOpacityMicromapFullyTransparent ? 1 : 0;
            }
            out.triangles += indices.size();
        }
        ForEachMeshUse(desc,
                       [&](u32 mesh, u32 material)
                       {
                           if (mesh < desc.meshes.size() && material < desc.materials.size() &&
                               !out.indices[mesh].empty())
                           {
                               out.materials[material] = true;
                           }
                       });
    }
    AddPlantCardMicromaps(desc, out);
    if (out.triangles == 0)
    {
        return out;
    }
    FinishMicromaps(out);
    return out;
}

ClusterOpacityMicromaps BakeClusterOpacityMicromaps(const SceneDesc& desc, const OpacityMicromapSettings& settings)
{
    ClusterOpacityMicromaps out;
    if (!desc.clusterGeometry || desc.clusterMicromaps.empty())
    {
        return out;
    }
    const ClusterGeometry& geometry = *desc.clusterGeometry;
    out.offsets.resize(geometry.meshes.size());
    out.materialBases.assign(geometry.meshes.size(), gpu::kInvalidIndex);
    out.materials.assign(desc.materials.size(), false);
    // Keys on a grid of 1/16 texel: a card's copies in other clusters (quantized over other ranges, within some 0.03
    // texel of each other) mostly share a bake, which is widened by the grid's step to hold for all of them.
    constexpr float kGrid = 16.0f;
    constexpr u32 kSpecialUnknown = ~0u;
    std::vector<Cutout> cutouts;
    std::vector<Job> jobs;
    std::unordered_map<JobKey, u32, JobKeyHash> jobOf;
    std::vector<u32> triangleJobs; // per linked triangle, in the order of `indices`
    std::vector<u8> scratch;
    for (const ClusterMicromapMesh& entry : desc.clusterMicromaps)
    {
        if (entry.mesh >= geometry.meshes.size() || out.materialBases[entry.mesh] != gpu::kInvalidIndex)
        {
            continue;
        }
        const ClusteredMesh& mesh = geometry.meshes[entry.mesh];
        out.materialBases[entry.mesh] = entry.materialBase;
        std::vector<u32>& offsets = out.offsets[entry.mesh];
        offsets.assign(mesh.clusters.size(), gpu::kInvalidIndex);
        for (const ClusterGroup& group : mesh.groups)
        {
            std::span<const u8> bytes; // the group's geometry, decompressed once one of its clusters needs it
            for (u32 i = 0; i < group.clusterCount; ++i)
            {
                const u32 c = group.firstCluster + i;
                const ClusterRecord& r = mesh.clusters[c];
                const u32 material =
                    entry.materialBase + (r.part < mesh.partMaterials.size() ? mesh.partMaterials[r.part] : 0);
                if (material >= desc.materials.size() || !Bakeable(desc, desc.materials[material]) || !r.HasUvs())
                {
                    continue;
                }
                if (bytes.empty())
                {
                    bytes = geometry.GroupGeometry(group, scratch);
                }
                const u32 cutoutIndex = CutoutIndex(cutouts, desc.materials[material]);
                const Cutout cutout = cutouts[cutoutIndex];
                const MaterialTextures& t = desc.textureSets[cutout.set];
                out.materials[material] = true;
                // The cluster's coordinates as the GPU decodes them (ClusterAccess.hlsli's ClusterVertexUv).
                gpu::ClusterUvRange range;
                std::memcpy(&range, bytes.data() + r.UvOffset(), sizeof(range));
                const u8* packed = bytes.data() + r.UvOffset() + sizeof(range);
                const u8* corners = bytes.data() + r.indexOffset;
                offsets[c] = u32(triangleJobs.size());
                for (u32 tri = 0; tri < r.triangleCount; ++tri)
                {
                    Job job;
                    job.cutout = cutoutIndex;
                    job.margin = 1.0f / kGrid;
                    JobKey key;
                    key.words[0] = cutoutIndex;
                    bool valid = true;
                    for (u32 k = 0; k < 3; ++k)
                    {
                        u32 word = 0;
                        std::memcpy(&word, packed + u32(corners[tri * 3 + k]) * 4u, 4);
                        const float2 uv = gpu::ClusterDecodeUv(range, word);
                        job.p[k] = {uv.x * cutout.uvScale * float(t.width) - 0.5f,
                                    uv.y * cutout.uvScale * float(t.height) - 0.5f};
                        valid = valid && std::isfinite(job.p[k].x) && std::isfinite(job.p[k].y) &&
                                std::abs(job.p[k].x) < 1e6f && std::abs(job.p[k].y) < 1e6f;
                        if (valid)
                        {
                            key.words[1 + 2 * k] = u32(i32(std::lround(job.p[k].x * kGrid)));
                            key.words[2 + 2 * k] = u32(i32(std::lround(job.p[k].y * kGrid)));
                        }
                    }
                    if (!valid)
                    {
                        triangleJobs.push_back(kSpecialUnknown);
                        continue;
                    }
                    const auto [it, inserted] = jobOf.try_emplace(key, u32(jobs.size()));
                    if (inserted)
                    {
                        job.level = JobLevel(job, settings);
                        jobs.push_back(job);
                    }
                    triangleJobs.push_back(it->second);
                }
            }
        }
    }
    if (triangleJobs.empty())
    {
        return out;
    }
    const std::vector<i32> jobIndex = BakeJobs(desc, settings, cutouts, jobs, out.micromaps);
    out.indices.reserve(triangleJobs.size());
    for (u32 job : triangleJobs)
    {
        const i32 index = job == kSpecialUnknown ? rhi::kOpacityMicromapFullyUnknownOpaque : jobIndex[job];
        out.indices.push_back(index);
        out.micromaps.opaqueTriangles += index == rhi::kOpacityMicromapFullyOpaque ? 1 : 0;
        out.micromaps.transparentTriangles += index == rhi::kOpacityMicromapFullyTransparent ? 1 : 0;
    }
    out.micromaps.triangles = out.indices.size();
    FinishMicromaps(out.micromaps);
    return out;
}

OpacityMicromapSet::OpacityMicromapSet(rhi::Device& device, UploadQueue& uploads, const SceneDesc& desc)
    : mDevice(device)
{
    const auto bakeStart = std::chrono::steady_clock::now();
    const OpacityMicromaps baked = BakeOpacityMicromaps(desc);
    const double bakeMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bakeStart).count();
    mOffsets.assign(desc.meshes.size(), kNone);
    if (baked.triangles == 0)
    {
        return;
    }
    std::vector<i32> indices;
    std::vector<u64> offsets(desc.meshes.size(), kNone);
    for (size_t m = 0; m < desc.meshes.size(); ++m)
    {
        if (!baked.indices[m].empty())
        {
            offsets[m] = indices.size() * sizeof(i32);
            indices.insert(indices.end(), baked.indices[m].begin(), baked.indices[m].end());
        }
    }
    const MicromapBuffers buffers = UploadMicromaps(device, uploads, desc.name, baked, indices);
    mData = buffers.data;
    mDescs = buffers.descs;
    mIndices = buffers.indices;
    mArray = buffers.array;
    if (!mArray.IsValid())
    {
        AIR_LOG(Warning, "Scene", "'{}': no opacity micromaps (the device made no array of {})", desc.name,
                baked.descs.size());
        return;
    }
    mOffsets = std::move(offsets);
    mMaterials = baked.materials;
    LogMicromaps(desc.name, baked, bakeMs);
}

OpacityMicromapSet::~OpacityMicromapSet()
{
    if (mArray.IsValid())
    {
        mDevice.DestroyAccelStruct(mArray);
    }
    for (rhi::BufferHandle buffer : {mData, mDescs, mIndices})
    {
        if (buffer.IsValid())
        {
            mDevice.DestroyBuffer(buffer);
        }
    }
}

bool OpacityMicromapSet::Link(u32 mesh, rhi::RayTracingGeometryTriangles& geometry) const
{
    if (!Has(mesh))
    {
        return false;
    }
    geometry.opaque = false;
    geometry.opacityMicromaps = mArray;
    geometry.opacityMicromapIndices = mIndices;
    geometry.opacityMicromapIndexOffset = mOffsets[mesh];
    return true;
}

u64 OpacityMicromapSet::ScratchSize() const
{
    return mArray.IsValid() ? mDevice.GetAccelStructScratchSize(mArray) : 0;
}

void OpacityMicromapSet::Build(rhi::CommandList& cmd, rhi::BufferHandle scratch) const
{
    if (mArray.IsValid())
    {
        cmd.BuildOpacityMicromapArray(mArray, scratch);
    }
}

ClusterOpacityMicromapSet::ClusterOpacityMicromapSet(rhi::Device& device, UploadQueue& uploads, const SceneDesc& desc)
    : mDevice(device)
{
    const auto bakeStart = std::chrono::steady_clock::now();
    ClusterOpacityMicromaps baked = BakeClusterOpacityMicromaps(desc);
    const double bakeMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bakeStart).count();
    if (baked.micromaps.triangles == 0)
    {
        return;
    }
    const std::string name = desc.name + ".Clusters";
    const MicromapBuffers buffers = UploadMicromaps(device, uploads, name, baked.micromaps, baked.indices);
    mData = buffers.data;
    mDescs = buffers.descs;
    mIndices = buffers.indices;
    mArray = buffers.array;
    if (!mArray.IsValid())
    {
        AIR_LOG(Warning, "Scene", "'{}': no opacity micromaps (the device made no array of {})", name,
                baked.micromaps.descs.size());
        return;
    }
    mArrayAddress = device.GetGpuAddress(mArray);
    mIndicesAddress = device.GetGpuAddress(mIndices);
    mOffsets = std::move(baked.offsets);
    mMaterialBases = std::move(baked.materialBases);
    mMaterials = std::move(baked.materials);
    LogMicromaps(name, baked.micromaps, bakeMs);
}

ClusterOpacityMicromapSet::~ClusterOpacityMicromapSet()
{
    if (mArray.IsValid())
    {
        mDevice.DestroyAccelStruct(mArray);
    }
    for (rhi::BufferHandle buffer : {mData, mDescs, mIndices})
    {
        if (buffer.IsValid())
        {
            mDevice.DestroyBuffer(buffer);
        }
    }
}

bool ClusterOpacityMicromapSet::Link(u32 mesh, u32 cluster, u32 materialBase, u64& array, u64& indices) const
{
    if (!mArray.IsValid() || mesh >= mOffsets.size() || cluster >= mOffsets[mesh].size() ||
        mOffsets[mesh][cluster] == gpu::kInvalidIndex || mMaterialBases[mesh] != materialBase)
    {
        return false;
    }
    array = mArrayAddress;
    indices = mIndicesAddress + u64(mOffsets[mesh][cluster]) * sizeof(i32);
    return true;
}

u64 ClusterOpacityMicromapSet::ScratchSize() const
{
    return mArray.IsValid() ? mDevice.GetAccelStructScratchSize(mArray) : 0;
}

void ClusterOpacityMicromapSet::Build(rhi::CommandList& cmd, rhi::BufferHandle scratch) const
{
    if (mArray.IsValid())
    {
        cmd.BuildOpacityMicromapArray(mArray, scratch);
    }
}

} // namespace air::renderer
