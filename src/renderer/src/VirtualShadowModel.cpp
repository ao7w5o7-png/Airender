// The virtual shadow maps' page cache on the CPU (VirtualShadowModel): the passes' own code (VirtualShadowCache.hlsli)
// run over a copy of the GPU's state buffer, laid out as the GPU's (VirtualShadowLayout), a thread after the other
// in the passes' order, with the lookup's page arithmetic (VirtualShadowPages.hlsli).

#include "air/renderer/VirtualShadows.h"

#include "air/renderer/VirtualShadowMaps.h"
#include "air/renderer/shader/VirtualShadowPages.hlsli"
#include "air/renderer/shader/VirtualShadowReceivers.hlsli"

#include <algorithm>
#include <cmath>
#include <vector>

namespace air::pt
{

using namespace gpu; // the shared code's names, unqualified as in HLSL

namespace
{

constexpr u32 kModelBloomWords = 1u << 15; // the cluster bits of a cut of 64K clusters (VirtualShadowMaps)

} // namespace

// The passes' code becomes member functions; the hooks read and write the state's words, and a wave is one lane.
struct VirtualShadowModel::State
{
    struct Caster
    {
        float2 position; // light space
        float2 extent;   // half its size across the sun
    };

    Config config;
    VirtualShadowLayout layout;
    std::vector<u32> words;
    VirtualShadowData data{};
    VirtualShadowLevel windows[kVsmMaxLevels] = {};
    bool started = false;
    float3 toSun;
    u32 passFrames = 0;
    u32 resets = 0;
    u32 parity = 0;
    bool comparing = false;    // this frame compares the shadow cut (Cluster)
    bool comparedOnce = false; // a frame did since the cache began (the first fills the cluster bits)
    std::vector<Caster> casters;
    u32 pairRoom = 0;             // Config::pairCapacity: the opaque pairs from the start, the cutouts from the end
    std::vector<u32> casterPairs; // per caster this frame
    double origin[3] = {};        // MoveOrigin: the world position of the positions' zero
    double pagesOrigin[3] = {};   // the one the pages' rendered anchors are relative to

    // VirtualShadowCache.hlsli's hooks.
    uint VsmLoad(uint at) const { return words[at / 4]; }
    void VsmStore(uint at, uint value) { words[at / 4] = value; }
    uint VsmAtomicAdd(uint at, uint value)
    {
        const uint before = words[at / 4];
        words[at / 4] = before + value;
        return before;
    }
    uint VsmAtomicOr(uint at, uint value)
    {
        const uint before = words[at / 4];
        words[at / 4] = before | value;
        return before;
    }
    void VsmAtomicMin(uint at, uint value) { words[at / 4] = std::min(words[at / 4], value); }
    void VsmAtomicMax(uint at, uint value) { words[at / 4] = std::max(words[at / 4], value); }
    VirtualShadowLevel VsmLoadLevel(uint level) const { return windows[level]; }
    void VsmStorePair(uint at, uint item, uint /*entry*/, bool /*cutout*/)
    {
        if (at < pairRoom)
        {
            ++casterPairs[item & ~kVsmItemChunk];
        }
    }
    static uint WaveActiveMin(uint value) { return value; }
    static uint WaveActiveMax(uint value) { return value; }
    static bool WaveActiveAllEqual(uint /*value*/) { return true; }
    static bool WaveIsFirstLane() { return true; }
    static uint WaveActiveCountBits(bool condition) { return condition ? 1u : 0u; }

// NOLINTBEGIN(readability-identifier-naming)
#include "../shaders/shadows/VirtualShadowCache.hlsli"
    // NOLINTEND(readability-identifier-naming)

    u32 Entries() const { return config.levels * kVsmLevelEntries; }
};

VirtualShadowModel::VirtualShadowModel(const Config& config) : mState(std::make_unique<State>())
{
    State& s = *mState;
    s.config = config;
    s.config.levels = std::clamp(config.levels, 1u, kVsmMaxLevels);
    s.config.budget = std::clamp(config.budget, 16u, config.poolPages);
    s.layout = VirtualShadowLayout::Make(s.config.levels, config.poolPages, s.config.budget, kModelBloomWords);
    s.words.assign(s.layout.bytes / 4, 0u);
    s.pairRoom = config.pairCapacity;
    VirtualShadowData& d = s.data;
    d.right.w = kVsmFinestTexel;
    d.up.w = 1.0f;
    d.cameraRight.w = config.lodBias;
    d.searchRadius = config.searchRadius;
    d.searchLevel = VsmKernelLevel(config.searchRadius, kVsmFinestTexel, s.config.levels);
    d.cutTolerance = config.cutTolerance;
    s.layout.Describe(d, 0);
}

VirtualShadowModel::~VirtualShadowModel() = default;

u32 VirtualShadowModel::FootprintLevel(float footprint) const
{
    return VsmFootprintLevel(footprint, kVsmFinestTexel, mState->config.lodBias, mState->config.levels);
}

void VirtualShadowModel::BeginFrame(float3 camera, float3 toSun)
{
    State& s = *mState;
    VirtualShadowData& d = s.data;
    toSun = normalize(toSun);
    const bool reset = !s.started || !(toSun == s.toSun);
    float3 right;
    float3 up;
    VirtualShadowBasis(toSun, right, up);
    if (reset)
    {
        s.started = true;
        s.toSun = toSun;
        s.passFrames = 0;
        s.parity = 0;
        s.comparedOnce = false;
        ++s.resets;
    }
    d.right = float4(right, kVsmFinestTexel);
    d.up = float4(up, 1.0f);
    d.toSun = float4(toSun, 0.5f);
    d.anchor = float4(camera, 0.0f);
    d.frame = ++s.passFrames;
    s.layout.Describe(d, s.parity);
    // The levels' grids in the world's light space (VirtualShadowMaps), wherever the render origin is.
    const double x = double(camera.x) + s.origin[0];
    const double y = double(camera.y) + s.origin[1];
    const double z = double(camera.z) + s.origin[2];
    PlaceVirtualShadowLevels(x * right.x + y * right.y + z * right.z, x * up.x + y * up.y + z * up.z, s.config.levels,
                             s.windows);
    // VirtualShadowShift in the frames the render origin moved: the pages' rendered anchors follow it.
    if (!reset &&
        (s.origin[0] != s.pagesOrigin[0] || s.origin[1] != s.pagesOrigin[1] || s.origin[2] != s.pagesOrigin[2]))
    {
        const float3 shift(float(s.pagesOrigin[0] - s.origin[0]), float(s.pagesOrigin[1] - s.origin[1]),
                           float(s.pagesOrigin[2] - s.origin[2]));
        for (u32 physical = 0; physical < s.config.poolPages; ++physical)
        {
            s.VsmShift(d, physical, shift);
        }
    }
    std::copy(std::begin(s.origin), std::end(s.origin), std::begin(s.pagesOrigin));
    // VirtualShadowReset in the frames that start the cache, then the marking's first group.
    if (reset)
    {
        const u32 threads =
            std::max({s.Entries(), s.config.poolPages, 2 * kModelBloomWords, kVsmCounterWords + kVsmHistogramWords});
        for (u32 i = 0; i < threads; ++i)
        {
            s.VsmReset(d, i);
        }
    }
    for (u32 i = 0; i < kVsmCounterWords + kVsmHistogramWords; ++i)
    {
        s.VsmStartCounters(i);
    }
    s.comparing = false;
    s.casters.clear();
}

void VirtualShadowModel::MoveOrigin(double x, double y, double z)
{
    State& s = *mState;
    s.origin[0] = x;
    s.origin[1] = y;
    s.origin[2] = z;
}

void VirtualShadowModel::Mark(float3 p, float footprint)
{
    State& s = *mState;
    s.VsmMarkReceiver(s.data, true, VsmLightPosition(s.data, p), footprint);
}

u32 VirtualShadowModel::MarkBall(float3 p, float radius)
{
    State& s = *mState;
    const u32 level = VsmBallLevel(s.data, radius, 0.0f);
    s.VsmMarkLevels(s.data, true, VsmLightPosition(s.data, p), level, level);
    return level;
}

void VirtualShadowModel::Change(float3 centre, float radius, float error)
{
    State& s = *mState;
    s.VsmInvalidate(s.data, VsmLightPosition(s.data, centre), radius + error, error);
}

void VirtualShadowModel::Cluster(u32 instance, u32 slot, u32 group, float3 centre, float radius, float error)
{
    State& s = *mState;
    if (!s.comparing)
    {
        // VirtualShadowMaps swaps the cluster bits' arrays in a frame that compares the cut.
        s.comparing = true;
        s.parity ^= 1;
        s.layout.Describe(s.data, s.parity);
    }
    if (s.VsmClusterIsNew(s.data, instance, slot, group, !s.comparedOnce))
    {
        s.VsmInvalidate(s.data, VsmLightPosition(s.data, centre), radius + error, error);
    }
}

void VirtualShadowModel::Caster(float3 centre, float3 halfSize)
{
    State& s = *mState;
    const VirtualShadowData& d = s.data;
    const float2 extent(dot(abs(float3(d.right.x, d.right.y, d.right.z)), halfSize),
                        dot(abs(float3(d.up.x, d.up.y, d.up.z)), halfSize));
    s.casters.push_back({VsmLightPosition(d, centre), extent});
}

VirtualShadowStats VirtualShadowModel::EndFrame()
{
    State& s = *mState;
    VirtualShadowData& d = s.data;
    for (u32 entry = 0; entry < s.Entries(); ++entry)
    {
        s.VsmUpdate(d, entry);
    }
    const u32 need = s.VsmEvictNeed();
    if (need > 0)
    {
        u32 threshold = 0;
        u32 limit = 0;
        s.VsmEvictThreshold(need, threshold, limit);
        for (u32 physical = 0; physical < s.config.poolPages; ++physical)
        {
            s.VsmEvict(d, physical, threshold, limit);
        }
    }
    for (u32 request = 0; request < s.VsmCounter(kVsmCounterRequests); ++request)
    {
        s.VsmAllocate(d, request);
    }
    u32 renders = 0;
    u32 take = 0;
    s.VsmArgsBegin(d, renders, take);
    for (u32 i = 0; i < take; ++i)
    {
        s.VsmArgsDirty(d, i, renders);
    }
    s.VsmSetCounter(kVsmCounterRenders, renders + take);
    s.casterPairs.assign(s.casters.size(), 0u);
    if (renders + take > 0)
    {
        for (u32 k = 0; k < u32(s.casters.size()); ++k)
        {
            s.VsmCullCaster(d, k | kVsmItemChunk, s.casters[k].position, s.casters[k].extent, false);
        }
    }
    s.VsmDrawArgs(s.pairRoom);
    const u32 finish = std::max({s.layout.budget, s.Entries() / 32, s.comparing ? kModelBloomWords : 0u});
    for (u32 i = 0; i < finish; ++i)
    {
        s.VsmFinish(d, i, s.comparing, s.pairRoom);
    }
    s.comparedOnce = s.comparedOnce || s.comparing;

    VirtualShadowStats st;
    ReadVirtualShadowCounters(s.words.data(), s.layout, st);
    st.active = true;
    st.frame = s.passFrames;
    st.levels = s.config.levels;
    st.poolPages = s.config.poolPages;
    st.resets = s.resets;
    st.memoryBytes = s.layout.bytes;
    return st;
}

bool VirtualShadowModel::IsRendered(float3 p, u32 level) const
{
    const State& s = *mState;
    if (level >= s.config.levels)
    {
        return false;
    }
    const VirtualShadowLevel& window = s.windows[level];
    const float2 position = VsmLightPosition(s.data, p);
    const float size = VsmTexel(kVsmFinestTexel, level);
    const int x = VsmPageOf((position.x + window.anchorX) / size);
    const int y = VsmPageOf((position.y + window.anchorY) / size);
    if (x < 0 || y < 0 || x >= int(kVsmLevelPages) || y >= int(kVsmLevelPages))
    {
        return false;
    }
    const int px = window.originX + x;
    const int py = window.originY + y;
    const u32 at = s.data.tableOffset + VsmEntry(level, px, py) * 8;
    return VsmEntryReads(s.VsmLoad(at), s.VsmLoad(at + 4), px, py);
}

float4 VirtualShadowModel::Rendered(float3 p, u32 level) const
{
    const State& s = *mState;
    if (level >= s.config.levels)
    {
        return float4(0.0f, 0.0f, 0.0f, -1.0f);
    }
    const VirtualShadowLevel& window = s.windows[level];
    const float2 position = VsmLightPosition(s.data, p);
    const float size = VsmTexel(kVsmFinestTexel, level);
    const int x = VsmPageOf((position.x + window.anchorX) / size);
    const int y = VsmPageOf((position.y + window.anchorY) / size);
    if (x < 0 || y < 0 || x >= int(kVsmLevelPages) || y >= int(kVsmLevelPages))
    {
        return float4(0.0f, 0.0f, 0.0f, -1.0f);
    }
    const int px = window.originX + x;
    const int py = window.originY + y;
    const u32 at = s.data.tableOffset + VsmEntry(level, px, py) * 8;
    if (!VsmEntryReads(s.VsmLoad(at), s.VsmLoad(at + 4), px, py))
    {
        return float4(0.0f, 0.0f, 0.0f, -1.0f);
    }
    const u32 physical = s.data.physicalOffset + (s.VsmLoad(at) & kVsmPhysicalMask) * 32 + 16;
    return float4(asfloat(s.VsmLoad(physical)), asfloat(s.VsmLoad(physical + 4)), asfloat(s.VsmLoad(physical + 8)),
                  asfloat(s.VsmLoad(physical + 12)));
}

bool VirtualShadowModel::LookupReads(float3 p, float3 n, u32 level) const
{
    const State& s = *mState;
    if (level >= s.config.levels)
    {
        return false;
    }
    // The trace's VsmLoadBlock (VirtualShadowSample.hlsli): every page of the block its kernels reach.
    const VirtualShadowLevel& window = s.windows[level];
    const float3 place = VsmLookupPlace(s.data, window, VsmTexel(kVsmFinestTexel, level), p, n);
    VsmRect rect;
    if (!VsmLookupRect(place.x, place.y, rect))
    {
        return false;
    }
    for (int y = rect.y0; y <= rect.y1; ++y)
    {
        for (int x = rect.x0; x <= rect.x1; ++x)
        {
            const int px = window.originX + x;
            const int py = window.originY + y;
            const u32 at = s.data.tableOffset + VsmEntry(level, px, py) * 8;
            if (!VsmEntryReads(s.VsmLoad(at), s.VsmLoad(at + 4), px, py))
            {
                return false;
            }
        }
    }
    return true;
}

u32 VirtualShadowModel::ReadablePages(u32 level) const
{
    const State& s = *mState;
    u32 count = 0;
    for (u32 slot = 0; slot < kVsmLevelEntries && level < s.config.levels; ++slot)
    {
        const u32 entry = (level << kVsmLevelShift) | slot;
        const u32 at = s.data.tableOffset + entry * 8;
        count += VsmReadable(s.VsmLoad(at)) && s.VsmLoad(at + 4) == VsmEntryPage(s.windows[level], entry) ? 1u : 0u;
    }
    return count;
}

u32 VirtualShadowModel::CasterPairs(u32 caster) const
{
    return caster < mState->casterPairs.size() ? mState->casterPairs[caster] : 0u;
}

} // namespace air::pt
