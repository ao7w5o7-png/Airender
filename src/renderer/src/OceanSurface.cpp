// The sea's surface (OceanSurface.h, docs/architecture.md §8.36).

#include "air/renderer/OceanSurface.h"

#include "air/core/Assert.h"
#include "air/renderer/Ocean.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace air::renderer
{
namespace
{

using namespace air::hlsl;
using namespace air::gpu;

constexpr double kPi = 3.14159265358979323846;
// A node's error: twice the RMS displacement of the waves its vertices miss.
constexpr double kErrorScale = 2.0;
// The spheres' margins: times the waves' RMS displacement, for culling and for the cut's level of detail.
constexpr double kSigma = 5.0;
constexpr double kCutSigma = 2.0;
// A level whose vertices would show waves of less than this RMS displacement (metres) is flat.
constexpr double kFlatRms = 2e-3;

i32 Signed(u32 i, u32 n)
{
    return i < n / 2 ? i32(i) : i32(i) - i32(n);
}

// OceanSurface.hlsli on the CPU, its texels from an Ocean's fields.
struct SurfaceTwin
{
    // NOLINTBEGIN(readability-identifier-naming)
    const Ocean* ocean = nullptr;
    const float* const* depthTexels = nullptr;
    const OceanMorph* ranges = nullptr;
    float4 OceanTexel(uint field, uint cascade, uint mip, uint x, uint z) const
    {
        const float4* texels = field == 0u ? ocean->Displacement(cascade, mip) : ocean->Derivatives(cascade, mip);
        return texels[size_t(z) * (ocean->Resolution() >> mip) + x];
    }
    float OceanDepthTexel(uint level, uint x, uint z) const
    {
        return depthTexels[level][size_t(z) * kOceanDepthResolution + x];
    }
    float3 OceanMorphCamera() const { return ranges->camera; }
    float2 OceanMorphRange(uint level) const { return level < ranges->levels ? ranges->range[level] : float2(0.0f); }
#include "air/renderer/shader/OceanSurface.hlsli"
    // NOLINTEND(readability-identifier-naming)
};

} // namespace

OceanSurface::OceanSurface(const Ocean& ocean, float spacing0, float seaLevel, OceanBasin basin)
    : mSpacing0(spacing0), mBasin(basin)
{
    int exponent = 0;
    AIR_CHECK(spacing0 > 0.0f && std::frexp(spacing0, &exponent) == 0.5f, "the sea's spacing {} is no power of two",
              spacing0);
    mHalf = float(kTerrainGrid) * spacing0 * float(1u << (kLevels - 1));
    const u32 n = ocean.Resolution();
    const u32 cascades = ocean.CascadeCount();
    mConstants.resolution = n;
    mConstants.cascades = cascades;
    mConstants.mips = ocean.Mips();
    mConstants.spacing0 = spacing0;
    mConstants.seaLevel = seaLevel;
    float scale[kOceanMaxCascades] = {};
    float bias[kOceanMaxCascades] = {};
    u32 dropped[kOceanMaxCascades] = {}; // the first level that reads no more of cascade c
    for (u32 c = 0; c < cascades; ++c)
    {
        mTiles[c] = double(ocean.Tile(c));
        scale[c] = float(n) / ocean.Tile(c);
        bias[c] = float(std::log2(double(spacing0) * double(scale[c])));
        dropped[c] = u32(std::clamp(std::ceil(double(ocean.Mips() - 1) - double(bias[c])), 0.0, double(kLevels + 1)));
    }
    mConstants.texelScale = float4(scale[0], scale[1], scale[2], scale[3]);
    mConstants.mipBias = float4(bias[0], bias[1], bias[2], bias[3]);

    // The displacement's variance each level's vertices show: a mode's up to the level that drops its cascade or
    // filters it out (its wavelength under 4 spacings), the horizontal displacement's included.
    const double chop = double(ocean.Spectrum().Waves().choppiness);
    std::array<double, kLevels + 2> shownFrom{}; // variance shown up to level l (exclusive), by the level it ends at
    double total = 0.0;
    const std::vector<float4>& amplitudes = ocean.Amplitudes();
    for (u32 c = 0; c < cascades; ++c)
    {
        const double dk = 2.0 * kPi / mTiles[c];
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const float4& h = amplitudes[(size_t(c) * n + z) * n + x];
                const double variance = 2.0 * (double(h.x) * h.x + double(h.y) * h.y) * (1.0 + chop * chop);
                if (variance <= 0.0)
                {
                    continue;
                }
                const double k =
                    std::sqrt(double(Signed(x, n)) * Signed(x, n) + double(Signed(z, n)) * Signed(z, n)) * dk;
                const double wavelength = 2.0 * kPi / k;
                // Shown on levels l with 4 spacing0 2^l <= wavelength, below the level dropping its cascade.
                const double fits = std::floor(std::log2(wavelength / (4.0 * double(spacing0))));
                const u32 end = fits < 0.0 ? 0u : std::min(u32(fits) + 1, dropped[c]);
                shownFrom[std::min(end, kLevels + 1)] += variance;
                total += variance;
            }
        }
    }
    // shown[l]: the variance of the modes shown on level l (those ending above it).
    std::array<double, kLevels + 2> shown{};
    for (u32 l = kLevels + 1; l-- > 0;)
    {
        shown[l] = (l + 1 <= kLevels + 1 ? shown[l + 1] : 0.0) + shownFrom[l + 1];
    }
    u32 flat = kLevels + 1;
    for (u32 l = 0; l <= kLevels; ++l)
    {
        if (shown[l] < kFlatRms * kFlatRms)
        {
            flat = l;
            break;
        }
    }
    mSpectrumFlat = flat;
    for (u32 l = 0; l <= kLevels; ++l)
    {
        const double missed = l >= flat ? shown[0] : shown[0] - shown[l];
        mSpectrumError[l] = float(kErrorScale * std::sqrt(std::max(missed, 0.0)));
    }
    SetWakeDetail(0.f);
    mRms = std::sqrt(total);
    mReach = float(kSigma * mRms);
    mCutReach = float(kCutSigma * mRms);
    float sigma[kOceanMaxCascades] = {};
    float omega[kOceanMaxCascades] = {};
    for (u32 c = 0; c < cascades; ++c)
    {
        sigma[c] = ocean.CascadeSigma(c);
        omega[c] = ocean.CascadeFrequency(c);
    }
    mShallow.cascadeSigma = float4(sigma[0], sigma[1], sigma[2], sigma[3]);
    mShallow.cascadeOmega = float4(omega[0], omega[1], omega[2], omega[3]);
    mShallow.depthMap = kOceanNoDepth;
    mShallow.depthTexel = 2.0f;
    mShallow.referenceDepth = std::max(ocean.Spectrum().Waves().depth, 0.0f);
    mShallow.breaking = 0.5f;
    SetAnchor(0.0, 0.0);
}

void OceanSurface::SetWakeDetail(float weight)
{
    mConstants.flatLevel = mSpectrumFlat;
    mLevelError = mSpectrumError;
    if (weight <= 0.f)
        return;
    // The local solver is absent from the FFT's variance. Estimate the lost
    // displacement from a 16% face slope and cap its LOD influence at 4 cm.
    // Keep the same monotone error for traversal and the parent morph.
    for (u32 l = 1; l <= kLevels; ++l)
    {
        const float missed = std::min(0.04f, 0.16f * (Spacing(l) - Spacing(0)));
        mLevelError[l] = std::max(mLevelError[l], missed * weight);
    }
    // OceanVertices reads the wake only below a pitch of 1.25 m.
    while (mConstants.flatLevel < kLevels && Spacing(mConstants.flatLevel) < 1.25f)
        ++mConstants.flatLevel;
}

void OceanSurface::SetDepthMap(const OceanShallowConstants& shallow, const float* level0, const float* level1)
{
    mShallow = shallow;
    mShallow.shelter = mBasin.Relative(mAnchorX, mAnchorZ);
    mDepthTexels[0] = level0;
    mDepthTexels[1] = level1;
    if (!level0 || !level1)
    {
        mShallow.depthMap = kOceanNoDepth;
    }
    SetSeabed(mShallow.depthMap != kOceanNoDepth);
}

void OceanSurface::SetSeabed(bool seabed)
{
    // The factors' most over depths from 1 cm to 2 km (2% apart), of either motion of any cascade: a bound of how much
    // the RMS displacement grows anywhere over the seabed.
    float most = 1.0f;
    if (seabed)
    {
        for (float depth = 0.01f; depth < 2000.0f; depth *= 1.02f)
        {
            float4 vertical;
            float4 horizontal;
            float surf = 0.0f;
            OceanShallowFactors(mShallow, mConstants.cascades, depth, 1.0f, vertical, horizontal, surf);
            for (u32 c = 0; c < mConstants.cascades; ++c)
            {
                most = std::max({most, OceanComponent(vertical, c), OceanComponent(horizontal, c)});
            }
        }
    }
    mReach = float(kSigma * mRms) * most;
}

void OceanSurface::NodeSphere(u32 level, u32 x, u32 z, float3& center, float& radius) const
{
    const float side = NodeSide(level);
    center = float3(NodeOrigin(level, x) + 0.5f * side, mConstants.seaLevel, NodeOrigin(level, z) + 0.5f * side);
    radius = side * 0.70710678f + mCutReach;
}

float4 OceanSurface::CullSphere(u32 level, u32 x, u32 z) const
{
    const float side = NodeSide(level);
    return float4(NodeOrigin(level, x) + 0.5f * side, mConstants.seaLevel, NodeOrigin(level, z) + 0.5f * side,
                  side * 0.70710678f + mReach);
}

void OceanSurface::SetAnchor(double x, double z)
{
    mAnchorX = x;
    mAnchorZ = z;
    mShallow.shelter = mBasin.Relative(x, z);
    float offsetX[kOceanMaxCascades] = {};
    float offsetZ[kOceanMaxCascades] = {};
    for (u32 c = 0; c < mConstants.cascades; ++c)
    {
        // The anchor's place in the tile in double precision, as Ocean's queries find it.
        double u = x / mTiles[c];
        double v = z / mTiles[c];
        offsetX[c] = float((u - std::floor(u)) * double(mConstants.resolution));
        offsetZ[c] = float((v - std::floor(v)) * double(mConstants.resolution));
    }
    mConstants.texelOffsetX = float4(offsetX[0], offsetX[1], offsetX[2], offsetX[3]);
    mConstants.texelOffsetZ = float4(offsetZ[0], offsetZ[1], offsetZ[2], offsetZ[3]);
}

void OceanSurface::AnchorFor(double x, double z, double& anchorX, double& anchorZ) const
{
    if (std::abs(x - mAnchorX) <= kAnchorStep && std::abs(z - mAnchorZ) <= kAnchorStep)
    {
        anchorX = mAnchorX;
        anchorZ = mAnchorZ;
        return;
    }
    anchorX = std::round(x / kAnchorStep) * kAnchorStep;
    anchorZ = std::round(z / kAnchorStep) * kAnchorStep;
}

u32 OceanSurface::Corners(const QuadtreeCut& cut, const QuadtreeNode& node)
{
    const u32 side = 1u << (kLevels - node.level);
    u32 corners = 0;
    for (u32 corner = 0; corner < 4; ++corner)
    {
        // The four cells of the node's level around the corner: the coarsest node of the cut holding one of them.
        const i64 cx = i64(node.x) + (corner & 1u);
        const i64 cz = i64(node.z) + (corner >> 1);
        u32 coarsest = node.level;
        for (u32 cell = 0; cell < 4; ++cell)
        {
            const i64 x = cx - 1 + (cell & 1u);
            const i64 z = cz - 1 + (cell >> 1);
            if (x >= 0 && z >= 0 && x < i64(side) && z < i64(side))
            {
                coarsest = std::max(coarsest, cut.HoldingLevel(node.level, u32(x), u32(z)));
            }
        }
        AIR_DCHECK(coarsest - node.level <= 2, "the sea's cut is not restricted at node {} {} {}", node.level, node.x,
                   node.z);
        corners |= (coarsest - node.level) << (corner * kOceanCornerBits);
    }
    return corners;
}

OceanVertexJob OceanSurface::Job(const QuadtreeNode& node, u32 slot, u32 corners) const
{
    OceanVertexJob job{};
    job.slot = slot;
    job.level = node.level;
    job.originX = NodeOrigin(node.level, node.x);
    job.originZ = NodeOrigin(node.level, node.z);
    job.mask = node.mask;
    job.corners = corners;
    job.child = (node.x & 1u) | (node.z & 1u) << 1;
    return job;
}

OceanMorph OceanSurface::Morph(float3 camera, float errorScale) const
{
    OceanMorph morph{};
    morph.camera = camera;
    morph.levels = std::min(mConstants.flatLevel, kOceanMorphLevels);
    for (u32 l = 0; l < morph.levels; ++l)
    {
        // Where the cut splits a node of level l and its parent (ClusterFineEnough: error times scale at the nearest
        // point of their spheres): the vertices of a node are all past the end when its parent splits, and before the
        // start when it splits itself (a diameter of it on), unless the levels lie too close for that (where the
        // waves they show differ little): there the range takes the last quarter of the way.
        const float split = mLevelError[l] * errorScale;
        const float parent = mLevelError[l + 1] * errorScale;
        const float diameter = 2.0f * (NodeSide(l) * 0.70710678f + mCutReach);
        const float start = std::min(split + diameter, 0.75f * parent);
        morph.range[l] = parent > 0.0f ? float2(start, parent) : float2(0.0f);
    }
    return morph;
}

void OceanSurface::MakeVertices(const Ocean& ocean, const OceanVertexJob& job, float3* positions, float3* normals,
                                const OceanMorph* morph) const
{
    AIR_CHECK(ocean.Resolution() == mConstants.resolution && ocean.CascadeCount() == mConstants.cascades,
              "the sea's surface was made for other cascades");
    const OceanMorph none{};
    SurfaceTwin twin;
    twin.ocean = &ocean;
    twin.depthTexels = mDepthTexels;
    twin.ranges = morph ? morph : &none;
    const float spacing = Spacing(job.level);
    for (u32 v = 0; v < kTerrainNodeVertices; ++v)
    {
        float3 p;
        float3 n;
        twin.OceanSurfaceVertex(mConstants, mShallow, job.originX, job.originZ, spacing, job.level, job.mask,
                                job.corners, job.child, v % (kTerrainGrid + 1), v / (kTerrainGrid + 1), p, n);
        positions[v] = p;
        normals[v] = normalize(n);
    }
}

} // namespace air::renderer
