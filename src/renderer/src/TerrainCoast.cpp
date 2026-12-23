// A coast for the procedural world (TerrainCoast.h, docs/architecture.md §8.36).
//
// The shapes: a beach rises at 4% for 50 m from the waterline, then a bank at 30% up to the land; under the water it
// follows the equilibrium profile of sandy beaches, depth = A x^(2/3) (A = depth / shelf^(2/3): 0.12 m^(1/3) by
// default, fine sand), with a sandbar 80 m out. A cliff stands on a rocky platform half a metre above the
// sea, its face at a slope of 5 (79 degrees) up to its top (at most CoastPlace::cliff), the land above rising from its
// edge at 35 degrees at most; under the water the rock falls to the seabed within a few hundred metres. How much of a
// cliff the coast makes depends on how high the land would stand there. Hills and mountains come down towards the coast
// over its last 1.6 km, scaled: their ridges and valleys run on to the sea.

#include "air/renderer/TerrainCoast.h"
#include "air/renderer/detail/PortableMath.h"
#include "air/renderer/detail/TerrainNoise.h"

#include <algorithm>
#include <cmath>

namespace air::renderer
{
namespace
{

constexpr float kBeachSlope = 0.04f; // the beach above the water
constexpr float kBeachWidth = 50.0f;
constexpr float kPlatformSlope = 0.06f;
constexpr float kBankSlope = 0.3f;  // the bank behind it
constexpr float kFaceSlope = 5.0f;  // a cliff's face
constexpr float kAboveSlope = 0.7f; // the land above a cliff (35 degrees)
constexpr float kShore = 0.5f;      // the rocky platform's height above the sea at the waterline (metres)
constexpr float kRockFall = 60.0f;  // metres in which the rock under the water falls by 1 - 1/e of the depth
constexpr float kHighLand = 30.0f;  // land higher above the sea than this is lowered towards it
constexpr float kDescent = 1600.0f; // within this many metres of the coastline
constexpr float kBarDistance = 80.0f;
constexpr float kBarWidth = 25.0f;
constexpr float kBarHeight = 0.6f;
constexpr double kLog2E = 1.4426950408889634;

} // namespace

CoastPlace CoastPlaceAt(const TerrainCoast& coast, float x, float z, float worldSize, u32 seed)
{
    CoastPlace p;
    if (!coast.enabled)
    {
        return p;
    }
    double sine = 0.0;
    double cosine = 1.0;
    detail::PortableSinCos(double(coast.heading) * 3.14159265358979323846 / 180.0, sine, cosine);
    const float sx = float(cosine);
    const float sz = float(sine);
    const float along = sx * z - sz * x;
    // Bays and headlands (hundreds of metres along the coast), coves and points (tens of metres anywhere).
    const float coves = 70.0f * detail::Fbm(x / 300.0f, z / 300.0f, seed + 73u, 3);
    const float bays = 520.0f * detail::Fbm(along / 2400.0f, 0.37f, seed + 71u, 2) +
                       170.0f * detail::Fbm(along / 700.0f, 5.81f, seed + 72u, 2) + coves;
    p.distance = sx * x + sz * z - coast.offset - bays;
    if (coast.island > 0.0f)
    {
        // The sea around the world: the coastline wanders about `island` metres inside a rounded square within its
        // edges.
        const float half = 0.5f * worldSize;
        const float u = std::abs(x) / half;
        const float v = std::abs(z) / half;
        const float u2 = u * u;
        const float v2 = v * v;
        const float r = std::sqrt(std::sqrt(u2 * u2 + v2 * v2)); // 1 on the rounded square
        const float wander = 480.0f * detail::Fbm(x / 1700.0f, z / 1700.0f, seed + 75u, 2) +
                             160.0f * detail::Fbm(x / 640.0f, z / 640.0f, seed + 77u, 2) + coves;
        p.distance = std::max(p.distance, coast.island - (1.0f - r) * half - wander);
    }
    p.platform = 11.0f + 5.0f * detail::Fbm(x / 70.0f, z / 70.0f, seed + 79u, 2);
    p.cliff = 26.0f + 14.0f * detail::Fbm(x / 240.0f, z / 240.0f, seed + 83u, 2);
    p.bed = 0.6f * detail::Fbm(x / 45.0f, z / 45.0f, seed + 89u, 2);
    const float s = p.distance;
    if (s > 0.0f)
    {
        // The seabed at most `depth` below the sea, and never below the heights' zero.
        const float depth = std::min(coast.depth, coast.seaLevel);
        const double a = double(depth) / detail::PortablePow(double(std::max(coast.shelf, 1.0f)), 2.0 / 3.0);
        const double bar = double(kBarHeight) * detail::PortableExp2(-double((s - kBarDistance) * (s - kBarDistance)) /
                                                                     double(kBarWidth * kBarWidth) * kLog2E);
        p.sand = float(std::min(a * detail::PortablePow(double(s), 2.0 / 3.0), double(depth)) - bar);
        p.rock = depth * (1.0f - float(detail::PortableExp2(-double(s / kRockFall) * kLog2E)));
    }
    return p;
}

CoastPlace CoastMix(const CoastPlace& a, const CoastPlace& b, float t)
{
    const auto mix = [t](float u, float v) { return u + (v - u) * t; };
    return {mix(a.distance, b.distance), mix(a.platform, b.platform), mix(a.cliff, b.cliff),
            mix(a.bed, b.bed),           mix(a.sand, b.sand),         mix(a.rock, b.rock)};
}

float CoastHeight(const TerrainCoast& coast, const CoastPlace& place, float land)
{
    if (!coast.enabled || place.distance < -3000.0f)
    {
        return land;
    }
    const float sea = coast.seaLevel;
    const float s = place.distance;
    // High land comes down towards the sea, its relief kept (ridges and valleys run on to the coast).
    float above = land - sea;
    above = std::min(above, kHighLand) +
            std::max(above - kHighLand, 0.0f) * detail::SmoothStep(0.0f, kDescent, std::max(-s, 0.0f));
    // How much of a cliff the land makes here: none where it lies low.
    const float cliff = detail::SmoothStep(6.0f, 20.0f, above);
    float profile = 0.0f;
    if (s <= 0.0f)
    {
        const float d = -s;
        const float beach = kBeachSlope * std::min(d, kBeachWidth) + kBankSlope * std::max(d - kBeachWidth, 0.0f) +
                            0.3f * place.bed * detail::SmoothStep(0.0f, 20.0f, d);
        const float top = std::min(std::max(above, kShore), place.cliff);
        const float face = kShore + kFaceSlope * (d - place.platform);
        const float faceTop = place.platform + (top - kShore) / kFaceSlope;
        const float slope = top + kAboveSlope * (d - faceTop);
        const float rock = std::max(kShore + kPlatformSlope * d, std::min(face, slope));
        profile = beach + (rock - beach) * cliff;
    }
    else
    {
        // The coarse grid interpolates distance and offshore depth separately. A cell
        // crossing the shore can carry positive depth even at zero distance. Continue
        // the dry slope through the contact, then join the shelf with matching tangents.
        const float depth = place.sand + (place.rock - place.sand) * cliff;
        const float grade = kBeachSlope + (kPlatformSlope - kBeachSlope) * cliff;
        const float strand = std::min(grade * s, std::min(coast.depth, sea));
        const float join = detail::SmoothStep(0.0f, 12.0f, s);
        profile = kShore * cliff - (depth + (strand - depth) * (1.0f - join)) +
                  place.bed * detail::SmoothStep(0.0f, 40.0f, s);
    }
    return sea + std::min(above, profile);
}

} // namespace air::renderer
