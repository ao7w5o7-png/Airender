// Lines plans: the hull shapes the set-ups use, and their hydrostatics by sections.

#include "air/physics/vehicles/Hull.h"

#include <algorithm>
#include <cmath>

namespace air::physics
{
namespace
{
constexpr float kHalfPi = 1.5707963f;
constexpr u32 kMaxSectionPoints = 32;

float Smooth(float a, float b, float x)
{
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

void Resize(HullShape& shape, u32 stations, u32 points)
{
    shape.stations = stations;
    shape.points = points;
    shape.z.assign(stations, 0.0f);
    shape.x.assign(size_t(stations) * points, 0.0f);
    shape.y.assign(size_t(stations) * points, 0.0f);
    shape.separation.assign(stations, 0);
}

void Set(HullShape& shape, u32 station, u32 point, float x, float y)
{
    shape.x[size_t(station) * shape.points + point] = x;
    shape.y[size_t(station) * shape.points + point] = y;
}

// A half-section below a waterline: its area, the area's moment about y = 0, its half-breadth at the
// waterline and its wetted girth.
struct SectionCut
{
    float area = 0.0f;
    float moment = 0.0f;
    float halfBreadth = 0.0f;
    float girth = 0.0f;
};

SectionCut CutSection(const HullShape& shape, u32 station, float waterline)
{
    // The half-section closed along the centreline, clipped to y <= waterline (Sutherland-Hodgman), then the
    // shoelace sums.
    float px[2 * kMaxSectionPoints + 4];
    float py[2 * kMaxSectionPoints + 4];
    u32 count = 0;
    const u32 points = shape.points;
    const auto emit = [&](float x, float y)
    {
        px[count] = x;
        py[count] = y;
        ++count;
    };
    SectionCut cut;
    const u32 corners = points + 1;
    const auto corner = [&](u32 i, float& x, float& y)
    {
        x = i < points ? shape.X(station, i) : 0.0f;
        y = shape.Y(station, i < points ? i : points - 1);
    };
    for (u32 i = 0; i < corners; ++i)
    {
        float ax, ay, bx, by;
        corner(i, ax, ay);
        corner((i + 1) % corners, bx, by);
        const bool aIn = ay <= waterline;
        const bool bIn = by <= waterline;
        if (aIn)
        {
            emit(ax, ay);
        }
        if (aIn != bIn)
        {
            const float t = (waterline - ay) / (by - ay);
            const float x = ax + t * (bx - ax);
            emit(x, waterline);
            if (i + 1 < points)
            {
                // Where the hull's own outline crosses the waterline.
                cut.halfBreadth = std::max(cut.halfBreadth, x);
            }
        }
        if (i + 1 < points)
        {
            // The girth of the hull's own outline below the waterline.
            const float lo = std::min(ay, by);
            const float hi = std::max(ay, by);
            if (lo < waterline)
            {
                const float share = hi > lo ? std::clamp((waterline - lo) / (hi - lo), 0.0f, 1.0f) : 1.0f;
                cut.girth += share * std::hypot(bx - ax, by - ay);
            }
        }
    }
    for (u32 i = 0; i < count; ++i)
    {
        const u32 j = (i + 1) % count;
        const float cross = px[i] * py[j] - px[j] * py[i];
        cut.area += 0.5f * cross;
        cut.moment += (py[i] + py[j]) * cross / 6.0f;
    }
    if (cut.area < 0.0f)
    {
        cut.area = -cut.area;
        cut.moment = -cut.moment;
    }
    return cut;
}
} // namespace

float HullShape::MaxHalfBreadth() const
{
    float widest = 0.0f;
    for (float value : x)
    {
        widest = std::max(widest, value);
    }
    return widest;
}

const char* HullShape::Validate() const
{
    if (stations < 3 || points < 3)
    {
        return "a hull needs at least 3 stations of 3 points";
    }
    if (z.size() != stations || x.size() != size_t(stations) * points || y.size() != x.size() ||
        separation.size() != stations)
    {
        return "the arrays do not match the station and point counts";
    }
    if (points > kMaxSectionPoints)
    {
        return "a section has at most 32 points";
    }
    if (chine == 0 || chine >= points - 1)
    {
        return "the chine lies between the keel and the sheer";
    }
    for (u32 i = 0; i < stations; ++i)
    {
        if (i > 0 && z[i] < z[i - 1])
        {
            return "stations run from the stern forward";
        }
        if (X(i, 0) != 0.0f)
        {
            return "the keel is on the centreline";
        }
        for (u32 k = 0; k < points; ++k)
        {
            if (X(i, k) < 0.0f)
            {
                return "half-breadths are not negative";
            }
        }
    }
    return "";
}

HullShape MakePlaningHull(const PlaningHullDesc& desc)
{
    HullShape shape;
    Resize(shape, desc.stations, 3);
    shape.chine = 1;
    shape.hardChine = true;
    const float halfChine = 0.5f * desc.chineBeam;
    const float halfSheer = 0.5f * desc.sheerBeam;
    const float midChineHeight = halfChine * std::tan(desc.midDeadrise);
    for (u32 i = 0; i < desc.stations; ++i)
    {
        const float t = float(i) / float(desc.stations - 1);
        shape.z[i] = t * desc.length;
        // The keel: straight, then the forefoot rising to the stem.
        const float forefoot = std::max(0.0f, (t - desc.forefootStart) / (1.0f - desc.forefootStart));
        const float keel = desc.stemHeight * std::pow(forefoot, 2.2f);
        // The chine in plan: a little narrower at the transom, drawn in to the stem.
        const float bow = std::max(0.0f, (t - desc.bowStart) / (1.0f - desc.bowStart));
        const float plan =
            (desc.transomTaper + (1.0f - desc.transomTaper) * Smooth(0.0f, 0.3f, t)) * (1.0f - std::pow(bow, 2.0f));
        const float chineHalf = std::max(halfChine * plan, 0.01f);
        // The chine in profile: set by the deadrise aft (warped from the transom's to the middle's), rising
        // to the stem forward.
        float chineHeight;
        if (t <= 0.5f)
        {
            const float deadrise = desc.transomDeadrise + (desc.midDeadrise - desc.transomDeadrise) * (t / 0.5f);
            chineHeight = keel + chineHalf * std::tan(deadrise);
        }
        else
        {
            chineHeight = midChineHeight + desc.chineRise * std::pow((t - 0.5f) / 0.5f, 1.5f);
            chineHeight = std::max(chineHeight, keel + chineHalf * std::tan(desc.midDeadrise));
        }
        const float sheerPlan = 1.0f - 0.97f * std::pow(std::max(0.0f, (t - 0.4f) / 0.6f), 2.3f);
        const float sheerHalf = std::max(halfSheer * sheerPlan, chineHalf * 1.04f + 0.01f);
        const float sheerHeight =
            std::max(desc.depth + (desc.bowDepth - desc.depth) * std::pow(t, 1.5f), chineHeight + 0.2f);
        Set(shape, i, 0, 0.0f, keel);
        Set(shape, i, 1, chineHalf, chineHeight);
        Set(shape, i, 2, sheerHalf, sheerHeight);
    }
    shape.separation[0] = 1;
    return shape;
}

HullShape MakeDisplacementHull(const DisplacementHullDesc& desc)
{
    HullShape shape;
    const u32 points = std::max(desc.points, 5u);
    Resize(shape, desc.stations, points);
    // The bilge's quarter takes all but the last two points; then the side and the deck's edge.
    const u32 quarter = points - 2;
    shape.chine = quarter - 1;
    shape.hardChine = false;
    const float halfBeam = 0.5f * desc.beam;
    const float bilgeHeight = 0.9f * desc.draught;
    for (u32 i = 0; i < desc.stations; ++i)
    {
        const float t = float(i) / float(desc.stations - 1);
        shape.z[i] = t * desc.length;
        float plan = 1.0f;
        float keel = 0.0f;
        if (t < desc.run)
        {
            const float s = 1.0f - t / desc.run;
            plan = desc.sternBeam + (1.0f - desc.sternBeam) * (1.0f - s * s);
            keel = desc.sternRise * desc.draught * std::pow(s, 1.6f);
        }
        if (t > 1.0f - desc.entrance)
        {
            const float s = (t - (1.0f - desc.entrance)) / desc.entrance;
            plan = std::max(1.0f - std::pow(s, 1.8f), 0.004f);
            const float foot = std::max(0.0f, (s - 0.55f) / 0.45f);
            keel = (desc.draught + 0.08f) * std::pow(foot, 3.0f);
        }
        const float half = halfBeam * plan;
        const float deck = desc.depth + desc.sheer * t * t;
        const float height = std::min(bilgeHeight, 0.6f * (deck - keel));
        for (u32 k = 0; k < quarter; ++k)
        {
            // A superellipse quarter from the keel to the top of the bilge.
            const float phi = kHalfPi * float(k) / float(quarter - 1);
            const float sx = std::pow(std::sin(phi), 2.0f / desc.bilge);
            const float cy = std::pow(std::max(std::cos(phi), 0.0f), 2.0f / desc.bilge);
            Set(shape, i, k, k == 0 ? 0.0f : half * sx, keel + height * (1.0f - cy));
        }
        const float top = keel + height;
        Set(shape, i, quarter, half * 1.01f, 0.5f * (top + deck));
        Set(shape, i, quarter + 1, half * 1.03f, deck);
    }
    return shape;
}

HullShape MakeFloatHull(const FloatHullDesc& desc)
{
    HullShape shape;
    const u32 after = std::max(4u, u32(std::lround(desc.stepPosition * float(desc.stations))));
    const u32 fore = std::max(5u, desc.stations - after);
    Resize(shape, after + fore, 3);
    shape.chine = 1;
    shape.hardChine = true;
    const float step = desc.stepPosition * desc.length;
    const float halfBeam = 0.5f * desc.beam;
    // The afterbody: stations from the stern (a = 1) to the step (a = 0).
    for (u32 i = 0; i < after; ++i)
    {
        const float a = 1.0f - float(i) / float(after - 1);
        shape.z[i] = step * (1.0f - a);
        const float keel = desc.stepHeight + a * step * std::tan(desc.afterbodyKeelAngle);
        const float half = halfBeam * (1.0f - (1.0f - desc.sternBeam) * std::pow(a, 1.5f));
        const float chine = std::min(keel + half * std::tan(desc.afterbodyDeadrise), desc.depth - 0.05f);
        Set(shape, i, 0, 0.0f, keel);
        Set(shape, i, 1, half, chine);
        Set(shape, i, 2, half, desc.depth);
    }
    // The forebody: from the step (s = 0) to the bow (s = 1).
    for (u32 j = 0; j < fore; ++j)
    {
        const u32 i = after + j;
        const float s = float(j) / float(fore - 1);
        shape.z[i] = step + s * (desc.length - step);
        const float keel = desc.bowRise * std::pow(std::max(0.0f, (s - 0.35f) / 0.65f), 2.5f);
        const float half = std::max(halfBeam * (1.0f - 0.94f * s * s * s), 0.01f);
        const float deadrise = desc.deadrise + (desc.bowDeadrise - desc.deadrise) * std::pow(s, 1.5f);
        const float chine = std::min(keel + half * std::tan(deadrise), desc.depth - 0.05f);
        Set(shape, i, 0, 0.0f, keel);
        Set(shape, i, 1, half, chine);
        Set(shape, i, 2, half, desc.depth);
    }
    shape.separation[0] = 1;
    shape.separation[after] = 1;
    return shape;
}

Hydrostatics ComputeHydrostatics(const HullShape& shape, float draught, float trim, float about)
{
    Hydrostatics result;
    const u32 n = shape.stations;
    std::vector<SectionCut> cuts(n);
    const float slope = std::tan(trim);
    for (u32 i = 0; i < n; ++i)
    {
        cuts[i] = CutSection(shape, i, draught + (shape.z[i] - about) * slope);
    }
    // The trapezoid rule over the stations (a step's two stations bound an interval of no length).
    double volume = 0.0, momentZ = 0.0, momentY = 0.0, plane = 0.0, planeZ = 0.0, inertiaT = 0.0, wetted = 0.0;
    float aft = 0.0f, forward = 0.0f;
    bool any = false;
    for (u32 i = 0; i + 1 < n; ++i)
    {
        const double dz = double(shape.z[i + 1]) - double(shape.z[i]);
        const SectionCut& a = cuts[i];
        const SectionCut& b = cuts[i + 1];
        volume += dz * (a.area + b.area);
        momentZ += dz * (a.area * shape.z[i] + b.area * shape.z[i + 1]);
        momentY += dz * (a.moment + b.moment);
        plane += dz * (a.halfBreadth + b.halfBreadth);
        planeZ += dz * (a.halfBreadth * shape.z[i] + b.halfBreadth * shape.z[i + 1]);
        inertiaT += dz * (std::pow(a.halfBreadth, 3.0f) + std::pow(b.halfBreadth, 3.0f)) / 3.0;
        wetted += dz * (a.girth + b.girth);
    }
    for (u32 i = 0; i < n; ++i)
    {
        if (cuts[i].area > 0.0f)
        {
            aft = any ? std::min(aft, shape.z[i]) : shape.z[i];
            forward = any ? std::max(forward, shape.z[i]) : shape.z[i];
            any = true;
        }
        result.midshipArea = std::max(result.midshipArea, 2.0f * cuts[i].area);
        result.waterlineBeam = std::max(result.waterlineBeam, 2.0f * cuts[i].halfBreadth);
    }
    result.volume = float(volume);
    result.waterplaneArea = float(plane);
    result.wettedArea = float(wetted);
    result.transomArea = 2.0f * cuts[0].area;
    result.waterlineLength = forward - aft;
    if (volume > 0.0)
    {
        result.lcb = float(momentZ / volume);
        result.vcb = float(momentY / volume);
        result.bmTransverse = float(inertiaT / volume);
    }
    if (plane > 0.0)
    {
        result.lcf = float(planeZ / plane);
        double inertiaL = 0.0;
        for (u32 i = 0; i + 1 < n; ++i)
        {
            const double dz = double(shape.z[i + 1]) - double(shape.z[i]);
            const double da = double(shape.z[i]) - result.lcf;
            const double db = double(shape.z[i + 1]) - result.lcf;
            inertiaL += dz * (cuts[i].halfBreadth * da * da + cuts[i + 1].halfBreadth * db * db);
        }
        result.bmLongitudinal = volume > 0.0 ? float(inertiaL / volume) : 0.0f;
    }
    return result;
}

float DraughtForVolume(const HullShape& shape, float volume)
{
    float lo = shape.y.empty() ? 0.0f : shape.y[0];
    float hi = lo;
    for (float value : shape.y)
    {
        lo = std::min(lo, value);
        hi = std::max(hi, value);
    }
    for (int i = 0; i < 48; ++i)
    {
        const float mid = 0.5f * (lo + hi);
        if (ComputeHydrostatics(shape, mid).volume < volume)
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    return 0.5f * (lo + hi);
}

std::vector<Vec3> HullOutline(const HullShape& shape, u32 maxPoints)
{
    // Whole stations, evenly thinned, both sides: the ends always.
    const u32 perStation = 2 * shape.points - 1;
    const u32 wanted = std::clamp(maxPoints / std::max(perStation, 1u), 2u, std::max(shape.stations, 2u));
    std::vector<Vec3> points;
    points.reserve(size_t(wanted) * perStation);
    for (u32 s = 0; s < wanted; ++s)
    {
        const u32 station = wanted > 1 ? (s * (shape.stations - 1)) / (wanted - 1) : 0;
        for (u32 p = 0; p < shape.points; ++p)
        {
            points.push_back({shape.X(station, p), shape.Y(station, p), shape.z[station]});
            if (p > 0)
            {
                points.push_back({-shape.X(station, p), shape.Y(station, p), shape.z[station]});
            }
        }
    }
    return points;
}

} // namespace air::physics
