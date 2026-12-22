#include "ProvingGround.h"

#include <algorithm>
#include <cmath>

namespace air::physics::road
{
namespace
{
// A sphere (or with radius 0 a point) moving along a direction against a plane through `point`.
GroundHit CastAtPlane(Vec3 point, Vec3 normal, Surface surface, Vec3 origin, float radius, Vec3 direction,
                      float maxDistance)
{
    const float height = Dot(origin - point, normal) - radius;
    const float approach = -Dot(direction, normal);
    if (height < 0.0f)
    {
        // Already in the ground: it is met at once.
        return {.hit = true,
                .distance = 0.0f,
                .point = origin - normal * (height + radius),
                .normal = normal,
                .surface = surface};
    }
    if (approach <= 1e-6f || height > approach * maxDistance)
    {
        return {};
    }
    const float distance = height / approach;
    return {.hit = true,
            .distance = distance,
            .point = origin + direction * distance - normal * radius,
            .normal = normal,
            .surface = surface};
}
} // namespace

PlaneGround PlaneGround::Slope(float grade, float heading, Surface surface)
{
    // The normal leans back from the direction of the climb.
    const Vec3 climb{std::sin(heading), 0.0f, std::cos(heading)};
    return PlaneGround({}, kUp - climb * grade, surface);
}

GroundHit PlaneGround::CastRay(Vec3 origin, Vec3 direction, float maxDistance) const
{
    return CastAtPlane(mPoint, mNormal, mSurface, origin, 0.0f, direction, maxDistance);
}

GroundHit PlaneGround::CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const
{
    return CastAtPlane(mPoint, mNormal, mSurface, origin, radius, direction, maxDistance);
}

float PlaneGround::HeightAt(float x, float z) const
{
    return mPoint.y - (mNormal.x * (x - mPoint.x) + mNormal.z * (z - mPoint.z)) / mNormal.y;
}

ProfileGround::ProfileGround(std::vector<Point> profile, float heading, Surface surface)
    : mProfile(std::move(profile)), mAlong{std::sin(heading), 0.0f, std::cos(heading)}, mSurface(surface)
{
    if (mProfile.empty())
    {
        mProfile.push_back({});
    }
}

ProfileGround ProfileGround::Kerb(float distance, float height, float nose, float heading)
{
    // A vertical face with a quarter-round nose, as cast kerbstones have.
    std::vector<Point> profile{{distance, 0.0f}, {distance, height - nose}};
    const int steps = 6;
    for (int i = 1; i <= steps; ++i)
    {
        const float angle = 1.5707963f * float(i) / float(steps);
        profile.push_back({distance + nose * (1.0f - std::cos(angle)), height - nose + nose * std::sin(angle)});
    }
    return ProfileGround(std::move(profile), heading);
}

ProfileGround ProfileGround::Washboard(float start, float length, float amplitude, float wavelength, Surface surface)
{
    std::vector<Point> profile;
    const int perWave = 24;
    const int count = int(length / wavelength * float(perWave));
    for (int i = 0; i <= count; ++i)
    {
        const float along = float(i) * wavelength / float(perWave);
        profile.push_back({start + along, amplitude * (1.0f - std::cos(6.2831853f * along / wavelength)) * 0.5f});
    }
    profile.push_back({start + length + 0.01f, 0.0f});
    return ProfileGround(std::move(profile), 0.0f, surface);
}

ProfileGround ProfileGround::Crest(float start, float grade, float height, float fall)
{
    const float top = start + height / grade;
    return ProfileGround({{start, 0.0f}, {top, height}, {top + 1.5f, height}, {top + 1.5f + height / fall, 0.0f}});
}

float ProfileGround::HeightAt(float x, float z) const
{
    const float along = x * mAlong.x + z * mAlong.z;
    if (along <= mProfile.front().distance)
    {
        return mProfile.front().height;
    }
    for (size_t i = 1; i < mProfile.size(); ++i)
    {
        if (along <= mProfile[i].distance)
        {
            const Point a = mProfile[i - 1], b = mProfile[i];
            const float span = b.distance - a.distance;
            // Over a vertical face the ground is its top.
            return span > 1e-6f ? a.height + (b.height - a.height) * (along - a.distance) / span
                                : std::max(a.height, b.height);
        }
    }
    return mProfile.back().height;
}

GroundHit ProfileGround::Cast(Vec3 origin, float radius, Vec3 direction, float maxDistance) const
{
    // In the plane of the profile (distance along, height) the sphere is a circle and the ground a line
    // through points: the first touch of the circle with any segment or corner.
    const float startAlong = origin.x * mAlong.x + origin.z * mAlong.z;
    const float moveAlong = direction.x * mAlong.x + direction.z * mAlong.z;
    const float startHeight = origin.y, moveHeight = direction.y;
    const float low = std::min(startAlong, startAlong + moveAlong * maxDistance) - radius - 1e-3f;
    const float high = std::max(startAlong, startAlong + moveAlong * maxDistance) + radius + 1e-3f;

    float best = maxDistance + 1.0f;
    float bestNormalAlong = 0.0f, bestNormalHeight = 1.0f;
    const auto consider = [&](float distance, float normalAlong, float normalHeight)
    {
        if (distance >= 0.0f && distance < best)
        {
            best = distance;
            bestNormalAlong = normalAlong;
            bestNormalHeight = normalHeight;
        }
    };
    // A corner: the circle's centre comes within the radius of it.
    const auto corner = [&](Point p)
    {
        const float a = startAlong - p.distance, h = startHeight - p.height;
        const float c = a * a + h * h - radius * radius;
        if (c <= 0.0f)
        {
            const float length = std::sqrt(a * a + h * h);
            length > 1e-6f ? consider(0.0f, a / length, h / length) : consider(0.0f, 0.0f, 1.0f);
            return;
        }
        const float q = moveAlong * moveAlong + moveHeight * moveHeight;
        const float b = a * moveAlong + h * moveHeight;
        const float root = b * b - q * c;
        if (q < 1e-12f || root < 0.0f || b >= 0.0f)
        {
            return;
        }
        const float distance = (-b - std::sqrt(root)) / q;
        const float na = a + moveAlong * distance, nh = h + moveHeight * distance;
        const float length = std::max(std::sqrt(na * na + nh * nh), 1e-6f);
        consider(distance, na / length, nh / length);
    };
    // A segment from a to b, the ground below it (to the right of its direction): its upper side.
    const auto segment = [&](Point a, Point b)
    {
        const float da = b.distance - a.distance, dh = b.height - a.height;
        const float length = std::sqrt(da * da + dh * dh);
        if (length < 1e-7f)
        {
            return;
        }
        const float normalAlong = -dh / length, normalHeight = da / length;
        const float height = (startAlong - a.distance) * normalAlong + (startHeight - a.height) * normalHeight - radius;
        const float approach = -(moveAlong * normalAlong + moveHeight * normalHeight);
        float distance = 0.0f;
        if (height > 0.0f)
        {
            if (approach <= 1e-7f)
            {
                return;
            }
            distance = height / approach;
        }
        else if (height < -2.0f * radius - 1e-4f)
        {
            return; // wholly behind this face: another one holds it
        }
        // The touching point must lie on the segment.
        const float touchAlong = startAlong + moveAlong * distance - normalAlong * radius;
        const float touchHeight = startHeight + moveHeight * distance - normalHeight * radius;
        const float t = ((touchAlong - a.distance) * da + (touchHeight - a.height) * dh) / (length * length);
        if (t >= 0.0f && t <= 1.0f)
        {
            consider(distance, normalAlong, normalHeight);
        }
    };

    const Point first = mProfile.front(), last = mProfile.back();
    segment({std::min(low, first.distance) - 1.0f, first.height}, first);
    segment(last, {std::max(high, last.distance) + 1.0f, last.height});
    const auto begin = std::lower_bound(mProfile.begin(), mProfile.end(), low,
                                        [](const Point& p, float value) { return p.distance < value; });
    for (auto it = begin == mProfile.begin() ? begin : begin - 1; it != mProfile.end() && it->distance <= high; ++it)
    {
        corner(*it);
        if (it + 1 != mProfile.end())
        {
            segment(*it, *(it + 1));
        }
    }
    if (best > maxDistance)
    {
        return {};
    }
    const Vec3 normal = mAlong * bestNormalAlong + kUp * bestNormalHeight;
    return {.hit = true,
            .distance = best,
            .point = origin + direction * best - normal * radius,
            .normal = normal,
            .surface = mSurface};
}

GroundHit ProfileGround::CastRay(Vec3 origin, Vec3 direction, float maxDistance) const
{
    return Cast(origin, 0.0f, direction, maxDistance);
}

GroundHit ProfileGround::CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const
{
    return Cast(origin, radius, direction, maxDistance);
}

float BankedGround::HeightAt(float x, float z) const
{
    return mCentre.y + (std::hypot(x - mCentre.x, z - mCentre.z) - mRadius) * mSlope;
}

GroundHit BankedGround::CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const
{
    // The cone is all but flat under a wheel: cast at its tangent plane where the sphere is, twice.
    Vec3 at = origin;
    GroundHit hit;
    for (int i = 0; i < 3; ++i)
    {
        const float dx = at.x - mCentre.x, dz = at.z - mCentre.z;
        const float distance = std::max(std::hypot(dx, dz), 1e-3f);
        const Vec3 outward{dx / distance, 0.0f, dz / distance};
        const Vec3 normal = Normalize(kUp - outward * mSlope);
        const Vec3 point{at.x, HeightAt(at.x, at.z), at.z};
        hit = CastAtPlane(point, normal, mSurface, origin, radius, direction, maxDistance);
        if (!hit.hit)
        {
            return hit;
        }
        at = hit.point;
    }
    return hit;
}

GroundHit BankedGround::CastRay(Vec3 origin, Vec3 direction, float maxDistance) const
{
    return CastSphere(origin, 0.0f, direction, maxDistance);
}

GroundHit PatchGround::CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const
{
    GroundHit hit = CastAtPlane({}, kUp, Surface::Tarmac, origin, radius, direction, maxDistance);
    if (hit.hit)
    {
        hit.surface = mSurfaceAt(hit.point.x, hit.point.z);
    }
    return hit;
}

GroundHit PatchGround::CastRay(Vec3 origin, Vec3 direction, float maxDistance) const
{
    return CastSphere(origin, 0.0f, direction, maxDistance);
}

} // namespace air::physics::road
