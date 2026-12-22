#pragma once

// Grounds to prove road vehicles on, each exact enough to stand in for the world in a test: a plane at
// any tilt (a slope), a profile swept sideways (a kerb, washboard, a ramp, a crest), a banked circle, and
// level ground whose surface changes from place to place.

#include "air/physics/Dynamics.h"

#include <vector>

namespace air::physics::road
{

// A plane through a point: level ground, a slope, a road with cross fall.
class PlaneGround final : public GroundProbe
{
public:
    PlaneGround(Vec3 point, Vec3 normal, Surface surface = Surface::Tarmac)
        : mPoint(point), mNormal(Normalize(normal)), mSurface(surface)
    {
    }
    // A slope through the origin that climbs towards a heading by `grade` metres per metre along the ground.
    static PlaneGround Slope(float grade, float heading = 0.0f, Surface surface = Surface::Tarmac);

    GroundHit CastRay(Vec3 origin, Vec3 direction, float maxDistance) const override;
    GroundHit CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const override;

    // The height of the plane at a place, m.
    float HeightAt(float x, float z) const;
    Vec3 Normal() const { return mNormal; }

private:
    Vec3 mPoint;
    Vec3 mNormal;
    Surface mSurface;
};

// Ground whose height follows a profile along one horizontal direction and is the same across it: the
// profile is a line through points (distance along the direction, height), level beyond both ends.
class ProfileGround final : public GroundProbe
{
public:
    struct Point
    {
        float distance = 0.0f; // m along the direction
        float height = 0.0f;   // m
    };
    ProfileGround(std::vector<Point> profile, float heading = 0.0f, Surface surface = Surface::Tarmac);

    // A kerb: the ground steps up by `height` at `distance`, with its edge rounded off over `nose` metres.
    static ProfileGround Kerb(float distance, float height, float nose = 0.02f, float heading = 0.0f);
    // Washboard: a sine of an amplitude and a wavelength from `start` on for `length` metres.
    static ProfileGround Washboard(float start, float length, float amplitude, float wavelength,
                                   Surface surface = Surface::Gravel);
    // A crest: a ramp up at a grade to a height, then a drop back at `fall` (a grade, steeper lets a car fly).
    static ProfileGround Crest(float start, float grade, float height, float fall);

    GroundHit CastRay(Vec3 origin, Vec3 direction, float maxDistance) const override;
    GroundHit CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const override;

    float HeightAt(float x, float z) const;

private:
    GroundHit Cast(Vec3 origin, float radius, Vec3 direction, float maxDistance) const;

    std::vector<Point> mProfile;
    Vec3 mAlong; // horizontal, unit
    Surface mSurface;
};

// A circular track banked towards its centre: the ground rises with the distance from the centre.
class BankedGround final : public GroundProbe
{
public:
    // `bank`: rad; the ground is at height zero at `radius` from the centre.
    BankedGround(Vec3 centre, float radius, float bank, Surface surface = Surface::Tarmac)
        : mCentre(centre), mRadius(radius), mSlope(std::tan(bank)), mSurface(surface)
    {
    }

    GroundHit CastRay(Vec3 origin, Vec3 direction, float maxDistance) const override;
    GroundHit CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const override;

    float HeightAt(float x, float z) const;

private:
    Vec3 mCentre;
    float mRadius;
    float mSlope;
    Surface mSurface;
};

// Level ground at height zero whose surface is chosen by place: a wet half, a patch of ice-like metal, a
// gravel shoulder.
class PatchGround final : public GroundProbe
{
public:
    using SurfaceAt = Surface (*)(float x, float z);
    explicit PatchGround(SurfaceAt surfaceAt) : mSurfaceAt(surfaceAt) {}

    GroundHit CastRay(Vec3 origin, Vec3 direction, float maxDistance) const override;
    GroundHit CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const override;

private:
    SurfaceAt mSurfaceAt;
};

} // namespace air::physics::road
