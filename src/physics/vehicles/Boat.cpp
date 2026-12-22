#include "air/physics/vehicles/Boat.h"

#include "BoatForces.h"

#include <utility>

namespace air::physics
{
BoatSetup SetupFor(BoatKind kind)
{
    switch (kind)
    {
    case BoatKind::Ferry:
        return {.shape = MakeDisplacementHull({}),
                .mass = 60000,
                .kg = 1.78f,
                .shaftPower = 275000,
                .engines = 2,
                .diameter = 0.95f,
                .ratedRpm = 2100,
                .screw = {1.35f, 0.08f, 2.8f},
                .efficiency = 0.62f,
                .helmAngle = 0.6f,
                .rudderArea = 0.92f,
                .driveDragArea = 0.025f,
                .skegArea = 0.35f,
                .windArea = {90, 0, 27},
                .windArm = {0, 1.7f, -1.2f},
                .slamLimit = 220000};
    case BoatKind::Tender:
        return {.shape = MakePlaningHull({.length = 4.5f,
                                          .chineBeam = 1.58f,
                                          .sheerBeam = 1.95f,
                                          .depth = .68f,
                                          .bowDepth = 1,
                                          .stemHeight = .5f,
                                          .chineRise = .3f}),
                .mass = 570,
                .kg = 0.45f,
                .shaftPower = 40000,
                .engines = 1,
                .diameter = 0.31f,
                .ratedRpm = 5600,
                .screw = {0, -.14f, -.22f},
                .efficiency = .58f,
                .helmAngle = .48f,
                .rudderArea = 0,
                .driveDragArea = .003f,
                .skegArea = .026f,
                .windArea = {2.6f, 0, 1.05f},
                .windArm = {0, .36f, -.2f},
                .slamLimit = 95000};
    default:
        return {.shape = MakePlaningHull({}),
                .mass = 7000,
                .kg = 1.0f,
                .shaftPower = 220000,
                .engines = 2,
                .diameter = .49f,
                .ratedRpm = 3500,
                .screw = {.74f, -.28f, -.22f},
                .efficiency = .61f,
                .helmAngle = .43f,
                .rudderArea = 0,
                .driveDragArea = .034f,
                .skegArea = .078f,
                .windArea = {20, 0, 7},
                .windArm = {0, 1.1f, -.45f},
                .slamLimit = 160000};
    }
}

Boat::Boat(BoatKind kind, const WaterSurface& water) : Boat(SetupFor(kind), water) {}

Boat::Boat(BoatSetup setup, const WaterSurface& water) : mWater(&water), mSetup(std::move(setup))
{
    const float draught = DraughtForVolume(mSetup.shape, mSetup.mass / kSeaWaterDensity);
    const float centre = ComputeHydrostatics(mSetup.shape, draught).lcb;
    mHull = Hull(mSetup.shape, {}, Pose{{0, -mSetup.kg, -centre}, {}}, mSetup.mass);
    mState = mHull.MakeState();
}

Vec3 Boat::ModelOffset() const
{
    return mHull.Mount().position + Vec3{0, mHull.DesignDraught(), mSetup.shape.Length() * 0.5f};
}

std::vector<Vec3> Boat::CollisionPoints() const
{
    auto points = HullOutline(mSetup.shape);
    for (Vec3& point : points)
    {
        point += mHull.Mount().position;
    }
    return points;
}

BodyState Boat::InitialState(Vec3 waterlineCentre, float heading) const
{
    const Quat orientation = FromHeading(heading);
    const float lengthRadius = 0.26f * mSetup.shape.Length();
    const float rollRadius = 0.75f * mSetup.shape.MaxHalfBreadth();
    const Vec3 inertia{lengthRadius * lengthRadius, lengthRadius * lengthRadius, rollRadius * rollRadius};
    return {.position = waterlineCentre - Rotate(orientation, ModelOffset()),
            .orientation = orientation,
            .mass = mSetup.mass,
            .inertia = mSetup.mass * inertia};
}

void Boat::Step(Body& body, float dt, double time)
{
    const BodyState& b = body.State();
    mLoads.Clear();
    mHull.Evaluate(b, *mWater, time, dt, mState, mLoads);
    HullLoads all = mLoads;
    const Quat q = b.orientation;
    const Vec3 forward = Rotate(q, kForward);
    const Vec3 left = Rotate(q, kLeft);
    const Vec3 up = Rotate(q, kUp);
    const auto apply = [&](Vec3 force, Vec3 arm)
    {
        all.force += force;
        all.torque += Cross(arm, force);
    };

    const Vec3 offset = mHull.Mount().position;
    const auto& spec = mSetup;
    const float throttle = std::clamp(mControls.throttle, -1.0f, 1.0f);
    const float helm = std::clamp(mControls.helm, -1.0f, 1.0f) * spec.helmAngle;
    const bool reverse = throttle < 0.0f;
    const float power = std::abs(throttle) * spec.shaftPower * spec.efficiency * (reverse ? 0.47f : 1.0f);
    const float angle = spec.rudderArea > 0 ? 0.0f : helm;
    const Vec3 axis = forward * std::cos(angle) - left * std::sin(angle);
    mTelemetry.thrust = 0;
    mTelemetry.rpm = spec.ratedRpm * std::cbrt(std::abs(throttle));
    for (unsigned i = 0; i < spec.engines; ++i)
    {
        const float hand = i == 0 ? 1.0f : -1.0f;
        const Vec3 screw{spec.screw.x * hand, spec.screw.y, spec.screw.z};
        const Vec3 arm = Rotate(q, offset + screw);
        const WaterSample water = mHull.WaterAt(mState, screw);
        const Vec3 velocity = b.velocity + Cross(b.angularVelocity, arm) - water.velocity;
        const float depth = water.height - (b.position.y + arm.y);
        const float immersed = std::clamp(depth / spec.diameter + 0.5f, 0.0f, 1.0f);
        const float advance = Dot(velocity, axis) * (reverse ? -1.0f : 1.0f);
        const float thrust =
            detail::DiskThrust(power, kSeaWaterDensity, spec.diameter, advance) * immersed * (reverse ? -1.0f : 1.0f);
        mTelemetry.thrust += thrust;
        // The two counter-rotating drives cancel their prop walk when equally immersed.
        const float walk = hand * thrust * (reverse ? 0.085f : 0.025f) / (1.0f + std::abs(advance));
        const float axial = Dot(velocity, forward);
        const float wash = std::sqrt(std::max(0.0f, thrust) / (kSeaWaterDensity * spec.diameter * spec.diameter));
        const float slip = Dot(velocity, left);
        const float side = -0.5f * kSeaWaterDensity * immersed *
                           (spec.skegArea * slip * std::abs(axial) +
                            spec.rudderArea * std::abs(axial + wash) *
                                std::clamp(slip + (axial + wash) * std::sin(helm), -10.0f, 10.0f)) *
                           2.2f;
        const float resistance = 0.5f * kSeaWaterDensity * spec.driveDragArea * immersed * axial * std::abs(axial);
        apply(axis * thrust + left * (walk + side) - forward * resistance, arm);
    }

    const Vec3 windArm = Rotate(q, spec.windArm);
    const Vec3 air = InverseRotate(q, mWind - b.velocity - Cross(b.angularVelocity, windArm));
    const Vec3 drag{spec.windArea.x * air.x * std::abs(air.x), 0, spec.windArea.z * air.z * std::abs(air.z)};
    apply(Rotate(q, drag) * (0.5f * kSeaLevelAirDensity), windArm);
    detail::Apply(body, all);

    mTelemetry.speed = Dot(b.velocity - mHull.WaterAt(mState, -offset).velocity, forward);
    mTelemetry.trim = std::asin(std::clamp(forward.y, -1.0f, 1.0f));
    mTelemetry.heel = std::atan2(left.y, up.y);
    mTelemetry.slam = mLoads.slam;
    mTelemetry.sprayPower = mLoads.sprayPower;
    mTelemetry.loadRatio = mLoads.slamPressure / spec.slamLimit;
    mTelemetry.damaged |= mTelemetry.loadRatio > 1.0f;
}
} // namespace air::physics
