#include "air/physics/vehicles/Aircraft.h"

#include "BoatForces.h"

namespace air::physics
{
namespace
{
float SignedControl(float input)
{
    return std::clamp(input, -1.0f, 1.0f);
}

float Blend(float value)
{
    const float t = std::clamp(value, 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}

// Small angles follow a finite-wing lift slope, separated flow tends towards a flat plate.
// No lift or drag when this panel's local airspeed is zero.
struct Section
{
    float normal;
    float axial;
    float lift;
};

Section Foil(float axial, float normal, float alpha, float chordLift, float slope, float stall, float drag,
             float induced, float area, float density)
{
    const float speed = std::sqrt(axial * axial + normal * normal);
    const float separated = Blend((std::abs(alpha) - stall) / 0.18f);
    const float attached = chordLift + slope * std::clamp(alpha, -stall, stall);
    const float cl = std::lerp(attached, std::sin(2.0f * alpha), separated);
    const float cd = drag + induced * cl * cl + 1.8f * separated * std::sin(alpha) * std::sin(alpha);
    const float scale = 0.5f * density * area * speed;
    return {scale * (cl * axial - cd * normal), -scale * (cl * normal + cd * axial), cl * speed * scale};
}
} // namespace

Aircraft::Aircraft(const WaterSurface& water, AircraftSetup setup) : mWater(&water), mSetup(setup)
{
    const auto shape = MakeFloatHull(setup.pontoon);
    const float draught = DraughtForVolume(shape, 0.5f * setup.mass / kSeaWaterDensity);
    const float centre = ComputeHydrostatics(shape, draught).lcb;
    const Pose port{{setup.floatSpacing * 0.5f, -setup.keelBelowCentre, -centre}, {}};
    mFloats[0] = Hull(shape, {}, port, 0.5f * setup.mass);
    mFloats[1] = mFloats[0];
    Pose starboard = port;
    starboard.position.x *= -1;
    mFloats[1].Remount(starboard);
    for (int i = 0; i < 2; ++i)
    {
        mStates[i] = mFloats[i].MakeState();
    }
}

BodyState Aircraft::InitialState(Vec3 waterlineCentre, float heading) const
{
    return {.position = waterlineCentre + kUp * (mSetup.keelBelowCentre - mFloats[0].DesignDraught()),
            .orientation = FromHeading(heading),
            .mass = mSetup.mass,
            .inertia = mSetup.inertia};
}

void Aircraft::Step(Body& body, float dt, double time)
{
    const BodyState& b = body.State();
    const Quat q = b.orientation;
    const Vec3 air = InverseRotate(q, b.velocity - mWind);
    const Vec3 spin = InverseRotate(q, b.angularVelocity);
    const float height = b.position.y - mWater->Sample(b.position.x, b.position.z, time).height;
    const float density = kSeaLevelAirDensity * std::exp(-std::max(0.0f, height) / 10400.0f);
    const float power = mSetup.power * std::clamp(mControls.throttle, 0.0f, 1.0f) * density / kSeaLevelAirDensity;
    // Effective shaft efficiency rises towards cruise as the advance ratio increases.
    const float efficiency = 0.50f + 0.33f * Blend(air.z / 55.0f);
    const float thrust = detail::DiskThrust(efficiency * power, density, mSetup.diameter, air.z);
    const float flaps = std::clamp(mControls.flaps, 0.0f, 1.0f);
    const float rudder = SignedControl(mControls.rudder);
    AircraftTelemetry t;
    t.damaged = mTelemetry.damaged;
    t.indicatedSpeed = Length(air) * std::sqrt(density / kSeaLevelAirDensity);
    t.verticalSpeed = b.velocity.y;
    t.alpha = std::atan2(-air.y, air.z);
    t.thrust = thrust;

    Vec3 force;
    Vec3 moment;
    const auto apply = [&](Vec3 push, Vec3 arm)
    {
        force += push;
        moment += Cross(arm, push);
    };
    apply(kForward * thrust, {0, 0.08f, 1.8f});

    const float aspect = 16.0f * std::max(0.0f, height + 0.58f) / mSetup.span;
    const float ground = aspect * aspect / (1.0f + aspect * aspect);
    for (float side : {-1.0f, 1.0f})
    {
        const Vec3 arm{side * mSetup.span * 0.225f, 0.58f, 0.02f};
        const Vec3 local = air + Cross(spin, arm);
        const float alpha = std::atan2(-local.y, local.z);
        const float cl0 = 0.36f + 1.85f * flaps - side * 0.24f * SignedControl(mControls.aileron);
        const float stall = 0.31f;
        const Section wing = Foil(local.z, local.y, alpha, cl0, 5.7f, stall, 0.041f + 0.105f * flaps * flaps,
                                  ground * 0.046f, mSetup.wingArea * 0.5f, density);
        apply({0, wing.normal, wing.axial}, arm);
        t.lift += wing.lift;
        t.stallWarning |= local.z > 0 && alpha > stall - 0.052f;
        t.stalled |= local.z > 0 && alpha > stall;
    }

    // Tail pressure includes the propeller stream. Only the central part of the tail sees it.
    const float wash = std::sqrt(thrust / (density * mSetup.diameter * mSetup.diameter));
    const Vec3 tailArm{0, 0.25f, -5.55f};
    const Vec3 tail = air + Cross(spin, tailArm) + kForward * (0.62f * wash);
    const float alphaTail = std::atan2(-tail.y, tail.z) - 0.31f * std::clamp(t.alpha, -0.31f, 0.31f) - 0.02f -
                            0.28f * SignedControl(mControls.elevator) - 0.12f * SignedControl(mControls.trim) -
                            0.02f * flaps;
    const Section elevator = Foil(tail.z, tail.y, alphaTail, 0, 4.0f, 0.32f, 0.011f, 0.073f, 4.8f, density);
    apply({0, elevator.normal, elevator.axial}, tailArm);
    const Vec3 finArm{0, 1.0f, -5.2f};
    const Vec3 finFlow = air + Cross(spin, finArm) + kForward * (0.65f * wash);
    const float beta = std::atan2(-finFlow.x, finFlow.z) - 0.27f * rudder;
    const Section fin = Foil(finFlow.z, finFlow.x, beta, 0, 3.7f, 0.34f, 0.011f, 0.09f, 3.0f, density);
    apply({fin.normal, 0, fin.axial}, finArm);
    // Projected drag of fuselage, struts, pontoons and bracing.
    const Vec3 dragArea{6.0f * air.x * std::abs(air.x), 4.0f * air.y * std::abs(air.y),
                        0.36f * air.z * std::abs(air.z)};
    apply(dragArea * (-0.5f * density), {0, -0.54f, 0});

    HullLoads loads;
    // Away from the waves the aircraft needs one water height, not two hull integrations.
    // The margin includes the float length, its mounting arm and local crests.
    if (height < mSetup.pontoon.length + mSetup.keelBelowCentre)
    {
        for (int i = 0; i < 2; ++i)
        {
            const Hull& pontoon = mFloats[i];
            const Vec3 before = loads.force;
            pontoon.Evaluate(b, *mWater, time, dt, mStates[i], loads);
            const Vec3 reaction = InverseRotate(q, loads.force - before);
            t.floatLoad = std::max(t.floatLoad, Length(reaction));
            t.floatResistance -= reaction.z;
            if (mControls.waterRudder)
            {
                const Vec3 point{0, 0.15f, 0};
                const Vec3 arm = pontoon.Mount().position + point;
                const auto sea = pontoon.WaterAt(mStates[i], point);
                const float depth = sea.height - (b.position.y + Rotate(q, arm).y);
                const Vec3 v = InverseRotate(q, b.velocity - sea.velocity) + Cross(spin, arm);
                const float wet = std::clamp(depth / 0.25f, 0.0f, 1.0f);
                apply(kLeft * (-0.08f * kSeaWaterDensity * wet * std::abs(v.z) * (v.x + 0.4f * rudder * v.z)), arm);
            }
        }
        t.sprayPower = loads.sprayPower;
        t.afloat = loads.wettedArea > 0;
        t.damaged |= t.floatLoad > mSetup.strutLimit;
    }
    else
    {
        for (auto& state : mStates)
        {
            state.primed = false;
        }
    }
    loads.force += Rotate(q, force);
    loads.torque += Rotate(q, moment);
    const AddedMassReaction reaction = SolveAddedMass(b, loads.addedMass, loads.force, loads.torque);
    body.AddForce(loads.force + reaction.force);
    body.AddTorque(loads.torque + reaction.torque);
    t.load = Dot(loads.force + reaction.force, Rotate(q, kUp)) / (b.mass * -kGravity.y);
    mTelemetry = t;
}
} // namespace air::physics
