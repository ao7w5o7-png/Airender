#include "TestFramework.h"

#include "air/physics/vehicles/RoadSurface.h"
#include "air/physics/vehicles/Tyre.h"

#include <cmath>

using namespace air::physics;
using namespace air::physics::road;

namespace
{
bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}

// The largest force over a sweep of one slip, and where it was found.
struct Peak
{
    float force = 0.0f;
    float slip = 0.0f;
};
Peak LongitudinalPeak(const Tyre& tyre, float load, Surface surface = Surface::Tarmac)
{
    Peak peak;
    for (int i = 1; i <= 2000; ++i)
    {
        const float slip = float(i) * 0.0005f;
        const float force = tyre.Steady(load, slip, 0.0f, 0.0f, surface).longitudinal;
        if (force > peak.force)
        {
            peak = {force, slip};
        }
    }
    return peak;
}
Peak LateralPeak(const Tyre& tyre, float load, Surface surface = Surface::Tarmac)
{
    Peak peak;
    for (int i = 1; i <= 2000; ++i)
    {
        const float angle = float(i) * 0.0005f;
        const float force = -tyre.Steady(load, 0.0f, angle, 0.0f, surface).lateral;
        if (force > peak.force)
        {
            peak = {force, angle};
        }
    }
    return peak;
}
} // namespace

TEST(Tyre_PureSlipCurvesHaveTheSetUpsStiffnessPeakAndSlidingShare)
{
    const TyreSetup setup;
    const Tyre tyre(setup);
    const float load = setup.nominalLoad;

    // Stiffness at zero slip.
    const float small = 0.001f;
    EXPECT(Near(tyre.Steady(load, small, 0.0f).longitudinal / small, setup.slipStiffness * load, 0.02f * 88000.0f));
    const float atNominal =
        setup.corneringStiffness * load * std::sin(2.0f * std::atan(1.0f / setup.corneringStiffnessLoad));
    EXPECT(Near(-tyre.Steady(load, 0.0f, small).lateral / small, atNominal, 0.02f * atNominal));

    // Peaks: the friction coefficients, at slips a passenger tyre peaks at (8 to 15% and 6 to 11 degrees).
    const Peak longitudinal = LongitudinalPeak(tyre, load);
    EXPECT(Near(longitudinal.force / load, setup.peakFrictionLong, 0.005f));
    EXPECT(longitudinal.slip > 0.08f && longitudinal.slip < 0.16f);
    EXPECT(Near(tyre.PeakSlipLong(load) / (1.0f - tyre.PeakSlipLong(load)), longitudinal.slip, 0.003f));
    const Peak lateral = LateralPeak(tyre, load);
    EXPECT(Near(lateral.force / load, setup.peakFrictionLat, 0.005f));
    EXPECT(lateral.slip > 0.10f && lateral.slip < 0.20f);

    // A locked wheel and a wheel that slides sideways keep the sliding share.
    EXPECT(Near(-tyre.Steady(load, -1.0f, 0.0f).longitudinal / longitudinal.force, setup.slidingFrictionLong, 0.01f));
    EXPECT(Near(-tyre.Steady(load, 0.0f, 1.5700f).lateral / lateral.force, setup.slidingFrictionLat, 0.01f));

    // Braking mirrors driving at small slip.
    EXPECT(Near(tyre.Steady(load, -0.01f, 0.0f).longitudinal, -tyre.Steady(load, 0.01f, 0.0f).longitudinal, 30.0f));
}

TEST(Tyre_FrictionFallsWithLoadAndCorneringStiffnessSaturates)
{
    const TyreSetup setup;
    const Tyre tyre(setup);
    const float light = LateralPeak(tyre, 0.5f * setup.nominalLoad).force / (0.5f * setup.nominalLoad);
    const float nominal = LateralPeak(tyre, setup.nominalLoad).force / setup.nominalLoad;
    const float heavy = LateralPeak(tyre, 2.0f * setup.nominalLoad).force / (2.0f * setup.nominalLoad);
    EXPECT(Near(light, setup.peakFrictionLat * (1.0f + 0.5f * setup.loadSensitivityLat), 0.005f));
    EXPECT(Near(heavy, setup.peakFrictionLat * (1.0f - setup.loadSensitivityLat), 0.005f));
    EXPECT(light > nominal && nominal > heavy);
    // Two tyres at uneven loads hold less than two at the mean: what makes load transfer cost grip.
    const float even = 2.0f * LateralPeak(tyre, setup.nominalLoad).force;
    const float uneven =
        LateralPeak(tyre, 0.4f * setup.nominalLoad).force + LateralPeak(tyre, 1.6f * setup.nominalLoad).force;
    EXPECT(uneven < 0.97f * even);
    // Cornering stiffness per load falls as the load grows.
    const float small = 0.001f;
    const float atLight = -tyre.Steady(2000.0f, 0.0f, small).lateral / small / 2000.0f;
    const float atHeavy = -tyre.Steady(8000.0f, 0.0f, small).lateral / small / 8000.0f;
    EXPECT(atLight > 1.4f * atHeavy);
}

TEST(Tyre_CombinedSlipStaysInsideTheFrictionEllipseAndSlidingOpposesTheVelocity)
{
    const TyreSetup setup;
    const Tyre tyre(setup);
    const float load = 4500.0f;
    float worst = 0.0f;
    for (int i = -20; i <= 20; ++i)
    {
        for (int j = -20; j <= 20; ++j)
        {
            const float slipRatio = std::max(-1.0f, float(i) * 0.06f);
            const float slipAngle = float(j) * 0.04f;
            const TyreForces f = tyre.Steady(load, slipRatio, slipAngle);
            const float used = std::hypot(f.longitudinal / f.peakLong, f.lateral / f.peakLat);
            worst = std::max(worst, used);
            EXPECT(std::isfinite(f.longitudinal) && std::isfinite(f.lateral));
            // The force never helps the slip along.
            EXPECT(f.longitudinal * slipRatio >= -1e-3f && f.lateral * slipAngle <= 1e-3f);
        }
    }
    EXPECT(worst <= 1.0005f && worst > 0.99f);

    // Braking takes cornering force away and the other way round.
    const float cornering = -tyre.Steady(load, 0.0f, 0.08f).lateral;
    const float corneringWhileBraking = -tyre.Steady(load, -0.10f, 0.08f).lateral;
    EXPECT(corneringWhileBraking < 0.75f * cornering && corneringWhileBraking > 0.2f * cornering);

    // A locked wheel that slides at 30 degrees to its heading: the force is straight against the motion.
    const float angle = 30.0f * 3.14159265f / 180.0f;
    const TyreForces sliding = tyre.Steady(load, -1.0f, angle);
    EXPECT(sliding.longitudinal < 0.0f && sliding.lateral < 0.0f);
    EXPECT(Near(std::atan2(-sliding.lateral, -sliding.longitudinal), angle, 0.01f));
}

TEST(Tyre_CamberPushesTowardsTheLeanOnlyWhileRolling)
{
    const TyreSetup setup;
    const Tyre tyre(setup);
    const float load = setup.nominalLoad;
    const float camber = 0.05f;
    EXPECT(Near(tyre.Steady(load, 0.0f, 0.0f, camber).lateral, setup.camberStiffness * load * camber, 5.0f));

    // Standing still, a leaning wheel pushes nowhere; rolling, the thrust builds up over a relaxation length.
    TyreState state;
    TyreMotion motion{.load = load, .camber = camber};
    TyreForces forces;
    for (int i = 0; i < 600; ++i)
    {
        forces = tyre.Step(state, motion, 1.0f / 600.0f);
    }
    EXPECT(std::abs(forces.lateral) < 1e-3f);
    motion.forwardSpeed = motion.rollingSpeed = 10.0f;
    const int steps = int(std::lround(tyre.RelaxationLat(load) / 10.0f * 600.0f));
    for (int i = 0; i < steps; ++i)
    {
        forces = tyre.Step(state, motion, 1.0f / 600.0f);
    }
    const float full = setup.camberStiffness * load * camber;
    EXPECT(forces.lateral > 0.55f * full && forces.lateral < 0.72f * full);
}

TEST(Tyre_ForceFollowsASlipAngleOverItsRelaxationLength)
{
    const TyreSetup setup;
    const Tyre tyre(setup);
    const float load = setup.nominalLoad;
    const float relaxation = tyre.RelaxationLat(load);
    // Published lateral relaxation lengths of passenger tyres are 0.3 to 0.7 m at their rated loads.
    EXPECT(relaxation > 0.3f && relaxation < 0.7f);
    EXPECT(tyre.RelaxationLong(load) > 0.1f && tyre.RelaxationLong(load) < 0.4f);
    for (float speed : {5.0f, 20.0f, 60.0f})
    {
        const float angle = 0.01f;
        const float dt = 1.0f / 600.0f;
        TyreState state;
        const TyreMotion motion{
            .load = load, .forwardSpeed = speed, .lateralSpeed = speed * std::tan(angle), .rollingSpeed = speed};
        const float steady = tyre.Steady(load, 0.0f, angle).lateral;
        float travelled = 0.0f;
        TyreForces forces;
        while (travelled < relaxation)
        {
            forces = tyre.Step(state, motion, dt);
            travelled += speed * dt;
        }
        // 63% after one relaxation length, whatever the speed (the implicit step lags a little at 60 m/s).
        EXPECT(forces.lateral / steady > 0.55f && forces.lateral / steady < 0.70f);
        for (int i = 0; i < 6000; ++i)
        {
            forces = tyre.Step(state, motion, dt);
        }
        EXPECT(Near(forces.lateral, steady, 0.002f * std::abs(steady)));
    }
}

// A mass that rests on one locked tyre and is pushed along the ground: the tyre as a parked car feels it.
namespace
{
struct Sled
{
    float position = 0.0f;
    float velocity = 0.0f;
};
void PushSled(const Tyre& tyre, TyreState& state, Sled& sled, float mass, float push, bool sideways, int steps,
              float dt)
{
    for (int i = 0; i < steps; ++i)
    {
        TyreMotion motion{.load = mass * 9.80665f};
        (sideways ? motion.lateralSpeed : motion.forwardSpeed) = sled.velocity;
        TyreForces forces = tyre.Step(state, motion, dt);
        Tyre::Finish(forces, motion.forwardSpeed, 0.0f);
        sled.velocity += (push + (sideways ? forces.lateral : forces.longitudinal)) / mass * dt;
        sled.position += sled.velocity * dt;
    }
}
} // namespace

TEST(Tyre_ALockedWheelHoldsLikeASpringAndDoesNotCreep)
{
    const TyreSetup setup;
    const Tyre tyre(setup);
    const float mass = 380.0f;
    const float dt = 1.0f / 600.0f;
    for (bool sideways : {false, true})
    {
        // A push of 0.3 g, as a steep slope gives: the carcass gives way by force over stiffness and holds.
        TyreState state;
        Sled sled;
        const float push = 0.3f * mass * 9.80665f;
        PushSled(tyre, state, sled, mass, push, sideways, 2 * 600, dt);
        const float stiffness = sideways ? setup.lateralStiffness : setup.longitudinalStiffness;
        EXPECT(std::abs(sled.velocity) < 1e-5f);
        EXPECT(sled.position > 0.8f * push / stiffness && sled.position < 1.6f * push / stiffness);
        const float held = sled.position;
        PushSled(tyre, state, sled, mass, push, sideways, 60 * 600, dt);
        EXPECT(std::abs(sled.position - held) < 1e-5f); // a minute later it has not moved
        EXPECT(std::abs(sled.velocity) < 1e-6f);
        // The push taken away, it springs back to where it stood.
        PushSled(tyre, state, sled, mass, 0.0f, sideways, 2 * 600, dt);
        EXPECT(std::abs(sled.position) < 2e-4f && std::abs(sled.velocity) < 1e-5f);

        // More than the tyre can hold: it slides, and at the sliding friction once it is fast.
        const float hard = 1.5f * mass * 9.80665f;
        PushSled(tyre, state, sled, mass, hard, sideways, 600, dt);
        const float before = sled.velocity;
        PushSled(tyre, state, sled, mass, hard, sideways, 600, dt);
        const float friction = 1.5f - (sled.velocity - before) / 9.80665f;
        const float peak = sideways ? setup.peakFrictionLat : setup.peakFrictionLong;
        const float sliding = sideways ? setup.slidingFrictionLat : setup.slidingFrictionLong;
        EXPECT(sled.velocity > 3.0f);
        EXPECT(friction > 0.97f * peak * sliding && friction < 1.08f * peak * sliding);

        // Left alone it stops and stays: no wound-up carcass pushes it back by more than its own give.
        PushSled(tyre, state, sled, mass, 0.0f, sideways, 4 * 600, dt);
        const float stopped = sled.position;
        EXPECT(std::abs(sled.velocity) < 1e-5f);
        PushSled(tyre, state, sled, mass, 0.0f, sideways, 10 * 600, dt);
        EXPECT(std::abs(sled.position - stopped) < 1e-5f);
    }
}

TEST(Tyre_SurfacesScaleGripAndLooseGroundKeepsRisingWithSlip)
{
    const TyreSetup setup;
    const Tyre tyre(setup);
    const float load = setup.nominalLoad;
    const float dry = LongitudinalPeak(tyre, load).force;
    for (size_t i = 0; i < size_t(Surface::Count); ++i)
    {
        const Surface surface = Surface(i);
        const Peak peak = LongitudinalPeak(tyre, load, surface);
        EXPECT(Near(peak.force / dry, PropertiesOf(surface).grip, 0.012f));
        EXPECT(tyre.RollingResistance(load, 10.0f, surface) > 0.0f);
    }
    // Wet tarmac peaks at a smaller slip than dry (same stiffness, less friction); gravel far later.
    EXPECT(LongitudinalPeak(tyre, load, Surface::WetTarmac).slip < LongitudinalPeak(tyre, load).slip);
    EXPECT(LongitudinalPeak(tyre, load, Surface::Gravel).slip > 0.3f);
    // A locked wheel on gravel holds more than a wheel kept at the slip that is best on tarmac: why cars
    // without anti-lock brakes stop shorter there.
    const float locked = -tyre.Steady(load, -1.0f, 0.0f, 0.0f, Surface::Gravel).longitudinal;
    const float controlled = -tyre.Steady(load, -0.12f, 0.0f, 0.0f, Surface::Gravel).longitudinal;
    EXPECT(locked > 1.05f * controlled);
    // On tarmac it is the other way round.
    EXPECT(-tyre.Steady(load, -1.0f, 0.0f).longitudinal < 0.85f * -tyre.Steady(load, -0.12f, 0.0f).longitudinal);
}

TEST(Tyre_RoughnessHasTheTablesHeightAndIsTheSameWhereverItIsAsked)
{
    for (Surface surface : {Surface::Tarmac, Surface::Gravel, Surface::Grass, Surface::Wood})
    {
        double sum = 0.0, squares = 0.0;
        int count = 0;
        for (int i = 0; i < 400; ++i)
        {
            for (int j = 0; j < 400; ++j)
            {
                const float h = RoughnessAt(surface, float(i) * 0.173f - 30.0f, float(j) * 0.211f + 12.0f);
                sum += h;
                squares += double(h) * h;
                ++count;
            }
        }
        const float mean = float(sum / count);
        const float rms = float(std::sqrt(squares / count));
        const float expected = PropertiesOf(surface).roughness;
        EXPECT(std::abs(mean) < 0.15f * expected);
        EXPECT(rms > 0.85f * expected && rms < 1.15f * expected);
        EXPECT(RoughnessAt(surface, 3.25f, -7.5f) == RoughnessAt(surface, 3.25f, -7.5f));
    }
}

TEST(Tyre_VerticalForceAndAirborneTyre)
{
    const TyreSetup setup;
    const Tyre tyre(setup);
    EXPECT(tyre.Load(-0.01f, 0.0f) == 0.0f);
    EXPECT(Near(tyre.Load(0.02f, 0.0f), setup.verticalStiffness * 0.02f, 1.0f));
    EXPECT(tyre.Load(0.001f, -10.0f) == 0.0f); // the ground never pulls
    TyreState state{0.05f, 0.05f};
    const TyreForces forces = tyre.Step(state, {.load = 0.0f, .forwardSpeed = 20.0f, .rollingSpeed = 5.0f}, 0.001f);
    EXPECT(forces.longitudinal == 0.0f && forces.lateral == 0.0f && state.slipLong == 0.0f && state.slipLat == 0.0f);
}
