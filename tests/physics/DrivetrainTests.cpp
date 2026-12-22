#include "TestFramework.h"

#include "air/physics/vehicles/Drivetrain.h"

#include <cmath>

using namespace air::physics::road;

namespace
{
constexpr float kDt = 1.0f / 600.0f;
constexpr float kRpm = 3.14159265f / 30.0f; // rad/s per rev/min

bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}

// A small turbocharged petrol engine and a seven-speed gearbox with an automatic clutch: front-driven.
DrivetrainSetup TestSetup(DriveLayout layout = DriveLayout::Front)
{
    DrivetrainSetup setup;
    setup.engine.curve[0] = {1000.0f * kRpm, 120.0f};
    setup.engine.curve[1] = {1500.0f * kRpm, 200.0f};
    setup.engine.curve[2] = {4000.0f * kRpm, 200.0f};
    setup.engine.curve[3] = {5000.0f * kRpm, 176.0f};
    setup.engine.curve[4] = {6000.0f * kRpm, 146.0f};
    setup.engine.pointCount = 5;
    setup.engine.idleSpeed = 800.0f * kRpm;
    setup.engine.limiterSpeed = 6300.0f * kRpm;
    const float ratios[] = {3.765f, 2.273f, 1.531f, 1.122f, 0.855f, 0.691f, 0.578f};
    for (int i = 0; i < 7; ++i)
    {
        setup.gearbox.ratios[i] = ratios[i];
    }
    setup.gearbox.gearCount = 7;
    setup.gearbox.finalDrive = 4.438f;
    setup.layout = layout;
    return setup;
}

// Four wheels on rollers: each carries a quarter of a car's inertia.
struct Rollers
{
    DrivenWheel wheels[4];
    explicit Rollers(float inertia = 34.0f) // 1450 kg at 0.307 m, a quarter each
    {
        for (DrivenWheel& wheel : wheels)
        {
            wheel.inertia = inertia;
        }
    }
};
} // namespace

TEST(Drivetrain_EngineIdlesRevsToTheLimiterAndFollowsItsCurve)
{
    const DrivetrainSetup setup = TestSetup();
    EXPECT(Near(setup.engine.FullTorque(2500.0f * kRpm), 200.0f, 0.01f));
    EXPECT(Near(setup.engine.FullTorque(5500.0f * kRpm), 161.0f, 0.5f));
    EXPECT(Near(setup.engine.FullTorque(500.0f * kRpm), 60.0f, 0.5f));
    EXPECT(setup.engine.FullTorque(8000.0f * kRpm) == 0.0f);

    Drivetrain drivetrain(setup);
    Rollers rollers;
    DrivetrainControls controls{.select = DriveSelect::Neutral};
    for (int i = 0; i < 3 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    EXPECT(Near(drivetrain.EngineSpeed(), setup.engine.idleSpeed, 0.02f * setup.engine.idleSpeed));
    EXPECT(rollers.wheels[0].speed == 0.0f && drivetrain.Gear() == 0);
    controls.throttle = 1.0f;
    float highest = 0.0f;
    for (int i = 0; i < 3 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
        highest = std::max(highest, drivetrain.EngineSpeed());
    }
    EXPECT(highest > setup.engine.limiterSpeed && highest < 1.03f * setup.engine.limiterSpeed);
    controls.throttle = 0.0f;
    for (int i = 0; i < 6 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    EXPECT(Near(drivetrain.EngineSpeed(), setup.engine.idleSpeed, 0.02f * setup.engine.idleSpeed));
}

TEST(Drivetrain_LaunchesThroughTheClutchAndChangesUpWithoutStalling)
{
    const DrivetrainSetup setup = TestSetup();
    Drivetrain drivetrain(setup);
    Rollers rollers;
    DrivetrainControls controls{.throttle = 1.0f};
    float lowestEngine = 1e9f, previous = 0.0f;
    bool slipped = false, backwards = false;
    int highestGear = 0;
    float lockedAt = -1.0f;
    for (int i = 0; i < 20 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
        lowestEngine = std::min(lowestEngine, drivetrain.EngineSpeed());
        slipped |= !drivetrain.ClutchLocked();
        backwards |= rollers.wheels[0].speed < previous - 1e-4f; // a dual clutch: the drive never lets go
        previous = rollers.wheels[0].speed;
        highestGear = std::max(highestGear, drivetrain.Gear());
        if (lockedAt < 0.0f && drivetrain.ClutchLocked() && drivetrain.Gear() == 1)
        {
            lockedAt = float(i) * kDt;
        }
        EXPECT(drivetrain.EngineSpeed() < 1.03f * setup.engine.limiterSpeed);
    }
    EXPECT(slipped && lockedAt > 0.2f && lockedAt < 2.5f); // a launch slips the clutch for a moment
    EXPECT(lowestEngine > 0.85f * setup.engine.idleSpeed);
    EXPECT(!backwards);
    EXPECT(highestGear >= 4);
    // Undriven wheels were not turned; both driven wheels got the same.
    EXPECT(rollers.wheels[2].speed == 0.0f && rollers.wheels[3].speed == 0.0f);
    EXPECT(Near(rollers.wheels[0].speed, rollers.wheels[1].speed, 1e-3f));
    // Locked in a gear, the engine turns at the wheels' speed times the reduction.
    EXPECT(drivetrain.ClutchLocked());
    EXPECT(Near(drivetrain.EngineSpeed(), drivetrain.Ratio(drivetrain.Gear()) * rollers.wheels[0].speed,
                0.01f * drivetrain.EngineSpeed()));

    // Lift off: the engine holds the wheels back, and the automatic comes down the gears to a creep
    // without stalling.
    controls.throttle = 0.0f;
    const float before = rollers.wheels[0].speed;
    for (int i = 0; i < 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    EXPECT(rollers.wheels[0].speed < before);
    for (DrivenWheel& wheel : rollers.wheels)
    {
        wheel.brake = 400.0f;
    }
    controls.holding = true;
    lowestEngine = 1e9f;
    for (int i = 0; i < 30 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
        lowestEngine = std::min(lowestEngine, drivetrain.EngineSpeed());
    }
    EXPECT(rollers.wheels[0].speed == 0.0f && rollers.wheels[1].speed == 0.0f);
    EXPECT(drivetrain.Gear() == 1);
    EXPECT(lowestEngine > 0.8f * setup.engine.idleSpeed);
    EXPECT(Near(drivetrain.EngineSpeed(), setup.engine.idleSpeed, 0.03f * setup.engine.idleSpeed));
}

TEST(Drivetrain_CreepsWithTheBrakeReleasedAndReverses)
{
    const DrivetrainSetup setup = TestSetup();
    Drivetrain drivetrain(setup);
    Rollers rollers;
    DrivetrainControls controls;
    for (int i = 0; i < 20 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    // At idle in first gear: walking pace.
    const float creep = rollers.wheels[0].speed * 0.307f;
    EXPECT(creep > 1.0f && creep < 2.0f);
    EXPECT(Near(drivetrain.EngineSpeed(), setup.engine.idleSpeed, 0.1f * setup.engine.idleSpeed));

    // Reverse is refused until the wheels have stopped, then drives them backwards.
    controls.select = DriveSelect::Reverse;
    drivetrain.Step(controls, rollers.wheels, kDt);
    EXPECT(drivetrain.Gear() == 0);
    for (DrivenWheel& wheel : rollers.wheels)
    {
        wheel.brake = 600.0f;
    }
    controls.holding = true;
    for (int i = 0; i < 3 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    EXPECT(drivetrain.Gear() == -1 && rollers.wheels[0].speed == 0.0f);
    for (DrivenWheel& wheel : rollers.wheels)
    {
        wheel.brake = 0.0f;
    }
    controls.holding = false;
    controls.throttle = 0.5f;
    for (int i = 0; i < 3 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    EXPECT(rollers.wheels[0].speed < -5.0f && drivetrain.Gear() == -1);
}

TEST(Drivetrain_BrakeStopsAWheelInItsTimeAndHoldsItStill)
{
    Drivetrain drivetrain(TestSetup());
    Rollers rollers(1.2f);
    DrivetrainControls controls{.select = DriveSelect::Neutral};
    for (DrivenWheel& wheel : rollers.wheels)
    {
        wheel.speed = 60.0f;
        wheel.brake = 360.0f;
    }
    rollers.wheels[1].speed = -60.0f;
    int steps = 0;
    while (rollers.wheels[0].speed != 0.0f && steps < 6000)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
        ++steps;
    }
    // 60 rad/s * 1.2 kg m^2 / 360 N m = 0.2 s.
    EXPECT(Near(float(steps) * kDt, 0.2f, 0.005f));
    EXPECT(rollers.wheels[1].speed == 0.0f);
    // A road torque below the brake's does not turn it; one above it does.
    rollers.wheels[2].torque = 300.0f;
    rollers.wheels[3].torque = -500.0f;
    for (int i = 0; i < 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    EXPECT(rollers.wheels[2].speed == 0.0f);
    EXPECT(Near(rollers.wheels[3].speed, -140.0f / 1.2f, 0.5f));
}

TEST(Drivetrain_DifferentialsSplitTorqueAndLocksHoldSpeedsTogether)
{
    // Open: a wheel with nothing to push against spins up and the other gets the same small torque.
    {
        Drivetrain drivetrain(TestSetup());
        Rollers rollers;
        rollers.wheels[1].inertia = 1.0f; // on ice
        DrivetrainControls controls{.throttle = 0.6f};
        for (int i = 0; i < 600; ++i)
        {
            drivetrain.Step(controls, rollers.wheels, kDt);
            EXPECT(Near(rollers.wheels[0].driveTorque, rollers.wheels[1].driveTorque, 1e-2f));
        }
        EXPECT(rollers.wheels[1].speed > 5.0f * rollers.wheels[0].speed);
    }
    // Locked: both turn together whatever they carry.
    {
        DrivetrainSetup setup = TestSetup();
        setup.front.type = DifferentialType::Locked;
        Drivetrain drivetrain(setup);
        Rollers rollers;
        rollers.wheels[1].inertia = 1.0f;
        DrivetrainControls controls{.throttle = 0.6f};
        for (int i = 0; i < 600; ++i)
        {
            drivetrain.Step(controls, rollers.wheels, kDt);
            EXPECT(Near(rollers.wheels[0].speed, rollers.wheels[1].speed, 1e-3f));
        }
        EXPECT(rollers.wheels[0].speed > 1.0f);
        EXPECT(rollers.wheels[0].driveTorque > 5.0f * rollers.wheels[1].driveTorque);
    }
    // Limited slip: the gripping wheel gets more than the spinning one, by the preload and the bias.
    {
        DrivetrainSetup setup = TestSetup();
        setup.front = {DifferentialType::LimitedSlip, 40.0f, 0.3f};
        Drivetrain drivetrain(setup);
        Rollers rollers;
        rollers.wheels[1].inertia = 1.0f;
        DrivetrainControls controls{.throttle = 1.0f};
        float most = 0.0f;
        for (int i = 0; i < 600; ++i)
        {
            drivetrain.Step(controls, rollers.wheels, kDt);
            most = std::max(most, rollers.wheels[0].driveTorque - rollers.wheels[1].driveTorque);
        }
        EXPECT(most > 2.0f * 40.0f);
        EXPECT(rollers.wheels[1].speed > rollers.wheels[0].speed);
    }
}

TEST(Drivetrain_RearAndAllWheelDriveSendTheTorqueWhereTheLayoutSays)
{
    {
        Drivetrain drivetrain(TestSetup(DriveLayout::Rear));
        Rollers rollers;
        DrivetrainControls controls{.throttle = 1.0f};
        for (int i = 0; i < 2 * 600; ++i)
        {
            drivetrain.Step(controls, rollers.wheels, kDt);
        }
        EXPECT(rollers.wheels[0].speed == 0.0f && rollers.wheels[1].speed == 0.0f);
        EXPECT(rollers.wheels[2].speed > 5.0f && Near(rollers.wheels[2].speed, rollers.wheels[3].speed, 1e-3f));
    }
    {
        DrivetrainSetup setup = TestSetup(DriveLayout::All);
        setup.frontShare = 0.4f;
        Drivetrain drivetrain(setup);
        Rollers rollers;
        DrivetrainControls controls{.throttle = 1.0f};
        for (int i = 0; i < 2 * 600; ++i)
        {
            drivetrain.Step(controls, rollers.wheels, kDt);
            const float front = rollers.wheels[0].driveTorque + rollers.wheels[1].driveTorque;
            const float rear = rollers.wheels[2].driveTorque + rollers.wheels[3].driveTorque;
            EXPECT(Near(front, 0.4f * (front + rear), 1e-2f * (1.0f + std::abs(front + rear))));
        }
        EXPECT(rollers.wheels[0].speed > 2.0f && rollers.wheels[2].speed > rollers.wheels[0].speed);
    }
    // A motorcycle: two wheels, the rear driven.
    {
        Drivetrain drivetrain(TestSetup(DriveLayout::RearSingle));
        DrivenWheel wheels[2];
        wheels[0].inertia = wheels[1].inertia = 20.0f;
        DrivetrainControls controls{.throttle = 1.0f};
        for (int i = 0; i < 600; ++i)
        {
            drivetrain.Step(controls, wheels, kDt);
        }
        EXPECT(wheels[0].speed == 0.0f && wheels[1].speed > 5.0f);
    }
}

TEST(Drivetrain_ManualChangesOnRequestAndRefusesToOverRev)
{
    const DrivetrainSetup setup = TestSetup();
    Drivetrain drivetrain(setup);
    Rollers rollers;
    DrivetrainControls controls{.throttle = 1.0f, .manual = true};
    for (int i = 0; i < 6 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    // Held in first: on the limiter.
    EXPECT(drivetrain.Gear() == 1);
    EXPECT(drivetrain.EngineSpeed() > 0.97f * setup.engine.limiterSpeed);
    controls.shift = 1;
    drivetrain.Step(controls, rollers.wheels, kDt);
    controls.shift = 0;
    EXPECT(drivetrain.Shifting());
    for (int i = 0; i < 300; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    EXPECT(drivetrain.Gear() == 2 && !drivetrain.Shifting());
    // Up to the limiter in second, then first is refused: it would turn the engine past it.
    for (int i = 0; i < 6 * 600; ++i)
    {
        drivetrain.Step(controls, rollers.wheels, kDt);
    }
    controls.shift = -1;
    drivetrain.Step(controls, rollers.wheels, kDt);
    controls.shift = 0;
    EXPECT(drivetrain.Gear() == 2 && !drivetrain.Shifting());
}
