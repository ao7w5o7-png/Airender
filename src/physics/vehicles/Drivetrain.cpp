#include "air/physics/vehicles/Drivetrain.h"

#include <algorithm>
#include <cmath>

namespace air::physics::road
{
namespace
{
constexpr float kIdleGain = 2.0f;        // N m per rad/s below idle: the governor
constexpr float kRevMatchGain = 0.02f;   // throttle per rad/s between engine and gearbox during a change
constexpr float kSyncTimeout = 0.6f;     // s after which the clutch closes on the new gear whatever the speeds
constexpr float kSyncSlip = 3.0f;        // rad/s across the clutch at which the new gear counts as taken
constexpr float kShiftPause = 0.4f;      // s the automatic stays in a gear it has just taken
constexpr float kStandstillSpeed = 2.0f; // wheel rad/s under which forward and reverse may be swapped

float Sign(float x)
{
    return x < 0.0f ? -1.0f : 1.0f;
}
} // namespace

float EngineSetup::FullTorque(float speed) const
{
    if (pointCount == 0 || speed <= 0.0f)
    {
        return 0.0f;
    }
    if (speed <= curve[0].speed)
    {
        return curve[0].torque * speed / curve[0].speed;
    }
    for (int i = 1; i < pointCount; ++i)
    {
        if (speed <= curve[i].speed)
        {
            const float t = (speed - curve[i - 1].speed) / (curve[i].speed - curve[i - 1].speed);
            return curve[i - 1].torque + (curve[i].torque - curve[i - 1].torque) * t;
        }
    }
    // Past the last point the torque falls away within a fifth more speed.
    const Point last = curve[pointCount - 1];
    return last.torque * std::max(0.0f, 1.0f - (speed - last.speed) / (0.2f * last.speed));
}

float EngineSetup::Friction(float speed) const
{
    return frictionTorque + frictionPerSpeed * std::max(speed, 0.0f);
}

Drivetrain::Drivetrain(const DrivetrainSetup& setup) : mSetup(setup)
{
    Reset();
}

float Drivetrain::Ratio(int gear) const
{
    const GearboxSetup& gearbox = mSetup.gearbox;
    if (gear < 0)
    {
        return -gearbox.reverseRatio * gearbox.finalDrive;
    }
    if (gear == 0 || gear > gearbox.gearCount)
    {
        return 0.0f;
    }
    return gearbox.ratios[gear - 1] * gearbox.finalDrive;
}

void Drivetrain::Reset(DriveSelect select)
{
    mEngineSpeed = mSetup.engine.idleSpeed;
    mEngineTorque = mClutchTorque = mThrottle = 0.0f;
    mGear = mNextGear = select == DriveSelect::Drive ? 1 : select == DriveSelect::Reverse ? -1 : 0;
    mShiftTime = mSyncTime = mShiftPause = 0.0f;
    mLocked = mLaunched = false;
}

void Drivetrain::ResetAtSpeed(int gear, float wheelSpeed)
{
    Reset();
    mGear = mNextGear = gear;
    mEngineSpeed = std::max(mSetup.engine.idleSpeed, Ratio(gear) * wheelSpeed);
    mLocked = mLaunched = mEngineSpeed > mSetup.engine.idleSpeed;
}

int Drivetrain::Shares(float* shares, int count) const
{
    for (int i = 0; i < count; ++i)
    {
        shares[i] = 0.0f;
    }
    if (count == 2)
    {
        shares[1] = 1.0f;
        return 1;
    }
    const float front = mSetup.layout == DriveLayout::Front ? 1.0f
                        : mSetup.layout == DriveLayout::All ? mSetup.frontShare
                                                            : 0.0f;
    shares[0] = shares[1] = 0.5f * front;
    shares[2] = shares[3] = 0.5f * (1.0f - front);
    return mSetup.layout == DriveLayout::All ? 4 : 2;
}

void Drivetrain::SelectGear(const DrivetrainControls& controls, float wheelSpeed, float dt)
{
    const GearboxSetup& gearbox = mSetup.gearbox;
    mShiftPause = std::max(0.0f, mShiftPause - dt);
    if (mShiftTime > 0.0f)
    {
        // Out of gear until the change is through; then the clutch brings the engine to the new gear's speed.
        mShiftTime = std::max(0.0f, mShiftTime - dt);
        if (mShiftTime == 0.0f)
        {
            mGear = mNextGear;
            mSyncTime = kSyncTimeout;
        }
        return;
    }
    if (mSyncTime > 0.0f)
    {
        return;
    }

    if (controls.select == DriveSelect::Neutral)
    {
        mGear = mNextGear = 0;
        return;
    }
    if (controls.select == DriveSelect::Reverse)
    {
        // Reverse goes in once the car has all but stopped; until then the clutch stays open.
        mGear = mNextGear = mGear == -1 || wheelSpeed < kStandstillSpeed ? -1 : 0;
        return;
    }
    if (mGear <= 0)
    {
        mGear = mNextGear = wheelSpeed > -kStandstillSpeed ? 1 : 0;
        return;
    }

    const auto begin = [&](int gear)
    {
        mNextGear = gear;
        mShiftTime = gearbox.shiftTime;
        if (mShiftTime <= 0.0f)
        {
            // A second clutch already holds the next gear: it takes over at once.
            mGear = gear;
            mSyncTime = kSyncTimeout;
        }
    };
    const float inputSpeed = Ratio(mGear) * wheelSpeed;
    const float lower = mGear > 1 ? Ratio(mGear - 1) * wheelSpeed : 0.0f;
    if (controls.manual)
    {
        if (controls.shift > 0 && mGear < gearbox.gearCount)
        {
            begin(mGear + 1);
        }
        else if (mGear > 1 && ((controls.shift < 0 && lower < 0.98f * mSetup.engine.limiterSpeed) ||
                               inputSpeed < 0.9f * mSetup.engine.idleSpeed))
        {
            // A change down that would not over-rev the engine, or one the engine needs so as not to stall.
            begin(mGear - 1);
        }
        return;
    }
    if (mShiftPause > 0.0f)
    {
        return;
    }
    const float throttle = std::clamp(controls.throttle, 0.0f, 1.0f);
    const float up = gearbox.upshiftSpeedClosed + (gearbox.upshiftSpeedOpen - gearbox.upshiftSpeedClosed) * throttle;
    const float down =
        gearbox.downshiftSpeedClosed + (gearbox.downshiftSpeedOpen - gearbox.downshiftSpeedClosed) * throttle;
    if (mGear < gearbox.gearCount && inputSpeed > up)
    {
        begin(mGear + 1);
    }
    else if (mGear > 1 && inputSpeed < down && lower < 0.95f * up)
    {
        begin(mGear - 1);
    }
}

void Drivetrain::Step(const DrivetrainControls& controls, std::span<DrivenWheel> wheels, float dt)
{
    const EngineSetup& engine = mSetup.engine;
    const int count = int(wheels.size());
    float shares[4] = {};
    Shares(shares, count);
    float wheelSpeed = 0.0f;
    for (int i = 0; i < count; ++i)
    {
        wheelSpeed += shares[i] * wheels[i].speed;
        wheels[i].driveTorque = 0.0f;
    }

    SelectGear(controls, wheelSpeed, dt);
    const float ratio = Ratio(mGear);
    const bool open = mShiftTime > 0.0f;
    const bool syncing = mSyncTime > 0.0f;
    const float nextInput = Ratio(mNextGear) * wheelSpeed;

    // The engine. Its torque follows the pedal with a lag. During a gear change the gearbox works the
    // engine instead, to bring it to the speed of the gear that comes (it cuts and blips by the ignition,
    // so the pedal's torque is back the moment the change is through).
    const float pedal = std::clamp(controls.throttle, 0.0f, 1.0f);
    const float lag = pedal > mThrottle ? engine.responseTime : 0.4f * engine.responseTime;
    mThrottle += (pedal - mThrottle) * (1.0f - std::exp(-dt / std::max(lag, 1e-4f)));
    const float opening = open || syncing ? std::clamp(kRevMatchGain * (nextInput - mEngineSpeed), 0.0f, 1.0f)
                                          : mThrottle * (1.0f - std::clamp(controls.cut, 0.0f, 1.0f));
    const float friction = engine.Friction(mEngineSpeed);
    float torque = mEngineSpeed > engine.limiterSpeed
                       ? -friction
                       : opening * engine.FullTorque(mEngineSpeed) - (1.0f - opening) * friction;
    // The idle governor gives what holds the idle speed, no more than half of what the engine has there.
    const float idle =
        std::min(kIdleGain * (engine.idleSpeed - mEngineSpeed), 0.5f * engine.FullTorque(engine.idleSpeed));
    torque = std::max(torque, idle);
    mEngineTorque = torque;

    // What the clutch can carry. From a standstill it takes up with the engine's speed, as a driver's foot
    // would; once it has closed it stays closed until the engine is almost down to idle.
    const ClutchSetup& clutch = mSetup.clutch;
    if (mEngineSpeed < 1.1f * engine.idleSpeed && !syncing)
    {
        mLaunched = false;
    }
    float capacity = 0.0f;
    if (open)
    {
        capacity = 0.0f;
    }
    else if (syncing)
    {
        // Changing up, the clutch carries what the engine will give in the new gear while it pulls the
        // engine's speed down: the drive goes on. Changing down, it waits, almost open, for the blip.
        capacity = mEngineSpeed > nextInput
                       ? std::clamp(mThrottle * engine.FullTorque(nextInput), 0.25f * clutch.capacity, clutch.capacity)
                       : 0.1f * clutch.capacity;
    }
    else if (ratio != 0.0f)
    {
        const float launch =
            clutch.capacity *
            std::clamp((mEngineSpeed - clutch.biteSpeed) / (clutch.lockSpeed - clutch.biteSpeed), 0.0f, 1.0f);
        capacity = mLaunched ? clutch.capacity : std::max(launch, controls.holding ? 0.0f : clutch.creepTorque);
    }

    // Every wheel's speed under the road's torque alone, with the tyre's standstill damping taken at the new
    // speed (an implicit step: that damper is stiff against a wheel's small inertia).
    float inertia[4], free[4];
    for (int i = 0; i < count; ++i)
    {
        const DrivenWheel& wheel = wheels[i];
        inertia[i] = wheel.inertia + dt * wheel.damping;
        free[i] = (wheel.inertia * wheel.speed + dt * (wheel.torque + wheel.damping * wheel.targetSpeed)) / inertia[i];
    }
    const float engineFree = mEngineSpeed + dt * torque / engine.inertia;

    // The clutch: the torque that would bring engine and gearbox to one speed within this step, held to
    // what it can carry.
    mClutchTorque = 0.0f;
    mLocked = false;
    float toWheels = 0.0f; // torque at the wheels per unit of clutch torque
    if (capacity > 0.0f)
    {
        float inputFree = 0.0f, compliance = 0.0f;
        for (int i = 0; i < count; ++i)
        {
            inputFree += shares[i] * free[i];
            compliance += shares[i] * shares[i] / inertia[i];
        }
        inputFree *= ratio;
        const auto lockTorque = [&](float gain)
        { return (engineFree - inputFree) / (dt * (1.0f / engine.inertia + ratio * gain * compliance)); };
        // The gearbox's losses take from whichever side drives.
        toWheels = ratio * mSetup.gearbox.efficiency;
        float hold = lockTorque(toWheels);
        if (hold < 0.0f)
        {
            toWheels = ratio / mSetup.gearbox.efficiency;
            hold = lockTorque(toWheels);
        }
        mClutchTorque = std::clamp(hold, -capacity, capacity);
        mLocked = std::abs(hold) <= capacity;
        if (mLocked && !syncing && mEngineSpeed > clutch.biteSpeed)
        {
            mLaunched = true;
        }
    }
    mEngineSpeed = std::max(engineFree - dt * mClutchTorque / engine.inertia, 0.0f);
    if (syncing)
    {
        mSyncTime = std::max(0.0f, mSyncTime - dt);
        if (mLocked || std::abs(mEngineSpeed - ratio * wheelSpeed) < kSyncSlip || mSyncTime == 0.0f)
        {
            mSyncTime = 0.0f;
            mLaunched = mEngineSpeed > clutch.biteSpeed;
            mShiftPause = kShiftPause;
        }
    }
    for (int i = 0; i < count; ++i)
    {
        wheels[i].driveTorque = shares[i] * toWheels * mClutchTorque;
        wheels[i].speed = free[i] + dt * wheels[i].driveTorque / inertia[i];
    }

    // Friction inside the differentials: between the two wheels of an axle, and between the axles.
    const auto couple = [&](const DifferentialSetup& differential, int a, int b, int c, int d)
    {
        if (differential.type == DifferentialType::Open)
        {
            return;
        }
        // Wheels a and b against wheels c and d (an axle's two wheels: a against c, b and d unused).
        const bool pairs = b >= 0;
        const float speedA = pairs ? 0.5f * (wheels[a].speed + wheels[b].speed) : wheels[a].speed;
        const float speedC = pairs ? 0.5f * (wheels[c].speed + wheels[d].speed) : wheels[c].speed;
        const float complianceA = pairs ? 0.25f * (1.0f / inertia[a] + 1.0f / inertia[b]) : 1.0f / inertia[a];
        const float complianceC = pairs ? 0.25f * (1.0f / inertia[c] + 1.0f / inertia[d]) : 1.0f / inertia[c];
        float through = std::abs(wheels[a].driveTorque + wheels[c].driveTorque);
        if (pairs)
        {
            through += std::abs(wheels[b].driveTorque + wheels[d].driveTorque);
        }
        const float hold = (speedA - speedC) / (dt * (complianceA + complianceC));
        const float limit = differential.type == DifferentialType::Locked
                                ? std::abs(hold)
                                : differential.preload + differential.bias * through;
        const float friction = std::clamp(hold, -limit, limit);
        const float each = pairs ? 0.5f * friction : friction;
        for (int wheel : {a, b})
        {
            if (wheel >= 0)
            {
                wheels[wheel].speed -= dt * each / inertia[wheel];
                wheels[wheel].driveTorque -= each;
            }
        }
        for (int wheel : {c, d})
        {
            if (wheel >= 0)
            {
                wheels[wheel].speed += dt * each / inertia[wheel];
                wheels[wheel].driveTorque += each;
            }
        }
    };
    if (count == 4)
    {
        if (mSetup.layout != DriveLayout::Rear)
        {
            couple(mSetup.front, 0, -1, 1, -1);
        }
        if (mSetup.layout != DriveLayout::Front)
        {
            couple(mSetup.rear, 2, -1, 3, -1);
        }
        if (mSetup.layout == DriveLayout::All)
        {
            couple(mSetup.centre, 0, 1, 2, 3);
        }
    }

    // Brakes and rolling resistance: friction that stops a wheel and then holds it.
    for (int i = 0; i < count; ++i)
    {
        const float limit = dt * wheels[i].brake / inertia[i];
        wheels[i].speed = std::abs(wheels[i].speed) <= limit ? 0.0f : wheels[i].speed - Sign(wheels[i].speed) * limit;
    }
}

} // namespace air::physics::road
