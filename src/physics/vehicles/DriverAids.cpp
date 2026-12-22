#include "air/physics/vehicles/DriverAids.h"

#include "air/physics/vehicles/RoadSurface.h"

#include <algorithm>
#include <cmath>

namespace air::physics::road
{
namespace
{
constexpr float kStillSpeed = 0.5f;         // m/s: at rest, for the pedals' choice of direction
constexpr float kPedalDown = 0.1f;          // a pedal counts as pressed
constexpr float kHoldSpeed = 1.5f;          // m/s below which auto hold brakes fully, fading out to ...
constexpr float kHoldRelease = 2.5f;        // m/s
constexpr float kHoldPedal = 0.2f;          // the pedal travel auto hold applies
constexpr float kAntiLockSpeed = 0.25f;     // m/s below which a wheel may lock: the car has all but stopped
constexpr float kSteerSlowSpeed = 2.0f;     // m/s up to which the input is the wheels' angle ...
constexpr float kSteerFastSpeed = 8.0f;     // ... and from which it is the front tyres' slip angle
constexpr float kStabilitySpeed = 5.0f;     // m/s from which the stability control works
constexpr float kStabilityGrip = 0.90f;     // share of the tyres' grip a steering angle may ask the yaw rate for
constexpr float kOversteerGain = 9000.0f;   // N m of yaw moment per rad/s the car turns too much
constexpr float kUndersteerGain = 4000.0f;  // per rad/s it turns too little
constexpr float kSideSlipGain = 40000.0f;   // per rad the rear tyres slide past their peak
constexpr float kStabilityTorque = 2500.0f; // N m at one wheel at most
constexpr float kTractionGain = 0.5f;       // of the engine cut per m/s of excess slip ...
constexpr float kTractionRate = 4.0f;       // ... and per m/s every second
constexpr float kSpinGain = 400.0f;         // N m of brake per m/s a driven wheel runs faster than its partner
constexpr float kSpinTorque = 800.0f;       // N m at most
constexpr float kSpinSpeed = 20.0f;         // m/s up to which a spinning wheel is braked

float Smoothstep(float a, float b, float x)
{
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float Towards(float value, float target, float step)
{
    return value < target ? std::min(value + step, target) : std::max(value - step, target);
}
} // namespace

CarAids::CarAids(const Car& car, const AidSetup& setup)
    : mCar(&car), mSetup(setup), mTyres{Tyre(car.Setup().front.tyre), Tyre(car.Setup().rear.tyre)}
{
    // What the stability control expects of the car is the car's own linear response: the cornering
    // stiffness of both axles at rest, the front one softened by the steering that gives way.
    const CarSetup& c = car.Setup();
    const float weight = c.mass * Length(kGravity);
    const float frontLoad = 0.5f * weight * c.frontWeight, rearLoad = 0.5f * weight * (1.0f - c.frontWeight);
    float front = 2.0f * mTyres[0].RelaxationLat(frontLoad) * c.front.tyre.lateralStiffness;
    const float rear = 2.0f * mTyres[1].RelaxationLat(rearLoad) * c.rear.tyre.lateralStiffness;
    const float trail =
        c.front.tyre.pneumaticTrail * std::sqrt(frontLoad / c.front.tyre.nominalLoad) + c.steering.casterTrail;
    front /= 1.0f + front * trail / c.steering.stiffness;
    mUndersteer = c.mass * (c.frontWeight / front - (1.0f - c.frontWeight) / rear);
    mFrontArm = c.wheelbase * (1.0f - c.frontWeight);
    mRearArm = c.wheelbase * c.frontWeight;
}

void CarAids::Reset()
{
    mActivity = {};
    mGo = mStop = mPressure = mWound = mSteer = mTravel = mTractionCut = 0.0f;
    mReverse = mGoWasDown = mStopWasDown = false;
    mShift = 0;
}

void CarAids::Control(const CarTelemetry& telemetry, float dt, CarControls& controls)
{
    const CarSetup& car = mCar->Setup();
    const float speed = telemetry.speed;
    mActivity = {};

    // --- The pedals -------------------------------------------------------------------------------
    float go = std::clamp(mInput.throttle, 0.0f, 1.0f);
    float stop = std::clamp(mInput.brake, 0.0f, 1.0f);
    DriveSelect select = mInput.select;
    if (switches.pedalsChooseDirection)
    {
        const bool still = std::abs(speed) < kStillSpeed;
        const bool goDown = go > kPedalDown, stopDown = stop > kPedalDown;
        if (still && !mReverse && stopDown && !mStopWasDown && !goDown)
        {
            mReverse = true;
        }
        else if (still && mReverse && goDown && !mGoWasDown && !stopDown)
        {
            mReverse = false;
        }
        mGoWasDown = goDown;
        mStopWasDown = stopDown;
        if (mReverse)
        {
            std::swap(go, stop);
        }
        select = mReverse ? DriveSelect::Reverse : DriveSelect::Drive;
    }
    else
    {
        mReverse = select == DriveSelect::Reverse;
    }
    mActivity.reverse = mReverse;
    if (mInput.digital)
    {
        mGo = go > mGo ? std::min(go, mGo + dt / mSetup.keyPedalTime) : std::max(go, mGo - dt / mSetup.keyPedalRelease);
        mStop = stop > mStop ? std::min(stop, mStop + dt / mSetup.keyPedalTime)
                             : std::max(stop, mStop - dt / mSetup.keyPedalRelease);
    }
    else
    {
        mGo = go;
        mStop = stop;
    }

    // --- The steering -----------------------------------------------------------------------------
    const float lock = car.steering.maxAngle;
    const float ask = -std::clamp(mInput.steer, -1.0f, 1.0f); // positive left from here on
    float command = ask;
    if (mInput.digital)
    {
        // A hand on the wheel: on at a pace that slows with speed, back faster, and back first when the
        // other key is pressed.
        const float rise = mSetup.keyRiseTime + (mSetup.keyRiseTimeFast - mSetup.keyRiseTime) *
                                                    std::clamp(std::abs(speed) / 40.0f, 0.0f, 1.0f);
        if (ask == 0.0f)
        {
            if (switches.selfCentring)
            {
                mWound = Towards(mWound, 0.0f, dt / mSetup.keyReturnTime);
            }
        }
        else if (mWound * ask < 0.0f)
        {
            mWound = Towards(mWound, 0.0f, dt / mSetup.keyReturnTime);
        }
        else
        {
            mWound = Towards(mWound, ask, dt / rise);
        }
        command = mWound;
    }
    else
    {
        mWound = ask;
    }
    mActivity.steerCommand = command;

    float target = command * lock;
    if (switches.speedSensitiveSteering)
    {
        // Where the front axle travels against the body: steering there asks nothing of the front tyres.
        // The steering follows it slowly, so that what the car does quickly still meets wheels that hold
        // their angle, and the input adds a share of the slip angle at which the front tyres grip best.
        const float fast = Smoothstep(kSteerSlowSpeed, kSteerFastSpeed, speed);
        const float travel =
            speed > 1.0f ? std::atan2(telemetry.sideSpeed + mFrontArm * telemetry.yawRate, speed) : 0.0f;
        mTravel += (travel - mTravel) * (1.0f - std::exp(-dt / mSetup.steerFollowTime));
        const WheelTelemetry& left = telemetry.wheels[0];
        const WheelTelemetry& right = telemetry.wheels[1];
        const WheelTelemetry& outer = left.load > right.load ? left : right;
        const float peak = std::atan(mTyres[0].PeakSlipLat(std::max(outer.load, 500.0f), outer.surface));
        target = fast * mTravel + command * (fast * mSetup.steerSlipShare * peak + (1.0f - fast) * lock);
    }
    else
    {
        mTravel = 0.0f;
    }
    target = std::clamp(target, -lock, lock);
    mSteer = Towards(mSteer, target, mSetup.handSpeed * dt);

    // --- The brakes -------------------------------------------------------------------------------
    mPressure += (mStop - mPressure) * (1.0f - std::exp(-dt / mSetup.boosterTime));
    float pedal = mPressure;
    if (switches.autoHold && mGo < 0.02f)
    {
        const float hold = kHoldPedal * (1.0f - Smoothstep(kHoldSpeed, kHoldRelease, std::abs(speed)));
        mActivity.holding = hold > pedal;
        pedal = std::max(pedal, hold);
    }
    float brake[kCarWheels];
    for (int i = 0; i < kCarWheels; ++i)
    {
        brake[i] = car.BrakeTorque(i, pedal);
    }
    float cut = 0.0f;
    const float direction = mReverse ? -1.0f : 1.0f;

    // --- Traction control -------------------------------------------------------------------------
    const DriveLayout layout = car.drivetrain.layout;
    const bool drivenFront = layout != DriveLayout::Rear, drivenRear = layout != DriveLayout::Front;
    if (switches.tractionControl)
    {
        float excess = -1e9f;
        for (int i = 0; i < kCarWheels; ++i)
        {
            if (!(i < 2 ? drivenFront : drivenRear))
            {
                continue;
            }
            const WheelTelemetry& wheel = telemetry.wheels[i];
            const TyreSetup& tyre = (i < 2 ? car.front : car.rear).tyre;
            const float slipSpeed = direction * (wheel.spin * tyre.rollingRadius - wheel.groundSpeed);
            const float peak = wheel.contact ? mTyres[i / 2].PeakSlipLong(wheel.load, wheel.surface) : 0.1f;
            const float allowed =
                std::min(mSetup.tractionSlipShare * peak, mSetup.antiLockMaxSlip) * std::abs(wheel.groundSpeed) +
                mSetup.tractionSlipSpeed;
            excess = std::max(excess, slipSpeed - allowed);
            // A wheel that spins away from its partner on an open differential is braked: the torque it
            // takes reaches the other one.
            const WheelTelemetry& partner = telemetry.wheels[i ^ 1];
            const float faster = direction * (wheel.spin - partner.spin) * tyre.rollingRadius;
            if (slipSpeed > allowed && faster > 1.0f && std::abs(speed) < kSpinSpeed && mGo > 0.05f)
            {
                brake[i] += std::min(kSpinGain * (faster - 1.0f), kSpinTorque);
                mActivity.tractionControl = true;
            }
        }
        mTractionCut = std::clamp(mTractionCut + kTractionRate * excess * dt, 0.0f, 1.0f);
        if (mGo < 0.02f)
        {
            mTractionCut = 0.0f;
        }
        cut = std::clamp(mTractionCut + kTractionGain * std::max(excess, 0.0f), 0.0f, 1.0f);
        mActivity.tractionControl |= cut > 0.02f;
    }
    else
    {
        mTractionCut = 0.0f;
    }

    // --- Stability control ------------------------------------------------------------------------
    if (switches.stabilityControl && speed > kStabilitySpeed && mInput.handbrake < 0.1f && !telemetry.airborne)
    {
        float grip = 0.0f;
        int touching = 0;
        for (const WheelTelemetry& wheel : telemetry.wheels)
        {
            if (wheel.contact)
            {
                grip += PropertiesOf(wheel.surface).grip;
                ++touching;
            }
        }
        grip = touching > 0 ? grip / float(touching) : 1.0f;
        // The yaw rate the steering asks for, as the car answers while its tyres grip, and no more than
        // they can turn it at.
        const float most = kStabilityGrip * grip * Length(kGravity) / speed;
        const float wanted = std::clamp(speed * mSteer / (car.wheelbase + mUndersteer * speed * speed), -most, most);
        mActivity.wantedYawRate = wanted;
        const float error = telemetry.yawRate - wanted;
        const float band = mSetup.stabilityBand + 0.08f * std::abs(wanted);
        float moment = 0.0f; // about the up axis, positive turns the car left
        bool tail = false;   // the rear has let go: a front wheel is braked, else a rear one
        if (std::abs(error) > band)
        {
            const float excess = error - std::copysign(band, error);
            tail = excess * telemetry.yawRate > 0.0f;
            moment = -(tail ? kOversteerGain : kUndersteerGain) * excess;
        }
        // The rear axle's slip angle past the peak of its tyres: the tail is coming round.
        const WheelTelemetry& rearLeft = telemetry.wheels[2];
        const WheelTelemetry& rearRight = telemetry.wheels[3];
        const WheelTelemetry& outer = rearLeft.load > rearRight.load ? rearLeft : rearRight;
        const float peak = std::atan(mTyres[1].PeakSlipLat(std::max(outer.load, 500.0f), outer.surface));
        const float slip = std::atan2(telemetry.sideSpeed - mRearArm * telemetry.yawRate, speed);
        if (std::abs(slip) > peak)
        {
            moment += kSideSlipGain * (slip - std::copysign(peak, slip));
            tail = true;
        }
        if (moment != 0.0f)
        {
            // Braking a wheel on the left turns the car left.
            const int wheel = (tail ? 0 : 2) + (moment > 0.0f ? 0 : 1);
            const AxleSetup& axle = tail ? car.front : car.rear;
            brake[wheel] +=
                std::min(std::abs(moment) / (0.5f * axle.track) * axle.tyre.rollingRadius, kStabilityTorque);
            // Power pushes a car that runs wide wider still, and a tail that is driven further round.
            if (!tail || drivenRear)
            {
                cut = std::max(cut, std::clamp(std::abs(moment) / 3000.0f, 0.0f, 1.0f));
            }
            mActivity.stabilityControl = true;
            mActivity.stabilityMoment = moment;
        }
    }

    // --- Anti-lock brakes -------------------------------------------------------------------------
    if (switches.antiLock)
    {
        for (int i = 0; i < kCarWheels; ++i)
        {
            const WheelTelemetry& wheel = telemetry.wheels[i];
            const float travel = std::abs(wheel.groundSpeed);
            if (!wheel.contact || travel < kAntiLockSpeed || brake[i] <= 0.0f)
            {
                continue;
            }
            const AxleSetup& axle = i < 2 ? car.front : car.rear;
            const float radius = axle.tyre.rollingRadius;
            const float way = wheel.groundSpeed > 0.0f ? 1.0f : -1.0f;
            // The wheel is held at the rolling speed where its tyre grips best: the brake may take what the
            // road turns the wheel with, and what brings the wheel to that speed in the valves' time.
            const float slip =
                std::min(mSetup.antiLockSlipShare * mTyres[i / 2].PeakSlipLong(wheel.load, wheel.surface),
                         mSetup.antiLockMaxSlip);
            const float rolling = way * wheel.spin * radius;
            const float road = -way * wheel.longitudinalForce * radius;
            const float hold =
                road + axle.wheelInertia * (rolling - travel / (1.0f + slip)) / (radius * mSetup.antiLockTime);
            if (hold < brake[i])
            {
                brake[i] = std::max(hold, 0.0f);
                mActivity.antiLock[i] = true;
            }
        }
    }

    // --- To the machinery -------------------------------------------------------------------------
    if (mInput.shift != 0)
    {
        mShift = mInput.shift;
        mInput.shift = 0;
    }
    controls.throttle = mGo;
    controls.engineCut = cut;
    for (int i = 0; i < kCarWheels; ++i)
    {
        controls.brakeTorque[i] = brake[i];
    }
    controls.handbrake = std::clamp(mInput.handbrake, 0.0f, 1.0f);
    controls.steer = mSteer;
    controls.select = select;
    controls.manual = mInput.manual;
    controls.shift = mShift;
    mShift = 0;
    mActivity.engineCut = cut;
}

} // namespace air::physics::road
