#pragma once

// Driver aids for a car: what stands between a driver's hands and feet and the car's machinery. The car
// below stays honest: every aid is a control law over what the car's instruments read, each with a switch,
// and with all of them off the driver's inputs reach the machinery as they are.
//
//   anti-lock brakes        each wheel's brake is held where the tyre grips best, never locked
//   traction control        the engine is cut, and a spinning wheel braked, while the driven wheels spin
//   stability control       single wheels are braked when the car turns more, or less, than it is steered
//   speed-sensitive steering  the input asks the front tyres for a share of the slip angle at which they
//                           grip best, not for an angle of the wheels: full input is the tightest turn the
//                           car can make at any speed, and with the input released the wheels follow the
//                           road under them, which steers into a slide
//   self-centring           keys have no travel: a held key winds the steering on at a hand's pace and a
//                           released one lets it run back; pedals from keys travel at a foot's pace
//   auto hold               below a walking pace with the pedals released, the brakes stop the car and
//                           hold it where it stands
//   pedals choose direction  the brake pressed anew at rest selects reverse and becomes the accelerator,
//                           and the throttle pressed anew at rest selects forwards again

#include "air/physics/vehicles/Car.h"

namespace air::physics::road
{

// What the driver does with a device.
struct DriverInput
{
    float throttle = 0.0f;                   // 0 .. 1
    float brake = 0.0f;                      // 0 .. 1
    float steer = 0.0f;                      // -1 .. 1; positive steers right, as sticks and wheels report it
    float handbrake = 0.0f;                  // 0 .. 1
    bool digital = false;                    // from keys: every value is all or nothing
    DriveSelect select = DriveSelect::Drive; // without `pedalsChooseDirection`
    bool manual = false;                     // gears change only on `shift`
    int shift = 0;                           // +1 / -1: one gear; taken once
};

struct AidSwitches
{
    bool antiLock = true;
    bool tractionControl = true;
    bool stabilityControl = true;
    bool speedSensitiveSteering = true;
    bool selfCentring = true;
    bool autoHold = true;
    bool pedalsChooseDirection = true;

    static AidSwitches None() { return {false, false, false, false, false, false, false}; }
};

// The aids' own numbers. Times are those of hands, feet and hydraulics.
struct AidSetup
{
    float handSpeed = 1.2f;          // rad/s of the road wheels: 1000 degrees a second at the steering wheel
    float keyRiseTime = 0.30f;       // s for a held key to wind the steering fully on at rest ...
    float keyRiseTimeFast = 0.60f;   // ... and at 40 m/s and above
    float keyReturnTime = 0.20f;     // s for a released key to let it run back
    float keyPedalTime = 0.20f;      // s for a foot to press a pedal fully
    float keyPedalRelease = 0.10f;   // s to lift it
    float boosterTime = 0.05f;       // s for the brake pressure to follow the pedal
    float steerSlipShare = 0.90f;    // full input asks for this share of the front tyres' peak slip angle
    float steerFollowTime = 0.25f;   // s over which the steering follows the front axle's direction of travel
    float antiLockSlipShare = 0.90f; // of the slip at the tyre's peak that a braked wheel is held at
    float antiLockMaxSlip = 0.25f;   // never more slip than this (loose ground peaks with the wheel locked)
    float antiLockTime = 0.03f;      // s in which a wheel is brought back to its slip
    float tractionSlipShare = 0.90f; // of the slip at the tyre's peak that a driven wheel may have
    float tractionSlipSpeed = 0.4f;  // m/s of slip always allowed: a car must be able to pull away
    float stabilityBand = 0.06f;     // rad/s of yaw rate error that is left alone
};

// What the aids did at the car's last step: the lamps in the instruments, and the report's traces.
struct AidActivity
{
    bool antiLock[kCarWheels] = {};
    bool tractionControl = false;
    bool stabilityControl = false;
    bool holding = false;
    bool reverse = false;
    float engineCut = 0.0f;       // 0 .. 1
    float steerCommand = 0.0f;    // -1 .. 1 after the keys' winding; positive left
    float wantedYawRate = 0.0f;   // rad/s, what the stability control reads from the steering
    float stabilityMoment = 0.0f; // N m about the up axis it asked of the brakes; positive turns left
};

class CarAids final : public CarController
{
public:
    explicit CarAids(const Car& car, const AidSetup& setup = {});

    AidSwitches switches;

    void SetInput(const DriverInput& input) { mInput = input; }
    const DriverInput& Input() const { return mInput; }
    const AidActivity& Activity() const { return mActivity; }
    // The understeer gradient the stability control expects of the car, rad per m/s^2.
    float UndersteerGradient() const { return mUndersteer; }
    // Forgets what was wound up: a car that was just placed.
    void Reset();

    void Control(const CarTelemetry& telemetry, float dt, CarControls& controls) override;

private:
    const Car* mCar;
    AidSetup mSetup;
    DriverInput mInput;
    AidActivity mActivity;
    Tyre mTyres[2];
    float mUndersteer = 0.0f;
    float mFrontArm = 0.0f, mRearArm = 0.0f; // from the centre of mass to the axles, m
    // State.
    float mGo = 0.0f, mStop = 0.0f; // pedal travel
    float mPressure = 0.0f;         // of the brakes, as pedal travel
    float mWound = 0.0f;            // the keys' steering, -1 .. 1, positive left
    float mSteer = 0.0f;            // rad at the road wheels, positive left
    float mTravel = 0.0f;           // the front axle's direction of travel against the body, slowly, rad
    float mTractionCut = 0.0f;
    bool mReverse = false;
    bool mGoWasDown = false, mStopWasDown = false;
    int mShift = 0;
};

} // namespace air::physics::road
