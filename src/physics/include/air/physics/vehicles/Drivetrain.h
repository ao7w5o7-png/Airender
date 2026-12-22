#pragma once

// From the pedal to the wheels: an engine's torque curve, a clutch that an automatic works, a gearbox, and
// differentials for front, rear and all-wheel drive. The drivetrain also owns the wheels' rotation, because
// clutch, differential locks and brakes are friction that either holds two speeds together or slips at its
// limit: each is solved for the torque that would hold, and limited, so a braked wheel stands exactly still
// and a locked clutch does not chatter, at any step.

#include "air/core/Types.h"

#include <span>

namespace air::physics::road
{

struct EngineSetup
{
    static constexpr int kMaxPoints = 12;
    struct Point
    {
        float speed = 0.0f;  // rad/s
        float torque = 0.0f; // N m at full throttle
    };
    Point curve[kMaxPoints];
    int pointCount = 0;
    float idleSpeed = 84.0f;         // rad/s
    float limiterSpeed = 660.0f;     // rad/s: no fuel above
    float inertia = 0.15f;           // crankshaft, flywheel and clutch, kg m^2
    float frictionTorque = 8.0f;     // what a closed throttle holds back at rest, N m
    float frictionPerSpeed = 0.030f; // and per rad/s
    float responseTime = 0.15f;      // s for the torque to follow the pedal up (intake, turbocharger)

    float FullTorque(float speed) const; // N m at full throttle
    float Friction(float speed) const;   // N m against the rotation at closed throttle
};

struct ClutchSetup
{
    float capacity = 250.0f;   // N m it carries when closed
    float biteSpeed = 100.0f;  // engine speed where a launch begins to take up, rad/s
    float lockSpeed = 230.0f;  // engine speed where it carries all it can, rad/s
    float creepTorque = 12.0f; // N m carried at idle with the brake released: the car creeps
};

struct GearboxSetup
{
    static constexpr int kMaxGears = 8;
    float ratios[kMaxGears] = {};
    int gearCount = 0;
    float reverseRatio = 3.5f;
    float finalDrive = 4.0f;  // every reduction after the gears
    float efficiency = 0.92f; // share of the torque that reaches the wheels
    float shiftTime = 0.0f;   // s without drive while a gear changes; 0: a second clutch holds the next gear
                              // and takes over at once (a dual-clutch gearbox)
    // The automatic's schedule: engine speeds (rad/s) at which it changes up and down, at a closed and at an
    // open throttle.
    float upshiftSpeedClosed = 230.0f;
    float upshiftSpeedOpen = 628.0f;
    float downshiftSpeedClosed = 120.0f;
    float downshiftSpeedOpen = 330.0f;
};

enum class DifferentialType : u8
{
    Open,        // equal torque to both sides
    LimitedSlip, // friction between the sides: a preload and a share of the torque it carries
    Locked       // both sides turn together
};

struct DifferentialSetup
{
    DifferentialType type = DifferentialType::Open;
    float preload = 0.0f; // N m
    float bias = 0.0f;    // friction per N m of torque through the differential
};

// Which wheels the engine turns. Wheels are ordered front left, front right, rear left, rear right; a
// motorcycle's are front, rear.
enum class DriveLayout : u8
{
    Front,
    Rear,
    All,
    RearSingle // a motorcycle's chain
};

struct DrivetrainSetup
{
    EngineSetup engine;
    ClutchSetup clutch;
    GearboxSetup gearbox;
    DriveLayout layout = DriveLayout::Front;
    DifferentialSetup front;
    DifferentialSetup rear;
    DifferentialSetup centre;
    float frontShare = 0.5f; // of the torque, with all wheels driven
};

enum class DriveSelect : u8
{
    Neutral,
    Drive,
    Reverse
};

// What the driver, or the aids in the driver's place, asks of the drivetrain.
struct DrivetrainControls
{
    float throttle = 0.0f; // 0 .. 1
    DriveSelect select = DriveSelect::Drive;
    bool manual = false;  // gears change only when asked
    int shift = 0;        // +1 / -1: one gear up or down, once (manual)
    bool holding = false; // the brake holds the car: the clutch lets go instead of creeping against it
    float cut = 0.0f;     // 0 .. 1: share of the engine's torque taken away at once (ignition: traction control)
};

// One wheel as the drivetrain turns it. The vehicle fills it before each step; the step sets the speed.
struct DrivenWheel
{
    float inertia = 1.0f;     // about the axle, kg m^2
    float speed = 0.0f;       // rad/s, positive rolling forward
    float torque = 0.0f;      // N m about the axle from the road
    float damping = 0.0f;     // N m s/rad pulling the speed towards targetSpeed (the tyre's standstill damping)
    float targetSpeed = 0.0f; // rad/s
    float brake = 0.0f;       // N m of friction that can only slow the wheel: brake and rolling resistance
    float driveTorque = 0.0f; // out: what the engine sent, N m
};

class Drivetrain
{
public:
    Drivetrain() = default;
    explicit Drivetrain(const DrivetrainSetup& setup);

    const DrivetrainSetup& Setup() const { return mSetup; }

    // Advances engine, clutch, gearbox and the wheels' rotation by dt. `wheels`: four for a car, two for a
    // motorcycle, in the layout's order.
    void Step(const DrivetrainControls& controls, std::span<DrivenWheel> wheels, float dt);

    float EngineSpeed() const { return mEngineSpeed; }   // rad/s
    float EngineTorque() const { return mEngineTorque; } // N m at the crankshaft, net
    float ClutchTorque() const { return mClutchTorque; } // N m through the clutch, towards the wheels
    float Throttle() const { return mThrottle; }         // what the engine answers to, after its lag
    int Gear() const { return mGear; }                   // -1 reverse, 0 neutral, 1 .. gearCount
    bool Shifting() const { return mShiftTime > 0.0f || mSyncTime > 0.0f; }
    bool ClutchLocked() const { return mLocked; }
    // The reduction from the engine to the driven wheels in a gear (negative in reverse, 0 in neutral).
    float Ratio(int gear) const;

    // Puts the engine at idle in first gear or neutral: a vehicle that was just placed.
    void Reset(DriveSelect select = DriveSelect::Drive);
    // Puts the drivetrain in a gear with the clutch closed at a wheel speed: a vehicle placed at speed.
    void ResetAtSpeed(int gear, float wheelSpeed);

private:
    void SelectGear(const DrivetrainControls& controls, float wheelSpeed, float dt);
    int Shares(float* shares, int count) const;

    DrivetrainSetup mSetup;
    float mEngineSpeed = 0.0f;
    float mEngineTorque = 0.0f;
    float mClutchTorque = 0.0f;
    float mThrottle = 0.0f;
    int mGear = 1;
    int mNextGear = 1;
    float mShiftTime = 0.0f;  // s left out of gear
    float mSyncTime = 0.0f;   // s left for the clutch to bring the engine to the new gear's speed
    float mShiftPause = 0.0f; // s before the automatic may change again
    bool mLocked = false;
    bool mLaunched = false; // the clutch has closed since the last standstill
};

} // namespace air::physics::road
