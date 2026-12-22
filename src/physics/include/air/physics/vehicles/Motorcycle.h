#pragma once

#include "air/physics/World.h"
#include "air/physics/vehicles/DriverAids.h"

namespace air::physics::road
{
struct MotorcycleSetup
{
    float kerbMass = 142;
    float riderMass = 75;
    float wheelbase = 1.455f;
    float frontShare = .475f;
    float height = .73f;
    Vec3 inertia{68, 52, 23};
    float dragArea = .56f;
    float trail = .109f;
    float bump = .175f;
    float droop = .085f;
    float spring[2] = {9500, 11800};
    float damping[2] = {820, 1030};
    float wheelInertia[2] = {.62f, .80f};
    float brakeTorque[2] = {710, 240};
    TyreSetup tyres[2];
    DrivetrainSetup drive;

    float Mass() const { return kerbMass + riderMass; }
    Vec3 CentreOfMass() const { return {0, height, wheelbase * (frontShare - .5f)}; }
};

MotorcycleSetup DualSport();
BodyDesc DualSportBody(Pose pose);

struct RiderAids
{
    bool leanAssist = true;
    bool footDown = true;
    bool antiLock = true;
    bool tractionControl = true;
    bool liftControl = true;
};

struct MotorcycleTelemetry
{
    float speed = 0, lean = 0, pitch = 0, yawRate = 0;
    float steer = 0, steeringTorque = 0;
    float engineSpeed = 0;
    int gear = 1;
    Vec3 acceleration;
    bool footDown = false, fallen = false, airborne = false;
    WheelTelemetry wheels[2]; // front, rear
};

// The rider applies torque to the bars. Above walking speed, only tyre forces
// can balance a leaning machine. Positive lean and steer are to the left.
class Motorcycle final : public Dynamics
{
public:
    Motorcycle(const MotorcycleSetup& setup, const GroundProbe& ground);
    RiderAids aids;
    void SetInput(const DriverInput& input) { mInput = input; }
    void ResetAtSpeed(float speed = 0);
    const MotorcycleTelemetry& Telemetry() const { return mData; }
    const MotorcycleSetup& Setup() const { return mSetup; }
    void Step(Body& body, float dt, double time) override;

    // Hold while standing beside a stationary bike. The lifting torque has a
    // finite limit and works through the same rigid body and contacts.
    void Lift(bool active) { mLifting = active; }

private:
    void Rider(Body& body, float dt);
    MotorcycleSetup mSetup;
    const GroundProbe* mGround;
    Tyre mTyres[2];
    TyreState mPatches[2];
    Drivetrain mDrive;
    MotorcycleTelemetry mData;
    DriverInput mInput;
    float mSteerRate = 0;
    float mCommand = 0;
    bool mLifting = false;
};
} // namespace air::physics::road
