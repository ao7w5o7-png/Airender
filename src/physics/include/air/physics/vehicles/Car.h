#pragma once

// A car: one rigid body on four wheels. Each wheel hangs on its suspension, stands on its tyre and is
// turned by the drivetrain; every step the car finds the ground under each wheel through the GroundProbe
// and adds what the four contact patches and the air do to the body. It never moves the body itself.
//
// Tyres and wheels are stiff, so the car takes steps of its own inside each of the world's (kSubstepRate):
// it follows the body through them with the forces it adds itself and hands the world their mean.
//
// Axes are the body's: x to the left, y up, z forward, the origin at the centre of mass. Wheels are
// numbered front left, front right, rear left, rear right.

#include "air/physics/Dynamics.h"
#include "air/physics/vehicles/Drivetrain.h"
#include "air/physics/vehicles/Suspension.h"
#include "air/physics/vehicles/Tyre.h"

namespace air::physics::road
{

struct AxleSetup
{
    float track = 1.55f;       // between the centres of the two tyres, m
    float wheelInertia = 1.0f; // one wheel with tyre, brake disc and hub about its axle, kg m^2
    SuspensionSetup suspension;
    TyreSetup tyre;
};

struct SteeringSetup
{
    float maxAngle = 0.60f;     // of the front axle's middle at full lock, rad
    float ackermann = 0.8f;     // 1: both wheels' axes meet on the rear axle's line; 0: parallel
    float ratio = 14.5f;        // steering wheel angle over road wheel angle
    float casterTrail = 0.02f;  // the steering axis meets the ground this far ahead of the contact, m
    float stiffness = 15000.0f; // of column, rack and bushes against the tyres' aligning moment, at the road
                                // wheels, N m/rad: the wheels give way to the cornering force (understeer)
};

struct BrakeSetup
{
    float maxTorque = 6200.0f;       // all four wheels together at full pedal, N m
    float frontShare = 0.72f;        // of it at the front wheels
    float handbrakeTorque = 1300.0f; // per rear wheel with the lever up, N m
    float responseTime = 0.02f;      // s for a caliper to follow its valve
};

struct AeroSetup
{
    float dragArea = 0.63f;      // drag coefficient times frontal area, m^2
    float sideArea = 2.6f;       // the same for air from the side, m^2
    float liftAreaFront = 0.10f; // lift coefficient times frontal area at each axle, m^2 (positive lifts)
    float liftAreaRear = 0.12f;
    float pressureHeight = 0.6f; // where the drag acts above the ground, m
};

struct CarSetup
{
    const char* name = "car";
    float mass = 1400.0f;                   // ready to drive with the driver, kg
    Vec3 inertia{2100.0f, 2250.0f, 520.0f}; // about the centre of mass: pitch (x), yaw (y), roll (z), kg m^2
    float wheelbase = 2.64f;                // m
    float frontWeight = 0.60f;              // share of the weight on the front wheels at rest
    float centreOfMassHeight = 0.55f;       // above the ground at the design load, m
    bool roadTexture = true;                // false for a smooth test pad or a measured surface with its own bumps
    AxleSetup front;
    AxleSetup rear;
    SteeringSetup steering;
    BrakeSetup brakes;
    AeroSetup aero;
    DrivetrainSetup drivetrain;

    // The brake torque each wheel gets at a pedal position (0 .. 1), N m.
    float BrakeTorque(int wheel, float pedal) const;
};

inline constexpr int kCarWheels = 4;

// What reaches the car's machinery: from the driver aids, or straight from a driver.
struct CarControls
{
    float throttle = 0.0f;              // 0 .. 1
    float engineCut = 0.0f;             // 0 .. 1: share of the engine's torque taken away at once
    float brakeTorque[kCarWheels] = {}; // asked of each wheel's brake, N m
    float handbrake = 0.0f;             // 0 .. 1, on the rear wheels
    float steer = 0.0f;                 // rad at the front axle's middle; positive steers left
    DriveSelect select = DriveSelect::Neutral;
    bool manual = false; // gears change only on `shift`
    int shift = 0;       // +1 / -1: one gear, once
};

struct WheelTelemetry
{
    bool contact = false;
    Surface surface = Surface::Tarmac;
    float load = 0.0f;              // N on the tyre
    float slipRatio = 0.0f;         // (rolling speed - ground speed) / ground speed: -1 locked, 0 rolling
    float slipAngle = 0.0f;         // rad; positive: the contact patch moves to the wheel's left
    float sliding = 0.0f;           // 0 gripping, 1 at the tyre's peak, above it sliding (marks, squeal)
    float longitudinalForce = 0.0f; // of the road on the tyre along the wheel's heading, N
    float lateralForce = 0.0f;      // to the wheel's left, N
    float groundSpeed = 0.0f;       // of the wheel's centre along its heading, m/s
    float spin = 0.0f;              // rad/s, positive rolling forward
    float rotation = 0.0f;          // rad the wheel has turned (for drawing; wraps at 2 pi)
    float steer = 0.0f;             // rad about the body's up axis; positive: left
    float camber = 0.0f;            // rad against the body; positive: the top leans left
    float travel = 0.0f;            // suspension, m from the design position; positive in bump
    float travelRate = 0.0f;        // m/s
    float brakeTorque = 0.0f;       // N m applied
    float driveTorque = 0.0f;       // N m from the engine
    Vec3 contactPoint;              // world
    Vec3 contactNormal;             // world
};

struct CarTelemetry
{
    WheelTelemetry wheels[kCarWheels];
    float speed = 0.0f;          // along the body's forward axis, m/s
    float sideSpeed = 0.0f;      // to the left, m/s
    float sideSlip = 0.0f;       // rad: atan(sideSpeed / speed)
    Vec3 acceleration;           // of the centre of mass in the body's frame (left, up, forward), m/s^2
    float yawRate = 0.0f;        // rad/s; positive turns left
    float roll = 0.0f;           // rad about the forward axis against the horizon; positive: right side down
    float pitch = 0.0f;          // rad about the left axis; positive: nose down
    float steer = 0.0f;          // rad at the front axle's middle; positive: left
    float steeringWheel = 0.0f;  // rad the steering wheel is turned; positive: left
    float steeringTorque = 0.0f; // N m the front tyres put on the steering about the up axis: it pulls
                                 // towards straight, so it is negative in a left turn
    float engineSpeed = 0.0f;    // rad/s
    float engineTorque = 0.0f;   // N m
    float throttle = 0.0f;       // what the engine answers to
    int gear = 0;                // -1 reverse, 0 neutral, 1 ..
    bool shifting = false;
    bool clutchLocked = false;
    float kineticEnergy = 0.0f; // of body, wheels and suspension (not the engine), J
    bool airborne = false;      // no wheel touches
};

// A control law that stands between the driver and the machinery (driver aids). The car asks it at every
// one of its own steps, where wheel slip is fresh.
class CarController
{
public:
    virtual void Control(const CarTelemetry& telemetry, float dt, CarControls& controls) = 0;

protected:
    ~CarController() = default;
};

class Car final : public Dynamics
{
public:
    // The car's own steps per second, at least: a world step is split evenly to reach it.
    static constexpr float kSubstepRate = 240.0f;

    Car(const CarSetup& setup, const GroundProbe& ground);

    const CarSetup& Setup() const { return mSetup; }

    // The state of a body that carries this car standing on level ground at a point, facing a heading.
    BodyState RestState(Vec3 groundPoint, float heading) const;
    // Where the centre of mass is above the point of the ground under the middle of the wheelbase, in the
    // body's frame: what places the drawn model and the collision shape against the body.
    Vec3 CentreOfMass() const;

    // The machinery's inputs. With a controller they are written by it at every step of the car.
    void SetControls(const CarControls& controls) { mControls = controls; }
    const CarControls& Controls() const { return mControls; }
    void SetController(CarController* controller) { mController = controller; }

    void Step(Body& body, float dt, double time) override;

    const CarTelemetry& Telemetry() const { return mTelemetry; }
    const Drivetrain& Powertrain() const { return mDrivetrain; }
    // A wheel's centre in the body's frame, m.
    Vec3 WheelCentre(int wheel) const;

    // Wheels at rest at the design position, engine idling: a car that was just placed.
    void Reset();
    // The same rolling at a speed with the gear that suits it: a car placed on the road at speed.
    void ResetAtSpeed(float speed);

private:
    struct Wheel
    {
        // Fixed.
        Vec3 design;          // the centre at the design position, body frame
        float side = 1.0f;    // +1 left, -1 right
        float preload = 0.0f; // the spring's force at the design position, N
        float jackBraking = 0.0f, jackDriving = 0.0f, jackLateral = 0.0f; // body lift per N of tyre force
        // State.
        float travel = 0.0f;
        float travelRate = 0.0f;
        float spin = 0.0f;
        float rotation = 0.0f;
        float brake = 0.0f; // N m applied, after the hydraulics' lag
        float roughness = 0.0f;
        TyreState tyre;
        // The ground under it, found once per world step: a plane.
        bool ground = false;
        bool touching = false; // the tyre was on it at the car's last own step
        Vec3 groundPoint;      // relative to the body's position at the step's start
        Vec3 groundNormal;
        Vec3 groundVelocity;
        Surface surface = Surface::Tarmac;
    };

    const AxleSetup& Axle(int wheel) const { return wheel < 2 ? mSetup.front : mSetup.rear; }
    void Probe(const BodyState& state, float dt);
    void Substep(const BodyState& state, Vec3 origin, float dt, Vec3& force, Vec3& torque);
    bool AtRest(const BodyState& state) const;

    CarSetup mSetup;
    const GroundProbe* mGround;
    CarController* mController = nullptr;
    Tyre mTyres[2]; // front, rear
    Drivetrain mDrivetrain;
    Wheel mWheels[kCarWheels];
    CarControls mControls;
    CarTelemetry mTelemetry;
    Vec3 mAcceleration;            // of the centre of mass over the last step, world
    Vec3 mLinearAcceleration;      // at the car's last own step, world
    Vec3 mAngularAcceleration;     //
    float mSteerCompliance = 0.0f; // rad the front wheels have given way
};

} // namespace air::physics::road
