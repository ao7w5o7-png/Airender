#include "RoadSetups.h"

namespace air::physics::road
{
namespace
{
constexpr float kRpm = 3.14159265f / 30.0f; // rad/s per rev/min
constexpr float kDegree = 3.14159265f / 180.0f;
} // namespace

// Mass, tyres, axle positions, engine and targets follow the data sheet of a 2013 estate car.
// The sheet gives six forward gears but no individual ratios. Ratios, losses and shift times
// below are engineering estimates for the fictional estate, not measured values.
// What makers do not publish is of the class: inertia after NHTSA's measured vehicle inertial parameters
// (Heydinger et al., SAE 1999-01-1336: compact cars of this mass, yaw 1900 to 2400, pitch 1800 to 2300,
// roll 400 to 550 kg m^2, centre of mass 0.52 to 0.58 m high); springs from the ride frequencies such cars
// are tuned to (front 1.2 to 1.3 Hz, rear a tenth higher: T. D. Gillespie, Fundamentals of Vehicle
// Dynamics, chapter 5), dampers at 0.3 to 0.4 of critical with rebound twice bump, anti-roll bars for a
// roll gradient near 5 degrees per g with the front the stiffer end (chapter 6).
CarSetup Estate()
{
    CarSetup car;
    car.name = "estate";
    car.mass = 1354.0f;
    car.inertia = {2000.0f, 2150.0f, 480.0f};
    car.wheelbase = 2.635f;
    car.frontWeight = 0.60f;
    car.centreOfMassHeight = 0.55f;

    // 205/55 R16 91V, a summer touring tyre at 2.3 bar. Unloaded radius from the size (16 in rim, 55% of
    // 205 mm); rolling circumference 1.93 m as tyre makers list it. Friction, stiffness and their fall with
    // load are those of published Magic Formula sets for passenger tyres of this size (Pacejka, Tire and
    // Vehicle Dynamics, 3rd ed., appendix 3: peak friction 1.0 to 1.2, slip stiffness 20 to 25 times the
    // load, cornering stiffness 15 to 18 times the load at 4 kN and peaking near twice that, relaxation
    // lengths of 0.5 m sideways); the vertical stiffness is the usual 200 to 220 kN/m.
    TyreSetup tyre;
    tyre.radius = 0.316f;
    tyre.rollingRadius = 0.307f;
    tyre.verticalStiffness = 210000.0f;
    tyre.verticalDamping = 500.0f;
    tyre.longitudinalStiffness = 350000.0f;
    tyre.lateralStiffness = 130000.0f;
    tyre.nominalLoad = 4000.0f;
    tyre.peakFrictionLong = 1.15f;
    tyre.peakFrictionLat = 1.03f;
    tyre.loadSensitivityLong = 0.08f;
    tyre.loadSensitivityLat = 0.14f;
    tyre.slidingFrictionLong = 0.80f;
    tyre.slidingFrictionLat = 0.90f;
    tyre.curvatureLong = -0.5f;
    tyre.curvatureLat = -0.8f;
    tyre.slipStiffness = 22.0f;
    tyre.corneringStiffness = 22.0f;
    tyre.corneringStiffnessLoad = 2.0f;
    tyre.camberStiffness = 1.0f;
    tyre.pneumaticTrail = 0.035f;

    // Front: struts, a 22 mm anti-roll bar. 405 kg on each wheel, 42 of them the wheel's own; 26.4 kN/m at
    // the wheel in series with the tyre carry the rest at 1.28 Hz.
    car.front.track = 1.549f;
    car.front.wheelInertia = 1.1f; // 18 kg of wheel and tyre, a 288 mm disc, the hub and half a drive shaft
    car.front.tyre = tyre;
    car.front.suspension = {.springRate = 26400.0f,
                            .bumpDamping = 1700.0f,
                            .reboundDamping = 3400.0f,
                            .damperKnee = 0.15f,
                            .damperBlowOff = 0.4f,
                            .bumpTravel = 0.085f,
                            .droopTravel = 0.095f,
                            .bumpStopLength = 0.045f,
                            .bumpStopRate = 40000.0f,
                            .antiRollRate = 17000.0f,
                            .unsprungMass = 42.0f,
                            .rollCentreHeight = 0.05f,
                            .antiPitchBraking = 0.36f,
                            .antiPitchDriving = 0.0f,
                            .camber = -0.5f * kDegree,
                            .camberGain = -0.25f,
                            .toe = 0.0f};
    // Rear: a twist beam, whose cross member is its anti-roll bar and whose trailing arms hold the tail
    // down under braking. 270 kg on each wheel, 36 of them its own; 21.4 kN/m carry the rest at 1.45 Hz.
    car.rear.track = 1.520f;
    car.rear.wheelInertia = 0.95f;
    car.rear.tyre = tyre;
    car.rear.suspension = {.springRate = 21400.0f,
                           .bumpDamping = 1300.0f,
                           .reboundDamping = 2700.0f,
                           .damperKnee = 0.15f,
                           .damperBlowOff = 0.4f,
                           .bumpTravel = 0.095f,
                           .droopTravel = 0.110f,
                           .bumpStopLength = 0.050f,
                           .bumpStopRate = 40000.0f,
                           .antiRollRate = 10000.0f,
                           .unsprungMass = 36.0f,
                           .rollCentreHeight = 0.12f,
                           .antiPitchBraking = 0.80f,
                           .antiPitchDriving = 0.0f,
                           .camber = -1.3f * kDegree,
                           .camberGain = -0.2f,
                           .toe = 0.2f * kDegree};

    // 2.75 turns from lock to lock; the angle at full lock gives the published turning circle between
    // kerbs (measured by the harness: CarTrials).
    car.steering = {.maxAngle = 0.60f, .ackermann = 0.8f, .ratio = 14.5f, .casterTrail = 0.02f, .stiffness = 15000.0f};

    // Discs all round. Full pedal asks for half as much again as the tyres hold (1.5 g), so that the
    // anti-lock system has work to do at every wheel; 72% of it at the front, where the weight goes. The
    // handbrake locks the rear wheels.
    car.brakes = {.maxTorque = 6200.0f, .frontShare = 0.72f, .handbrakeTorque = 1300.0f, .responseTime = 0.02f};

    car.aero = {
        .dragArea = 0.64f, .sideArea = 4.5f, .liftAreaFront = 0.08f, .liftAreaRear = 0.12f, .pressureHeight = 0.60f};

    // 1.4 litre petrol, 250 Nm at 1500 to 3500 rpm, 103 kW at 4500 to 6000 rpm.
    EngineSetup& engine = car.drivetrain.engine;
    const EngineSetup::Point curve[] = {{1000.0f * kRpm, 145.0f}, {1500.0f * kRpm, 250.0f}, {3500.0f * kRpm, 250.0f},
                                        {4500.0f * kRpm, 218.6f}, {5000.0f * kRpm, 196.7f}, {5500.0f * kRpm, 178.8f},
                                        {6000.0f * kRpm, 163.9f}, {6400.0f * kRpm, 137.0f}};
    engine.pointCount = 0;
    for (const EngineSetup::Point& point : curve)
    {
        engine.curve[engine.pointCount++] = point;
    }
    engine.idleSpeed = 800.0f * kRpm;
    engine.limiterSpeed = 6300.0f * kRpm;
    engine.inertia = 0.15f;
    engine.frictionTorque = 8.0f; // motoring friction of a 1.4 litre engine: 14 N m at 2000, 27 at 6000 rev/min
    engine.frictionPerSpeed = 0.030f;
    engine.responseTime = 0.20f; // the turbocharger
    car.drivetrain.clutch = {
        .capacity = 310.0f, .biteSpeed = 950.0f * kRpm, .lockSpeed = 2000.0f * kRpm, .creepTorque = 12.0f};
    GearboxSetup& gearbox = car.drivetrain.gearbox;
    const float ratios[] = {3.615f, 1.947f, 1.281f, 0.973f, 0.778f, 0.646f};
    gearbox.gearCount = 0;
    for (float ratio : ratios)
    {
        gearbox.ratios[gearbox.gearCount++] = ratio;
    }
    gearbox.reverseRatio = 4.17f;
    gearbox.finalDrive = 3.94f;
    gearbox.efficiency = 0.92f;
    gearbox.shiftTime = 0.19f;
    gearbox.upshiftSpeedClosed = 2000.0f * kRpm;
    gearbox.upshiftSpeedOpen = 6000.0f * kRpm;
    gearbox.downshiftSpeedClosed = 1150.0f * kRpm;
    gearbox.downshiftSpeedOpen = 3300.0f * kRpm;
    car.drivetrain.layout = DriveLayout::Front;
    return car;
}

BodyDesc EstateBody(Pose pose)
{
    // Simplified sill and cabin collision volumes for the reference chassis. The wheel
    // contacts are carried by the suspension model, never by the sill geometry.
    const CompoundPart parts[] = {{MakeBox({0.860f, 0.306f, 2.175f}, Surface::Metal), {{0.0f, 0.517f, -0.085f}, {}}},
                                  {MakeBox({0.659f, 0.2915f, 1.290f}, Surface::Metal), {{0.0f, 1.1115f, -0.670f}, {}}}};
    const CarSetup setup = Estate();
    BodyDesc body;
    body.shape = MakeCompound(parts);
    body.pose = pose;
    body.layer = Layer::Vehicle;
    body.mass = setup.mass;
    body.inertia = setup.inertia;
    body.hasCentreOfMass = true;
    body.centreOfMass = {0.0f, setup.centreOfMassHeight, setup.wheelbase * (setup.frontWeight - 0.5f)};
    return body;
}

CarSetup EstateRearDriven()
{
    CarSetup car = Estate();
    car.name = "estate, rear-driven";
    car.frontWeight = 0.52f;
    car.drivetrain.layout = DriveLayout::Rear;
    car.drivetrain.rear = {DifferentialType::LimitedSlip, 40.0f, 0.25f};
    car.rear.suspension.antiPitchDriving = 0.4f;
    return car;
}

CarSetup EstateAllWheelDriven()
{
    CarSetup car = Estate();
    car.name = "estate, all-wheel-driven";
    car.mass = 1430.0f;
    car.frontWeight = 0.58f;
    car.drivetrain.layout = DriveLayout::All;
    car.drivetrain.frontShare = 0.5f;
    car.drivetrain.centre = {DifferentialType::LimitedSlip, 60.0f, 0.3f};
    return car;
}

} // namespace air::physics::road
