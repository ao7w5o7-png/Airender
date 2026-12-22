#include "air/physics/vehicles/Motorcycle.h"

#include <algorithm>
#include <cmath>

namespace air::physics::road
{
namespace
{
constexpr float kRpm = 3.14159265f / 30;
constexpr float kG = -kGravity.y;
constexpr float kMaxSteer = .64f;
} // namespace

MotorcycleSetup DualSport()
{
    // 2025 dual-sport reference, 286 cc. Geometry, tyres, travel, mass,
    // peak power and torque are from the manufacturer's press kit.
    // Inertia, load split, rates, grip and intermediate torque points are
    // class estimates including a 75 kg seated rider.
    MotorcycleSetup setup;
    for (int i = 0; i < 2; ++i)
    {
        TyreSetup& tyre = setup.tyres[i];
        tyre.radius = i == 0 ? .3467f : .3246f;
        tyre.rollingRadius = tyre.radius - .009f;
        tyre.crownRadius = i == 0 ? .04f : .06f;
        tyre.nominalLoad = 1060;
        tyre.longitudinalStiffness = 125000;
        tyre.lateralStiffness = 78000;
        tyre.peakFrictionLat = .98f;
        tyre.peakFrictionLong = 1.02f;
        tyre.camberStiffness = .85f;
        tyre.corneringStiffness = 15;
        tyre.rollingResistanceFactor = 1.4f;
    }
    DrivetrainSetup& drive = setup.drive;
    drive.layout = DriveLayout::RearSingle;
    drive.engine = {.curve = {{1500 * kRpm, 13},
                              {3500 * kRpm, 20},
                              {5500 * kRpm, 25},
                              {6500 * kRpm, 26.6f},
                              {7500 * kRpm, 25.3f},
                              {8500 * kRpm, 22.58f},
                              {9500 * kRpm, 18}},
                    .pointCount = 7,
                    .idleSpeed = 1450 * kRpm,
                    .limiterSpeed = 9600 * kRpm,
                    .inertia = .027f,
                    .frictionTorque = 1.4f,
                    .frictionPerSpeed = .004f,
                    .responseTime = .08f};
    drive.clutch = {.capacity = 46, .biteSpeed = 1900 * kRpm, .lockSpeed = 4300 * kRpm, .creepTorque = 0};
    drive.gearbox = {.ratios = {3.538f, 2.25f, 1.65f, 1.346f, 1.115f, .925f},
                     .gearCount = 6,
                     .finalDrive = 8.6f,
                     .efficiency = .92f,
                     .shiftTime = .14f,
                     .upshiftSpeedClosed = 4600 * kRpm,
                     .upshiftSpeedOpen = 9000 * kRpm,
                     .downshiftSpeedClosed = 2300 * kRpm,
                     .downshiftSpeedOpen = 5400 * kRpm};
    return setup;
}

BodyDesc DualSportBody(Pose pose)
{
    const MotorcycleSetup setup = DualSport();
    const CompoundPart parts[] = {{MakeBox({.18f, .26f, .56f}, Surface::Metal), {{0, .57f, 0}, {}}},
                                  {MakeBox({.36f, .07f, .09f}, Surface::Metal), {{0, 1.12f, .42f}, {}}},
                                  {MakeBox({.17f, .29f, .14f}, Surface::Metal), {{0, 1.18f, -.08f}, {}}}};
    BodyDesc body;
    body.pose = pose;
    body.shape = MakeCompound(parts);
    body.mass = setup.Mass();
    body.inertia = setup.inertia;
    body.hasCentreOfMass = true;
    body.centreOfMass = setup.CentreOfMass();
    body.layer = Layer::Vehicle;
    return body;
}

Motorcycle::Motorcycle(const MotorcycleSetup& setup, const GroundProbe& ground)
    : mSetup(setup), mGround(&ground), mTyres{Tyre(setup.tyres[0]), Tyre(setup.tyres[1])}, mDrive(setup.drive)
{
    ResetAtSpeed();
}

void Motorcycle::ResetAtSpeed(float speed)
{
    mData = {};
    mSteerRate = mCommand = 0;
    mLifting = false;
    mData.speed = speed;
    for (int i = 0; i < 2; ++i)
    {
        mData.wheels[i].spin = speed / mSetup.tyres[i].rollingRadius;
        mPatches[i] = {};
    }
    const float spin = mData.wheels[1].spin;
    int gear = 1;
    for (int i = 2; i <= mSetup.drive.gearbox.gearCount; ++i)
    {
        if (mDrive.Ratio(i) * spin >= 4300 * kRpm)
            gear = i;
    }
    mDrive.ResetAtSpeed(gear, spin);
}

void Motorcycle::Rider(Body& body, float dt)
{
    const BodyState& s = body.State();
    const Vec3 forward = Rotate(s.orientation, kForward);
    const float speed = std::abs(mData.speed);
    const float lean = mData.lean;
    const float leanRate = -Dot(s.angularVelocity, forward);
    const float desired = -std::clamp(mInput.steer, -1.f, 1.f);
    const float rate = mInput.digital ? 2.6f : 8.f;
    mCommand += std::clamp(desired - mCommand, -rate * dt, rate * dt);
    const float rolling = std::clamp((speed - 1.5f) / 3.5f, 0.f, 1.f);
    const float target = mCommand * std::min(.64f, std::atan(speed * speed / (4.f * kG)));
    const float ratio = mSetup.wheelbase * kG / std::max(speed * speed, 15.f);
    // At equilibrium the heading curvature follows tan(lean) g / v^2.
    // Ask for less steering into the corner when more lean is needed.
    // Starting upright this briefly steers the tyre the opposite way.
    const float trim = std::atan(ratio * std::tan(std::clamp(lean, -.9f, .9f)));
    const float correction = std::clamp(ratio, .012f, .6f) * (1.8f * (lean - target) + .9f * leanRate);
    const float slow = mCommand * .48f;
    const float request = aids.leanAssist ? std::lerp(slow, trim + correction, rolling) : slow;

    // Bar inertia and restoring moment from the previous front contact.
    const float trail = mSetup.trail * mData.wheels[0].lateralForce;
    const float torque = 540 * (std::clamp(request, -kMaxSteer, kMaxSteer) - mData.steer) - 17 * mSteerRate;
    mData.steeringTorque = mData.fallen ? 0.f : std::clamp(torque + trail, -100.f, 100.f);
    mSteerRate += (mData.steeringTorque - trail - 1.6f * mSteerRate) * dt / .17f;
    mData.steer = std::clamp(mData.steer + mSteerRate * dt, -kMaxSteer, kMaxSteer);
    if (std::abs(mData.steer) >= kMaxSteer)
        mSteerRate = 0;

    mData.footDown = aids.footDown && speed < 3 && std::abs(lean) < .69f && !mData.airborne;
    if (mLifting && speed < 1.5f)
    {
        body.AddTorque(forward * std::clamp(4200 * lean + 870 * leanRate, -1600.f, 1600.f));
    }
    else if (mData.footDown)
    {
        const float restore = 5400 * (lean - target) + 980 * leanRate;
        body.AddTorque(forward * std::clamp(restore, -480.f, 480.f));
    }
}

void Motorcycle::Step(Body& body, float dt, double)
{
    const BodyState& s = body.State();
    const Vec3 up = Rotate(s.orientation, kUp);
    const Vec3 forward = Rotate(s.orientation, kForward);
    const Vec3 left = Rotate(s.orientation, kLeft);
    mData.speed = Dot(s.velocity, forward);
    mData.yawRate = s.angularVelocity.y;
    mData.lean = std::atan2(-left.y, up.y);
    mData.pitch = -std::asin(std::clamp(forward.y, -1.f, 1.f));
    mData.fallen = up.y < .45f;
    body.AllowSleep(mInput.throttle <= .01f && !mLifting && Length(s.velocity) < .01f &&
                    Length(s.angularVelocity) < .01f);
    if (body.Asleep())
        return;
    Rider(body, dt);

    float throttle = mData.fallen ? 0.f : std::clamp(mInput.throttle, 0.f, 1.f);
    float brake = std::clamp(mInput.brake, 0.f, 1.f);
    if (aids.liftControl)
    {
        const float pitchRate = Dot(s.angularVelocity, left);
        const float pitch = mData.pitch + pitchRate * .12f;
        throttle *= std::clamp(1.7f + pitch * 7, 0.f, 1.f);
        // Back the brake off before rear contact is lost. The lever stays
        // under the rider's control and the tyre retains some side force.
        brake *= std::clamp(1.31f - pitch * 5.25f, 0.f, .85f);
    }
    if (aids.tractionControl && mData.wheels[1].spin * mSetup.tyres[1].rollingRadius > .9f + 1.16f * mData.speed)
    {
        throttle = 0;
    }

    DrivenWheel drive[2];
    TyreForces forces[2];
    Vec3 along[2], across[2];
    mData.airborne = true;
    for (int i = 0; i < 2; ++i)
    {
        WheelTelemetry& w = mData.wheels[i];
        const TyreSetup& tyre = mSetup.tyres[i];
        const float radius = tyre.rollingRadius;
        const float z = mSetup.wheelbase * ((i == 0 ? 1.f : 0.f) - mSetup.frontShare);
        const Vec3 wheel = s.position + forward * z - up * (mSetup.height - tyre.crownRadius);
        const float reach = mSetup.bump + .2f;
        const GroundHit hit = mGround->CastSphere(wheel + up * reach, tyre.crownRadius, -up, reach + mSetup.droop);
        const float support = Dot(up, hit.normal);
        drive[i].speed = w.spin;
        drive[i].inertia = mSetup.wheelInertia[i];
        drive[i].brake = brake * mSetup.brakeTorque[i];
        w.contact = false;
        w.steer = i == 0 ? mData.steer : 0;
        w.travel = -mSetup.droop;
        w.travelRate = w.load = w.groundSpeed = 0;
        if (hit.hit && support > .43f && !mData.fallen)
        {
            const Vec3 velocity = VelocityAt(s, hit.point) - hit.velocity;
            // Use the contact plane. A sweep can start overlapping and
            // report zero travel even with a well-defined surface point.
            const float deflection = (tyre.crownRadius - Dot(wheel - hit.point, hit.normal)) / support;
            w.travel = std::min(deflection, mSetup.bump);
            w.travelRate = -Dot(velocity, hit.normal) / support;
            const float preload = s.mass * kG * (i == 0 ? mSetup.frontShare : 1.f - mSetup.frontShare);
            const float limit = std::max(0.f, deflection - mSetup.bump) * 86000;
            const float reaction = preload + mSetup.spring[i] * w.travel + mSetup.damping[i] * w.travelRate + limit;
            w.load = std::max(0.f, reaction);
            w.contact = w.load > 0;
            w.contactPoint = hit.point;
            w.contactNormal = hit.normal;
            w.surface = hit.surface;
            const Vec3 axis = left * std::cos(w.steer) - forward * std::sin(w.steer);
            along[i] = Normalize(Cross(axis, hit.normal));
            across[i] = Cross(hit.normal, along[i]);
            w.groundSpeed = Dot(velocity, along[i]);
            w.camber = -std::asin(std::clamp(Dot(axis, hit.normal), -1.f, 1.f));
            if (w.contact)
            {
                mData.airborne = false;
                const TyreMotion motion{w.load,          w.groundSpeed, Dot(velocity, across[i]),
                                        w.spin * radius, w.camber,      w.surface};
                forces[i] = mTyres[i].Step(mPatches[i], motion, dt);
                drive[i].torque = -forces[i].longitudinal * radius;
                drive[i].targetSpeed = w.groundSpeed / radius;
                drive[i].damping = forces[i].longitudinalDamping * radius * radius;
                if (aids.antiLock && w.groundSpeed > .5f)
                {
                    if (i == 1)
                    {
                        // As load transfers to the fork, give the rear contact
                        // lateral reserve to keep the bike straight.
                        drive[i].brake = std::min(drive[i].brake, .48f * w.load * radius);
                    }
                    const float slip = std::min(.2f, mTyres[i].PeakSlipLong(w.load, w.surface));
                    const float delta = w.spin - drive[i].targetSpeed / (1 + slip);
                    const float hold = drive[i].torque + drive[i].inertia * delta / .018f;
                    drive[i].brake = std::min(drive[i].brake, std::max(hold, 0.f));
                }
                drive[i].brake += mTyres[i].RollingResistance(w.load, w.groundSpeed, w.surface);
            }
        }
        if (!w.contact)
            mPatches[i] = {};
    }

    const DriveSelect gear =
        mInput.select == DriveSelect::Drive && !mData.fallen ? DriveSelect::Drive : DriveSelect::Neutral;
    mDrive.Step({throttle, gear, mInput.manual, mInput.shift, brake > .1f}, drive, dt);
    mInput.shift = 0;
    mData.gear = mDrive.Gear();
    mData.engineSpeed = mDrive.EngineSpeed();
    Vec3 total = s.velocity * (-.5f * 1.225f * mSetup.dragArea * Length(s.velocity));
    body.AddForce(total);
    for (int i = 0; i < 2; ++i)
    {
        WheelTelemetry& w = mData.wheels[i];
        w.spin = drive[i].speed;
        w.rotation = std::fmod(w.rotation + dt * w.spin, 6.28318531f);
        w.brakeTorque = drive[i].brake;
        w.driveTorque = drive[i].driveTorque;
        Tyre::Finish(forces[i], w.groundSpeed, w.spin * mSetup.tyres[i].rollingRadius);
        w.longitudinalForce = forces[i].longitudinal;
        w.lateralForce = forces[i].lateral;
        w.slipAngle = forces[i].slipAngle;
        w.slipRatio = forces[i].slipRatio;
        w.sliding = forces[i].sliding;
        if (w.contact)
        {
            const Vec3 force = w.contactNormal * w.load + along[i] * w.longitudinalForce + across[i] * w.lateralForce;
            body.AddForce(force, w.contactPoint);
            total += force;
        }
    }
    mData.acceleration = InverseRotate(s.orientation, total / s.mass + kGravity);
}
} // namespace air::physics::road
