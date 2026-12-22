#include "air/physics/vehicles/Car.h"

#include "air/physics/vehicles/RoadSurface.h"

#include <algorithm>
#include <cmath>

namespace air::physics::road
{
namespace
{
constexpr float kAirDensity = 1.225f;    // kg/m^3: sea level, 15 degrees
constexpr float kProbeReach = 0.5f;      // m below full droop in which the ground is still looked for
constexpr float kHoldTorque = 40.0f;     // N m of brake demand that tells the clutch the driver holds the car
constexpr float kComplianceTime = 0.01f; // s for the steering to give way to the tyres' moment
constexpr float kTwoPi = 6.28318530718f;
// A car is at rest when nothing in it moves faster than this.
constexpr float kRestSpeed = 0.02f; // m/s, and rad/s for the body's rotation

// The angular velocity gained per second from a torque: the inertia is diagonal in the body's frame.
Vec3 AngularAcceleration(const BodyState& state, Vec3 torque)
{
    const Vec3 spin = InverseRotate(state.orientation, state.angularVelocity);
    const Vec3 local = InverseRotate(state.orientation, torque) - Cross(spin, Scale(state.inertia, spin));
    return Rotate(state.orientation, {local.x / state.inertia.x, local.y / state.inertia.y, local.z / state.inertia.z});
}
} // namespace

float CarSetup::BrakeTorque(int wheel, float pedal) const
{
    const float share = wheel < 2 ? brakes.frontShare : 1.0f - brakes.frontShare;
    return std::clamp(pedal, 0.0f, 1.0f) * brakes.maxTorque * share * 0.5f;
}

Car::Car(const CarSetup& setup, const GroundProbe& ground)
    : mSetup(setup), mGround(&ground), mTyres{Tyre(setup.front.tyre), Tyre(setup.rear.tyre)},
      mDrivetrain(setup.drivetrain)
{
    const float weight = setup.mass * Length(kGravity);
    const float toFront = setup.wheelbase * (1.0f - setup.frontWeight);
    const float toRear = setup.wheelbase * setup.frontWeight;
    const float lever = setup.centreOfMassHeight / setup.wheelbase;
    const DriveLayout layout = setup.drivetrain.layout;
    for (int i = 0; i < kCarWheels; ++i)
    {
        const bool front = i < 2;
        const AxleSetup& axle = Axle(i);
        Wheel& wheel = mWheels[i];
        wheel.side = i % 2 == 0 ? 1.0f : -1.0f;
        // At the design position the tyre is pressed in by the wheel's share of the weight, and the spring
        // carries that less the wheel's own: the body placed at its design height stands still.
        const float load = 0.5f * weight * (front ? setup.frontWeight : 1.0f - setup.frontWeight);
        wheel.preload = load - axle.suspension.unsprungMass * Length(kGravity);
        const float loadedRadius = axle.tyre.radius - load / axle.tyre.verticalStiffness;
        wheel.design = {wheel.side * 0.5f * axle.track, loadedRadius - setup.centreOfMassHeight,
                        front ? toFront : -toRear};
        // The links' share of the load transfer, as lift of the body per newton at the contact patch:
        // "x% anti-dive" is x% of h/L over the axle's share of the braking (Milliken, section 17.3).
        const float brakeShare = front ? setup.brakes.frontShare : 1.0f - setup.brakes.frontShare;
        const float driveShare = layout == DriveLayout::Front  ? (front ? 1.0f : 0.0f)
                                 : layout == DriveLayout::Rear ? (front ? 0.0f : 1.0f)
                                 : front                       ? setup.drivetrain.frontShare
                                                               : 1.0f - setup.drivetrain.frontShare;
        const float towards = front ? -1.0f : 1.0f;
        wheel.jackBraking = towards * axle.suspension.antiPitchBraking * lever / std::max(brakeShare, 0.05f);
        wheel.jackDriving = driveShare > 0.0f ? towards * axle.suspension.antiPitchDriving * lever / driveShare : 0.0f;
        wheel.jackLateral = -wheel.side * 2.0f * axle.suspension.rollCentreHeight / axle.track;
    }
    Reset();
}

void Car::Reset()
{
    for (Wheel& wheel : mWheels)
    {
        wheel.travel = wheel.travelRate = wheel.spin = wheel.rotation = wheel.brake = wheel.roughness = 0.0f;
        wheel.tyre = {};
        wheel.ground = wheel.touching = false;
    }
    mDrivetrain.Reset();
    mTelemetry = {};
    mAcceleration = mLinearAcceleration = mAngularAcceleration = {};
    mSteerCompliance = 0.0f;
}

void Car::ResetAtSpeed(float speed)
{
    Reset();
    const float spin = speed / mSetup.front.tyre.rollingRadius;
    for (int i = 0; i < kCarWheels; ++i)
    {
        mWheels[i].spin = speed / Axle(i).tyre.rollingRadius;
    }
    // The highest gear that keeps the engine in the upper half of its range.
    int gear = 1;
    for (int candidate = 2; candidate <= mSetup.drivetrain.gearbox.gearCount; ++candidate)
    {
        if (mDrivetrain.Ratio(candidate) * spin > 0.45f * mSetup.drivetrain.engine.limiterSpeed)
        {
            gear = candidate;
        }
    }
    mDrivetrain.ResetAtSpeed(speed > 0.5f ? gear : 1, spin);
    mTelemetry.speed = speed;
}

BodyState Car::RestState(Vec3 groundPoint, float heading) const
{
    BodyState state;
    state.position = groundPoint + kUp * mSetup.centreOfMassHeight;
    state.orientation = FromHeading(heading);
    state.mass = mSetup.mass;
    state.inertia = mSetup.inertia;
    return state;
}

Vec3 Car::CentreOfMass() const
{
    return {0.0f, mSetup.centreOfMassHeight, mSetup.wheelbase * (mSetup.frontWeight - 0.5f)};
}

Vec3 Car::WheelCentre(int wheel) const
{
    return mWheels[wheel].design + kUp * mWheels[wheel].travel;
}

void Car::Probe(const BodyState& state, float dt)
{
    const Vec3 up = Rotate(state.orientation, kUp);
    for (int i = 0; i < kCarWheels; ++i)
    {
        Wheel& wheel = mWheels[i];
        const SuspensionSetup& suspension = Axle(i).suspension;
        // A sphere of the tyre's radius let down from the top of the wheel's travel, where the wheel will
        // be in the middle of this step.
        const Vec3 arm = Rotate(state.orientation, wheel.design + kUp * suspension.bumpTravel);
        const Vec3 velocity = state.velocity + Cross(state.angularVelocity, arm);
        const Vec3 origin = state.position + arm + velocity * (0.5f * dt);
        const float reach = suspension.bumpTravel + suspension.droopTravel + kProbeReach;
        const float radius = Axle(i).tyre.radius;
        GroundHit hit = mGround->CastSphere(origin, radius, -up, reach);
        if (hit.hit && hit.distance <= 0.0f)
        {
            // A bottomed-out tyre can already overlap the road at the start
            // of the sweep. Recover the actual face for spring compression,
            // even on probes that only return a zero travel distance.
            hit = mGround->CastSphere(origin + up * radius, radius, -up, reach + radius);
        }
        // What faces the wheel from the side is a wall: the body's own shape meets it.
        wheel.ground = hit.hit && Dot(hit.normal, up) > 0.3f;
        if (wheel.ground)
        {
            wheel.groundPoint = hit.point - state.position;
            wheel.groundNormal = hit.normal;
            wheel.groundVelocity = hit.velocity;
            wheel.surface = hit.surface;
        }
    }
}

bool Car::AtRest(const BodyState& state) const
{
    // Against the ground it stands on, which may move (a deck).
    Vec3 ground;
    int count = 0;
    for (const Wheel& wheel : mWheels)
    {
        if (wheel.spin != 0.0f || std::abs(wheel.travelRate) > kRestSpeed)
        {
            return false;
        }
        if (wheel.ground)
        {
            ground += wheel.groundVelocity;
            ++count;
        }
    }
    if (count > 0)
    {
        ground = ground / float(count);
    }
    return mControls.throttle <= 0.01f && Length(state.velocity - ground) <= kRestSpeed &&
           Length(state.angularVelocity) <= kRestSpeed;
}

void Car::Step(Body& body, float dt, double)
{
    BodyState state = body.State();
    if (body.Asleep() && AtRest(state))
    {
        // The solver put the rigid body to sleep after the previous step. Clear
        // the last sample of suspension motion along with the resting chassis.
        mTelemetry.speed = mTelemetry.sideSpeed = mTelemetry.yawRate = 0.0f;
        mTelemetry.kineticEnergy = 0.0f;
        mTelemetry.acceleration = {};
        mLinearAcceleration = mAngularAcceleration = {};
        for (int i = 0; i < kCarWheels; ++i)
        {
            mWheels[i].travelRate = mTelemetry.wheels[i].travelRate = 0.0f;
        }
        if (mController)
        {
            mController->Control(mTelemetry, dt, mControls);
        }
        // Releasing the brakes must let a parked vehicle roll downhill or creep
        // in gear. Wake before probing so the same substep also receives support.
        if (mControls.throttle <= 0.01f && (mControls.handbrake > 0.01f || mControls.brakeTorque[0] > kHoldTorque))
        {
            return;
        }
        body.AllowSleep(false);
    }

    Probe(state, dt);

    // The car's own steps: the body is followed through them with the forces the car adds and gravity,
    // relative to where it started (far from the world's origin a float has centimetres left).
    const int steps = std::max(1, int(std::ceil(dt * kSubstepRate - 1e-3f)));
    const float step = dt / float(steps);
    const Vec3 origin = state.position;
    const Vec3 startVelocity = state.velocity;
    state.position = {};
    Vec3 impulse, angularImpulse;
    for (int i = 0; i < steps; ++i)
    {
        Vec3 force, torque;
        Substep(state, origin, step, force, torque);
        mLinearAcceleration = kGravity + force / state.mass;
        mAngularAcceleration = AngularAcceleration(state, torque);
        state.velocity += mLinearAcceleration * step;
        state.angularVelocity += mAngularAcceleration * step;
        state.position += state.velocity * step;
        state.orientation = Integrate(state.orientation, state.angularVelocity, step);
        impulse += force * step;
        angularImpulse += torque * step;
    }
    body.AddForce(impulse / dt);
    body.AddTorque(angularImpulse / dt);
    mAcceleration = (state.velocity - startVelocity) / dt;

    // The body as the instruments see it, at the end of the step.
    const Vec3 velocity = InverseRotate(state.orientation, state.velocity);
    const Vec3 left = Rotate(state.orientation, kLeft);
    const Vec3 forward = Rotate(state.orientation, kForward);
    mTelemetry.speed = velocity.z;
    mTelemetry.sideSpeed = velocity.x;
    mTelemetry.sideSlip = std::abs(velocity.z) > 1.0f ? std::atan2(velocity.x, std::abs(velocity.z)) : 0.0f;
    mTelemetry.acceleration = InverseRotate(state.orientation, mAcceleration);
    mTelemetry.yawRate = Dot(state.angularVelocity, Rotate(state.orientation, kUp));
    mTelemetry.roll = std::asin(std::clamp(left.y, -1.0f, 1.0f));
    mTelemetry.pitch = -std::asin(std::clamp(forward.y, -1.0f, 1.0f));
    const Vec3 spin = InverseRotate(state.orientation, state.angularVelocity);
    float energy =
        0.5f * state.mass * Dot(state.velocity, state.velocity) + 0.5f * Dot(spin, Scale(state.inertia, spin));
    for (int i = 0; i < kCarWheels; ++i)
    {
        const Wheel& wheel = mWheels[i];
        energy += 0.5f * Axle(i).wheelInertia * wheel.spin * wheel.spin +
                  0.5f * Axle(i).suspension.unsprungMass * wheel.travelRate * wheel.travelRate;
    }
    mTelemetry.kineticEnergy = energy;

    body.AllowSleep(AtRest(state));
}

void Car::Substep(const BodyState& state, Vec3 origin, float dt, Vec3& force, Vec3& torque)
{
    if (mController)
    {
        mController->Control(mTelemetry, dt, mControls);
    }
    const CarControls controls = mControls;
    mControls.shift = 0; // asked once

    const Quat orientation = state.orientation;
    const Vec3 up = Rotate(orientation, kUp);
    const Vec3 left = Rotate(orientation, kLeft);
    const Vec3 forward = Rotate(orientation, kForward);
    const Vec3 spin = state.angularVelocity;

    struct Contact
    {
        bool touching = false;
        Vec3 arm;   // the wheel's centre from the centre of mass, world axes
        Vec3 point; // the contact from the centre of mass
        Vec3 normal, forward, left;
        float load = 0.0f;
        float forwardSpeed = 0.0f;
        TyreForces forces;
    };
    Contact contacts[kCarWheels];
    DrivenWheel driven[kCarWheels];
    const float brakeFollow = 1.0f - std::exp(-dt / std::max(mSetup.brakes.responseTime, 1e-4f));
    const float steerTan =
        std::tan(std::clamp(controls.steer, -mSetup.steering.maxAngle, mSetup.steering.maxAngle) + mSteerCompliance);
    const float gravityAlong = Dot(kGravity, up);
    float brakeDemand = 0.0f;

    for (int i = 0; i < kCarWheels; ++i)
    {
        Wheel& wheel = mWheels[i];
        const AxleSetup& axle = Axle(i);
        const Tyre& tyre = mTyres[i / 2];
        const TyreSetup& tyreSetup = axle.tyre;
        Contact& contact = contacts[i];
        WheelTelemetry& telemetry = mTelemetry.wheels[i];

        // Where the wheel points: steering with its Ackermann geometry, toe, and camber as the links hold it.
        float steer = -wheel.side * axle.suspension.toe;
        if (i < 2)
        {
            const float inner = wheel.side * mSetup.steering.ackermann * 0.5f * axle.track / mSetup.wheelbase;
            steer += std::atan(steerTan / (1.0f - inner * steerTan));
        }
        const float camber = wheel.side * (axle.suspension.camber + axle.suspension.camberGain * wheel.travel);
        const float cosCamber = std::cos(camber);
        const Vec3 axis =
            Rotate(orientation, {cosCamber * std::cos(steer), -std::sin(camber), -cosCamber * std::sin(steer)});

        contact.arm = Rotate(orientation, wheel.design + kUp * wheel.travel);
        const Vec3 centreVelocity = state.velocity + Cross(spin, contact.arm) + up * wheel.travelRate;

        const float demand =
            std::max(controls.brakeTorque[i], 0.0f) +
            (i >= 2 ? std::clamp(controls.handbrake, 0.0f, 1.0f) * mSetup.brakes.handbrakeTorque : 0.0f);
        brakeDemand += demand;
        wheel.brake += (demand - wheel.brake) * brakeFollow;

        DrivenWheel& turned = driven[i];
        turned.inertia = axle.wheelInertia;
        turned.speed = wheel.spin;
        turned.brake = wheel.brake;

        if (wheel.ground)
        {
            const Vec3 normal = wheel.groundNormal;
            const float rough = mSetup.roadTexture
                                    ? RoughnessAt(wheel.surface, origin.x + state.position.x + contact.arm.x,
                                                  origin.z + state.position.z + contact.arm.z)
                                    : 0.0f;
            const float height = Dot(state.position + contact.arm - wheel.groundPoint, normal) - rough;
            const float closing = (wheel.touching ? (rough - wheel.roughness) / dt : 0.0f) -
                                  Dot(centreVelocity - wheel.groundVelocity, normal);
            wheel.roughness = rough;
            contact.load = tyre.Load(tyreSetup.radius - height, closing);
            if (contact.load > 0.0f)
            {
                contact.touching = true;
                contact.normal = normal;
                contact.forward = Normalize(Cross(axis, normal));
                contact.left = Cross(normal, contact.forward);
                contact.point = contact.arm - normal * height;
                const Vec3 patchVelocity =
                    centreVelocity + Cross(spin, contact.point - contact.arm) - wheel.groundVelocity;
                contact.forwardSpeed = Dot(patchVelocity, contact.forward);
                const TyreMotion motion{.load = contact.load,
                                        .forwardSpeed = contact.forwardSpeed,
                                        .lateralSpeed = Dot(patchVelocity, contact.left),
                                        .rollingSpeed = wheel.spin * tyreSetup.rollingRadius,
                                        .camber = -std::asin(std::clamp(Dot(axis, normal), -1.0f, 1.0f)),
                                        .surface = wheel.surface};
                contact.forces = tyre.Step(wheel.tyre, motion, dt);
                turned.torque = -contact.forces.longitudinal * tyreSetup.rollingRadius;
                turned.damping = contact.forces.longitudinalDamping * tyreSetup.rollingRadius * tyreSetup.rollingRadius;
                turned.targetSpeed = contact.forwardSpeed / tyreSetup.rollingRadius;
                turned.brake += tyre.RollingResistance(contact.load, contact.forwardSpeed, wheel.surface);
            }
        }
        wheel.touching = contact.touching;
        if (!contact.touching)
        {
            wheel.tyre = {};
        }
        telemetry.contact = contact.touching;
        telemetry.surface = wheel.surface;
        telemetry.load = contact.load;
        telemetry.steer = steer;
        telemetry.camber = camber;
        telemetry.groundSpeed = contact.forwardSpeed;
        telemetry.slipRatio = contact.forces.slipRatio;
        telemetry.slipAngle = contact.forces.slipAngle;
        telemetry.sliding = contact.forces.sliding;
        telemetry.contactPoint = origin + state.position + contact.point;
        telemetry.contactNormal = contact.normal;
    }

    // Engine, clutch, gears, differentials and brakes turn the wheels. A driver who holds the car on the
    // brake does not have the clutch creep against it.
    const DrivetrainControls drive{.throttle = controls.throttle,
                                   .select = controls.select,
                                   .manual = controls.manual,
                                   .shift = controls.shift,
                                   .holding = brakeDemand > kHoldTorque,
                                   .cut = controls.engineCut};
    mDrivetrain.Step(drive, driven, dt);

    force = {};
    torque = {};
    float steeringTorque = 0.0f;
    bool airborne = true;
    // Opposite ends of the same bar must use the same pair of displacements.
    const float travelBefore[] = {mWheels[0].travel, mWheels[1].travel, mWheels[2].travel, mWheels[3].travel};
    for (int i = 0; i < kCarWheels; ++i)
    {
        Wheel& wheel = mWheels[i];
        const AxleSetup& axle = Axle(i);
        const SuspensionSetup& suspension = axle.suspension;
        Contact& contact = contacts[i];
        WheelTelemetry& telemetry = mTelemetry.wheels[i];

        wheel.spin = driven[i].speed;
        wheel.rotation = std::fmod(wheel.rotation + wheel.spin * dt, kTwoPi);

        // What the road does to the tyre: all of it reaches the body through wheel and links, except what
        // it takes to move the wheel's own mass along its travel.
        Vec3 road;
        float jack = 0.0f;
        if (contact.touching)
        {
            airborne = false;
            Tyre::Finish(contact.forces, contact.forwardSpeed, wheel.spin * axle.tyre.rollingRadius);
            const Vec3 along = contact.normal * contact.load + contact.forward * contact.forces.longitudinal;
            const Vec3 across = contact.left * contact.forces.lateral;
            road = along + across;
            force += road;
            // The lateral force acts behind the contact's centre by the pneumatic trail.
            torque +=
                Cross(contact.point, along) + Cross(contact.point - contact.forward * contact.forces.trail, across);
            const Vec3 grip = road - contact.normal * contact.load;
            const float gripForward = Dot(grip, forward);
            jack = gripForward * (gripForward < 0.0f ? wheel.jackBraking : wheel.jackDriving) +
                   Dot(grip, left) * wheel.jackLateral;
            if (i < 2)
            {
                steeringTorque -= contact.forces.lateral * (contact.forces.trail + mSetup.steering.casterTrail);
            }
        }

        // The wheel between tyre and suspension, in the frame of a body that is itself accelerating.
        const float other = travelBefore[i ^ 1];
        const float bar = suspension.antiRollRate / (axle.track * axle.track) * (wheel.travel - other);
        const float apart = SuspensionForce(suspension, wheel.preload, wheel.travel, wheel.travelRate) + bar + jack;
        const float bodyAlong = Dot(mLinearAcceleration + Cross(mAngularAcceleration, contact.arm), up);
        float rate =
            wheel.travelRate + ((Dot(road, up) - apart) / suspension.unsprungMass + gravityAlong - bodyAlong) * dt;
        float travel = wheel.travel + rate * dt;
        if (travel > suspension.bumpTravel)
        {
            travel = suspension.bumpTravel;
            rate = std::min(rate, 0.0f);
        }
        else if (travel < -suspension.droopTravel)
        {
            travel = -suspension.droopTravel;
            rate = std::max(rate, 0.0f);
        }
        const Vec3 taken = up * (suspension.unsprungMass * (rate - wheel.travelRate) / dt);
        wheel.travel = travel;
        wheel.travelRate = rate;
        force -= taken;
        torque -= Cross(contact.arm, taken);

        telemetry.spin = wheel.spin;
        telemetry.rotation = wheel.rotation;
        telemetry.travel = wheel.travel;
        telemetry.travelRate = wheel.travelRate;
        telemetry.brakeTorque = wheel.brake;
        telemetry.driveTorque = driven[i].driveTorque;
        telemetry.longitudinalForce = contact.forces.longitudinal;
        telemetry.lateralForce = contact.forces.lateral;
    }

    // The steering gives way to the moment of the front tyres.
    mSteerCompliance +=
        (steeringTorque / mSetup.steering.stiffness - mSteerCompliance) * (1.0f - std::exp(-dt / kComplianceTime));

    // The air: drag along and across the body at the height of its centre of pressure, lift at each axle.
    const Vec3 wind = InverseRotate(orientation, state.velocity);
    const float pressure = 0.5f * kAirDensity * Length(wind);
    const AeroSetup& aero = mSetup.aero;
    const Vec3 drag =
        Rotate(orientation, {-pressure * aero.sideArea * wind.x, 0.0f, -pressure * aero.dragArea * wind.z});
    const float lift = 0.5f * kAirDensity * wind.z * wind.z;
    force += drag + up * (lift * (aero.liftAreaFront + aero.liftAreaRear));
    torque += Cross(up * (aero.pressureHeight - mSetup.centreOfMassHeight), drag) +
              Cross(forward * mWheels[0].design.z, up * (lift * aero.liftAreaFront)) +
              Cross(forward * mWheels[2].design.z, up * (lift * aero.liftAreaRear));

    // What a controller needs fresh at the car's next step.
    const Vec3 velocity = InverseRotate(orientation, state.velocity);
    mTelemetry.speed = velocity.z;
    mTelemetry.sideSpeed = velocity.x;
    mTelemetry.yawRate = Dot(spin, up);
    mTelemetry.acceleration = InverseRotate(orientation, kGravity + force / state.mass);
    mTelemetry.steer = controls.steer;
    mTelemetry.steeringWheel = controls.steer * mSetup.steering.ratio;
    mTelemetry.steeringTorque = steeringTorque;
    mTelemetry.engineSpeed = mDrivetrain.EngineSpeed();
    mTelemetry.engineTorque = mDrivetrain.EngineTorque();
    mTelemetry.throttle = mDrivetrain.Throttle();
    mTelemetry.gear = mDrivetrain.Gear();
    mTelemetry.shifting = mDrivetrain.Shifting();
    mTelemetry.clutchLocked = mDrivetrain.ClutchLocked();
    mTelemetry.airborne = airborne;
}

} // namespace air::physics::road
