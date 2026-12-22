#pragma once

// The seam between the rigid-body world and the models that drive bodies through it: a car on its tyres, a
// hull in the water, a wing in the air. A model reads a body's state and adds forces; it never moves the
// body itself. The world implements Body and GroundProbe; callers supply a WaterSurface for water height
// and velocity. Tests use the stand-ins at the end of this file, so every model runs headless on its own.

#include "air/core/Types.h"
#include "air/physics/Math.h"

#include <cstddef>

namespace air::physics
{

// What the ground is made of: grip, rolling resistance, sound and marks follow from it.
enum class Surface : u8
{
    Tarmac,
    WetTarmac,
    Concrete,
    Gravel,
    Dirt,
    Grass,
    Sand,
    Wood,
    Metal,
    Rock,
    Mud,
    Snow,
    Count
};

struct BodyState
{
    Vec3 position;                  // the centre of mass in the world, m
    Quat orientation;               // body to world
    Vec3 velocity;                  // of the centre of mass, world, m/s
    Vec3 angularVelocity;           // world, rad/s
    float mass = 1.0f;              // kg
    Vec3 inertia{1.0f, 1.0f, 1.0f}; // principal moments about the centre of mass along the body's axes, kg m^2
};

constexpr Pose PoseOf(const BodyState& state)
{
    return {state.position, state.orientation};
}
// The velocity of the body's material at a world point, m/s.
constexpr Vec3 VelocityAt(const BodyState& state, Vec3 worldPoint)
{
    return state.velocity + Cross(state.angularVelocity, worldPoint - state.position);
}

// A rigid body as a model sees it. Forces and torques add up over one substep and are cleared by it.
class Body
{
public:
    virtual const BodyState& State() const = 0;
    virtual void AddForce(Vec3 forceWorld) = 0;                      // N, at the centre of mass
    virtual void AddForce(Vec3 forceWorld, Vec3 pointWorld) = 0;     // N, at a world point
    virtual void AddTorque(Vec3 torqueWorld) = 0;                    // N m
    virtual void AddImpulse(Vec3 impulseWorld, Vec3 pointWorld) = 0; // N s, at once

    // Rest. A body with a model stays awake, and its model is stepped, as long as the model does not say
    // otherwise: a model that knows it stands still (no throttle, wheels stopped) may let the world put the
    // body to sleep once it has not moved for half a second. Asleep, the body's energy is exactly zero and
    // the forces the model adds are dropped; the model is still stepped, and AllowSleep(false) or an impulse
    // wakes the body within the same substep.
    virtual void AllowSleep(bool allow) { (void)allow; }
    virtual bool Asleep() const { return false; }

protected:
    ~Body() = default;
};

struct GroundHit
{
    bool hit = false;
    float distance = 0.0f; // along the cast, m
    Vec3 point;            // world
    Vec3 normal;           // world, unit, towards the caster
    Surface surface = Surface::Tarmac;
    Vec3 velocity; // of what was hit, at the point, m/s (a deck, another car's roof)
};

// What is under a wheel, a foot or a float strut.
class GroundProbe
{
public:
    // The direction must have unit length.
    virtual GroundHit CastRay(Vec3 origin, Vec3 direction, float maxDistance) const = 0;
    // A sphere swept along the direction: a tyre meets a kerb before its centre line does.
    virtual GroundHit CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const = 0;

protected:
    ~GroundProbe() = default;
};

struct WaterSample
{
    float height = 0.0f;           // of the surface above the world's zero, m
    Vec3 normal{0.0f, 1.0f, 0.0f}; // world, unit
    Vec3 velocity;                 // of the water at the surface, m/s
};

// The sea as dynamics see it: the same waves the renderer draws.
class WaterSurface
{
public:
    virtual WaterSample Sample(float x, float z, double time) const = 0;
    // Many points at one time; an implementation that can share work overrides this.
    virtual void Sample(const Vec3* points, size_t count, double time, WaterSample* samples) const
    {
        for (size_t i = 0; i < count; ++i)
        {
            samples[i] = Sample(points[i].x, points[i].z, time);
        }
    }

protected:
    ~WaterSurface() = default;
};

// A model that turns state into forces. The world calls Step before each of its substeps, on the stepping
// thread, in the order the models were added: the same inputs give the same run.
class Dynamics
{
public:
    virtual ~Dynamics() = default;
    // dt: the substep, s. time: the simulation's clock at the substep's start, s.
    virtual void Step(Body& body, float dt, double time) = 0;
};

inline constexpr Vec3 kGravity{0.0f, -9.80665f, 0.0f}; // m/s^2

// A rigid body integrated on its own (semi-implicit Euler, gravity, no collisions): the world's stand-in
// in the tests of dynamics models.
class FreeBody final : public Body
{
public:
    explicit FreeBody(const BodyState& state) : mState(state) {}

    const BodyState& State() const override { return mState; }
    BodyState& State() { return mState; }
    void AddForce(Vec3 forceWorld) override { mForce += forceWorld; }
    void AddForce(Vec3 forceWorld, Vec3 pointWorld) override
    {
        mForce += forceWorld;
        mTorque += Cross(pointWorld - mState.position, forceWorld);
    }
    void AddTorque(Vec3 torqueWorld) override { mTorque += torqueWorld; }
    void AddImpulse(Vec3 impulseWorld, Vec3 pointWorld) override;
    // Advances by dt under the forces added since the last call, then clears them.
    void Integrate(float dt, Vec3 gravity = kGravity);

private:
    BodyState mState;
    Vec3 mForce;
    Vec3 mTorque;
};

// Flat ground at a height, of one surface, at rest.
class FlatGround final : public GroundProbe
{
public:
    explicit FlatGround(float height = 0.0f, Surface surface = Surface::Tarmac) : mHeight(height), mSurface(surface) {}

    GroundHit CastRay(Vec3 origin, Vec3 direction, float maxDistance) const override;
    GroundHit CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const override;

private:
    float mHeight;
    Surface mSurface;
};

// Still water at a height.
class StillWater final : public WaterSurface
{
public:
    explicit StillWater(float height = 0.0f) : mHeight(height) {}

    WaterSample Sample(float, float, double) const override { return {.height = mHeight}; }

private:
    float mHeight;
};

} // namespace air::physics
