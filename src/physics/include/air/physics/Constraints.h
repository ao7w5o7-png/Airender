#pragma once

// Joints between two bodies, or between a body and the world (an invalid id on either side). Small on
// purpose: doors, trailers and mooring lines come later. Points and axes are given in the world, at the
// bodies' poses of the moment the joint is made; a joint goes when either of its bodies is destroyed.
// Angles and travels are b's against a: hang a door on the world as b, and its angle is the door's.

#include "air/core/Types.h"
#include "air/physics/Math.h"
#include "air/physics/World.h"

namespace air::physics
{

struct ConstraintId
{
    u32 value = ~0u;

    constexpr bool IsValid() const { return value != ~0u; }
    constexpr bool operator==(const ConstraintId&) const = default;
};

// Holds two bodies as they are to each other now.
struct FixedDesc
{
    BodyId a, b;
};

// Lets the bodies turn about an axis through a point.
struct HingeDesc
{
    BodyId a, b;
    Vec3 point;                  // world, m
    Vec3 axis{0.0f, 1.0f, 0.0f}; // world, unit
    // The angle of b against a about the axis, zero as made: minAngle <= 0 <= maxAngle. Beyond +-pi: free.
    float minAngle = -4.0f;         // rad
    float maxAngle = 4.0f;          // rad
    float maxFrictionTorque = 0.0f; // N m
};

// Lets the bodies slide along an axis.
struct SliderDesc
{
    BodyId a, b;
    Vec3 axis{1.0f, 0.0f, 0.0f}; // world, unit
    // The travel of b against a along the axis, zero as made: minDistance <= 0 <= maxDistance.
    float minDistance = -1e30f;    // m
    float maxDistance = 1e30f;     // m
    float maxFrictionForce = 0.0f; // N
};

// Keeps two points between two distances apart: a rod, or a line that only pulls (minDistance 0).
struct DistanceDesc
{
    BodyId a, b;
    Vec3 pointA, pointB; // world, m
    // Negative: the distance between the points as made.
    float minDistance = -1.0f; // m
    float maxDistance = -1.0f; // m
    // A soft limit: a spring of this frequency (Hz) and damping ratio; zero: rigid.
    float frequency = 0.0f;
    float damping = 0.0f;
};

ConstraintId AddFixed(World& world, const FixedDesc& desc);
ConstraintId AddHinge(World& world, const HingeDesc& desc);
ConstraintId AddSlider(World& world, const SliderDesc& desc);
ConstraintId AddDistance(World& world, const DistanceDesc& desc);
void RemoveConstraint(World& world, ConstraintId constraint);
bool IsValid(const World& world, ConstraintId constraint);

// A hinge's motor drives towards an angular velocity (rad/s) with at most a torque (N m); zero torque
// switches it off. Its angle (rad) is that of the limits.
void SetHingeMotor(World& world, ConstraintId hinge, float targetVelocity, float maxTorque);
float HingeAngle(const World& world, ConstraintId hinge);
// A slider's motor drives towards a velocity (m/s) with at most a force (N); zero force switches it off.
void SetSliderMotor(World& world, ConstraintId slider, float targetVelocity, float maxForce);
float SliderPosition(const World& world, ConstraintId slider);

} // namespace air::physics
