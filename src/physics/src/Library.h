#pragma once

// Where air_physics meets the library behind it: its headers, the conversions between our types and its
// own, the materials that carry our surfaces, and its start-up. Private to src/physics/src.

#include "air/physics/Dynamics.h"
#include "air/physics/Math.h"
#include "air/physics/Shapes.h"

#include <Jolt/Jolt.h>

#include <Jolt/Physics/Body/MassProperties.h>
#include <Jolt/Physics/Collision/PhysicsMaterial.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>

namespace air::physics::detail
{

// Starts the library once for the process (allocator, type tables, the surfaces' materials). Safe from any
// thread; everything that touches the library calls it first.
void EnsureLibrary();

inline JPH::Vec3 ToJolt(Vec3 v)
{
    return JPH::Vec3(v.x, v.y, v.z);
}
inline Vec3 FromJolt(JPH::Vec3Arg v)
{
    return {v.GetX(), v.GetY(), v.GetZ()};
}
inline JPH::Quat ToJolt(Quat q)
{
    return JPH::Quat(q.x, q.y, q.z, q.w);
}
inline Quat FromJolt(JPH::QuatArg q)
{
    return {q.GetX(), q.GetY(), q.GetZ(), q.GetW()};
}

// The material that marks a shape or a triangle as a surface; one per surface for the whole process.
const JPH::PhysicsMaterial* MaterialOf(Surface surface);
// Any material of ours; what is not (the library's default) reads as concrete.
Surface SurfaceOf(const JPH::PhysicsMaterial* material);

struct ShapeAccess
{
    static const JPH::Shape* Get(const ShapeRef& ref) { return static_cast<const JPH::Shape*>(ref.mShape); }
    // Takes a reference of its own.
    static ShapeRef Make(const JPH::Shape* shape);
};

// How heavy a body is and how it resists turning, kg and kg m^2.
struct BodyMass
{
    float mass = 1.0f;
    JPH::Vec3 inertia = JPH::Vec3::sOne();   // about the body's own axes
    JPH::Vec3 moments = JPH::Vec3::sOne();   // about its principal axes
    JPH::Quat axes = JPH::Quat::sIdentity(); // from those to its own
};
BodyMass BodyMassOf(const JPH::Shape& shape, float mass);

} // namespace air::physics::detail
