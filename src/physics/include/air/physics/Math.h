#pragma once

// The physics library's vectors and rotations. Kept small on purpose: what dynamics models need to turn a
// body's state into forces.
//
// Axes are the renderer's world: metres, y up, right-handed. Its camera at yaw 0 looks along -z with +x on
// its right (renderer::Camera::Forward / Right), so a body that looks along +z, as the models do (glTF: +z
// front, +y up), has +x on its LEFT. A positive rotation about +y turns +z towards +x: to the left, counter-
// clockwise seen from above; so do a yaw rate and a steering angle counted about +y.
//
// An external 2D frame may be a mirror image of that (a positive heading turning right): map it into
// the world before it reaches this library. A heading h of such a frame is the
// rotation about +y by (phi - h), phi = atan2(forward.x, forward.z) the world direction of the frame's z
// axis: never feed such a heading to FromHeading.

#include <cmath>

namespace air::physics
{

struct Vec3
{
    float x = 0.0f, y = 0.0f, z = 0.0f;

    constexpr Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    constexpr Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    constexpr Vec3 operator-() const { return {-x, -y, -z}; }
    constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    constexpr Vec3& operator+=(Vec3 b) { return *this = *this + b; }
    constexpr Vec3& operator-=(Vec3 b) { return *this = *this - b; }
    constexpr Vec3& operator*=(float s) { return *this = *this * s; }
    constexpr bool operator==(const Vec3&) const = default;
};

constexpr Vec3 operator*(float s, Vec3 v)
{
    return v * s;
}
constexpr float Dot(Vec3 a, Vec3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
constexpr Vec3 Cross(Vec3 a, Vec3 b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
// Component-wise product: a diagonal inertia times an angular velocity in its frame.
constexpr Vec3 Scale(Vec3 a, Vec3 b)
{
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
inline float Length(Vec3 v)
{
    return std::sqrt(Dot(v, v));
}
// The zero vector stays zero.
inline Vec3 Normalize(Vec3 v)
{
    const float length = Length(v);
    return length > 0.0f ? v / length : Vec3{};
}

// The axes of a body's own frame: x to its left, y up, z forward. (There is no kRight: it was {1, 0, 0}, which
// is the left side; code that means the +x axis says kLeft, code that means the right side says -kLeft.)
inline constexpr Vec3 kLeft{1.0f, 0.0f, 0.0f};
inline constexpr Vec3 kUp{0.0f, 1.0f, 0.0f};
inline constexpr Vec3 kForward{0.0f, 0.0f, 1.0f};

// A unit quaternion: the rotation from a body's frame to the world.
struct Quat
{
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;

    constexpr bool operator==(const Quat&) const = default;
};

// The rotation b followed by a.
constexpr Quat operator*(Quat a, Quat b)
{
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
constexpr Quat Conjugate(Quat q)
{
    return {-q.x, -q.y, -q.z, q.w};
}
inline Quat Normalize(Quat q)
{
    const float length = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return length > 0.0f ? Quat{q.x / length, q.y / length, q.z / length, q.w / length} : Quat{};
}
// Body to world.
constexpr Vec3 Rotate(Quat q, Vec3 v)
{
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = Cross(u, v) * 2.0f;
    return v + t * q.w + Cross(u, t);
}
// World to body.
constexpr Vec3 InverseRotate(Quat q, Vec3 v)
{
    return Rotate(Conjugate(q), v);
}
// The axis must have unit length.
inline Quat FromAxisAngle(Vec3 axis, float radians)
{
    const float s = std::sin(0.5f * radians);
    return {axis.x * s, axis.y * s, axis.z * s, std::cos(0.5f * radians)};
}
// The rotation about +y by an angle: a body turned by it looks along (sin a, 0, cos a). Positive turns left.
inline Quat FromHeading(float radians)
{
    return FromAxisAngle(kUp, radians);
}
// The orientation after turning for dt at a world angular velocity (rad/s).
inline Quat Integrate(Quat q, Vec3 angularVelocity, float dt)
{
    const float angle = Length(angularVelocity) * dt;
    if (angle < 1e-9f)
    {
        return q;
    }
    return Normalize(FromAxisAngle(Normalize(angularVelocity), angle) * q);
}

// Where a body is: a point of its frame p is at position + Rotate(orientation, p).
struct Pose
{
    Vec3 position;
    Quat orientation;
};
constexpr Vec3 ToWorld(const Pose& pose, Vec3 bodyPoint)
{
    return pose.position + Rotate(pose.orientation, bodyPoint);
}
constexpr Vec3 ToBody(const Pose& pose, Vec3 worldPoint)
{
    return InverseRotate(pose.orientation, worldPoint - pose.position);
}
// The pose of a frame given in another: parent * child.
constexpr Pose operator*(const Pose& parent, const Pose& child)
{
    return {ToWorld(parent, child.position), parent.orientation * child.orientation};
}
constexpr Pose Inverse(const Pose& pose)
{
    return {InverseRotate(pose.orientation, -pose.position), Conjugate(pose.orientation)};
}
// Between two poses of one body a step apart, t in 0 .. 1: what rendering draws between simulation steps.
inline Pose Interpolate(const Pose& a, const Pose& b, float t)
{
    // The shorter way round; a normalised blend is exact enough over one step's rotation.
    const float dot = a.orientation.x * b.orientation.x + a.orientation.y * b.orientation.y +
                      a.orientation.z * b.orientation.z + a.orientation.w * b.orientation.w;
    const float tb = dot < 0.0f ? -t : t;
    const float ta = 1.0f - t;
    return {a.position + (b.position - a.position) * t,
            Normalize(Quat{ta * a.orientation.x + tb * b.orientation.x, ta * a.orientation.y + tb * b.orientation.y,
                           ta * a.orientation.z + tb * b.orientation.z, ta * a.orientation.w + tb * b.orientation.w})};
}

} // namespace air::physics
