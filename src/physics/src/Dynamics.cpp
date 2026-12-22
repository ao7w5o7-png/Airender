#include "air/physics/Dynamics.h"

namespace air::physics
{
namespace
{
// The angular velocity gained from an angular impulse or a torque over a step: the inertia is diagonal in
// the body's frame.
Vec3 AngularResponse(const BodyState& state, Vec3 world)
{
    const Vec3 body = InverseRotate(state.orientation, world);
    return Rotate(state.orientation, {body.x / state.inertia.x, body.y / state.inertia.y, body.z / state.inertia.z});
}
} // namespace

void FreeBody::AddImpulse(Vec3 impulseWorld, Vec3 pointWorld)
{
    mState.velocity += impulseWorld / mState.mass;
    mState.angularVelocity += AngularResponse(mState, Cross(pointWorld - mState.position, impulseWorld));
}

void FreeBody::Integrate(float dt, Vec3 gravity)
{
    // The gyroscopic term keeps a spinning body's angular momentum, not its angular velocity.
    const Vec3 spin = InverseRotate(mState.orientation, mState.angularVelocity);
    const Vec3 gyroscopic = Rotate(mState.orientation, Cross(spin, Scale(mState.inertia, spin)));
    mState.velocity += (gravity + mForce / mState.mass) * dt;
    mState.angularVelocity += AngularResponse(mState, mTorque - gyroscopic) * dt;
    mState.position += mState.velocity * dt;
    mState.orientation = physics::Integrate(mState.orientation, mState.angularVelocity, dt);
    mForce = {};
    mTorque = {};
}

GroundHit FlatGround::CastRay(Vec3 origin, Vec3 direction, float maxDistance) const
{
    if (direction.y >= 0.0f || origin.y < mHeight)
    {
        return {};
    }
    const float distance = (mHeight - origin.y) / direction.y;
    if (distance > maxDistance)
    {
        return {};
    }
    return {
        .hit = true, .distance = distance, .point = origin + direction * distance, .normal = kUp, .surface = mSurface};
}

GroundHit FlatGround::CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const
{
    // The sphere's lowest point meets the plane first.
    GroundHit hit = CastRay(origin - kUp * radius, direction, maxDistance);
    return hit;
}

} // namespace air::physics
