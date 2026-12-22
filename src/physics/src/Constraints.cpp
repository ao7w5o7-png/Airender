#include "air/physics/Constraints.h"

#include "WorldImpl.h"

#include "air/core/Log.h"

#include <Jolt/Physics/Constraints/DistanceConstraint.h>
#include <Jolt/Physics/Constraints/FixedConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SliderConstraint.h>

#include <algorithm>

namespace air::physics
{
using detail::ToJolt;

namespace
{
enum Kind : u8
{
    Fixed,
    Hinge,
    Slider,
    Distance
};

constexpr float kPi = 3.14159265358979f;

// The two bodies of a joint; an invalid id stands for the world. False when an id is stale or nothing
// could move.
bool BodiesOf(World::Impl& impl, BodyId a, BodyId b, JPH::Body*& bodyA, JPH::Body*& bodyB)
{
    bodyA = a.IsValid() ? impl.TryGet(a) : &JPH::Body::sFixedToWorld;
    bodyB = b.IsValid() ? impl.TryGet(b) : &JPH::Body::sFixedToWorld;
    if (bodyA == nullptr || bodyB == nullptr || bodyA == bodyB || (bodyA->IsStatic() && bodyB->IsStatic()))
    {
        AIR_LOG(Error, "Physics", "a joint needs two different bodies, one of them not static");
        return false;
    }
    return true;
}

ConstraintId Add(World::Impl& impl, JPH::TwoBodyConstraint* constraint, Kind kind)
{
    u32 index;
    if (!impl.freeJoints.empty())
    {
        index = impl.freeJoints.back();
        impl.freeJoints.pop_back();
    }
    else
    {
        index = u32(impl.joints.size());
        if (index >= 0xffffu)
        {
            AIR_LOG(Error, "Physics", "too many joints");
            JPH::Ref<JPH::TwoBodyConstraint> release(constraint);
            return {};
        }
        impl.joints.emplace_back();
    }
    detail::Joint& joint = impl.joints[index];
    joint.constraint = constraint;
    joint.kind = kind;
    impl.system.AddConstraint(constraint);
    impl.Bodies().ActivateConstraint(constraint);
    return {(u32(joint.generation) << 16) | index};
}

detail::Joint* Find(const World::Impl& impl, ConstraintId id, int kind = -1)
{
    const u32 index = id.value & 0xffffu;
    if (!id.IsValid() || index >= impl.joints.size())
    {
        return nullptr;
    }
    // The table is the world's own: finding a joint through a const world changes nothing of it.
    detail::Joint& joint = const_cast<detail::Joint&>(impl.joints[index]);
    const bool found =
        joint.constraint != nullptr && joint.generation == (id.value >> 16) && (kind < 0 || joint.kind == kind);
    return found ? &joint : nullptr;
}

void Release(World::Impl& impl, u32 index)
{
    detail::Joint& joint = impl.joints[index];
    impl.Bodies().ActivateConstraint(joint.constraint); // what it held may fall
    impl.system.RemoveConstraint(joint.constraint);
    joint.constraint = nullptr;
    ++joint.generation;
    impl.freeJoints.push_back(index);
}
} // namespace

void World::Impl::RemoveJointsOf(const JPH::Body& body)
{
    for (u32 index = 0; index < joints.size(); ++index)
    {
        const detail::Joint& joint = joints[index];
        if (joint.constraint != nullptr &&
            (joint.constraint->GetBody1() == &body || joint.constraint->GetBody2() == &body))
        {
            Release(*this, index);
        }
    }
}

ConstraintId AddFixed(World& world, const FixedDesc& desc)
{
    World::Impl& impl = world.GetImpl();
    JPH::Body *a, *b;
    if (!BodiesOf(impl, desc.a, desc.b, a, b))
    {
        return {};
    }
    JPH::FixedConstraintSettings settings;
    settings.SetEmbedded();
    settings.mAutoDetectPoint = true;
    return Add(impl, settings.Create(*a, *b), Kind::Fixed);
}

ConstraintId AddHinge(World& world, const HingeDesc& desc)
{
    World::Impl& impl = world.GetImpl();
    JPH::Body *a, *b;
    if (!BodiesOf(impl, desc.a, desc.b, a, b))
    {
        return {};
    }
    JPH::HingeConstraintSettings settings;
    settings.SetEmbedded();
    const JPH::Vec3 axis = ToJolt(Normalize(desc.axis));
    settings.mPoint1 = settings.mPoint2 = ToJolt(desc.point);
    settings.mHingeAxis1 = settings.mHingeAxis2 = axis;
    settings.mNormalAxis1 = settings.mNormalAxis2 = axis.GetNormalizedPerpendicular();
    settings.mLimitsMin = std::clamp(desc.minAngle, -kPi, 0.0f);
    settings.mLimitsMax = std::clamp(desc.maxAngle, 0.0f, kPi);
    settings.mMaxFrictionTorque = std::max(desc.maxFrictionTorque, 0.0f);
    return Add(impl, settings.Create(*a, *b), Kind::Hinge);
}

ConstraintId AddSlider(World& world, const SliderDesc& desc)
{
    World::Impl& impl = world.GetImpl();
    JPH::Body *a, *b;
    if (!BodiesOf(impl, desc.a, desc.b, a, b))
    {
        return {};
    }
    JPH::SliderConstraintSettings settings;
    settings.SetEmbedded();
    settings.mAutoDetectPoint = true;
    settings.SetSliderAxis(ToJolt(Normalize(desc.axis)));
    settings.mLimitsMin = std::min(desc.minDistance, 0.0f);
    settings.mLimitsMax = std::max(desc.maxDistance, 0.0f);
    settings.mMaxFrictionForce = std::max(desc.maxFrictionForce, 0.0f);
    return Add(impl, settings.Create(*a, *b), Kind::Slider);
}

ConstraintId AddDistance(World& world, const DistanceDesc& desc)
{
    World::Impl& impl = world.GetImpl();
    JPH::Body *a, *b;
    if (!BodiesOf(impl, desc.a, desc.b, a, b))
    {
        return {};
    }
    JPH::DistanceConstraintSettings settings;
    settings.SetEmbedded();
    settings.mPoint1 = ToJolt(desc.pointA);
    settings.mPoint2 = ToJolt(desc.pointB);
    settings.mMinDistance = desc.minDistance;
    settings.mMaxDistance = desc.maxDistance;
    if (desc.frequency > 0.0f)
    {
        settings.mLimitsSpringSettings =
            JPH::SpringSettings(JPH::ESpringMode::FrequencyAndDamping, desc.frequency, std::max(desc.damping, 0.0f));
    }
    return Add(impl, settings.Create(*a, *b), Kind::Distance);
}

void RemoveConstraint(World& world, ConstraintId constraint)
{
    World::Impl& impl = world.GetImpl();
    if (Find(impl, constraint) != nullptr)
    {
        Release(impl, constraint.value & 0xffffu);
    }
}

bool IsValid(const World& world, ConstraintId constraint)
{
    return Find(world.GetImpl(), constraint) != nullptr;
}

void SetHingeMotor(World& world, ConstraintId hinge, float targetVelocity, float maxTorque)
{
    World::Impl& impl = world.GetImpl();
    if (const detail::Joint* joint = Find(impl, hinge, Kind::Hinge))
    {
        JPH::HingeConstraint* constraint = static_cast<JPH::HingeConstraint*>(joint->constraint.GetPtr());
        constraint->GetMotorSettings().SetTorqueLimit(std::max(maxTorque, 0.0f));
        constraint->SetTargetAngularVelocity(targetVelocity);
        constraint->SetMotorState(maxTorque > 0.0f ? JPH::EMotorState::Velocity : JPH::EMotorState::Off);
        impl.Bodies().ActivateConstraint(constraint);
    }
}

float HingeAngle(const World& world, ConstraintId hinge)
{
    const detail::Joint* joint = Find(world.GetImpl(), hinge, Kind::Hinge);
    return joint != nullptr ? static_cast<const JPH::HingeConstraint*>(joint->constraint.GetPtr())->GetCurrentAngle()
                            : 0.0f;
}

void SetSliderMotor(World& world, ConstraintId slider, float targetVelocity, float maxForce)
{
    World::Impl& impl = world.GetImpl();
    if (const detail::Joint* joint = Find(impl, slider, Kind::Slider))
    {
        JPH::SliderConstraint* constraint = static_cast<JPH::SliderConstraint*>(joint->constraint.GetPtr());
        constraint->GetMotorSettings().SetForceLimit(std::max(maxForce, 0.0f));
        constraint->SetTargetVelocity(targetVelocity);
        constraint->SetMotorState(maxForce > 0.0f ? JPH::EMotorState::Velocity : JPH::EMotorState::Off);
        impl.Bodies().ActivateConstraint(constraint);
    }
}

float SliderPosition(const World& world, ConstraintId slider)
{
    const detail::Joint* joint = Find(world.GetImpl(), slider, Kind::Slider);
    return joint != nullptr
               ? static_cast<const JPH::SliderConstraint*>(joint->constraint.GetPtr())->GetCurrentPosition()
               : 0.0f;
}

} // namespace air::physics
