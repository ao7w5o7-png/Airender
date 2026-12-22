#pragma once

// A character's insides: the library's own, and what our way of walking keeps between steps.

#include "WorldImpl.h"

#include "air/physics/Character.h"

#include <Jolt/Physics/Character/CharacterVirtual.h>

namespace air::physics
{

struct Character::Impl final : public JPH::CharacterContactListener
{
    Impl(World& owner, const CharacterDesc& characterDesc);
    ~Impl() override;

    // One step of kStepSeconds: called by the world, before its bodies move.
    void Step();
    void Push(Vec3 meant);
    void Settle();
    void Refresh();
    float SpeedOf(Gait gait) const;
    void Meet(const JPH::CharacterContact& contact, JPH::CharacterContactSettings& settings);
    void OnContactAdded(const JPH::CharacterVirtual* character, const JPH::CharacterContact& contact,
                        JPH::CharacterContactSettings& settings) override;
    void OnContactPersisted(const JPH::CharacterVirtual* character, const JPH::CharacterContact& contact,
                            JPH::CharacterContactSettings& settings) override;

    World& ownerWorld;
    World::Impl& world;
    CharacterDesc desc;
    detail::MaskBroadPhaseFilter broadPhaseFilter;
    detail::MaskObjectFilter objectFilter;
    JPH::Ref<JPH::CharacterVirtual> character;
    JPH::CharacterVirtual::ExtendedUpdateSettings update;
    CharacterInput input;
    CharacterState state;
    Vec3 previous;          // the feet at the start of the last step
    Vec3 velocity;          // what it moves with, m/s (the library's own holds what it was told to try)
    Vec3 walk;              // its own velocity over the ground, horizontal, m/s
    float jumpSpeed = 0.0f; // m/s
    bool grounded = false;  // it stood on something when the last step began
    BodyId struckBy;        // of the step being made
    float struckSpeed = 0.0f;
};

} // namespace air::physics
