#include "air/physics/Character.h"

#include "CharacterImpl.h"
#include "WorldImpl.h"

#include "air/core/Assert.h"

#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>

#include <algorithm>
#include <cmath>

namespace air::physics
{
using detail::FromJolt;
using detail::ToJolt;

namespace
{
// The library keeps a character this far from what it walks on and along (it sweeps a shape that touches
// nothing, which is cheaper and does not get stuck): the swept capsule is smaller by it, so the person's own
// size is where the world stops them.
constexpr float kPadding = 0.02f; // m
// Steps and slopes drawn at the limit must pass: a little more than the brief's 0.3 m and 45 degrees.
constexpr float kStepGrace = 0.05f;    // m
constexpr float kSlopeGrace = 0.0087f; // rad: half a degree

// The layers a character is stopped by: the world, props, vehicles, bodies in its own layer and the bodies
// of other characters. Not debris, not sensors (they find its body).
constexpr LayerMask kCharacterCollides =
    MaskOf(Layer::Static) | MaskOf(Layer::Dynamic) | MaskOf(Layer::Character) | MaskOf(Layer::Vehicle);

Vec3 Horizontal(Vec3 v)
{
    return {v.x, 0.0f, v.z};
}

// a moved towards b by at most `step`.
Vec3 Towards(Vec3 a, Vec3 b, float step)
{
    const Vec3 delta = b - a;
    const float distance = Length(delta);
    return distance <= step ? b : a + delta * (step / distance);
}

// A capsule standing on the origin of its frame, lowered by `drop`.
JPH::RefConst<JPH::Shape> StandingCapsule(float height, float radius, float drop)
{
    const float halfHeight = std::max(0.5f * height - radius, 0.01f);
    JPH::RotatedTranslatedShapeSettings settings(JPH::Vec3(0.0f, halfHeight + radius - drop, 0.0f),
                                                 JPH::Quat::sIdentity(), new JPH::CapsuleShape(halfHeight, radius));
    settings.SetEmbedded();
    return settings.Create().Get();
}
} // namespace

Character::Impl::Impl(World& owner, const CharacterDesc& characterDesc)
    : ownerWorld(owner), world(owner.GetImpl()), desc(characterDesc), broadPhaseFilter(kCharacterCollides),
      objectFilter(kCharacterCollides)
{
    desc.radius = std::max(desc.radius, 2.0f * kPadding);
    desc.height = std::max(desc.height, 2.0f * desc.radius);
    JPH::CharacterVirtualSettings settings;
    settings.SetEmbedded();
    settings.mID = JPH::CharacterID(world.nextCharacter++);
    settings.mUp = JPH::Vec3::sAxisY();
    settings.mMass = desc.mass;
    settings.mMaxStrength = desc.pushForce;
    settings.mMaxSlopeAngle = desc.maxSlope + kSlopeGrace;
    settings.mCharacterPadding = kPadding;
    // The swept capsule: the person's, less the padding all round. The library lifts it by the padding, so
    // that the position it reports is where the feet are.
    const float radius = desc.radius - kPadding;
    settings.mShape = StandingCapsule(desc.height - 2.0f * kPadding, radius, 0.0f);
    // Only what touches the lower half sphere carries the character.
    settings.mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -radius);
    // The body that stands for it: the person's own capsule, feet at the position.
    settings.mInnerBodyShape = StandingCapsule(desc.height, desc.radius, kPadding);
    settings.mInnerBodyLayer = detail::kCharacterBodyLayer;
    character = new JPH::CharacterVirtual(&settings, ToJolt(desc.position), JPH::Quat::sIdentity(), desc.userData,
                                          &world.system);
    character->SetListener(this);
    const JPH::BodyID inner = character->GetInnerBodyID();
    AIR_CHECK(!inner.IsInvalid(), "Character: the world is full ({} bodies)", world.desc.maxBodies);
    world.extras[inner.GetIndex()] = {};
    world.extras[inner.GetIndex()].sequence = inner.GetSequenceNumber();
    world.extras[inner.GetIndex()].character = true;

    update.mWalkStairsStepUp = JPH::Vec3(0.0f, desc.stepHeight + kStepGrace, 0.0f);
    update.mStickToFloorStepDown = JPH::Vec3(0.0f, -(desc.stepHeight + kStepGrace), 0.0f);
    // The speed that lifts the feet by jumpHeight when the fall is integrated a step at a time, as it is here:
    // the rise is v^2 / (2 g) + v dt / 2.
    const float g = Length(FromJolt(world.system.GetGravity()));
    const float half = 0.5f * g * kStepSeconds;
    jumpSpeed = g > 0.0f ? -half + std::sqrt(half * half + 2.0f * g * std::max(desc.jumpHeight, 0.0f)) : 0.0f;

    previous = desc.position;
    Settle();
}

Character::Impl::~Impl() = default;

void Character::Impl::Settle()
{
    // Put somewhere, it is at rest on what it stands on there (a deck under way carries it from the first
    // step), or at rest in the air.
    character->RefreshContacts(broadPhaseFilter, objectFilter, {}, {}, *world.temp);
    grounded = character->GetGroundState() == JPH::CharacterBase::EGroundState::OnGround;
    velocity = grounded ? FromJolt(character->GetGroundVelocity()) : Vec3{};
    walk = {};
    struckBy = {};
    struckSpeed = 0.0f;
    character->SetLinearVelocity(ToJolt(velocity));
    Refresh();
}

float Character::Impl::SpeedOf(Gait gait) const
{
    return gait == Gait::Walk ? desc.walkSpeed : gait == Gait::Sprint ? desc.sprintSpeed : desc.jogSpeed;
}

void Character::Impl::Step()
{
    JPH::CharacterVirtual& c = *character;
    const float dt = kStepSeconds;
    previous = FromJolt(c.GetPosition());
    // What it stands on may have changed its speed since the last step (a deck the game moves, a lorry).
    c.UpdateGroundVelocity();
    const Vec3 groundVelocity = FromJolt(c.GetGroundVelocity());
    const Vec3 normal = FromJolt(c.GetGroundNormal());
    // On its feet: on something it can stand on and not leaving it (a jump leaves at once).
    const bool onGround = c.GetGroundState() == JPH::CharacterBase::EGroundState::OnGround && normal.y > 0.0f &&
                          Dot(velocity - groundVelocity, normal) < 0.1f;

    Vec3 wish = Horizontal(input.direction);
    const float wishLength = Length(wish);
    wish = wish * (SpeedOf(input.gait) / std::max(wishLength, 1.0f));

    Vec3 next;
    if (onGround)
    {
        if (!grounded)
        {
            walk = Horizontal(velocity - groundVelocity); // landed: it keeps what it came with
        }
        walk = Towards(walk, wish, desc.acceleration * dt);
        // Along the ground at that speed: the same heading, tilted into the ground's plane.
        Vec3 along = walk;
        along.y = -(walk.x * normal.x + walk.z * normal.z) / normal.y;
        const float tilted = Length(along);
        if (tilted > 0.0f)
        {
            along *= Length(walk) / tilted;
        }
        velocity = groundVelocity + along;
        grounded = !(input.jump && jumpSpeed > 0.0f);
        if (!grounded)
        {
            velocity += kUp * jumpSpeed;
            input.jump = false;
        }
        // ExtendedUpdate already follows the floor over a crest. Adding a downward
        // velocity introduces a second constraint which can cancel a moving wall's
        // push for a frame, or prevent a passenger from following a descending deck.
        next = velocity;
    }
    else
    {
        // Falling, or sliding down what is too steep to stand on: what it has, gravity, and a little say.
        next = velocity + FromJolt(world.system.GetGravity()) * dt;
        if (wishLength > 0.0f)
        {
            const Vec3 steered = Towards(Horizontal(next), wish, desc.airControl * desc.acceleration * dt);
            next = {steered.x, next.y, steered.z};
        }
        grounded = false;
    }
    c.SetLinearVelocity(ToJolt(next));
    struckBy = {};
    struckSpeed = 0.0f;
    auto movement = update;
    if (wishLength > 0.0f)
    {
        // A step needs room for a foot beyond the riser. Without that check,
        // successive strips of trim on a wall can act like a staircase.
        // A point ray can slip past a narrow post while the knee still
        // intersects its cap. Sweep a knee-sized sphere above the step.
        const float knee = desc.radius * 0.5f;
        const float run = desc.radius - knee + movement.mWalkStairsStepForwardTest + Length(walk) * dt;
        Hit obstacle;
        if (ownerWorld.CastSphere(previous + kUp * (desc.stepHeight + kStepGrace + knee), knee, Normalize(wish), run,
                                  {MaskOf(Layer::Static), {}}, obstacle))
            movement.mWalkStairsStepUp = JPH::Vec3::sZero();
    }
    c.ExtendedUpdate(dt, world.system.GetGravity(), movement, broadPhaseFilter, objectFilter, {}, {}, *world.temp);
    // Following a millimetre bevel between pavers can briefly produce an
    // upward velocity. Retain support over the joint unless taking off.
    if (grounded && c.GetGroundState() == JPH::CharacterBase::EGroundState::InAir &&
        std::abs(c.GetPosition().GetY() - previous.y) < 0.01f)
        c.StickToFloor(JPH::Vec3(0, -0.01f, 0), broadPhaseFilter, objectFilter, {}, {}, *world.temp);
    if (!onGround)
    {
        // What the world let it keep of that: a ceiling ends a jump, a slope turns a fall into a slide.
        velocity = (FromJolt(c.GetPosition()) - previous) / dt;
        const float kept = Length(velocity), meant = Length(next);
        if (kept > meant)
        {
            velocity *= meant / kept;
        }
    }
    Push(next);
    Refresh();
    // Report actual horizontal travel while pushing against a wall or a
    // heavy prop. The motor retains its request for the next push.
    if (grounded)
    {
        const Vec3 actual = (state.position - previous) / dt;
        state.velocity.x = actual.x;
        state.velocity.z = actual.z;
    }
}

void Character::Impl::Push(Vec3 meant)
{
    // The person leans on what is in the way with at most their force, over all they touch. (The library's
    // own push is bounded per contact and per pass of its solver, which came to three times the force.)
    float budget = desc.pushForce * kStepSeconds; // N s
    for (const JPH::CharacterContact& contact : character->GetActiveContacts())
    {
        if (!contact.mHadCollision || contact.mWasDiscarded || contact.mMotionTypeB != JPH::EMotionType::Dynamic ||
            budget <= 0.0f)
        {
            continue;
        }
        JPH::Body* body = world.system.GetBodyLockInterfaceNoLock().TryGetBody(contact.mBodyB);
        if (body == nullptr || !body->IsInBroadPhase())
        {
            continue;
        }
        // How fast the character means to close in on the body along the contact (the normal points at the
        // character), and a share of what would part them within the step where they overlap; then the
        // impulse that gives the body that speed.
        constexpr float kPartShare = 0.4f;
        const float closing = (contact.mLinearVelocity - ToJolt(meant)).Dot(contact.mContactNormal) -
                              std::min(contact.mDistance, 0.0f) * kPartShare / kStepSeconds;
        if (closing <= 0.0f)
        {
            continue;
        }
        const JPH::Vec3 arm = JPH::Vec3(contact.mPosition - body->GetCenterOfMassPosition());
        const JPH::Vec3 jacobian = arm.Cross(contact.mContactNormal);
        const float inverseMass = body->GetInverseInertia().Multiply3x3(jacobian).Dot(jacobian) +
                                  body->GetMotionProperties()->GetInverseMass();
        if (inverseMass <= 0.0f)
        {
            continue;
        }
        const float impulse = std::min(closing / inverseMass, budget);
        JPH::Vec3 push = -impulse * contact.mContactNormal;
        // Not downwards: the weight on what it stands on is the library's to add.
        if (push.GetY() < 0.0f)
        {
            push.SetY(0.0f);
        }
        if (push.LengthSq() > 0.0f)
        {
            budget -= impulse;
            world.Bodies().AddImpulse(contact.mBodyB, push, contact.mPosition);
        }
    }
}

void Character::Impl::Refresh()
{
    const JPH::CharacterVirtual& c = *character;
    state.position = FromJolt(c.GetPosition());
    state.velocity = velocity;
    switch (c.GetGroundState())
    {
    case JPH::CharacterBase::EGroundState::OnGround: state.footing = Footing::Ground; break;
    case JPH::CharacterBase::EGroundState::OnSteepGround: state.footing = Footing::Steep; break;
    default: state.footing = Footing::Air; break;
    }
    state.ground = {};
    state.groundNormal = kUp;
    state.groundVelocity = {};
    state.groundYawRate = 0.0f;
    state.groundSurface = Surface::Concrete;
    if (state.footing != Footing::Air)
    {
        state.ground = {c.GetGroundBodyID().GetIndexAndSequenceNumber()};
        state.groundNormal = FromJolt(c.GetGroundNormal());
        state.groundVelocity = FromJolt(c.GetGroundVelocity());
        state.groundSurface = detail::SurfaceOf(c.GetGroundMaterial());
        if (const JPH::Body* body = world.system.GetBodyLockInterfaceNoLock().TryGetBody(c.GetGroundBodyID()))
        {
            state.groundYawRate = body->IsStatic() ? 0.0f : body->GetAngularVelocity().GetY();
        }
    }
    state.struckBy = struckBy;
    state.struckSpeed = struckSpeed;
}

void Character::Impl::Meet(const JPH::CharacterContact& contact, JPH::CharacterContactSettings& settings)
{
    if (contact.mMotionTypeB == JPH::EMotionType::Static || contact.mIsSensorB)
    {
        return;
    }
    if (contact.mMotionTypeB == JPH::EMotionType::Dynamic)
    {
        // What is light against the person (under a quarter of their mass: a ball, a chair) does not shove
        // them about: they stop it, as hard as they push. Anything heavier takes them along.
        const JPH::Body* body = world.system.GetBodyLockInterfaceNoLock().TryGetBody(contact.mBodyB);
        const float inverseMass = body != nullptr ? body->GetMotionProperties()->GetInverseMass() : 0.0f;
        settings.mCanPushCharacter = inverseMass * desc.mass <= 4.0f;
        settings.mCanReceiveImpulses = false; // Push() does it, once a step
    }
    // How fast the two close in along the contact (the normal points at the character).
    const float closing = (contact.mLinearVelocity - character->GetLinearVelocity()).Dot(contact.mContactNormal);
    if (closing > struckSpeed)
    {
        struckSpeed = closing;
        struckBy = {contact.mBodyB.GetIndexAndSequenceNumber()};
    }
}

void Character::Impl::OnContactAdded(const JPH::CharacterVirtual*, const JPH::CharacterContact& contact,
                                     JPH::CharacterContactSettings& settings)
{
    Meet(contact, settings);
}

void Character::Impl::OnContactPersisted(const JPH::CharacterVirtual*, const JPH::CharacterContact& contact,
                                         JPH::CharacterContactSettings& settings)
{
    Meet(contact, settings);
}

Character::Character(World& world, const CharacterDesc& desc) : mImpl(std::make_unique<Impl>(world, desc))
{
    mImpl->world.characters.push_back(this);
}

Character::~Character()
{
    World::Impl& world = mImpl->world;
    std::erase(world.characters, this);
    world.extras[mImpl->character->GetInnerBodyID().GetIndex()].character = false;
}

void Character::SetInput(const CharacterInput& input)
{
    mImpl->input = input;
}

const CharacterState& Character::State() const
{
    return mImpl->state;
}

Vec3 Character::PreviousPosition() const
{
    return mImpl->previous;
}

const CharacterDesc& Character::Desc() const
{
    return mImpl->desc;
}

void Character::Teleport(Vec3 position)
{
    Impl& impl = *mImpl;
    impl.character->SetPosition(ToJolt(position));
    impl.world.Jump(impl.character->GetInnerBodyID());
    impl.previous = position;
    impl.Settle();
}

void Character::SetVelocity(Vec3 velocity)
{
    Impl& impl = *mImpl;
    impl.character->SetLinearVelocity(ToJolt(velocity));
    impl.velocity = velocity;
    impl.grounded = false; // it lands with this, or flies with it
    impl.state.velocity = velocity;
}

BodyId Character::Body() const
{
    return {mImpl->character->GetInnerBodyID().GetIndexAndSequenceNumber()};
}

} // namespace air::physics
