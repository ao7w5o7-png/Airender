#pragma once

// A person on foot: a capsule that goes where it is told as far as the world lets it. It is not a rigid
// body: it does not tip over or bounce, it walks. It climbs steps, holds on slopes it can stand on and
// slides down steeper ones, is carried by what it stands on (a deck, a lorry's bed), pushes dynamic bodies
// with the force a person has, jumps and falls.
//
// The world steps its characters at the start of every Step, in the order they were made, before the bodies:
// what a character pushes moves in the same step. A character must go before its world does.
//
// Among the bodies a character is a capsule of its own (Body()): rays and swept shapes that ask for
// Layer::Character find it, sensors report it, and it pushes nothing: what the character does to the bodies
// around it, it does by its own force. A car that runs into it is not stopped by it; the character is shoved
// aside, and State().struckBy says by what and how fast.

#include "air/core/Types.h"
#include "air/physics/Dynamics.h"
#include "air/physics/Math.h"
#include "air/physics/World.h"

#include <memory>

namespace air::physics
{

struct CharacterDesc
{
    Vec3 position;       // of the feet, m
    float height = 1.8f; // feet to crown, m
    float radius = 0.3f; // m
    float mass = 80.0f;  // kg

    float walkSpeed = 1.4f;   // m/s
    float jogSpeed = 3.2f;    // m/s
    float sprintSpeed = 6.0f; // m/s
    // How fast it reaches its speed on the ground, and how much of that it has in the air.
    float acceleration = 12.0f; // m/s^2
    float airControl = 0.2f;

    // Speeds are along the ground: up a slope it covers less ground on the map.
    float maxSlope = 0.7854f; // rad: it stands and walks up to this (45 degrees) and slides beyond
    float stepHeight = 0.3f;  // m: what it climbs without jumping
    float jumpHeight = 0.5f;  // m: how high its feet rise in a jump from standing
    // What it pushes dynamic bodies with, N: a person leaning on a crate (about half their weight). What
    // weighs under a quarter of the character does not move it; anything heavier that runs into it takes it
    // along, against that force.
    float pushForce = 400.0f;
    u64 userData = 0;
};

enum class Gait : u8
{
    Walk,
    Jog,
    Sprint
};

// What the player or a mind wants of the character; it holds until the next SetInput.
struct CharacterInput
{
    // Where to go: a direction in the world's horizontal plane (y is ignored). Its length up to 1 scales the
    // gait's speed; zero stands still.
    Vec3 direction;
    Gait gait = Gait::Jog;
    // Leaves the ground at the next step if it stands on something; cleared once it has.
    bool jump = false;
};

enum class Footing : u8
{
    Ground, // stands or walks on something it can stand on
    Steep,  // on a slope too steep to stand on: sliding
    Air     // jumping or falling
};

struct CharacterState
{
    Vec3 position; // of the feet, m
    Vec3 velocity; // m/s
    Footing footing = Footing::Air;
    // What is under the feet; meaningful unless in the air.
    BodyId ground;
    Vec3 groundNormal{0.0f, 1.0f, 0.0f};
    Vec3 groundVelocity;        // of the ground at the feet, m/s: what carries the character
    float groundYawRate = 0.0f; // of the ground about +y, rad/s: a turning deck turns who stands on it
    Surface groundSurface = Surface::Concrete;
    // The moving or movable body that closed in on the character fastest during the last step (a car, a
    // swinging load, a crate it ran into), and how fast along the contact, m/s. Invalid and zero: none.
    BodyId struckBy;
    float struckSpeed = 0.0f;
};

class Character
{
public:
    // The world has room for one more (World::IsFull): a character stands in it as a body.
    Character(World& world, const CharacterDesc& desc);
    ~Character();
    Character(const Character&) = delete;
    Character& operator=(const Character&) = delete;

    void SetInput(const CharacterInput& input);
    const CharacterState& State() const;
    // The feet at the start of the last step: draw between it and State().position.
    Vec3 PreviousPosition() const;
    const CharacterDesc& Desc() const;

    // Puts the character somewhere else at once, at rest on what it stands on there (or in the air).
    void Teleport(Vec3 position);
    void SetVelocity(Vec3 velocity);
    // The body that stands for the character among the others: what casts and sensors find and vehicles hit.
    BodyId Body() const;

    struct Impl;
    Impl& GetImpl() { return *mImpl; }
    const Impl& GetImpl() const { return *mImpl; }

private:
    std::unique_ptr<Impl> mImpl;
};

} // namespace air::physics
