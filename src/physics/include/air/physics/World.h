#pragma once

// The rigid-body world: bodies made of shapes, stepped at a fixed rate, with contacts, queries and the
// dynamics models that drive bodies (Dynamics.h). No type of the library behind it appears here.
//
// One thread owns a world: the thread that steps it also creates, moves and queries its bodies. The step
// can spread over the TaskSystem. Models run before each substep and contacts are read
// after the step, both on the stepping thread.
// Shapes are the exception: they may be made on any task (Shapes.h).
//
// The same calls in the same order give the same bits (StateHash), on every machine: bodies are created and
// stepped in order, contacts are sorted, and the library is built for cross-platform determinism.

#include "air/core/Types.h"
#include "air/physics/Dynamics.h"
#include "air/physics/Math.h"
#include "air/physics/Physics.h"
#include "air/physics/Shapes.h"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace air
{
class TaskSystem;
}

namespace air::physics
{

// Names a body. Stale after the body is destroyed: every call checks, and answers as for no body.
struct BodyId
{
    u32 value = ~0u;

    constexpr bool IsValid() const { return value != ~0u; }
    constexpr bool operator==(const BodyId&) const = default;
};

// What a body is to the others. Which pairs collide:
//
//              Static  Dynamic  Character  Vehicle  Debris  Sensor
//   Static       -        x         x         x        x       -
//   Dynamic      x        x         x         x        x       x
//   Character    x        x         x         x        -       x
//   Vehicle      x        x         x         x        -       x
//   Debris       x        x         -         -        -       -
//   Sensor       -        x         x         x        -       -
//
// Debris is what may not stop a person or a car (splinters, cans): it rests on the world and on props.
// A sensor is a volume that reports who is inside and pushes nothing.
enum class Layer : u8
{
    Static,
    Dynamic,
    Character,
    Vehicle,
    Debris,
    Sensor,
    Count
};

// A set of layers, for queries.
using LayerMask = u32;
constexpr LayerMask MaskOf(Layer layer)
{
    return 1u << u32(layer);
}
inline constexpr LayerMask kAllLayers = (1u << u32(Layer::Count)) - 1u;
// What stops things: everything but sensors.
inline constexpr LayerMask kSolidLayers = kAllLayers & ~MaskOf(Layer::Sensor);
// What a wheel or a foot stands on: the world, props and other vehicles.
inline constexpr LayerMask kGroundLayers = MaskOf(Layer::Static) | MaskOf(Layer::Dynamic) | MaskOf(Layer::Vehicle);

enum class Motion : u8
{
    Static,    // never moves
    Kinematic, // moved by the game (MoveKinematic), pushes dynamic bodies, is pushed by nothing
    Dynamic    // moved by forces and contacts
};

// Whether a dynamic body's motion is swept through the world, so that it cannot pass through thin things
// however fast or small it is.
enum class Sweep : u8
{
    Auto,  // swept: it costs nothing until the body crosses most of its own thickness in one substep
    Never, // stepped from place to place (cheaper for swarms of debris nobody misses)
    Always // swept
};

// How a surface behaves where two bodies touch (tyres have tables of their own in the vehicle models): the
// friction of the surface against its like, and how much of the closing speed a hit on it gives back.
struct SurfaceContact
{
    float friction = 0.6f;
    float restitution = 0.0f;
};
SurfaceContact ContactOf(Surface surface);

struct BodyDesc
{
    ShapeRef shape;
    Pose pose; // of the shape's frame in the world
    Motion motion = Motion::Dynamic;
    Layer layer = Layer::Dynamic;

    // Mass of a dynamic body: from the shape at `density` (kg/m^3), or `mass` (kg) when it is positive, with
    // the shape's inertia scaled to it, or with `inertia` when that is given too (principal moments about the
    // centre of mass along the body's axes, kg m^2).
    float density = 1000.0f;
    float mass = 0.0f;
    Vec3 inertia;
    // Moves the centre of mass from where the shape's volume puts it to this point of the shape's frame.
    bool hasCentreOfMass = false;
    Vec3 centreOfMass;

    Vec3 velocity;        // of the centre of mass, m/s
    Vec3 angularVelocity; // rad/s
    // Contact between two bodies takes the geometric mean of their frictions and the larger restitution.
    // Negative (the default): what the surface under the contact says (ContactOf), triangle by triangle;
    // a value here holds for the whole body.
    float friction = -1.0f;
    float restitution = -1.0f;
    // Velocity lost per second (dv/dt = -c v). Zero by default: drag is a force a model adds, not a fudge.
    float linearDamping = 0.0f;
    float angularDamping = 0.0f;
    float gravityScale = 1.0f;
    // A body at rest for half a second sleeps until something touches or pushes it.
    bool canSleep = true;
    bool startAsleep = false;
    Sweep sweep = Sweep::Auto;
    // Reports contacts, pushes nothing (use Layer::Sensor).
    bool sensor = false;
    u64 userData = 0; // the game's: an actor's index, a pointer
};

// Two bodies met, stayed in touch or parted during the last step.
enum class ContactPhase : u8
{
    Began,
    Persisted,
    Ended
};

struct Contact
{
    ContactPhase phase = ContactPhase::Began;
    BodyId a, b; // a.value < b.value
    u64 userDataA = 0, userDataB = 0;
    // The rest is zero for Ended.
    Vec3 point;            // world, the middle of the touching patch, m
    Vec3 normal;           // world, unit, from a towards b
    Vec3 relativeVelocity; // of b's material against a's at the point, before the contact acted, m/s
    float impulse = 0.0f;  // along the normal, what stops them going through each other, N s (an estimate
                           // made when the contact is found: the solver's own impulse may differ slightly)
    Surface surfaceA = Surface::Concrete;
    Surface surfaceB = Surface::Concrete;
};

struct QueryFilter
{
    LayerMask layers = kSolidLayers;
    BodyId ignore; // the caster's own body
};

struct Hit
{
    BodyId body;
    float distance = 0.0f; // along the cast, m
    Vec3 point;            // world: where the ray or the swept shape touches
    Vec3 normal;           // world, unit, out of what was hit, towards the caster
    Surface surface = Surface::Concrete;
    Vec3 velocity; // of the hit body's material at the point, m/s
    u64 userData = 0;
};

struct WorldDesc
{
    Vec3 gravity = kGravity;
    // Substeps of each fixed step: contacts are found and solved, and models are stepped, this many times in
    // kStepSeconds. Tyres and suspensions want a short step; every substep costs a whole collision pass.
    u32 substeps = 4;
    u32 maxBodies = 16384;
    u32 maxBodyPairs = 65536;
    u32 maxContacts = 32768;
    // Optional scheduler for large steps. It must outlive this world. Null keeps all work on the owner.
    TaskSystem* tasks = nullptr;
};

class World;

// The world as a ground probe (Dynamics.h) for one body: casts skip that body, so a wheel's ray may start
// inside its own chassis. Keep it next to the model that uses it; it must not outlive the world.
class WorldGround final : public GroundProbe
{
public:
    WorldGround(const World& world, BodyId ignore, LayerMask layers = kGroundLayers)
        : mWorld(&world), mIgnore(ignore), mLayers(layers)
    {
    }

    GroundHit CastRay(Vec3 origin, Vec3 direction, float maxDistance) const override;
    GroundHit CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const override;

private:
    const World* mWorld;
    BodyId mIgnore;
    LayerMask mLayers;
};

class World
{
public:
    explicit World(const WorldDesc& desc = {});
    ~World();
    World(const World&) = delete;
    World& operator=(const World&) = delete;

    // --- Bodies ---------------------------------------------------------------------------------------
    // An invalid id when it is refused: the shape is empty or cannot move, the mass or the inertia is more or less than
    // 32 bits compute with, or the world is full. Why is in `error`, or in the log without one.
    BodyId CreateBody(const BodyDesc& desc, std::string* error = nullptr);
    void DestroyBody(BodyId body); // its models and constraints go with it
    bool IsValid(BodyId body) const;
    u32 BodyCount() const;
    // It takes no body more, and no character: WorldDesc::maxBodies.
    bool IsFull() const;

    // The shape's frame in the world: where the model of the thing is drawn.
    Pose BodyPose(BodyId body) const;
    // The same at the start of the last step: draw at Interpolate(PreviousPose, BodyPose, alpha), alpha the
    // part of a step that has passed since the last one.
    Pose PreviousPose(BodyId body) const;
    // How often it was put somewhere else at once (SetPose, Character::Teleport). Another number than a picture ago:
    // nobody saw it on the way.
    u32 JumpCount(BodyId body) const;
    // Position, velocity and mass about the centre of mass, as models see it.
    BodyState State(BodyId body) const;
    // The centre of mass in the shape's frame: State().position == ToWorld(BodyPose(), CentreOfMass()).
    Vec3 CentreOfMass(BodyId body) const;
    Vec3 VelocityAt(BodyId body, Vec3 worldPoint) const;
    Motion MotionOf(BodyId body) const;
    Layer LayerOf(BodyId body) const;
    ShapeRef ShapeOf(BodyId body) const;
    u64 UserData(BodyId body) const;
    void SetUserData(BodyId body, u64 userData);

    // Puts the body somewhere else at once (a teleport: nothing in between is hit) and wakes it.
    void SetPose(BodyId body, const Pose& pose);
    // Nothing moves faster than 500 m/s or turns faster than 47 rad/s, whoever asks for it and however.
    void SetVelocity(BodyId body, Vec3 velocity, Vec3 angularVelocity);
    // A kinematic body travels to the pose over the next step, pushing what is in its way.
    void MoveKinematic(BodyId body, const Pose& target);
    void SetLayer(BodyId body, Layer layer);
    // `updateMass`: a dynamic body weighs from now on what this shape does at 1000 kg/m^3; else it stays as heavy as it
    // was. A shape that CreateBody would refuse is not taken, which the log says.
    void SetShape(BodyId body, const ShapeRef& shape, bool updateMass);

    // Forces act over the next step (every one of its substeps) and are cleared by it; impulses act at once.
    // All of them wake the body.
    void AddForce(BodyId body, Vec3 forceWorld);                      // N, at the centre of mass
    void AddForce(BodyId body, Vec3 forceWorld, Vec3 pointWorld);     // N, at a world point
    void AddTorque(BodyId body, Vec3 torqueWorld);                    // N m
    void AddImpulse(BodyId body, Vec3 impulseWorld);                  // N s, at the centre of mass
    void AddImpulse(BodyId body, Vec3 impulseWorld, Vec3 pointWorld); // N s, at a world point
    void AddAngularImpulse(BodyId body, Vec3 impulseWorld);           // N m s

    bool IsAsleep(BodyId body) const;
    void Wake(BodyId body);
    void Sleep(BodyId body);
    void SetCanSleep(BodyId body, bool canSleep);
    u32 AwakeCount() const;

    // --- Models ---------------------------------------------------------------------------------------
    // Registers a model with a body (Dynamics.h). Before each substep every model's Step is called with its
    // body, in the order the models were added. A body with a model stays awake unless the model lets it rest
    // (Body::AllowSleep). The model is not owned and must outlive its registration.
    void AddDynamics(BodyId body, Dynamics& model);
    void RemoveDynamics(Dynamics& model);
    // The world's ground for that body's wheels, feet and struts.
    WorldGround Ground(BodyId ignore = {}, LayerMask layers = kGroundLayers) const { return {*this, ignore, layers}; }

    // --- Stepping -------------------------------------------------------------------------------------
    // Advances the world by kStepSeconds.
    void Step();
    u64 StepCount() const;
    double Time() const; // StepCount() * kStepSeconds, s
    u32 Substeps() const;
    void SetSubsteps(u32 substeps);
    Vec3 Gravity() const;
    void SetGravity(Vec3 gravity);
    // The contacts of the last step, sorted by bodies: valid until the next step.
    std::span<const Contact> Contacts() const;
    // A hash of every body's pose and velocity: two runs fed the same calls agree in every bit.
    u64 StateHash() const;

    // --- Queries --------------------------------------------------------------------------------------
    // Directions must have unit length. A cast that starts inside something reports it at distance 0.
    // Triangles (meshes, height fields) are met from their solid side only, as bodies meet them. Of two
    // hits equally near, the body with the lower id is the closest; "all" names every body the cast meets
    // once, at its nearest point, nearest first.
    bool CastRay(Vec3 origin, Vec3 direction, float maxDistance, const QueryFilter& filter, Hit& closest) const;
    void CastRayAll(Vec3 origin, Vec3 direction, float maxDistance, const QueryFilter& filter,
                    std::vector<Hit>& hits) const; // nearest first
    bool CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance, const QueryFilter& filter,
                    Hit& closest) const;
    bool CastBox(const Pose& start, Vec3 halfExtents, Vec3 direction, float maxDistance, const QueryFilter& filter,
                 Hit& closest) const;
    bool CastCapsule(const Pose& start, float halfHeight, float radius, Vec3 direction, float maxDistance,
                     const QueryFilter& filter, Hit& closest) const;
    bool CastShape(const ShapeRef& shape, const Pose& start, Vec3 direction, float maxDistance,
                   const QueryFilter& filter, Hit& closest) const;
    void CastShapeAll(const ShapeRef& shape, const Pose& start, Vec3 direction, float maxDistance,
                      const QueryFilter& filter, std::vector<Hit>& hits) const; // nearest first
    // The bodies a volume touches, in the order of their ids.
    void OverlapSphere(Vec3 centre, float radius, const QueryFilter& filter, std::vector<BodyId>& bodies) const;
    void OverlapBox(const Pose& pose, Vec3 halfExtents, const QueryFilter& filter, std::vector<BodyId>& bodies) const;
    void OverlapCapsule(const Pose& pose, float halfHeight, float radius, const QueryFilter& filter,
                        std::vector<BodyId>& bodies) const;
    void OverlapShape(const ShapeRef& shape, const Pose& pose, const QueryFilter& filter,
                      std::vector<BodyId>& bodies) const;
    // The bodies whose bounds touch the box min .. max (cheap: no shapes are tested).
    void BodiesInBounds(Vec3 min, Vec3 max, const QueryFilter& filter, std::vector<BodyId>& bodies) const;

    struct Impl;
    Impl& GetImpl() { return *mImpl; }
    const Impl& GetImpl() const { return *mImpl; }

private:
    std::unique_ptr<Impl> mImpl;
};

} // namespace air::physics
