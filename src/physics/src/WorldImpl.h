#pragma once

// The world's insides, shared by the files of src/physics/src that implement its parts.

#include "Library.h"

#include "air/physics/World.h"

#include <Jolt/Core/JobSystem.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Constraints/TwoBodyConstraint.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <memory>
#include <vector>

namespace air::physics
{

class Character;

namespace detail
{

// Beside World.h's layers the library knows one more: the body that stands for a character among the
// others (Character.h). The character itself moves by casts of its own; its body only has to be found, by
// rays and by sensors, and to push nothing. To the game it reads as Layer::Character.
inline constexpr JPH::ObjectLayer kCharacterBodyLayer = JPH::ObjectLayer(Layer::Count);
inline constexpr u32 kObjectLayerCount = u32(Layer::Count) + 1;
inline constexpr LayerMask kCharacterBodyBit = 1u << u32(Layer::Count);

// Which layers a layer collides with (World.h's table, and the character bodies' row), as bits by layer.
LayerMask CollidesWith(JPH::ObjectLayer layer);
// A mask of World.h's layers as the library's: who asks for characters finds their bodies.
constexpr LayerMask WithCharacterBodies(LayerMask layers)
{
    return (layers & MaskOf(Layer::Character)) != 0 ? layers | kCharacterBodyBit : layers;
}

// The broad phase keeps one tree per group of layers: what never moves, what moves, debris, sensors.
inline constexpr JPH::BroadPhaseLayer kBroadStatic(0);
inline constexpr JPH::BroadPhaseLayer kBroadMoving(1);
inline constexpr JPH::BroadPhaseLayer kBroadDebris(2);
inline constexpr JPH::BroadPhaseLayer kBroadSensor(3);
inline constexpr JPH::uint kBroadLayerCount = 4;
JPH::BroadPhaseLayer BroadLayerOf(JPH::ObjectLayer layer);

class BroadPhaseLayers final : public JPH::BroadPhaseLayerInterface
{
public:
    JPH::uint GetNumBroadPhaseLayers() const override { return kBroadLayerCount; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override { return BroadLayerOf(layer); }
};

class ObjectVsBroadPhase final : public JPH::ObjectVsBroadPhaseLayerFilter
{
public:
    bool ShouldCollide(JPH::ObjectLayer layer, JPH::BroadPhaseLayer broadLayer) const override;
};

class ObjectPairs final : public JPH::ObjectLayerPairFilter
{
public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override
    {
        return ((CollidesWith(a) >> b) & 1u) != 0;
    }
};

// A query's filter as the library's three.
class MaskBroadPhaseFilter final : public JPH::BroadPhaseLayerFilter
{
public:
    explicit MaskBroadPhaseFilter(LayerMask layers);
    bool ShouldCollide(JPH::BroadPhaseLayer layer) const override { return (mBroadLayers >> layer.GetValue()) & 1u; }

private:
    u32 mBroadLayers = 0;
};

class MaskObjectFilter final : public JPH::ObjectLayerFilter
{
public:
    explicit MaskObjectFilter(LayerMask layers) : mLayers(WithCharacterBodies(layers)) {}
    bool ShouldCollide(JPH::ObjectLayer layer) const override { return (mLayers >> layer) & 1u; }

private:
    LayerMask mLayers;
};

struct QueryFilters
{
    explicit QueryFilters(const QueryFilter& filter)
        : broadPhase(filter.layers), object(filter.layers), body(JPH::BodyID(filter.ignore.value))
    {
    }

    MaskBroadPhaseFilter broadPhase;
    MaskObjectFilter object;
    JPH::IgnoreSingleBodyFilter body;
};

// What the world keeps beside each of the library's bodies, by the body's index.
struct BodyExtra
{
    Vec3 inertia;           // the diagonal of the inertia tensor in the body's frame, kg m^2
    Pose previous;          // the pose at the start of step `previousStep`
    u64 previousStep = 0;   // 0: none stored
    u32 sequence = ~0u;     // of the id this slot was created with
    u32 jumps = 0;          // World::JumpCount
    u32 pending = 0;        // 1 + its place in Impl::forces; 0: none
    bool character = false; // a character's body: the character moves it, nobody else
};

// A contact as the listener saw it, on whichever thread; the world sorts and merges them after the step.
struct RawContact
{
    u32 a = 0, b = 0; // body ids, a < b
    u32 subA = 0, subB = 0;
    u8 kind = 0; // 0 added, 1 persisted, 2 removed
    Surface surfaceA = Surface::Concrete, surfaceB = Surface::Concrete;
    float impulse = 0.0f;
    Vec3 point, normal, relativeVelocity;
};

class ContactCollector final : public JPH::ContactListener
{
public:
    void Reset(u32 threads);
    void OnContactAdded(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold,
                        JPH::ContactSettings& settings) override;
    void OnContactPersisted(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold,
                            JPH::ContactSettings& settings) override;
    void OnContactRemoved(const JPH::SubShapeIDPair& pair) override;

    // One list per thread that may run the step's jobs: nothing is shared while they run.
    std::vector<std::vector<RawContact>> perThread;
    TaskSystem* tasks = nullptr;

private:
    std::vector<RawContact>& Mine();
    void Record(u8 kind, const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold,
                const JPH::ContactSettings& settings);
};

// A contact's friction and restitution from both sides' bodies or, where a body leaves it open, surfaces.
float CombineFriction(const JPH::Body& a, const JPH::SubShapeID& subA, const JPH::Body& b, const JPH::SubShapeID& subB);
float CombineRestitution(const JPH::Body& a, const JPH::SubShapeID& subA, const JPH::Body& b,
                         const JPH::SubShapeID& subB);

// A model registered with a body, and the body as that model sees it.
struct ModelBody final : public Body
{
    const BodyState& State() const override { return state; }
    void AddForce(Vec3 forceWorld) override { force += forceWorld; }
    void AddForce(Vec3 forceWorld, Vec3 pointWorld) override
    {
        force += forceWorld;
        torque += Cross(pointWorld - state.position, forceWorld);
    }
    void AddTorque(Vec3 torqueWorld) override { torque += torqueWorld; }
    void AddImpulse(Vec3 impulseWorld, Vec3 pointWorld) override;
    void AllowSleep(bool allow) override { allowSleep = allow; }
    bool Asleep() const override { return asleep; }

    World::Impl* world = nullptr;
    Dynamics* model = nullptr;
    JPH::BodyID id;
    BodyState state;
    Vec3 force, torque; // added by the model during its Step
    bool allowSleep = false;
    bool asleep = false;
};

// A joint (Constraints.h) and the count of how often its slot was used, which is part of its id.
struct Joint
{
    JPH::Ref<JPH::TwoBodyConstraint> constraint;
    u16 generation = 0;
    u8 kind = 0;
};

// A force the game added between steps: it acts in every substep of the next one.
struct PendingForce
{
    JPH::BodyID id;
    Vec3 force, torque;
};

} // namespace detail

struct World::Impl
{
    explicit Impl(const WorldDesc& desc);
    ~Impl();

    JPH::Body* TryGet(BodyId body) const
    {
        return system.GetBodyLockInterfaceNoLock().TryGetBody(JPH::BodyID(body.value));
    }
    // The same, for calls that move or change a body: a character's body is the character's to move.
    JPH::Body* TryGetOwn(BodyId body) const
    {
        JPH::Body* jolt = TryGet(body);
        return jolt != nullptr && !extras[jolt->GetID().GetIndex()].character ? jolt : nullptr;
    }
    JPH::BodyInterface& Bodies() { return system.GetBodyInterfaceNoLock(); }
    const JPH::BodyInterface& Bodies() const { return system.GetBodyInterfaceNoLock(); }
    // The body was put somewhere else: there is nothing to interpolate from.
    void Jump(JPH::BodyID id)
    {
        extras[id.GetIndex()].previousStep = 0;
        ++extras[id.GetIndex()].jumps;
    }
    void FillState(const JPH::Body& body, BodyState& state) const;
    void StepModels(float dt, double time);
    void MergeContacts();
    bool FillHit(JPH::BodyID id, JPH::SubShapeID subShape, Vec3 point, Hit& hit) const;

    WorldDesc desc;
    detail::BroadPhaseLayers broadPhaseLayers;
    detail::ObjectVsBroadPhase objectVsBroadPhase;
    detail::ObjectPairs objectPairs;
    std::unique_ptr<JPH::TempAllocator> temp;
    std::unique_ptr<JPH::JobSystem> jobs;
    std::unique_ptr<JPH::JobSystem> parallelJobs;
    JPH::PhysicsSystem system;
    detail::ContactCollector collector;

    std::vector<detail::BodyExtra> extras;
    std::vector<std::unique_ptr<detail::ModelBody>> models; // in the order they were added
    std::vector<detail::PendingForce> forces;
    std::vector<Character*> characters; // in the order they were made
    u32 nextCharacter = 1;              // the library sorts characters by an id: ours count per world
    std::vector<detail::Joint> joints;
    std::vector<u32> freeJoints;
    // Takes the joints of a body that goes away.
    void RemoveJointsOf(const JPH::Body& body);
    std::vector<detail::RawContact> raw;
    std::vector<Contact> contacts;
    // How many touching patches each pair of bodies has, across steps: a pair begins with its first and
    // ends with its last. Sorted by (a, b).
    struct Pair
    {
        u32 a, b;
        i32 patches;
    };
    std::vector<Pair> pairs, pairsNext;
    u64 stepCount = 0;
    u32 substeps = 1;
};

} // namespace air::physics
