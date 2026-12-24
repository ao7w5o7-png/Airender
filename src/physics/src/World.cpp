#include "air/physics/World.h"

#include "CharacterImpl.h"
#include "Jobs.h"
#include "WorldImpl.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/TaskSystem.h"

#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/EstimateCollisionResponse.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/PhysicsSettings.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <tuple>
#include <utility>

namespace air::physics
{
using detail::FromJolt;
using detail::ShapeAccess;
using detail::ToJolt;

namespace detail
{

LayerMask CollidesWith(JPH::ObjectLayer layer)
{
    constexpr LayerMask kStatic = MaskOf(Layer::Static), kDynamic = MaskOf(Layer::Dynamic),
                        kCharacter = MaskOf(Layer::Character), kVehicle = MaskOf(Layer::Vehicle),
                        kDebris = MaskOf(Layer::Debris), kSensor = MaskOf(Layer::Sensor);
    if (layer == kCharacterBodyLayer)
    {
        return kSensor;
    }
    switch (Layer(layer))
    {
    case Layer::Static: return kDynamic | kCharacter | kVehicle | kDebris;
    case Layer::Dynamic: return kStatic | kDynamic | kCharacter | kVehicle | kDebris | kSensor;
    case Layer::Character:
    case Layer::Vehicle: return kStatic | kDynamic | kCharacter | kVehicle | kSensor;
    case Layer::Debris: return kStatic | kDynamic;
    case Layer::Sensor: return kDynamic | kCharacter | kVehicle | kCharacterBodyBit;
    default: return 0;
    }
}

JPH::BroadPhaseLayer BroadLayerOf(JPH::ObjectLayer layer)
{
    switch (Layer(layer))
    {
    case Layer::Static: return kBroadStatic;
    case Layer::Debris: return kBroadDebris;
    case Layer::Sensor: return kBroadSensor;
    default: return kBroadMoving;
    }
}

namespace
{
// The layers kept in a broad phase layer.
LayerMask LayersIn(JPH::BroadPhaseLayer broadLayer)
{
    LayerMask layers = 0;
    for (u32 i = 0; i < kObjectLayerCount; ++i)
    {
        if (BroadLayerOf(JPH::ObjectLayer(i)) == broadLayer)
        {
            layers |= 1u << i;
        }
    }
    return layers;
}
} // namespace

bool ObjectVsBroadPhase::ShouldCollide(JPH::ObjectLayer layer, JPH::BroadPhaseLayer broadLayer) const
{
    return (CollidesWith(layer) & LayersIn(broadLayer)) != 0;
}

MaskBroadPhaseFilter::MaskBroadPhaseFilter(LayerMask layers)
{
    layers = WithCharacterBodies(layers);
    for (u32 i = 0; i < kObjectLayerCount; ++i)
    {
        if ((layers >> i) & 1u)
        {
            mBroadLayers |= 1u << BroadLayerOf(JPH::ObjectLayer(i)).GetValue();
        }
    }
}

// --- Contacts -------------------------------------------------------------------------------------

void ContactCollector::Reset(u32 threads)
{
    perThread.resize(threads);
    for (std::vector<RawContact>& list : perThread)
    {
        list.clear();
    }
}

std::vector<RawContact>& ContactCollector::Mine()
{
    // Slot 0 is the thread that steps the world, the others are the task system's workers.
    const u32 worker = tasks != nullptr ? tasks->GetCurrentWorker() : ~0u;
    const size_t slot = worker == ~0u ? 0 : size_t(worker) + 1;
    return perThread[slot < perThread.size() ? slot : 0];
}

void ContactCollector::Record(u8 kind, const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold,
                              const JPH::ContactSettings& settings)
{
    RawContact contact;
    contact.kind = kind;
    contact.a = a.GetID().GetIndexAndSequenceNumber();
    contact.b = b.GetID().GetIndexAndSequenceNumber();
    contact.subA = manifold.mSubShapeID1.GetValue();
    contact.subB = manifold.mSubShapeID2.GetValue();
    contact.surfaceA = SurfaceOf(a.GetShape()->GetMaterial(manifold.mSubShapeID1));
    contact.surfaceB = SurfaceOf(b.GetShape()->GetMaterial(manifold.mSubShapeID2));
    const JPH::uint points = manifold.mRelativeContactPointsOn1.size();
    JPH::Vec3 middle = JPH::Vec3::sZero();
    for (JPH::uint i = 0; i < points; ++i)
    {
        middle += manifold.mRelativeContactPointsOn1[i];
    }
    const JPH::RVec3 point = manifold.mBaseOffset + (points > 0 ? middle / float(points) : middle);
    contact.point = FromJolt(point);
    contact.normal = FromJolt(manifold.mWorldSpaceNormal);
    contact.relativeVelocity = FromJolt(b.GetPointVelocity(point) - a.GetPointVelocity(point));
    // The impulse that will stop the two is known only to the solver, later: estimate it for a new contact,
    // which is the one that makes a sound or a dent.
    if (kind == 0 && !settings.mIsSensor && (a.IsDynamic() || b.IsDynamic()))
    {
        JPH::CollisionEstimationResult estimate;
        JPH::EstimateCollisionResponse(a, b, manifold, estimate, settings);
        for (const float impulse : estimate.mContactImpulse)
        {
            contact.impulse += impulse;
        }
    }
    if (contact.a > contact.b)
    {
        std::swap(contact.a, contact.b);
        std::swap(contact.subA, contact.subB);
        std::swap(contact.surfaceA, contact.surfaceB);
        contact.normal = -contact.normal;
        contact.relativeVelocity = -contact.relativeVelocity;
    }
    Mine().push_back(contact);
}

void ContactCollector::OnContactAdded(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold,
                                      JPH::ContactSettings& settings)
{
    Record(0, a, b, manifold, settings);
}

void ContactCollector::OnContactPersisted(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold,
                                          JPH::ContactSettings& settings)
{
    Record(1, a, b, manifold, settings);
}

void ContactCollector::OnContactRemoved(const JPH::SubShapeIDPair& pair)
{
    RawContact contact;
    contact.kind = 2;
    contact.a = pair.GetBody1ID().GetIndexAndSequenceNumber();
    contact.b = pair.GetBody2ID().GetIndexAndSequenceNumber();
    contact.subA = pair.GetSubShapeID1().GetValue();
    contact.subB = pair.GetSubShapeID2().GetValue();
    if (contact.a > contact.b)
    {
        std::swap(contact.a, contact.b);
        std::swap(contact.subA, contact.subB);
    }
    Mine().push_back(contact);
}

// --- Surfaces -------------------------------------------------------------------------------------

namespace
{
float FrictionOf(const JPH::Body& body, const JPH::SubShapeID& subShape)
{
    const float own = body.GetFriction();
    return own >= 0.0f ? own : ContactOf(SurfaceOf(body.GetShape()->GetMaterial(subShape))).friction;
}

float RestitutionOf(const JPH::Body& body, const JPH::SubShapeID& subShape)
{
    const float own = body.GetRestitution();
    return own >= 0.0f ? own : ContactOf(SurfaceOf(body.GetShape()->GetMaterial(subShape))).restitution;
}
} // namespace

float CombineFriction(const JPH::Body& a, const JPH::SubShapeID& subA, const JPH::Body& b, const JPH::SubShapeID& subB)
{
    return std::sqrt(FrictionOf(a, subA) * FrictionOf(b, subB));
}

float CombineRestitution(const JPH::Body& a, const JPH::SubShapeID& subA, const JPH::Body& b,
                         const JPH::SubShapeID& subB)
{
    return std::max(RestitutionOf(a, subA), RestitutionOf(b, subB));
}

// --- Pushes ---------------------------------------------------------------------------------------

namespace
{
// Bodies are kept from going faster than this by far. A push that asks for more is made to ask for this: beyond, the
// squares of the velocities leave 32 bits. `change`: of the velocity for each unit of the push.
JPH::Vec3 Tamed(Vec3 push, float change)
{
    constexpr float kFastest = 1e9f; // m/s, rad/s
    const float largest = std::max({std::abs(push.x), std::abs(push.y), std::abs(push.z)});
    return ToJolt(largest * change <= kFastest ? push
                  : std::isfinite(largest)     ? push * (kFastest / change / largest)
                                               : Vec3{});
}

float MoveOf(const JPH::Body& body)
{
    return body.GetMotionProperties()->GetInverseMass();
}

float TurnOf(const JPH::Body& body)
{
    return body.GetMotionProperties()->GetInverseInertiaDiagonal().ReduceMax();
}

// At once, and wakes the body.
void PushAtPoint(JPH::BodyInterface& bodies, const JPH::Body& body, Vec3 impulse, Vec3 point)
{
    const Vec3 turn = Cross(point - FromJolt(body.GetCenterOfMassPosition()), impulse);
    bodies.AddImpulse(body.GetID(), Tamed(impulse, MoveOf(body)));
    bodies.AddAngularImpulse(body.GetID(), Tamed(turn, TurnOf(body)));
}
} // namespace

// --- Models ---------------------------------------------------------------------------------------

void ModelBody::AddImpulse(Vec3 impulseWorld, Vec3 pointWorld)
{
    if (const JPH::Body* body = world->system.GetBodyLockInterfaceNoLock().TryGetBody(id))
    {
        PushAtPoint(world->Bodies(), *body, impulseWorld, pointWorld);
        state.velocity = FromJolt(body->GetLinearVelocity());
        state.angularVelocity = FromJolt(body->GetAngularVelocity());
        asleep = false;
    }
}

} // namespace detail

SurfaceContact ContactOf(Surface surface)
{
    // Friction of a surface against its like, so that the geometric mean of two gives the pair's: wood on
    // concrete 0.63 (tables: 0.62), steel on concrete 0.57 (0.57), wood on snow 0.22 (0.2 dry). Restitution
    // is small everywhere: what falls on a street mostly stays down.
    static constexpr SurfaceContact kContacts[size_t(Surface::Count)] = {
        {0.80f, 0.10f}, // Tarmac
        {0.50f, 0.10f}, // WetTarmac
        {0.80f, 0.10f}, // Concrete
        {0.60f, 0.05f}, // Gravel
        {0.60f, 0.03f}, // Dirt
        {0.45f, 0.03f}, // Grass
        {0.60f, 0.00f}, // Sand
        {0.50f, 0.15f}, // Wood
        {0.40f, 0.20f}, // Metal
        {0.80f, 0.10f}, // Rock
        {0.30f, 0.00f}, // Mud
        {0.10f, 0.00f}, // Snow
    };
    return surface < Surface::Count ? kContacts[size_t(surface)] : SurfaceContact{};
}

// --- The world ------------------------------------------------------------------------------------

World::Impl::Impl(const WorldDesc& worldDesc) : desc(worldDesc)
{
    detail::EnsureLibrary();
    // The step's scratch memory: a stack that falls back to the heap when a pile-up outgrows it.
    temp = std::make_unique<JPH::TempAllocatorImplWithMallocFallback>(16u << 20);
    jobs = std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs);
    if (desc.tasks)
        parallelJobs = std::make_unique<detail::TaskJobs>(*desc.tasks);
    system.Init(desc.maxBodies, 0, desc.maxBodyPairs, desc.maxContacts, broadPhaseLayers, objectVsBroadPhase,
                objectPairs);
    system.SetGravity(ToJolt(desc.gravity));
    collector.tasks = desc.tasks;
    system.SetContactListener(&collector);
    system.SetCombineFriction(&detail::CombineFriction);
    system.SetCombineRestitution(&detail::CombineRestitution);
    extras.resize(desc.maxBodies);
    substeps = std::max(desc.substeps, 1u);
}

World::Impl::~Impl()
{
    if (!characters.empty())
    {
        AIR_LOG(Error, "Physics", "{} characters outlive their world", characters.size());
    }
    // Joints go before their bodies, bodies before the system that holds them.
    for (detail::Joint& joint : joints)
    {
        if (joint.constraint != nullptr)
        {
            system.RemoveConstraint(joint.constraint);
            joint.constraint = nullptr;
        }
    }
    JPH::BodyIDVector ids;
    system.GetBodies(ids);
    if (!ids.empty())
    {
        Bodies().RemoveBodies(ids.data(), int(ids.size()));
        Bodies().DestroyBodies(ids.data(), int(ids.size()));
    }
}

void World::Impl::FillState(const JPH::Body& body, BodyState& state) const
{
    state.position = FromJolt(body.GetCenterOfMassPosition());
    state.orientation = FromJolt(body.GetRotation());
    state.velocity = FromJolt(body.GetLinearVelocity());
    state.angularVelocity = FromJolt(body.GetAngularVelocity());
    const float inverseMass = body.IsDynamic() ? body.GetMotionProperties()->GetInverseMass() : 0.0f;
    state.mass = inverseMass > 0.0f ? 1.0f / inverseMass : 0.0f;
    state.inertia = inverseMass > 0.0f ? extras[body.GetID().GetIndex()].inertia : Vec3{};
}

void World::Impl::StepModels(float dt, double time)
{
    for (const std::unique_ptr<detail::ModelBody>& entry : models)
    {
        detail::ModelBody& model = *entry;
        JPH::Body* body = system.GetBodyLockInterfaceNoLock().TryGetBody(model.id);
        if (body == nullptr)
        {
            continue;
        }
        FillState(*body, model.state);
        model.asleep = !body->IsActive();
        model.force = model.torque = {};
        model.model->Step(model, dt, time);
        if (body->GetAllowSleeping() != model.allowSleep)
        {
            body->SetAllowSleeping(model.allowSleep);
        }
        if (!model.allowSleep && !body->IsActive())
        {
            Bodies().ActivateBody(model.id);
        }
        // A sleeping body's forces are dropped: its model let it rest.
        if (body->IsActive())
        {
            body->AddForce(detail::Tamed(model.force, detail::MoveOf(*body) * dt));
            body->AddTorque(detail::Tamed(model.torque, detail::TurnOf(*body) * dt));
        }
    }
}

void World::Impl::MergeContacts()
{
    raw.clear();
    for (const std::vector<detail::RawContact>& list : collector.perThread)
    {
        raw.insert(raw.end(), list.begin(), list.end());
    }
    // Threads report in any order: every field takes part, so equal inputs sort the same way. Within a pair
    // the hardest new contact comes first.
    const auto bits = [](float value)
    {
        u32 word;
        std::memcpy(&word, &value, sizeof(word));
        return word;
    };
    std::sort(raw.begin(), raw.end(),
              [&](const detail::RawContact& x, const detail::RawContact& y)
              {
                  if (x.a != y.a || x.b != y.b)
                  {
                      return std::tie(x.a, x.b) < std::tie(y.a, y.b);
                  }
                  if (x.kind != y.kind)
                  {
                      return x.kind < y.kind;
                  }
                  if (x.impulse != y.impulse)
                  {
                      return x.impulse > y.impulse;
                  }
                  const auto key = [&](const detail::RawContact& c)
                  {
                      return std::make_tuple(c.subA, c.subB, bits(c.point.x), bits(c.point.y), bits(c.point.z),
                                             bits(c.relativeVelocity.x), bits(c.relativeVelocity.y),
                                             bits(c.relativeVelocity.z), bits(c.normal.x), bits(c.normal.y),
                                             bits(c.normal.z));
                  };
                  return key(x) < key(y);
              });
    contacts.clear();
    pairsNext.clear();
    const auto userData = [&](u32 id)
    {
        const JPH::Body* body = system.GetBodyLockInterfaceNoLock().TryGetBody(JPH::BodyID(id));
        return body != nullptr ? body->GetUserData() : u64(0);
    };
    size_t known = 0;
    for (size_t begin = 0; begin < raw.size();)
    {
        const detail::RawContact& first = raw[begin];
        size_t end = begin;
        i32 added = 0, removed = 0;
        for (; end < raw.size() && raw[end].a == first.a && raw[end].b == first.b; ++end)
        {
            added += raw[end].kind == 0 ? 1 : 0;
            removed += raw[end].kind == 2 ? 1 : 0;
        }
        // Pairs that had no event this step stay as they are.
        for (; known < pairs.size() && std::tie(pairs[known].a, pairs[known].b) < std::tie(first.a, first.b); ++known)
        {
            pairsNext.push_back(pairs[known]);
        }
        i32 before = 0;
        if (known < pairs.size() && pairs[known].a == first.a && pairs[known].b == first.b)
        {
            before = pairs[known++].patches;
        }
        const i32 after = std::max(before + added - removed, 0);
        if (after > 0)
        {
            pairsNext.push_back({first.a, first.b, after});
        }
        Contact contact;
        contact.a = {first.a};
        contact.b = {first.b};
        contact.userDataA = userData(first.a);
        contact.userDataB = userData(first.b);
        if (first.kind != 2) // the pair's first entry is its hardest touching patch, if it touched at all
        {
            contact.point = first.point;
            contact.normal = first.normal;
            contact.relativeVelocity = first.relativeVelocity;
            contact.impulse = first.impulse;
            contact.surfaceA = first.surfaceA;
            contact.surfaceB = first.surfaceB;
            contact.phase = before == 0 ? ContactPhase::Began : ContactPhase::Persisted;
            contacts.push_back(contact);
        }
        if (after == 0 && (before > 0 || added > 0))
        {
            Contact ended;
            ended.phase = ContactPhase::Ended;
            ended.a = contact.a;
            ended.b = contact.b;
            ended.userDataA = contact.userDataA;
            ended.userDataB = contact.userDataB;
            contacts.push_back(ended);
        }
        begin = end;
    }
    for (; known < pairs.size(); ++known)
    {
        pairsNext.push_back(pairs[known]);
    }
    pairs.swap(pairsNext);
}

World::World(const WorldDesc& desc) : mImpl(std::make_unique<Impl>(desc)) {}

World::~World() = default;

namespace
{
// What the squares and the products of a moving body's momentum leave room for in 32 bits.
constexpr float kLightest = 1e-9f, kHeaviest = 1e12f;         // kg
constexpr float kLeastInertia = 1e-18f, kMostInertia = 1e17f; // kg m^2

JPH::Vec3 AtMost(JPH::Vec3 velocity, float fastest)
{
    const float speed = velocity.Length();
    return speed > fastest ? velocity * (0.999999f * fastest / speed) : velocity; // not a bit above, once rounded
}

std::string FindFault(const detail::BodyMass& body)
{
    if (!(body.mass >= kLightest && body.mass <= kHeaviest))
    {
        return std::format("its mass is {:g} kg: a body that moves has between {:g} and {:g}", body.mass, kLightest,
                           kHeaviest);
    }
    const float least = body.moments.ReduceMin(), most = body.moments.ReduceMax();
    if (!(least >= kLeastInertia && most <= kMostInertia))
    {
        return std::format("its moment of inertia is {:g} kg m^2: a body that moves has between {:g} and {:g}",
                           least >= kLeastInertia ? most : least, kLeastInertia, kMostInertia);
    }
    return {};
}

void SetMass(World::Impl& impl, JPH::Body& body, const detail::BodyMass& mass)
{
    JPH::MotionProperties& motion = *body.GetMotionProperties();
    // The library takes moments of less than 1e-6 kg m^2 for a mistake, and those of a ball of 1 m in their place: it
    // gets the mass, and the moments of a small body as of any other behind its back.
    motion.SetMassProperties(motion.GetAllowedDOFs(), {mass.mass, JPH::Mat44::sIdentity()});
    motion.SetInverseInertia(mass.moments.Reciprocal(), mass.axes);
    impl.extras[body.GetID().GetIndex()].inertia = FromJolt(mass.inertia);
}
} // namespace

BodyId World::CreateBody(const BodyDesc& desc, std::string* error)
{
    Impl& impl = *mImpl;
    const auto refuse = [&](std::string reason) -> BodyId
    {
        if (error != nullptr)
        {
            *error = std::move(reason);
        }
        else
        {
            AIR_LOG(Error, "Physics", "CreateBody: {}", reason);
        }
        return {};
    };
    if (!desc.shape)
    {
        return refuse("no shape");
    }
    JPH::RefConst<JPH::Shape> shape = ShapeAccess::Get(desc.shape);
    if (desc.motion == Motion::Dynamic && shape->MustBeStatic())
    {
        return refuse("a mesh or a height field cannot be a dynamic body");
    }
    if (desc.hasCentreOfMass)
    {
        const JPH::Vec3 offset = ToJolt(desc.centreOfMass) - shape->GetCenterOfMass();
        JPH::OffsetCenterOfMassShapeSettings moved(offset, shape);
        moved.SetEmbedded();
        const JPH::ShapeSettings::ShapeResult result = moved.Create();
        if (result.HasError())
        {
            return refuse(std::format("centre of mass: {}", result.GetError().c_str()));
        }
        shape = result.Get();
    }
    const JPH::EMotionType motion = desc.motion == Motion::Static      ? JPH::EMotionType::Static
                                    : desc.motion == Motion::Kinematic ? JPH::EMotionType::Kinematic
                                                                       : JPH::EMotionType::Dynamic;
    JPH::BodyCreationSettings settings(shape, ToJolt(desc.pose.position), ToJolt(Normalize(desc.pose.orientation)),
                                       motion, JPH::ObjectLayer(desc.layer));
    settings.mLinearVelocity = AtMost(ToJolt(desc.velocity), settings.mMaxLinearVelocity);
    settings.mAngularVelocity = AtMost(ToJolt(desc.angularVelocity), settings.mMaxAngularVelocity);
    settings.mUserData = desc.userData;
    settings.mIsSensor = desc.sensor;
    settings.mAllowSleeping = desc.canSleep;
    settings.mFriction = desc.friction;
    settings.mRestitution = desc.restitution;
    settings.mLinearDamping = desc.linearDamping;
    settings.mAngularDamping = desc.angularDamping;
    settings.mGravityFactor = desc.gravityScale;
    settings.mMotionQuality =
        desc.sweep == Sweep::Never ? JPH::EMotionQuality::Discrete : JPH::EMotionQuality::LinearCast;
    // A spinning body keeps its angular momentum, not its angular velocity (as FreeBody does).
    settings.mApplyGyroscopicForce = true;
    // A kinematic body moves as it is told: its mass never counts, and a mesh has none. A dynamic one gets its own
    // below.
    settings.mOverrideMassProperties = JPH::EOverrideMassProperties::MassAndInertiaProvided;
    settings.mMassPropertiesOverride = {1.0f, JPH::Mat44::sIdentity()};
    detail::BodyMass mass;
    if (desc.motion == Motion::Dynamic)
    {
        const bool givenInertia = desc.inertia.x > 0.0f && desc.inertia.y > 0.0f && desc.inertia.z > 0.0f;
        if (desc.mass > 0.0f && givenInertia)
        {
            mass.mass = desc.mass;
            mass.inertia = mass.moments = ToJolt(desc.inertia);
        }
        else
        {
            mass = detail::BodyMassOf(
                *shape, desc.mass > 0.0f ? desc.mass : shape->GetMassProperties().mMass * desc.density / 1000.0f);
        }
        if (std::string fault = FindFault(mass); !fault.empty())
        {
            return refuse(std::move(fault));
        }
    }
    const JPH::BodyID id = impl.Bodies().CreateAndAddBody(settings, desc.startAsleep ? JPH::EActivation::DontActivate
                                                                                     : JPH::EActivation::Activate);
    if (id.IsInvalid())
    {
        return refuse(std::format("the world is full: it holds {} bodies", impl.desc.maxBodies));
    }
    detail::BodyExtra& extra = impl.extras[id.GetIndex()];
    extra = {};
    extra.sequence = id.GetSequenceNumber();
    if (desc.motion == Motion::Dynamic)
    {
        SetMass(impl, *impl.system.GetBodyLockInterfaceNoLock().TryGetBody(id), mass);
    }
    return {id.GetIndexAndSequenceNumber()};
}

void World::DestroyBody(BodyId body)
{
    Impl& impl = *mImpl;
    if (impl.TryGetOwn(body) == nullptr)
    {
        return;
    }
    const JPH::BodyID id(body.value);
    std::erase_if(impl.models, [&](const std::unique_ptr<detail::ModelBody>& model) { return model->id == id; });
    if (const u32 pending = std::exchange(impl.extras[id.GetIndex()].pending, 0))
    {
        impl.forces[pending - 1].id = {};
    }
    impl.RemoveJointsOf(*impl.TryGet(body));
    impl.Bodies().RemoveBody(id);
    impl.Bodies().DestroyBody(id);
}

bool World::IsValid(BodyId body) const
{
    return mImpl->TryGet(body) != nullptr;
}

bool World::IsFull() const
{
    return mImpl->system.GetNumBodies() >= mImpl->system.GetMaxBodies();
}

u32 World::BodyCount() const
{
    return mImpl->system.GetNumBodies();
}

Pose World::BodyPose(BodyId body) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    return jolt != nullptr ? Pose{FromJolt(jolt->GetPosition()), FromJolt(jolt->GetRotation())} : Pose{};
}

Pose World::PreviousPose(BodyId body) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    if (jolt == nullptr)
    {
        return {};
    }
    const detail::BodyExtra& extra = mImpl->extras[jolt->GetID().GetIndex()];
    return extra.previousStep == mImpl->stepCount && extra.previousStep != 0
               ? extra.previous
               : Pose{FromJolt(jolt->GetPosition()), FromJolt(jolt->GetRotation())};
}

u32 World::JumpCount(BodyId body) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    return jolt != nullptr ? mImpl->extras[jolt->GetID().GetIndex()].jumps : 0;
}

BodyState World::State(BodyId body) const
{
    BodyState state;
    state.mass = 0.0f;
    state.inertia = {};
    if (const JPH::Body* jolt = mImpl->TryGet(body))
    {
        mImpl->FillState(*jolt, state);
    }
    return state;
}

Vec3 World::CentreOfMass(BodyId body) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    return jolt != nullptr ? FromJolt(jolt->GetShape()->GetCenterOfMass()) : Vec3{};
}

Vec3 World::VelocityAt(BodyId body, Vec3 worldPoint) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    return jolt != nullptr && !jolt->IsStatic() ? FromJolt(jolt->GetPointVelocity(ToJolt(worldPoint))) : Vec3{};
}

Motion World::MotionOf(BodyId body) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    return jolt == nullptr || jolt->IsStatic() ? Motion::Static
           : jolt->IsKinematic()               ? Motion::Kinematic
                                               : Motion::Dynamic;
}

Layer World::LayerOf(BodyId body) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    if (jolt == nullptr)
    {
        return Layer::Static;
    }
    return jolt->GetObjectLayer() == detail::kCharacterBodyLayer ? Layer::Character : Layer(jolt->GetObjectLayer());
}

ShapeRef World::ShapeOf(BodyId body) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    return jolt != nullptr ? ShapeAccess::Make(jolt->GetShape()) : ShapeRef{};
}

u64 World::UserData(BodyId body) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    return jolt != nullptr ? jolt->GetUserData() : 0;
}

void World::SetUserData(BodyId body, u64 userData)
{
    if (JPH::Body* jolt = mImpl->TryGet(body))
    {
        jolt->SetUserData(userData);
    }
}

void World::SetPose(BodyId body, const Pose& pose)
{
    Impl& impl = *mImpl;
    if (const JPH::Body* jolt = impl.TryGetOwn(body))
    {
        impl.Bodies().SetPositionAndRotation(
            JPH::BodyID(body.value), ToJolt(pose.position), ToJolt(Normalize(pose.orientation)),
            jolt->IsStatic() ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
        impl.Jump(jolt->GetID());
    }
}

void World::SetVelocity(BodyId body, Vec3 velocity, Vec3 angularVelocity)
{
    Impl& impl = *mImpl;
    const JPH::Body* jolt = impl.TryGetOwn(body);
    if (jolt != nullptr && !jolt->IsStatic())
    {
        impl.Bodies().SetLinearAndAngularVelocity(JPH::BodyID(body.value), ToJolt(velocity), ToJolt(angularVelocity));
    }
}

void World::MoveKinematic(BodyId body, const Pose& target)
{
    Impl& impl = *mImpl;
    const JPH::Body* jolt = impl.TryGetOwn(body);
    if (jolt != nullptr && !jolt->IsStatic())
    {
        impl.Bodies().MoveKinematic(JPH::BodyID(body.value), ToJolt(target.position),
                                    ToJolt(Normalize(target.orientation)), kStepSeconds);
    }
}

void World::SetLayer(BodyId body, Layer layer)
{
    if (mImpl->TryGetOwn(body) != nullptr)
    {
        mImpl->Bodies().SetObjectLayer(JPH::BodyID(body.value), JPH::ObjectLayer(layer));
    }
}

void World::SetShape(BodyId body, const ShapeRef& shape, bool updateMass)
{
    Impl& impl = *mImpl;
    JPH::Body* const jolt = impl.TryGetOwn(body);
    if (jolt == nullptr || !shape)
    {
        return;
    }
    const JPH::Shape* next = ShapeAccess::Get(shape);
    detail::BodyMass mass;
    if (jolt->IsDynamic())
    {
        std::string fault = "a mesh or a height field cannot be a dynamic body";
        if (!next->MustBeStatic())
        {
            mass = detail::BodyMassOf(*next, next->GetMassProperties().mMass);
            fault = updateMass ? FindFault(mass) : std::string();
        }
        if (!fault.empty())
        {
            AIR_LOG(Error, "Physics", "SetShape: {}", fault);
            return;
        }
    }
    impl.Bodies().SetShape(jolt->GetID(), next, false, JPH::EActivation::Activate);
    if (jolt->IsDynamic() && updateMass)
    {
        SetMass(impl, *jolt, mass);
    }
}

namespace
{
// An external force for the next step: one entry per body, in the order bodies were first pushed.
void Push(World::Impl& impl, BodyId body, Vec3 force, Vec3 torque)
{
    const JPH::Body* jolt = impl.TryGet(body);
    if (jolt == nullptr || !jolt->IsDynamic())
    {
        return;
    }
    const JPH::BodyID id(body.value);
    u32& place = impl.extras[id.GetIndex()].pending;
    if (place == 0)
    {
        impl.forces.push_back({id, {}, {}});
        place = u32(impl.forces.size());
    }
    impl.forces[place - 1].force += force;
    impl.forces[place - 1].torque += torque;
}

} // namespace

void World::AddForce(BodyId body, Vec3 forceWorld)
{
    Push(*mImpl, body, forceWorld, {});
}

void World::AddForce(BodyId body, Vec3 forceWorld, Vec3 pointWorld)
{
    if (const JPH::Body* jolt = mImpl->TryGet(body))
    {
        Push(*mImpl, body, forceWorld, Cross(pointWorld - FromJolt(jolt->GetCenterOfMassPosition()), forceWorld));
    }
}

void World::AddTorque(BodyId body, Vec3 torqueWorld)
{
    Push(*mImpl, body, {}, torqueWorld);
}

void World::AddImpulse(BodyId body, Vec3 impulseWorld)
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    if (jolt != nullptr && jolt->IsDynamic())
    {
        mImpl->Bodies().AddImpulse(jolt->GetID(), detail::Tamed(impulseWorld, detail::MoveOf(*jolt)));
    }
}

void World::AddImpulse(BodyId body, Vec3 impulseWorld, Vec3 pointWorld)
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    if (jolt != nullptr && jolt->IsDynamic())
    {
        detail::PushAtPoint(mImpl->Bodies(), *jolt, impulseWorld, pointWorld);
    }
}

void World::AddAngularImpulse(BodyId body, Vec3 impulseWorld)
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    if (jolt != nullptr && jolt->IsDynamic())
    {
        mImpl->Bodies().AddAngularImpulse(jolt->GetID(), detail::Tamed(impulseWorld, detail::TurnOf(*jolt)));
    }
}

bool World::IsAsleep(BodyId body) const
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    return jolt != nullptr && !jolt->IsStatic() && !jolt->IsActive();
}

void World::Wake(BodyId body)
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    if (jolt != nullptr && !jolt->IsStatic())
    {
        mImpl->Bodies().ActivateBody(JPH::BodyID(body.value));
    }
}

void World::Sleep(BodyId body)
{
    const JPH::Body* jolt = mImpl->TryGet(body);
    if (jolt != nullptr && !jolt->IsStatic())
    {
        mImpl->Bodies().DeactivateBody(JPH::BodyID(body.value));
    }
}

void World::SetCanSleep(BodyId body, bool canSleep)
{
    JPH::Body* jolt = mImpl->TryGet(body);
    if (jolt != nullptr && !jolt->IsStatic())
    {
        jolt->SetAllowSleeping(canSleep);
    }
}

u32 World::AwakeCount() const
{
    return mImpl->system.GetNumActiveBodies(JPH::EBodyType::RigidBody);
}

void World::AddDynamics(BodyId body, Dynamics& model)
{
    Impl& impl = *mImpl;
    const JPH::Body* jolt = impl.TryGet(body);
    if (jolt == nullptr || !jolt->IsDynamic())
    {
        AIR_LOG(Error, "Physics", "AddDynamics: a model needs a dynamic body");
        return;
    }
    auto entry = std::make_unique<detail::ModelBody>();
    entry->world = &impl;
    entry->model = &model;
    entry->id = JPH::BodyID(body.value);
    impl.FillState(*jolt, entry->state);
    impl.models.push_back(std::move(entry));
    Wake(body);
}

void World::RemoveDynamics(Dynamics& model)
{
    Impl& impl = *mImpl;
    for (auto it = impl.models.begin(); it != impl.models.end();)
    {
        if ((*it)->model == &model)
        {
            // Left to itself, the body may rest again.
            if (JPH::Body* body = impl.system.GetBodyLockInterfaceNoLock().TryGetBody((*it)->id))
            {
                body->SetAllowSleeping(true);
            }
            it = impl.models.erase(it);
        }
        else
        {
            ++it;
        }
    }
}

void World::Step()
{
    Impl& impl = *mImpl;
    // What is awake may move: keep where it was, for drawing between steps.
    const u64 step = impl.stepCount + 1;
    const JPH::uint32 awake = impl.system.GetNumActiveBodies(JPH::EBodyType::RigidBody);
    const JPH::BodyID* active = impl.system.GetActiveBodiesUnsafe(JPH::EBodyType::RigidBody);
    for (JPH::uint32 i = 0; i < awake; ++i)
    {
        if (const JPH::Body* body = impl.system.GetBodyLockInterfaceNoLock().TryGetBody(active[i]))
        {
            detail::BodyExtra& extra = impl.extras[active[i].GetIndex()];
            extra.previous = {FromJolt(body->GetPosition()), FromJolt(body->GetRotation())};
            extra.previousStep = step;
        }
    }
    // People first: what they push and stand on moves in this step.
    for (Character* character : impl.characters)
    {
        character->GetImpl().Step();
    }
    impl.collector.Reset(impl.desc.tasks != nullptr ? impl.desc.tasks->GetWorkerCount() + 1 : 1);
    // Keep small steps on the owner. With few active bodies, waking workers
    // for four short solves costs more than the solves themselves.
    JPH::JobSystem* jobs = impl.parallelJobs && awake >= 32 ? impl.parallelJobs.get() : impl.jobs.get();
    const float dt = kStepSeconds / float(impl.substeps);
    for (u32 substep = 0; substep < impl.substeps; ++substep)
    {
        const double time = double(impl.stepCount) * double(kStepSeconds) + double(substep) * double(dt);
        impl.StepModels(dt, time);
        for (const detail::PendingForce& pending : impl.forces)
        {
            if (const JPH::Body* body = impl.system.GetBodyLockInterfaceNoLock().TryGetBody(pending.id))
            {
                impl.Bodies().AddForceAndTorque(pending.id, detail::Tamed(pending.force, detail::MoveOf(*body) * dt),
                                                detail::Tamed(pending.torque, detail::TurnOf(*body) * dt));
            }
        }
        const JPH::EPhysicsUpdateError error = impl.system.Update(dt, 1, impl.temp.get(), jobs);
        if (error != JPH::EPhysicsUpdateError::None)
        {
            AIR_LOG(Warning, "Physics", "step {}: the world's tables are full (error {}): contacts were dropped", step,
                    u32(error));
        }
    }
    for (const detail::PendingForce& pending : impl.forces)
    {
        if (!pending.id.IsInvalid())
        {
            impl.extras[pending.id.GetIndex()].pending = 0;
        }
    }
    impl.forces.clear();
    impl.stepCount = step;
    impl.MergeContacts();
}

u64 World::StepCount() const
{
    return mImpl->stepCount;
}

double World::Time() const
{
    return double(mImpl->stepCount) * double(kStepSeconds);
}

u32 World::Substeps() const
{
    return mImpl->substeps;
}

void World::SetSubsteps(u32 substeps)
{
    mImpl->substeps = std::max(substeps, 1u);
}

Vec3 World::Gravity() const
{
    return FromJolt(mImpl->system.GetGravity());
}

void World::SetGravity(Vec3 gravity)
{
    mImpl->system.SetGravity(ToJolt(gravity));
}

std::span<const Contact> World::Contacts() const
{
    return mImpl->contacts;
}

u64 World::StateHash() const
{
    const Impl& impl = *mImpl;
    JPH::BodyIDVector ids;
    impl.system.GetBodies(ids);
    std::sort(ids.begin(), ids.end());
    u64 hash = 1469598103934665603ull; // FNV-1a
    const auto mix = [&](const void* data, size_t size)
    {
        const u8* bytes = static_cast<const u8*>(data);
        for (size_t i = 0; i < size; ++i)
        {
            hash = (hash ^ bytes[i]) * 1099511628211ull;
        }
    };
    for (const JPH::BodyID id : ids)
    {
        const JPH::Body* body = impl.system.GetBodyLockInterfaceNoLock().TryGetBody(id);
        if (body == nullptr)
        {
            continue;
        }
        const u32 value = id.GetIndexAndSequenceNumber();
        const Vec3 position = FromJolt(body->GetPosition());
        const Quat rotation = FromJolt(body->GetRotation());
        const Vec3 velocity = body->IsStatic() ? Vec3{} : FromJolt(body->GetLinearVelocity());
        const Vec3 angular = body->IsStatic() ? Vec3{} : FromJolt(body->GetAngularVelocity());
        const u8 awake = body->IsActive() ? 1 : 0;
        mix(&value, sizeof(value));
        mix(&position, sizeof(position));
        mix(&rotation, sizeof(rotation));
        mix(&velocity, sizeof(velocity));
        mix(&angular, sizeof(angular));
        mix(&awake, sizeof(awake));
    }
    for (const Character* character : impl.characters)
    {
        const CharacterState& state = character->State();
        const u8 footing = u8(state.footing);
        mix(&state.position, sizeof(state.position));
        mix(&state.velocity, sizeof(state.velocity));
        mix(&footing, sizeof(footing));
    }
    return hash;
}

} // namespace air::physics
