// air.physics, air.character and air.rotation.

#include "Modules.h"

#include "air/core/TaskSystem.h"
#include "air/gameplay/Bind.h"

#include <algorithm>
#include <cmath>

namespace air::gameplay
{

namespace
{

// How scripts describe a body. The names are BodyDesc's.
struct BodySetup
{
    Vec3 position;
    Vec3 rotation;
    std::optional<physics::Motion> motion;
    std::optional<physics::Layer> layer;
    physics::Surface surface = physics::Surface::Concrete;
    std::optional<float> mass;
    float density = 1000.0f;
    Vec3 velocity;
    Vec3 angularVelocity;
    std::optional<float> friction;
    std::optional<float> restitution;
    float linearDamping = 0.0f;
    float angularDamping = 0.0f;
    float gravityScale = 1.0f;
    bool sensor = false;
    std::optional<bool> touches;
    u32 owner = 0;
};

struct CharacterSetup : physics::CharacterDesc
{
    u32 owner = 0;
};

} // namespace

} // namespace air::gameplay

namespace air::script
{

template <> struct Record<gameplay::BodySetup>
{
    using T = gameplay::BodySetup;
    static constexpr std::string_view kName = "BodySetup";
    static constexpr std::string_view kAbout = "How a body starts, and what it is to the others.";
    static constexpr auto kFields = std::tuple(
        Field("position", &T::position, "m", gameplay::kPlaceLimits),
        Field("rotation", &T::rotation, "air.rotation", gameplay::kRotationLimits),
        Field("motion", &T::motion,
              "\"dynamic\", and \"static\" for a sensor. A kinematic body goes where moveTo sends it and pushes what "
              "it meets."),
        Field("layer", &T::layer,
              "What it is to the others: \"static\" for one that never moves, \"sensor\" for a "
              "sensor, else \"dynamic\"."),
        Field("surface", &T::surface, "Friction and bounce as this has them; \"concrete\"."),
        Field("mass", &T::mass, "kg; left out, it follows from `density`.", gameplay::kMassLimits),
        Field("density", &T::density, "kg/m^3; 1000.", {0.1, 1e5}),
        Field("velocity", &T::velocity, "m/s; nothing goes faster than 500.", gameplay::kVelocityLimits),
        Field("angularVelocity", &T::angularVelocity, "rad/s; nothing turns faster than 47.",
              gameplay::kVelocityLimits),
        Field("friction", &T::friction, "In place of the surface's.", {0.0, 100.0}),
        Field("restitution", &T::restitution, "How much of a hit's speed it gives back; in place of the surface's.",
              {0.0, 1.0}),
        Field("linearDamping", &T::linearDamping, "The part of its velocity it loses in a second; 0.", {0.0, 1e4}),
        Field("angularDamping", &T::angularDamping, "The same of its angular velocity; 0.", {0.0, 1e4}),
        Field("gravityScale", &T::gravityScale, "1 when left out.", {-1e3, 1e3}),
        Field("sensor", &T::sensor, "It pushes nothing and tells who is inside it."),
        Field("touches", &T::touches, "What it touches is told as events (@air/world); sensors do so by themselves."),
        Field("owner", &T::owner, "The id of the entity it belongs to; @air/components sets it."));
};
template <> struct Record<gameplay::CharacterSetup>
{
    using T = gameplay::CharacterSetup;
    static constexpr std::string_view kName = "CharacterSetup";
    static constexpr std::string_view kAbout = "A person: a capsule that walks, climbs steps, jumps, pushes and falls.";
    static constexpr auto kFields = std::tuple(
        Field<T, physics::Vec3>("position", &T::position, "Of the feet, m.", gameplay::kPlaceLimits),
        Field<T, float>("height", &T::height, "m; 1.8.", {0.05, 100.0}),
        Field<T, float>("radius", &T::radius, "m; 0.3.", {0.01, 50.0}),
        Field<T, float>("mass", &T::mass, "kg; 80.", gameplay::kMassLimits),
        Field<T, float>("walkSpeed", &T::walkSpeed, "m/s; 1.4.", {0.0, 1e3}),
        Field<T, float>("jogSpeed", &T::jogSpeed, "m/s; 3.2.", {0.0, 1e3}),
        Field<T, float>("sprintSpeed", &T::sprintSpeed, "m/s; 6.", {0.0, 1e3}),
        Field<T, float>("acceleration", &T::acceleration, "m/s^2 on the ground; 12.", {0.0, 1e6}),
        Field<T, float>("airControl", &T::airControl, "How much of it there is in the air; 0.2.", {0.0, 100.0}),
        Field<T, float>("maxSlope", &T::maxSlope, "rad: it stands up to this and slides beyond; 45 degrees.",
                        {0.0, 1.5707}),
        Field<T, float>("stepHeight", &T::stepHeight, "m it climbs without jumping; 0.3.", {0.0, 100.0}),
        Field<T, float>("jumpHeight", &T::jumpHeight, "m; 0.5.", {0.0, 1e4}),
        Field<T, float>("pushForce", &T::pushForce, "N; 400.", {0.0, 1e9}),
        Field("owner", &T::owner, "The id of the entity it belongs to; @air/components sets it."));
};

} // namespace air::script

namespace air::gameplay
{

namespace
{

using physics::BodyId;
using physics::World;
using script::Fail;
using script::Within;

// --- rotations ---------------------------------------------------------------------------------------------------

Vec3 Rotated(Vec3 rotation, Vec3 v)
{
    return Rotate(ToQuat(rotation), v);
}

Vec3 Unrotated(Vec3 rotation, Vec3 v)
{
    return InverseRotate(ToQuat(rotation), v);
}

Vec3 Combined(Vec3 first, Vec3 second)
{
    return ToRotation(ToQuat(second) * ToQuat(first));
}

Vec3 Between(Vec3 from, Vec3 to, float part)
{
    const Quat a = ToQuat(from);
    return ToRotation(Normalize(a * ToQuat(ToRotation(Conjugate(a) * ToQuat(to)) * part)));
}

// The rotation that turns +z to `forward` and keeps +y as far up as it can.
Vec3 Looking(Vec3 forward, std::optional<Vec3> up)
{
    const Vec3 z = Normalize(forward);
    if (Length(z) == 0.0f)
    {
        Fail("a direction of length 0 leads nowhere");
    }
    Vec3 x = Cross(up.value_or(physics::kUp), z);
    if (Length(x) < 1e-6f) // along `up`
    {
        x = Cross(std::abs(z.y) < 0.9f ? physics::kUp : physics::kForward, z);
    }
    x = Normalize(x);
    const Vec3 y = Cross(z, x);
    // From the matrix with these columns; the largest of w, x, y, z first, which keeps the division sound.
    const float trace = x.x + y.y + z.z;
    Quat q;
    if (trace > 0.0f)
    {
        const float s = 2.0f * std::sqrt(trace + 1.0f);
        q = {(y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25f * s};
    }
    else if (x.x > y.y && x.x > z.z)
    {
        const float s = 2.0f * std::sqrt(1.0f + x.x - y.y - z.z);
        q = {0.25f * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s};
    }
    else if (y.y > z.z)
    {
        const float s = 2.0f * std::sqrt(1.0f + y.y - x.x - z.z);
        q = {(y.x + x.y) / s, 0.25f * s, (z.y + y.z) / s, (z.x - x.z) / s};
    }
    else
    {
        const float s = 2.0f * std::sqrt(1.0f + z.z - x.x - y.y);
        q = {(z.x + x.z) / s, (z.y + y.z) / s, 0.25f * s, (x.y - y.x) / s};
    }
    return ToRotation(Normalize(q));
}

// --- bodies ------------------------------------------------------------------------------------------------------

BodyId Alive(const World& world, BodyId body)
{
    if (!world.IsValid(body)) [[unlikely]]
    {
        Fail("this body was destroyed");
    }
    return body;
}

Vec3 Place(Vec3 position)
{
    return Within(kPlaceLimits, position, "the position");
}

float Size(float value, std::string_view what)
{
    return Within(kSizeLimits, value, what);
}

// Its height without the round ends.
void IsCapsule(float height, float radius)
{
    if (!(height > 2.0f * radius))
    {
        Fail("a capsule {} high is no higher than its two round ends of {}", height, radius);
    }
}

u64 UserData(u32 owner, bool touches)
{
    return owner | (touches ? kTellsTouches : 0);
}

BodyId Create(World& world, physics::ShapeRef shape, const std::optional<BodySetup>& given)
{
    using physics::Layer;
    using physics::Motion;
    const BodySetup setup = given.value_or(BodySetup{});
    const Motion motion = setup.motion.value_or(setup.sensor ? Motion::Static : Motion::Dynamic);
    const Layer layer = setup.sensor ? Layer::Sensor : motion == Motion::Static ? Layer::Static : Layer::Dynamic;
    std::string error;
    const BodyId body = world.CreateBody({.shape = std::move(shape),
                                          .pose = {setup.position, ToQuat(setup.rotation)},
                                          .motion = motion,
                                          .layer = setup.layer.value_or(layer),
                                          .density = setup.density,
                                          .mass = setup.mass.value_or(0.0f), // from the density
                                          .velocity = setup.velocity,
                                          .angularVelocity = setup.angularVelocity,
                                          .friction = setup.friction.value_or(-1.0f), // the surface's
                                          .restitution = setup.restitution.value_or(-1.0f),
                                          .linearDamping = setup.linearDamping,
                                          .angularDamping = setup.angularDamping,
                                          .gravityScale = setup.gravityScale,
                                          .sensor = setup.sensor,
                                          .userData = UserData(setup.owner, setup.touches.value_or(setup.sensor))},
                                         &error);
    if (!body.IsValid())
    {
        Fail("{}", error);
    }
    return body;
}

physics::Surface SurfaceOf(const std::optional<BodySetup>& setup)
{
    return setup ? setup->surface : BodySetup{}.surface;
}

BodyId CreateBox(World& world, Bodies& bodies, Vec3 size, const std::optional<BodySetup>& setup)
{
    Within(kSizeLimits, size, "the size");
    return Create(world, bodies.Box(size, SurfaceOf(setup)), setup);
}

BodyId CreateSphere(World& world, Bodies& bodies, float radius, const std::optional<BodySetup>& setup)
{
    return Create(world, bodies.Sphere(Size(radius, "the radius"), SurfaceOf(setup)), setup);
}

BodyId CreateCapsule(World& world, Bodies& bodies, float height, float radius, const std::optional<BodySetup>& setup)
{
    IsCapsule(Size(height, "the height"), Size(radius, "the radius"));
    return Create(world, bodies.Capsule(height, radius, SurfaceOf(setup)), setup);
}

BodyId CreateCylinder(World& world, Bodies& bodies, float height, float radius, const std::optional<BodySetup>& setup)
{
    Size(height, "the height");
    return Create(world, bodies.Cylinder(height, Size(radius, "the radius"), SurfaceOf(setup)), setup);
}

BodyId CreateHull(World& world, const std::vector<Vec3>& points, const std::optional<BodySetup>& setup)
{
    for (const Vec3 point : points)
    {
        Within({-kSizeLimits.most, kSizeLimits.most}, point, "a point");
    }
    physics::ShapeRef shape = physics::MakeConvexHull(points, SurfaceOf(setup));
    if (!shape)
    {
        Fail("a hull needs four points or more that do not lie in one plane");
    }
    return Create(world, std::move(shape), setup);
}

void Destroy(World& world, BodyId body)
{
    world.DestroyBody(Alive(world, body));
}

bool Exists(World& world, BodyId body)
{
    return world.IsValid(body);
}

Vec3 PositionOf(World& world, BodyId body)
{
    return world.BodyPose(Alive(world, body)).position;
}

Vec3 RotationOf(World& world, BodyId body)
{
    return ToRotation(world.BodyPose(Alive(world, body)).orientation);
}

std::tuple<Vec3, Vec3> VelocityOf(World& world, BodyId body)
{
    const physics::BodyState state = world.State(Alive(world, body));
    return {state.velocity, state.angularVelocity};
}

float MassOf(World& world, BodyId body)
{
    return world.State(Alive(world, body)).mass;
}

u32 Owner(World& world, BodyId body)
{
    return OwnerOf(world.UserData(Alive(world, body)));
}

void SetOwner(World& world, BodyId body, u32 owner)
{
    world.SetUserData(body, UserData(owner, world.UserData(Alive(world, body)) & kTellsTouches));
}

void SetPose(World& world, BodyId body, Vec3 position, std::optional<Vec3> rotation)
{
    const Quat old = world.BodyPose(Alive(world, body)).orientation;
    world.SetPose(body, {Place(position), rotation ? ToQuat(*rotation) : old});
}

void MoveTo(World& world, BodyId body, Vec3 position, std::optional<Vec3> rotation)
{
    if (world.MotionOf(Alive(world, body)) != physics::Motion::Kinematic)
    {
        Fail("only a kinematic body goes where it is sent");
    }
    world.MoveKinematic(body, {Place(position), rotation ? ToQuat(*rotation) : world.BodyPose(body).orientation});
}

void SetVelocity(World& world, BodyId body, Vec3 velocity, std::optional<Vec3> angularVelocity)
{
    const Vec3 old = world.State(Alive(world, body)).angularVelocity;
    world.SetVelocity(body, Within(kVelocityLimits, velocity, "the velocity"),
                      Within(kVelocityLimits, angularVelocity.value_or(old), "the angular velocity"));
}

void AddForce(World& world, BodyId body, Vec3 force, std::optional<Vec3> point)
{
    Within(kForceLimits, force, "the force");
    Alive(world, body);
    point ? world.AddForce(body, force, Place(*point)) : world.AddForce(body, force);
}

void AddImpulse(World& world, BodyId body, Vec3 impulse, std::optional<Vec3> point)
{
    Within(kForceLimits, impulse, "the impulse");
    Alive(world, body);
    point ? world.AddImpulse(body, impulse, Place(*point)) : world.AddImpulse(body, impulse);
}

void AddTorque(World& world, BodyId body, Vec3 torque)
{
    world.AddTorque(Alive(world, body), Within(kForceLimits, torque, "the torque"));
}

void AddAngularImpulse(World& world, BodyId body, Vec3 impulse)
{
    world.AddAngularImpulse(Alive(world, body), Within(kForceLimits, impulse, "the impulse"));
}

bool IsAsleep(World& world, BodyId body)
{
    return world.IsAsleep(Alive(world, body));
}

void Wake(World& world, BodyId body)
{
    world.Wake(Alive(world, body));
}

void SetGravity(World& world, Vec3 gravity)
{
    world.SetGravity(Within(kAccelerationLimits, gravity, "the gravity"));
}

// --- queries -----------------------------------------------------------------------------------------------------

physics::QueryFilter Filter(std::optional<BodyId> ignore, std::optional<u32> layers)
{
    return {.layers = layers.value_or(physics::kSolidLayers), .ignore = ignore.value_or(BodyId{})};
}

Vec3 Direction(Vec3 direction)
{
    const float length = Length(direction);
    if (!(length > 0.0f) || !std::isfinite(length))
    {
        Fail("a direction of length {} leads nowhere", length);
    }
    return direction * (1.0f / length);
}

float Reach(float reach)
{
    return Within(kReachLimits, reach, "how far to look");
}

using Met = std::tuple<std::optional<float>, Vec3, Vec3, std::optional<BodyId>>;

Met CastRay(World& world, Vec3 origin, Vec3 direction, float reach, std::optional<BodyId> ignore,
            std::optional<u32> layers)
{
    physics::Hit hit;
    if (!world.CastRay(Place(origin), Direction(direction), Reach(reach), Filter(ignore, layers), hit))
    {
        return {std::nullopt, {}, {}, std::nullopt};
    }
    return {hit.distance, hit.point, hit.normal, hit.body};
}

Met CastSphere(World& world, Vec3 origin, float radius, Vec3 direction, float reach, std::optional<BodyId> ignore,
               std::optional<u32> layers)
{
    physics::Hit hit;
    if (!world.CastSphere(Place(origin), Size(radius, "the radius"), Direction(direction), Reach(reach),
                          Filter(ignore, layers), hit))
    {
        return {std::nullopt, {}, {}, std::nullopt};
    }
    return {hit.distance, hit.point, hit.normal, hit.body};
}

// Many rays on all cores: queries only read the world, which nothing changes while a script waits.
std::vector<double> CastRays(World& world, TaskSystem& tasks, const std::vector<Vec3>& origins,
                             const std::vector<Vec3>& directions, float reach, std::optional<u32> layers)
{
    constexpr u32 kBatch = 32; // about 20 microseconds
    if (origins.size() != directions.size())
    {
        Fail("{} origins and {} directions", origins.size(), directions.size());
    }
    Reach(reach);
    for (const Vec3 origin : origins)
    {
        Place(origin);
    }
    std::vector<double> distances(origins.size());
    const physics::QueryFilter filter = Filter(std::nullopt, layers);
    const auto cast = [&](u32 i)
    {
        const float length = Length(directions[i]);
        physics::Hit hit;
        const bool met = length > 0.0f && std::isfinite(length) &&
                         world.CastRay(origins[i], directions[i] * (1.0f / length), reach, filter, hit);
        distances[i] = met ? hit.distance : reach;
    };
    tasks.ParallelFor(u32(origins.size()), cast, kBatch);
    return distances;
}

std::vector<BodyId> OverlapSphere(World& world, Vec3 centre, float radius, std::optional<BodyId> ignore,
                                  std::optional<u32> layers)
{
    std::vector<BodyId> bodies;
    world.OverlapSphere(Place(centre), Size(radius, "the radius"), Filter(ignore, layers), bodies);
    return bodies;
}

std::vector<BodyId> OverlapBox(World& world, Vec3 centre, Vec3 size, std::optional<Vec3> rotation,
                               std::optional<BodyId> ignore, std::optional<u32> layers)
{
    Within(kSizeLimits, size, "the size");
    std::vector<BodyId> bodies;
    world.OverlapBox({Place(centre), ToQuat(rotation.value_or(Vec3{}))}, size * 0.5f, Filter(ignore, layers), bodies);
    return bodies;
}

// --- people ------------------------------------------------------------------------------------------------------

physics::Character& Person(Bodies& bodies, CharacterId id)
{
    physics::Character* character = bodies.Find(id);
    if (!character) [[unlikely]]
    {
        Fail("this character was destroyed");
    }
    return *character;
}

CharacterId CreateCharacter(World& world, Bodies& bodies, const std::optional<CharacterSetup>& given)
{
    const CharacterSetup setup = given.value_or(CharacterSetup{});
    IsCapsule(setup.height, setup.radius);
    if (world.IsFull())
    {
        Fail("the world is full: it holds {} bodies", world.BodyCount());
    }
    physics::CharacterDesc desc = setup;
    desc.userData = UserData(setup.owner, false);
    return bodies.Add(desc);
}

void DestroyCharacter(Bodies& bodies, CharacterId id)
{
    Person(bodies, id);
    bodies.Remove(id);
}

bool CharacterExists(Bodies& bodies, CharacterId id)
{
    return bodies.Find(id) != nullptr;
}

void Steer(Bodies& bodies, CharacterId id, Vec3 direction, std::optional<physics::Gait> gait, std::optional<bool> jump)
{
    Within(kVelocityLimits, direction, "the direction");
    Person(bodies, id)
        .SetInput({.direction = direction, .gait = gait.value_or(physics::Gait::Jog), .jump = jump.value_or(false)});
}

Vec3 CharacterPosition(Bodies& bodies, CharacterId id)
{
    return Person(bodies, id).State().position;
}

Vec3 CharacterVelocity(Bodies& bodies, CharacterId id)
{
    return Person(bodies, id).State().velocity;
}

void Teleport(Bodies& bodies, CharacterId id, Vec3 position)
{
    Person(bodies, id).Teleport(Place(position));
}

void SetCharacterVelocity(Bodies& bodies, CharacterId id, Vec3 velocity)
{
    Person(bodies, id).SetVelocity(Within(kVelocityLimits, velocity, "the velocity"));
}

physics::Footing FootingOf(Bodies& bodies, CharacterId id)
{
    return Person(bodies, id).State().footing;
}

std::tuple<std::optional<BodyId>, Vec3, physics::Surface> GroundOf(Bodies& bodies, CharacterId id)
{
    const physics::CharacterState& state = Person(bodies, id).State();
    return {state.ground.IsValid() ? std::optional(state.ground) : std::nullopt, state.groundNormal,
            state.groundSurface};
}

std::tuple<std::optional<BodyId>, float> StruckBy(Bodies& bodies, CharacterId id)
{
    const physics::CharacterState& state = Person(bodies, id).State();
    return {state.struckBy.IsValid() ? std::optional(state.struckBy) : std::nullopt, state.struckSpeed};
}

BodyId BodyOf(Bodies& bodies, CharacterId id)
{
    return Person(bodies, id).Body();
}

void SetCharacterOwner(World& world, Bodies& bodies, CharacterId id, u32 owner)
{
    SetOwner(world, Person(bodies, id).Body(), owner);
}

} // namespace

Quat ToQuat(Vec3 rotation)
{
    const float angle = Length(Within(kRotationLimits, rotation, "the rotation"));
    return angle > 0.0f ? physics::FromAxisAngle(rotation * (1.0f / angle), angle) : Quat{};
}

Vec3 ToRotation(Quat q)
{
    const float sign = q.w < 0.0f ? -1.0f : 1.0f; // the shorter way round
    const Vec3 axis{q.x * sign, q.y * sign, q.z * sign};
    const float sine = Length(axis);
    return sine > 0.0f ? axis * (2.0f * std::atan2(sine, q.w * sign) / sine) : Vec3{};
}

void AddPhysicsModules(script::Api& api)
{
    script::ApiModule& physics = api.Module(
        "air.physics",
        "Rigid bodies and what they meet. Metres, seconds, kilograms; y is up. The world moves on after every step of "
        "the scripts. A direction need not have length 1. `ignore` is a body a query passes through, and `layers` the "
        "sum of constants below: which bodies it meets, SOLID when it is left out.");
    physics.Function<&CreateBox>("createBox", "size, setup", "`size` is the whole box's, m.")
        .Function<&CreateSphere>("createSphere", "radius, setup", "")
        .Function<&CreateCapsule>("createCapsule", "height, radius, setup", "Upright, `height` from end to end.")
        .Function<&CreateCylinder>("createCylinder", "height, radius, setup", "Upright.")
        .Function<&CreateHull>("createHull", "points, setup",
                               "The convex body around the points. Made anew at every call: for a few, not for many.")
        .Function<&Destroy>("destroy", "body", "")
        .Function<&Exists>("exists", "body", "")
        .Function<&World::BodyCount>("count", "", "Bodies in the world.")
        .Function<&PositionOf>("position", "body", "")
        .Function<&RotationOf>("rotation", "body", "")
        .Function<&VelocityOf>("velocity", "body", "m/s, and the angular velocity in rad/s.")
        .Function<&MassOf>("mass", "body", "kg")
        .Function<&Owner>("owner", "body", "The id of the entity it belongs to; 0: none.")
        .Function<&SetOwner>("setOwner", "body, owner", "")
        .Function<&SetPose>("setPose", "body, position, rotation",
                            "Puts the body somewhere else at once; nothing in between is hit.")
        .Function<&MoveTo>("moveTo", "body, position, rotation",
                           "Sends a kinematic body there over the next step, pushing what is in its way.")
        .Function<&SetVelocity>("setVelocity", "body, velocity, angularVelocity", "")
        .Function<&AddForce>("addForce", "body, force, point",
                             "N during the next step, at the centre of mass or at a point of the world.")
        .Function<&AddTorque>("addTorque", "body, torque", "N m during the next step.")
        .Function<&AddImpulse>("addImpulse", "body, impulse, point",
                               "N s at once, at the centre of mass or at a point of the world.")
        .Function<&AddAngularImpulse>("addAngularImpulse", "body, impulse", "N m s at once.")
        .Function<&IsAsleep>("isAsleep", "body", "It has come to rest and costs nothing until something touches it.")
        .Function<&Wake>("wake", "body", "")
        .Function<&World::Gravity>("gravity", "", "m/s^2")
        .Function<&SetGravity>("setGravity", "gravity", "")
        .Function<&CastRay>("castRay", "origin, direction, reach, ignore, layers",
                            "The nearest body a ray meets: how far away, the point, the surface's normal and the body. "
                            "nil when there is none within reach.")
        .Function<&CastSphere>("castSphere", "origin, radius, direction, reach, ignore, layers",
                               "The same for a ball that flies along the ray.")
        .Function<&CastRays>("castRays", "origins, directions, reach, layers",
                             "Many rays at once, on all cores: how far each gets, `reach` when it meets nothing. From "
                             "about a hundred rays on faster than castRay in a loop.")
        .Function<&OverlapSphere>("overlapSphere", "centre, radius, ignore, layers", "The bodies in a ball.")
        .Function<&OverlapBox>("overlapBox", "centre, size, rotation, ignore, layers", "The bodies in a box.")
        .Constant("STATIC", physics::MaskOf(physics::Layer::Static), "What never moves.")
        .Constant("DYNAMIC", physics::MaskOf(physics::Layer::Dynamic), "Things.")
        .Constant("CHARACTER", physics::MaskOf(physics::Layer::Character), "People.")
        .Constant("VEHICLE", physics::MaskOf(physics::Layer::Vehicle), "")
        .Constant("DEBRIS", physics::MaskOf(physics::Layer::Debris), "What may not stop a person or a car.")
        .Constant("SENSOR", physics::MaskOf(physics::Layer::Sensor), "")
        .Constant("SOLID", physics::kSolidLayers, "All but sensors.")
        .Constant("GROUND", physics::kGroundLayers, "What one can stand on: static, dynamic and vehicles.");

    api.Module("air.character", "People on foot: they go where they are steered as far as the world lets them.")
        .Function<&CreateCharacter>("create", "setup", "")
        .Function<&DestroyCharacter>("destroy", "character", "")
        .Function<&CharacterExists>("exists", "character", "")
        .Function<&Steer>("steer", "character, direction, gait, jump",
                          "Where to go, in the ground's plane; its length up to 1 scales the gait's speed (\"jog\"). "
                          "Holds until the next call. `jump` leaves the ground at the next step.")
        .Function<&CharacterPosition>("position", "character", "Of the feet, m.")
        .Function<&CharacterVelocity>("velocity", "character", "m/s")
        .Function<&Teleport>("teleport", "character, position", "")
        .Function<&SetCharacterVelocity>("setVelocity", "character, velocity", "")
        .Function<&FootingOf>("footing", "character", "What it stands on: ground, a slope too steep to stand, or air.")
        .Function<&GroundOf>("ground", "character", "The body under its feet, the ground's normal and its surface.")
        .Function<&StruckBy>("struckBy", "character",
                             "The body that ran into it hardest during the last step, and how fast, m/s.")
        .Function<&BodyOf>("body", "character", "What casts, overlaps and touches name it by.")
        .Function<&SetCharacterOwner>("setOwner", "character, owner", "");

    api.Module("air.rotation", "Rotations are vectors: the axis, as long as the angle in radians. vector.zero does not "
                               "turn, and -r turns back what r turned. Things look along +z with +x on their left.")
        .Function<&Rotated>("apply", "rotation, v", "The vector turned.")
        .Function<&Unrotated>("undo", "rotation, v",
                              "The vector before it was turned: from the world to a thing's own.")
        .Function<&Combined>("combine", "first, second", "The one after the other.")
        .Function<&Between>("between", "from, to, part", "A part of the way, 0 .. 1, by the shorter way round.")
        .Function<&Looking>("looking", "direction, up", "The rotation of what looks there, upright.");
}

} // namespace air::gameplay
