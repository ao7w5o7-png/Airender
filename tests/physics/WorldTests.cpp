#include "TestFramework.h"

#include "air/physics/World.h"

#include <cmath>

using namespace air;
using namespace air::physics;

namespace
{
bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}

// A slab whose top is the plane y = 0.
BodyId AddGround(World& world, Surface surface = Surface::Tarmac)
{
    BodyDesc desc;
    desc.shape = MakeBox({50.0f, 0.5f, 50.0f}, surface);
    desc.pose.position = {0.0f, -0.5f, 0.0f};
    desc.motion = Motion::Static;
    desc.layer = Layer::Static;
    return world.CreateBody(desc);
}

// Holds its body up against gravity and counts its calls.
struct Hover final : Dynamics
{
    void Step(Body& body, float dt, double time) override
    {
        lastDt = dt;
        lastTime = time;
        ++calls;
        body.AddForce(-kGravity * body.State().mass * lift);
    }

    float lift = 1.0f;
    float lastDt = 0.0f;
    double lastTime = 0.0;
    int calls = 0;
};
} // namespace

TEST(World_BoxFallsOntoTheGroundAndSleeps)
{
    World world;
    AddGround(world);
    BodyDesc desc;
    desc.shape = MakeBox({0.5f, 0.5f, 0.5f}, Surface::Wood);
    desc.pose.position = {0.0f, 3.0f, 0.0f};
    desc.density = 600.0f;
    const BodyId box = world.CreateBody(desc);
    EXPECT(box.IsValid() && world.IsValid(box));
    EXPECT(Near(world.State(box).mass, 600.0f, 0.5f));
    // A cube's moment of inertia: m a^2 / 6.
    EXPECT(Near(world.State(box).inertia.x, 100.0f, 0.5f));
    bool began = false;
    for (int i = 0; i < 180; ++i)
    {
        world.Step();
        for (const Contact& contact : world.Contacts())
        {
            // The first touch; it bounces a little (wood on tarmac gives 15% back) and begins again, slower.
            if (contact.phase == ContactPhase::Began && contact.b == box && !began)
            {
                began = true;
                // Fell 2.5 m: about 7 m/s, and the ground stops 600 kg of it.
                EXPECT(contact.relativeVelocity.y < -6.0f && contact.relativeVelocity.y > -7.5f);
                EXPECT(contact.impulse > 3000.0f && contact.impulse < 5000.0f);
                EXPECT(contact.surfaceA == Surface::Tarmac && contact.surfaceB == Surface::Wood);
                EXPECT(contact.normal.y > 0.99f);
            }
        }
    }
    EXPECT(began);
    EXPECT(Near(world.BodyPose(box).position.y, 0.5f, 0.01f));
    EXPECT(world.IsAsleep(box));
    EXPECT(world.AwakeCount() == 0);
    EXPECT(world.StepCount() == 180 && Near(float(world.Time()), 3.0f, 1e-5f));
}

TEST(World_ModelsAreSteppedBeforeEverySubstep)
{
    WorldDesc worldDesc;
    worldDesc.substeps = 4;
    World world(worldDesc);
    BodyDesc desc;
    desc.shape = MakeSphere(0.5f);
    desc.pose.position = {0.0f, 10.0f, 0.0f};
    desc.mass = 80.0f;
    const BodyId ball = world.CreateBody(desc);
    Hover hover;
    world.AddDynamics(ball, hover);
    for (int i = 0; i < 60; ++i)
    {
        world.Step();
    }
    EXPECT(hover.calls == 240);
    EXPECT(Near(hover.lastDt, kStepSeconds / 4.0f, 1e-9f));
    EXPECT(std::abs(hover.lastTime - (1.0 - double(kStepSeconds) / 4.0)) < 1e-6);
    // Lift equal to weight: it stays where it is, and awake, since its model does not let it sleep.
    EXPECT(Near(world.BodyPose(ball).position.y, 10.0f, 1e-3f));
    EXPECT(!world.IsAsleep(ball));
    // Without the model it falls: half a second, 1.2 m.
    world.RemoveDynamics(hover);
    for (int i = 0; i < 30; ++i)
    {
        world.Step();
    }
    EXPECT(hover.calls == 240);
    EXPECT(Near(world.BodyPose(ball).position.y, 10.0f - 0.5f * 9.80665f * 0.25f, 0.03f));
}

TEST(World_AFreeBodyAndAWorldBodyAgree)
{
    // The stand-in the dynamics tests use and a body of the world, under the same force and torque for a
    // second, away from any contact: the same integrator, so the same motion.
    struct Push final : Dynamics
    {
        void Step(Body& body, float, double) override
        {
            body.AddForce({300.0f, 9000.0f, -150.0f}, ToWorld(PoseOf(body.State()), {0.4f, 0.0f, 1.0f}));
            body.AddTorque({20.0f, -50.0f, 10.0f});
        }
    } push;
    WorldDesc worldDesc;
    worldDesc.substeps = 4;
    World world(worldDesc);
    BodyDesc desc;
    desc.shape = MakeBox({0.9f, 0.6f, 2.2f});
    desc.pose.position = {0.0f, 50.0f, 0.0f};
    desc.mass = 1400.0f;
    desc.inertia = {2200.0f, 2500.0f, 600.0f};
    const BodyId body = world.CreateBody(desc);
    world.AddDynamics(body, push);
    FreeBody free(world.State(body));
    const float dt = kStepSeconds / 4.0f;
    for (int i = 0; i < 60; ++i)
    {
        world.Step();
        for (int j = 0; j < 4; ++j)
        {
            push.Step(free, dt, 0.0);
            free.Integrate(dt);
        }
    }
    const BodyState a = world.State(body), b = free.State();
    EXPECT(Length(a.position - b.position) < 0.01f);
    EXPECT(Length(a.velocity - b.velocity) < 0.01f);
    // The world takes the gyroscopic term implicitly, the stand-in explicitly: tumbling at 3.6 rad/s they part
    // by 0.6% in a second.
    EXPECT(Length(b.angularVelocity) > 3.0f);
    EXPECT(Length(a.angularVelocity - b.angularVelocity) < 0.01f * Length(b.angularVelocity));
    EXPECT(Dot(Rotate(a.orientation, kForward), Rotate(b.orientation, kForward)) > 0.999f);
}

TEST(World_GroundProbeSkipsItsOwnBodyAndNamesTheSurface)
{
    World world;
    AddGround(world, Surface::Gravel);
    BodyDesc desc;
    desc.shape = MakeBox({0.9f, 0.4f, 2.0f}, Surface::Metal);
    desc.pose.position = {0.0f, 0.9f, 0.0f}; // the chassis' underside 0.5 m above the ground
    desc.layer = Layer::Vehicle;
    desc.mass = 1200.0f;
    const BodyId chassis = world.CreateBody(desc);
    const WorldGround ground = world.Ground(chassis);
    // From inside the chassis, down: the ground, not the chassis.
    const GroundHit ray = ground.CastRay({0.5f, 0.9f, 1.0f}, -kUp, 2.0f);
    EXPECT(ray.hit && Near(ray.distance, 0.9f, 1e-3f) && ray.surface == Surface::Gravel);
    EXPECT(Near(ray.normal.y, 1.0f, 1e-4f) && Near(ray.point.y, 0.0f, 1e-3f));
    const GroundHit sphere = ground.CastSphere({0.5f, 0.9f, 1.0f}, 0.3f, -kUp, 2.0f);
    EXPECT(sphere.hit && Near(sphere.distance, 0.6f, 2e-3f) && sphere.surface == Surface::Gravel);
    EXPECT(!ground.CastRay({0.5f, 0.9f, 1.0f}, -kUp, 0.5f).hit);
    // A probe that skips nothing meets the chassis first, at once.
    const GroundHit own = world.Ground().CastRay({0.5f, 0.9f, 1.0f}, -kUp, 2.0f);
    EXPECT(own.hit && own.surface == Surface::Metal && Near(own.distance, 0.0f, 1e-4f));
    // What is hit carries its velocity: a deck moving at 3 m/s.
    BodyDesc deck;
    deck.shape = MakeBox({2.0f, 0.1f, 2.0f}, Surface::Wood);
    deck.pose.position = {10.0f, 1.0f, 0.0f};
    deck.motion = Motion::Kinematic;
    deck.layer = Layer::Dynamic;
    const BodyId ferry = world.CreateBody(deck);
    world.SetVelocity(ferry, {3.0f, 0.0f, 0.0f}, {});
    const GroundHit moving = ground.CastRay({10.0f, 3.0f, 0.0f}, -kUp, 5.0f);
    EXPECT(moving.hit && moving.surface == Surface::Wood && Near(moving.velocity.x, 3.0f, 1e-4f));
    EXPECT(Near(moving.distance, 1.9f, 1e-3f));
}
