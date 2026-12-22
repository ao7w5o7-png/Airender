#include "TestFramework.h"

#include "air/physics/World.h"

#include <cmath>
#include <vector>

using namespace air;
using namespace air::physics;

namespace
{
bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}
bool Near(Vec3 a, Vec3 b, float tolerance)
{
    return Length(a - b) <= tolerance;
}

BodyId AddGround(World& world, Surface surface = Surface::Concrete)
{
    BodyDesc desc;
    desc.shape = MakeBox({50.0f, 0.5f, 50.0f}, surface);
    desc.pose.position = {0.0f, -0.5f, 0.0f};
    desc.motion = Motion::Static;
    desc.layer = Layer::Static;
    return world.CreateBody(desc);
}
} // namespace

TEST(World_ForcesAndImpulsesActAtPoints)
{
    WorldDesc space;
    space.gravity = {};
    World world(space);
    BodyDesc desc;
    desc.shape = MakeBox({0.5f, 0.5f, 0.5f});
    desc.mass = 10.0f;
    desc.inertia = {2.0f, 4.0f, 8.0f};
    desc.canSleep = false;
    const BodyId body = world.CreateBody(desc);
    // A force through the centre of mass for one step: dv = F dt / m, no turning.
    world.AddForce(body, {30.0f, 0.0f, 0.0f});
    world.Step();
    BodyState state = world.State(body);
    EXPECT(Near(state.velocity, {3.0f * kStepSeconds, 0.0f, 0.0f}, 1e-6f));
    EXPECT(Length(state.angularVelocity) < 1e-7f);
    // It is gone after the step: the velocity stays.
    world.Step();
    EXPECT(Near(world.State(body).velocity, state.velocity, 1e-7f));
    // The same force 1 m to the left (+x) of the centre, pushing forwards (+z): the torque x F = +x x +z = -y,
    // so it turns about -y at T / I_y.
    world.SetVelocity(body, {}, {});
    world.SetPose(body, {});
    world.AddForce(body, {0.0f, 0.0f, 8.0f}, {1.0f, 0.0f, 0.0f});
    world.Step();
    state = world.State(body);
    EXPECT(Near(state.velocity, {0.0f, 0.0f, 0.8f * kStepSeconds}, 1e-6f));
    EXPECT(Near(state.angularVelocity, {0.0f, -2.0f * kStepSeconds, 0.0f}, 2e-5f));
    // A torque alone.
    world.SetVelocity(body, {}, {});
    world.SetPose(body, {});
    world.AddTorque(body, {4.0f, 0.0f, 0.0f});
    world.Step();
    EXPECT(Near(world.State(body).angularVelocity, {2.0f * kStepSeconds, 0.0f, 0.0f}, 2e-5f));
    // Impulses act at once: J / m, and r x J / I about the centre.
    world.SetVelocity(body, {}, {});
    world.SetPose(body, {});
    world.AddImpulse(body, {0.0f, 5.0f, 0.0f});
    EXPECT(Near(world.State(body).velocity, {0.0f, 0.5f, 0.0f}, 1e-6f));
    world.AddImpulse(body, {0.0f, 0.0f, 16.0f}, {0.0f, 1.0f, 0.0f}); // +y x +z = +x
    EXPECT(Near(world.State(body).velocity, {0.0f, 0.5f, 1.6f}, 1e-6f));
    EXPECT(Near(world.State(body).angularVelocity, {8.0f, 0.0f, 0.0f}, 1e-5f));
    world.AddAngularImpulse(body, {0.0f, 0.0f, 4.0f});
    EXPECT(Near(world.State(body).angularVelocity, {8.0f, 0.0f, 0.5f}, 1e-5f));
    EXPECT(Near(world.VelocityAt(body, {0.0f, 1.0f, 0.0f}), Vec3{0.0f, 0.5f, 1.6f} + Cross({8.0f, 0.0f, 0.5f}, kUp),
                1e-5f));
    // Static bodies take none of it.
    const BodyId ground = AddGround(world);
    world.AddImpulse(ground, {0.0f, 100.0f, 0.0f});
    world.AddForce(ground, {0.0f, 100.0f, 0.0f});
    world.Step();
    EXPECT(Near(world.BodyPose(ground).position, {0.0f, -0.5f, 0.0f}, 0.0f));
    EXPECT(world.MotionOf(ground) == Motion::Static && world.MotionOf(body) == Motion::Dynamic);
    EXPECT(world.LayerOf(ground) == Layer::Static && world.LayerOf(body) == Layer::Dynamic);
}

TEST(World_AKinematicBodyPushesAndIsNotPushed)
{
    World world;
    AddGround(world);
    BodyDesc plough;
    plough.shape = MakeBox({0.25f, 0.5f, 2.0f}, Surface::Metal);
    plough.pose.position = {-5.0f, 0.5f, 0.0f};
    plough.motion = Motion::Kinematic;
    const BodyId blade = world.CreateBody(plough);
    BodyDesc crate;
    crate.shape = MakeBox({0.5f, 0.5f, 0.5f}, Surface::Wood);
    crate.pose.position = {-3.0f, 0.5f, 0.0f};
    crate.mass = 2000.0f; // heavy: it is pushed all the same
    const BodyId box = world.CreateBody(crate);
    // 2 m/s for three seconds.
    for (int i = 1; i <= 180; ++i)
    {
        world.MoveKinematic(blade, {{-5.0f + 2.0f * float(i) * kStepSeconds, 0.5f, 0.0f}, {}});
        world.Step();
    }
    // The blade is where it was sent, to the bit of a rounding; the crate is ahead of it.
    EXPECT(Near(world.BodyPose(blade).position, {1.0f, 0.5f, 0.0f}, 1e-3f));
    EXPECT(world.BodyPose(box).position.x > 1.0f + 0.25f + 0.5f - 0.02f);
    EXPECT(Near(world.BodyPose(box).position.y, 0.5f, 0.02f));
    EXPECT(Near(world.State(blade).velocity, {2.0f, 0.0f, 0.0f}, 1e-3f));
    EXPECT(world.MotionOf(blade) == Motion::Kinematic);
}

TEST(World_ThePreviousPoseIsWhereTheStepBegan)
{
    World world;
    BodyDesc desc;
    desc.shape = MakeSphere(0.25f);
    desc.pose.position = {0.0f, 10.0f, 0.0f};
    desc.velocity = {3.0f, 0.0f, 0.0f};
    const BodyId ball = world.CreateBody(desc);
    // Before any step there is nothing to draw between.
    EXPECT(Near(world.PreviousPose(ball).position, {0.0f, 10.0f, 0.0f}, 0.0f));
    world.Step();
    const Pose first = world.BodyPose(ball);
    EXPECT(Near(world.PreviousPose(ball).position, {0.0f, 10.0f, 0.0f}, 0.0f));
    world.Step();
    EXPECT(world.PreviousPose(ball).position == first.position);
    const Pose now = world.BodyPose(ball);
    const Pose half = Interpolate(world.PreviousPose(ball), now, 0.5f);
    EXPECT(Near(half.position, (first.position + now.position) * 0.5f, 1e-6f));
    EXPECT(Near(now.position.x - first.position.x, 3.0f * kStepSeconds, 1e-5f));
    // A teleport leaves nothing to draw between.
    world.SetPose(ball, {{100.0f, 5.0f, 0.0f}, {}});
    EXPECT(Near(world.PreviousPose(ball).position, {100.0f, 5.0f, 0.0f}, 0.0f));
    EXPECT(world.StepCount() == 2 && Near(float(world.Time()), 2.0f * kStepSeconds, 1e-6f));
}

TEST(World_BodiesSleepWakeAndGoAway)
{
    World world;
    AddGround(world);
    BodyDesc desc;
    desc.shape = MakeBox({0.5f, 0.5f, 0.5f});
    desc.pose.position = {0.0f, 0.5f, 0.0f};
    desc.userData = 0x1234567890abcdefull;
    const BodyId box = world.CreateBody(desc);
    desc.pose.position = {5.0f, 0.5f, 0.0f};
    desc.canSleep = false;
    const BodyId restless = world.CreateBody(desc);
    desc.pose.position = {10.0f, 0.5f, 0.0f};
    desc.canSleep = true;
    desc.startAsleep = true;
    const BodyId dozing = world.CreateBody(desc);
    EXPECT(world.IsAsleep(dozing) && !world.IsAsleep(box));
    EXPECT(world.BodyCount() == 4 && world.AwakeCount() == 2);
    for (int i = 0; i < 90; ++i)
    {
        world.Step();
    }
    EXPECT(world.IsAsleep(box) && !world.IsAsleep(restless) && world.IsAsleep(dozing));
    EXPECT(world.UserData(box) == 0x1234567890abcdefull);
    world.SetUserData(box, 7);
    EXPECT(world.UserData(box) == 7);
    // A push wakes it; so does a call; it may be sent to sleep.
    world.AddImpulse(box, {0.0f, 100.0f, 0.0f});
    EXPECT(!world.IsAsleep(box));
    world.Sleep(box);
    EXPECT(world.IsAsleep(box));
    world.Wake(box);
    EXPECT(!world.IsAsleep(box));
    world.Sleep(box);
    world.AddForce(box, {10.0f, 0.0f, 0.0f});
    world.Step();
    EXPECT(!world.IsAsleep(box));
    world.SetCanSleep(restless, true);
    for (int i = 0; i < 90; ++i)
    {
        world.Step();
    }
    EXPECT(world.IsAsleep(restless));
    // A body that is gone answers as no body, and its id is not the next body's.
    world.DestroyBody(box);
    EXPECT(!world.IsValid(box) && world.BodyCount() == 3);
    EXPECT(world.UserData(box) == 0 && world.State(box).mass == 0.0f && !world.IsAsleep(box));
    world.AddImpulse(box, {1.0f, 0.0f, 0.0f});
    world.DestroyBody(box);
    desc.startAsleep = false;
    const BodyId next = world.CreateBody(desc);
    EXPECT(world.IsValid(next) && next != box && !world.IsValid(box));
}

TEST(World_ASensorReportsAndPushesNothing)
{
    World world;
    AddGround(world);
    BodyDesc gate;
    gate.shape = MakeBox({2.0f, 1.0f, 2.0f});
    gate.pose.position = {0.0f, 3.0f, 0.0f};
    gate.motion = Motion::Static;
    gate.layer = Layer::Sensor;
    gate.sensor = true;
    gate.userData = 42;
    const BodyId sensor = world.CreateBody(gate);
    BodyDesc desc;
    desc.shape = MakeSphere(0.25f);
    desc.pose.position = {0.0f, 8.0f, 0.0f};
    desc.userData = 9;
    const BodyId ball = world.CreateBody(desc);
    int began = 0, ended = 0;
    float speedInside = 0.0f;
    for (int i = 0; i < 120; ++i)
    {
        world.Step();
        for (const Contact& contact : world.Contacts())
        {
            if (contact.a == sensor && contact.b == ball)
            {
                EXPECT(contact.userDataA == 42 && contact.userDataB == 9);
                began += contact.phase == ContactPhase::Began ? 1 : 0;
                ended += contact.phase == ContactPhase::Ended ? 1 : 0;
                if (contact.phase == ContactPhase::Persisted)
                {
                    speedInside = std::max(speedInside, -world.State(ball).velocity.y);
                }
            }
        }
    }
    EXPECT(began == 1 && ended == 1);
    // It fell through at the speed of a free fall (6.3 m/s entering, 8.9 m/s leaving), and lies on the ground.
    EXPECT(speedInside > 8.0f);
    EXPECT(Near(world.BodyPose(ball).position.y, 0.25f, 0.01f));
    // Rays pass a sensor unless they ask for it.
    Hit hit;
    EXPECT(world.CastRay({1.5f, 10.0f, 0.0f}, -kUp, 20.0f, {}, hit) && hit.body != sensor);
    EXPECT(world.CastRay({1.5f, 10.0f, 0.0f}, -kUp, 20.0f, {MaskOf(Layer::Sensor), {}}, hit) && hit.body == sensor);
}

TEST(World_LayersDecideWhoCollides)
{
    World world;
    AddGround(world);
    // A parked car's worth of box in the vehicle layer, a crate, and above each a can of debris and a crate.
    BodyDesc desc;
    desc.shape = MakeBox({1.0f, 0.5f, 1.0f});
    desc.pose.position = {0.0f, 0.5f, 0.0f};
    desc.layer = Layer::Vehicle;
    desc.mass = 1000.0f;
    world.CreateBody(desc);
    desc.pose.position = {10.0f, 0.5f, 0.0f};
    desc.layer = Layer::Dynamic;
    world.CreateBody(desc);
    BodyDesc small;
    small.shape = MakeBox({0.1f, 0.1f, 0.1f}, Surface::Metal);
    small.layer = Layer::Debris;
    small.pose.position = {0.0f, 3.0f, 0.0f};
    const BodyId canOverCar = world.CreateBody(small);
    small.pose.position = {10.0f, 3.0f, 0.0f};
    const BodyId canOverCrate = world.CreateBody(small);
    small.layer = Layer::Dynamic;
    small.pose.position = {0.5f, 3.0f, 0.5f};
    const BodyId crateOverCar = world.CreateBody(small);
    for (int i = 0; i < 180; ++i)
    {
        world.Step();
    }
    // Debris falls through the car onto the ground, rests on the crate; a prop rests on the car.
    EXPECT(Near(world.BodyPose(canOverCar).position.y, 0.1f, 0.01f));
    EXPECT(Near(world.BodyPose(canOverCrate).position.y, 1.1f, 0.01f));
    EXPECT(Near(world.BodyPose(crateOverCar).position.y, 1.1f, 0.01f));
    // A body may change its layer: the can on the crate becomes a prop and stays, the prop on the car
    // becomes debris and drops through.
    world.SetLayer(crateOverCar, Layer::Debris);
    world.Wake(crateOverCar);
    for (int i = 0; i < 120; ++i)
    {
        world.Step();
    }
    EXPECT(Near(world.BodyPose(crateOverCar).position.y, 0.1f, 0.01f));
    EXPECT(world.LayerOf(crateOverCar) == Layer::Debris);
}

TEST(World_OfTwoEqualHitsTheLowerBodyIsNamed)
{
    // Two slabs side by side, their tops in one plane: a cast onto the seam meets both equally far.
    for (int order = 0; order < 2; ++order)
    {
        World world;
        BodyDesc desc;
        desc.shape = MakeBox({1.0f, 0.5f, 1.0f}, Surface::Concrete, 0.0f);
        desc.motion = Motion::Static;
        desc.layer = Layer::Static;
        desc.pose.position = {order == 0 ? -1.0f : 1.0f, -0.5f, 0.0f};
        const BodyId first = world.CreateBody(desc);
        desc.pose.position = {order == 0 ? 1.0f : -1.0f, -0.5f, 0.0f};
        const BodyId second = world.CreateBody(desc);
        EXPECT(first.value < second.value);
        std::vector<Hit> hits;
        world.CastRayAll({0.0f, 2.0f, 0.0f}, -kUp, 5.0f, {}, hits);
        EXPECT(hits.size() == 2);
        if (hits.size() == 2)
        {
            EXPECT(hits[0].distance == hits[1].distance && hits[0].body == first && hits[1].body == second);
        }
        Hit hit;
        EXPECT(world.CastRay({0.0f, 2.0f, 0.0f}, -kUp, 5.0f, {}, hit) && hit.body == first);
        EXPECT(world.CastSphere({0.0f, 2.0f, 0.0f}, 0.25f, -kUp, 5.0f, {}, hit) && hit.body == first);
        EXPECT(world.CastRay({0.0f, 2.0f, 0.0f}, -kUp, 5.0f, {kSolidLayers, first}, hit) && hit.body == second);
    }
}
