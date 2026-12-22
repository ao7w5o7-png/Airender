#include "TestFramework.h"

#include "air/physics/Constraints.h"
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
} // namespace

TEST(World_AFixedJointMakesTwoBodiesOne)
{
    WorldDesc space;
    space.gravity = {};
    World world(space);
    BodyDesc desc;
    desc.shape = MakeBox({0.5f, 0.5f, 0.5f});
    desc.mass = 10.0f;
    const BodyId a = world.CreateBody(desc);
    desc.pose.position = {2.0f, 0.0f, 0.0f};
    const BodyId b = world.CreateBody(desc);
    const ConstraintId joint = AddFixed(world, {a, b});
    EXPECT(IsValid(world, joint));
    // A blow on one of them, off its centre: both travel and turn as one body of 20 kg.
    world.AddImpulse(b, {0.0f, 40.0f, 20.0f}, {2.0f, 0.0f, 0.0f});
    float worst = 0.0f;
    for (int i = 0; i < 240; ++i)
    {
        world.Step();
        const Pose pa = world.BodyPose(a), pb = world.BodyPose(b);
        worst = std::max(worst, Length(ToBody(pa, pb.position) - Vec3{2.0f, 0.0f, 0.0f}));
        worst = std::max(worst, Length(Rotate(pa.orientation, kLeft) - Rotate(pb.orientation, kLeft)));
        worst = std::max(worst, Length(Rotate(pa.orientation, kUp) - Rotate(pb.orientation, kUp)));
    }
    EXPECT(worst < 2e-3f);
    const Vec3 momentum = (world.State(a).velocity + world.State(b).velocity) * 10.0f;
    EXPECT(Near(momentum, {0.0f, 40.0f, 20.0f}, 0.05f));
    // To the world: it hangs where it is.
    world.SetGravity(kGravity);
    desc.pose.position = {10.0f, 5.0f, 0.0f};
    const BodyId hung = world.CreateBody(desc);
    const ConstraintId nail = AddFixed(world, {hung, {}});
    for (int i = 0; i < 120; ++i)
    {
        world.Step();
    }
    EXPECT(Near(world.BodyPose(hung).position, {10.0f, 5.0f, 0.0f}, 2e-3f));
    // Taken away, it falls; a joint whose body goes away goes with it.
    RemoveConstraint(world, nail);
    EXPECT(!IsValid(world, nail));
    for (int i = 0; i < 60; ++i)
    {
        world.Step();
    }
    EXPECT(world.BodyPose(hung).position.y < 1.0f);
    world.DestroyBody(a);
    EXPECT(!IsValid(world, joint));
    const ConstraintId again = AddFixed(world, {b, hung});
    EXPECT(IsValid(world, again) && again != joint && again != nail);
    // Nothing to join.
    EXPECT(!AddFixed(world, {a, b}).IsValid());
    EXPECT(!AddFixed(world, {{}, {}}).IsValid());
    EXPECT(!AddFixed(world, {b, b}).IsValid());
}

TEST(World_AHingeTurnsAboutItsAxisBetweenItsLimits)
{
    WorldDesc space;
    space.gravity = {};
    World world(space);
    // A door 1 m wide hung on the world along +y at its edge, reaching towards +x.
    BodyDesc desc;
    desc.shape = MakeBox({0.5f, 1.0f, 0.02f}, Surface::Wood, 0.01f);
    desc.pose.position = {0.5f, 1.0f, 0.0f};
    desc.mass = 20.0f;
    const BodyId door = world.CreateBody(desc);
    HingeDesc hinge;
    hinge.b = door;
    hinge.point = {0.0f, 1.0f, 0.0f};
    hinge.axis = kUp;
    hinge.minAngle = -0.5f;
    hinge.maxAngle = 1.0f;
    const ConstraintId joint = AddHinge(world, hinge);
    EXPECT(IsValid(world, joint) && HingeAngle(world, joint) == 0.0f);
    // The motor turns it at 1 rad/s about +y: after half a second it has turned half a radian, its far edge
    // from +x towards -z.
    SetHingeMotor(world, joint, 1.0f, 500.0f);
    for (int i = 0; i < 30; ++i)
    {
        world.Step();
    }
    EXPECT(Near(HingeAngle(world, joint), 0.5f, 0.03f));
    EXPECT(Near(world.BodyPose(door).position, Vec3{std::cos(0.5f), 2.0f, -std::sin(0.5f)} * 0.5f, 0.03f));
    EXPECT(Near(world.State(door).angularVelocity, {0.0f, 1.0f, 0.0f}, 0.02f));
    // It stops at its limits, either way, and the pin holds.
    for (int i = 0; i < 90; ++i)
    {
        world.Step();
    }
    EXPECT(Near(HingeAngle(world, joint), 1.0f, 0.01f));
    SetHingeMotor(world, joint, -2.0f, 500.0f);
    for (int i = 0; i < 120; ++i)
    {
        world.Step();
    }
    EXPECT(Near(HingeAngle(world, joint), -0.5f, 0.01f));
    EXPECT(Near(ToWorld(world.BodyPose(door), {-0.5f, 0.0f, 0.0f}), {0.0f, 1.0f, 0.0f}, 2e-3f));
    // Switched off it swings freely: a pendulum under gravity. A ball 1 m below a pin about z, let go at 0.1
    // rad, swings with the period of a physical pendulum: 2 pi sqrt((L^2 + 2/5 r^2) / (g L)) = 2.010 s.
    world.SetGravity(kGravity);
    BodyDesc bob;
    bob.shape = MakeSphere(0.1f, Surface::Metal);
    bob.pose.position = Vec3{10.0f, 5.0f, 0.0f} + Vec3{std::sin(0.1f), -std::cos(0.1f), 0.0f};
    bob.canSleep = false;
    const BodyId ball = world.CreateBody(bob);
    HingeDesc pin;
    pin.b = ball;
    pin.point = {10.0f, 5.0f, 0.0f};
    pin.axis = kForward;
    AddHinge(world, pin);
    int crossings = 0;
    double firstCrossing = 0.0, lastCrossing = 0.0;
    float before = world.BodyPose(ball).position.x - 10.0f;
    for (int i = 0; i < 1200; ++i)
    {
        world.Step();
        const float now = world.BodyPose(ball).position.x - 10.0f;
        if (before > 0.0f && now <= 0.0f) // once a period, timed to a fraction of a step
        {
            const double time = world.Time() - double(kStepSeconds) * double(now / (now - before));
            firstCrossing = crossings == 0 ? time : firstCrossing;
            lastCrossing = time;
            ++crossings;
        }
        before = now;
    }
    EXPECT(crossings >= 9);
    const double period = (lastCrossing - firstCrossing) / double(crossings - 1);
    std::printf("  pendulum: period %.4f s (2.0104 s)\n", period);
    EXPECT(std::abs(period - 2.0104) < 0.01);
    // The rod stays 1 m long.
    EXPECT(Near(Length(world.BodyPose(ball).position - Vec3{10.0f, 5.0f, 0.0f}), 1.0f, 2e-3f));
}

TEST(World_ASliderLiftsWhatItsMotorCanCarry)
{
    World world;
    BodyDesc desc;
    desc.shape = MakeBox({1.0f, 0.1f, 1.0f}, Surface::Metal);
    desc.pose.position = {0.0f, 1.0f, 0.0f};
    desc.mass = 100.0f;
    desc.canSleep = false;
    const BodyId lift = world.CreateBody(desc);
    SliderDesc slider;
    slider.b = lift;
    slider.axis = kUp;
    slider.minDistance = 0.0f;
    slider.maxDistance = 2.0f;
    const ConstraintId joint = AddSlider(world, slider);
    EXPECT(IsValid(world, joint));
    // Without a motor it rests on its lower stop.
    for (int i = 0; i < 60; ++i)
    {
        world.Step();
    }
    EXPECT(Near(SliderPosition(world, joint), 0.0f, 2e-3f));
    // A motor weaker than the weight (981 N) does not lift it; a stronger one does, at its speed, to the stop.
    SetSliderMotor(world, joint, 0.5f, 900.0f);
    for (int i = 0; i < 60; ++i)
    {
        world.Step();
    }
    EXPECT(Near(SliderPosition(world, joint), 0.0f, 2e-3f));
    SetSliderMotor(world, joint, 0.5f, 3000.0f);
    for (int i = 0; i < 120; ++i)
    {
        world.Step();
    }
    EXPECT(Near(SliderPosition(world, joint), 1.0f, 0.03f));
    EXPECT(Near(world.State(lift).velocity, {0.0f, 0.5f, 0.0f}, 0.01f));
    for (int i = 0; i < 180; ++i)
    {
        world.Step();
    }
    EXPECT(Near(SliderPosition(world, joint), 2.0f, 2e-3f));
    // It went straight up and did not turn.
    EXPECT(Near(world.BodyPose(lift).position, {0.0f, 3.0f, 0.0f}, 3e-3f));
    EXPECT(Rotate(world.BodyPose(lift).orientation, kUp).y > 0.99999f);
}

TEST(World_ADistanceJointIsARodOrARope)
{
    World world;
    BodyDesc desc;
    desc.shape = MakeSphere(0.1f, Surface::Metal);
    desc.pose.position = {0.0f, 10.0f, 0.0f};
    desc.canSleep = false;
    const BodyId weight = world.CreateBody(desc);
    // A rope of 2 m from a point of the world to the ball, which starts at that point: it falls 2 m, then
    // the rope holds.
    DistanceDesc rope;
    rope.a = weight;
    rope.pointA = {0.0f, 10.0f, 0.0f};
    rope.pointB = {0.0f, 10.0f, 0.0f};
    rope.minDistance = 0.0f;
    rope.maxDistance = 2.0f;
    EXPECT(AddDistance(world, rope).IsValid());
    float lowest = 10.0f;
    for (int i = 0; i < 25; ++i)
    {
        world.Step();
    }
    // 0.42 s of free fall: 0.85 m, the rope still slack.
    EXPECT(Near(world.BodyPose(weight).position.y, 10.0f - 0.5f * 9.80665f * 0.4167f * 0.4167f, 0.03f));
    for (int i = 0; i < 300; ++i)
    {
        world.Step();
        lowest = std::min(lowest, world.BodyPose(weight).position.y);
    }
    EXPECT(lowest > 8.0f - 0.02f && lowest < 8.0f + 0.01f);
    // A rod between two balls keeps them 1.5 m apart while they tumble.
    desc.pose.position = {5.0f, 10.0f, 0.0f};
    const BodyId one = world.CreateBody(desc);
    desc.pose.position = {6.5f, 10.0f, 0.0f};
    desc.velocity = {0.0f, 4.0f, 3.0f};
    const BodyId two = world.CreateBody(desc);
    DistanceDesc rod;
    rod.a = one;
    rod.b = two;
    rod.pointA = {5.0f, 10.0f, 0.0f};
    rod.pointB = {6.5f, 10.0f, 0.0f};
    EXPECT(AddDistance(world, rod).IsValid());
    float worst = 0.0f;
    for (int i = 0; i < 60; ++i)
    {
        world.Step();
        worst = std::max(worst, std::abs(Length(world.BodyPose(one).position - world.BodyPose(two).position) - 1.5f));
    }
    EXPECT(worst < 3e-3f);
}
