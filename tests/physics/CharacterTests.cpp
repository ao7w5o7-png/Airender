#include "TestFramework.h"

#include "air/physics/Character.h"
#include "air/physics/World.h"

#include <cmath>
#include <vector>

using namespace air;
using namespace air::physics;

namespace
{
constexpr float kPi = 3.14159265f;

bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}
bool Near(Vec3 a, Vec3 b, float tolerance)
{
    return Length(a - b) <= tolerance;
}

BodyId AddBox(World& world, Vec3 centre, Vec3 halfExtents, Surface surface = Surface::Concrete, Quat orientation = {})
{
    BodyDesc desc;
    desc.shape = MakeBox(halfExtents, surface);
    desc.pose = {centre, orientation};
    desc.motion = Motion::Static;
    desc.layer = Layer::Static;
    return world.CreateBody(desc);
}

BodyId AddGround(World& world, Surface surface = Surface::Concrete)
{
    return AddBox(world, {0.0f, -0.5f, 0.0f}, {100.0f, 0.5f, 100.0f}, surface);
}

void Run(World& world, int steps)
{
    for (int i = 0; i < steps; ++i)
    {
        world.Step();
    }
}
} // namespace

TEST(Character_StandsWhereItIsPut)
{
    World world;
    const BodyId ground = AddGround(world, Surface::Tarmac);
    CharacterDesc desc;
    desc.position = {2.0f, 0.0f, 3.0f};
    Character character(world, desc);
    EXPECT(character.State().footing == Footing::Ground);
    Run(world, 300);
    const CharacterState& state = character.State();
    // Its feet on the ground to the millimetre, and it has not crept.
    EXPECT(Near(state.position, {2.0f, 0.0f, 3.0f}, 1e-3f));
    EXPECT(Length(state.velocity) < 1e-3f);
    EXPECT(state.footing == Footing::Ground && state.ground == ground && state.groundSurface == Surface::Tarmac);
    EXPECT(Near(state.groundNormal, kUp, 1e-4f));
    EXPECT(character.PreviousPosition() == state.position);
    // Put down a little above the ground it drops onto it; put elsewhere it is there at once.
    character.Teleport({-5.0f, 0.4f, 0.0f});
    EXPECT(character.State().footing == Footing::Air && Near(character.State().position, {-5.0f, 0.4f, 0.0f}, 0.0f));
    Run(world, 60);
    EXPECT(Near(character.State().position, {-5.0f, 0.0f, 0.0f}, 1e-3f));
    EXPECT(character.State().footing == Footing::Ground);
}

// What is drawn of a person follows their body: between two steps, and at once where they are put elsewhere.
TEST(Character_ItsBodyIsDrawnBetweenTheSteps)
{
    World world;
    AddGround(world);
    Character character(world, {});
    Run(world, 120); // long enough to fall asleep
    character.SetInput({kLeft, Gait::Jog, false});
    Run(world, 60);
    const Vec3 before = world.BodyPose(character.Body()).position;
    world.Step();
    const Vec3 now = world.BodyPose(character.Body()).position;
    EXPECT(Near(now.x - before.x, 3.2f * kStepSeconds, 1e-3f));
    EXPECT(world.PreviousPose(character.Body()).position == before);
    const u32 jumps = world.JumpCount(character.Body());
    character.Teleport({-5.0f, 0.0f, 0.0f});
    EXPECT(world.PreviousPose(character.Body()).position == world.BodyPose(character.Body()).position);
    EXPECT(world.JumpCount(character.Body()) == jumps + 1);
}

TEST(Character_WalksJogsAndSprintsAtItsSpeeds)
{
    // DIRECTION.md section 6: walks 1.4 m/s, jogs 3.2, sprints 6.
    const struct
    {
        Gait gait;
        float speed;
    } kGaits[] = {{Gait::Walk, 1.4f}, {Gait::Jog, 3.2f}, {Gait::Sprint, 6.0f}};
    for (const auto& gait : kGaits)
    {
        World world;
        AddGround(world);
        Character character(world, {});
        const Vec3 heading = Normalize(Vec3{0.6f, 0.0f, 0.8f});
        character.SetInput({heading, gait.gait, false});
        // Up to speed in speed / acceleration seconds (12 m/s^2) and a step.
        const int rise = int(gait.speed / 12.0f * 60.0f) + 2;
        Run(world, rise);
        EXPECT(Near(Length(character.State().velocity), gait.speed, 1e-3f));
        const Vec3 start = character.State().position;
        Run(world, 300);
        const Vec3 travelled = character.State().position - start;
        std::printf("  gait %d: %.4f m/s over 5 s\n", int(gait.gait), Length(travelled) / 5.0f);
        EXPECT(Near(Length(travelled) / 5.0f, gait.speed, 0.002f * gait.speed));
        // Straight along its heading, on the ground.
        EXPECT(Length(Cross(Normalize(travelled), heading)) < 1e-3f && Near(character.State().position.y, 0.0f, 1e-3f));
        EXPECT(character.State().footing == Footing::Ground);
        // Half a push on the stick, half the speed; none, and it stops as fast as it started.
        character.SetInput({heading * 0.5f, gait.gait, false});
        Run(world, 60);
        EXPECT(Near(Length(character.State().velocity), 0.5f * gait.speed, 1e-3f));
        character.SetInput({});
        Run(world, rise);
        EXPECT(Length(character.State().velocity) < 1e-3f);
    }
}

TEST(Character_ClimbsStepsOfThirtyCentimetres)
{
    World world;
    AddGround(world);
    // Five steps of 0.3 m, 0.4 m deep, going up along +x from x = 2, then a landing.
    for (int i = 0; i < 5; ++i)
    {
        const float height = 0.3f * float(i + 1);
        AddBox(world, {2.2f + 0.4f * float(i), 0.5f * height, 0.0f}, {0.2f, 0.5f * height, 2.0f});
    }
    AddBox(world, {7.0f, 0.75f, 0.0f}, {3.0f, 0.75f, 2.0f});
    for (const Gait gait : {Gait::Walk, Gait::Jog, Gait::Sprint})
    {
        Character character(world, {});
        character.SetInput({kLeft, gait, false});
        float highest = 0.0f;
        for (int i = 0; i < 600 && character.State().position.x < 6.0f; ++i)
        {
            world.Step();
            highest = std::max(highest, character.State().position.y);
        }
        const CharacterState& state = character.State();
        EXPECT(state.position.x >= 6.0f);
        EXPECT(Near(state.position.y, 1.5f, 2e-3f) && state.footing == Footing::Ground);
        EXPECT(highest < 1.5f + 0.06f); // it steps, it does not leap
        // And down again without leaving the ground for more than the blink of a step.
        character.SetInput({-kLeft, gait, false});
        int airborne = 0, longest = 0;
        for (int i = 0; i < 900 && character.State().position.x > 0.5f; ++i)
        {
            world.Step();
            airborne = character.State().footing == Footing::Air ? airborne + 1 : 0;
            longest = std::max(longest, airborne);
        }
        EXPECT(character.State().position.x <= 0.5f && Near(character.State().position.y, 0.0f, 2e-3f));
        if (gait != Gait::Sprint) // at a sprint it flies down a flight: 0.1 m a step over 0.4 m treads
        {
            EXPECT(longest <= 2);
        }
    }
    // A step of 0.45 m stops it: it stands against it, a radius from its face.
    AddBox(world, {-4.0f, 0.225f, 0.0f}, {1.0f, 0.225f, 2.0f});
    Character character(world, {});
    character.SetInput({-kLeft, Gait::Sprint, false});
    Run(world, 240);
    EXPECT(Near(character.State().position.x, -3.0f + 0.3f, 0.01f));
    EXPECT(Near(character.State().position.y, 0.0f, 2e-3f));
}

TEST(Character_HoldsOnSlopesToFortyFiveDegreesAndSlidesBeyond)
{
    for (const float degrees : {20.0f, 45.0f, 50.0f})
    {
        World world;
        AddGround(world);
        // A ramp rising along +x from the origin.
        const float angle = degrees * kPi / 180.0f;
        const Quat tilt = FromAxisAngle(kForward, angle);
        const Vec3 along = Rotate(tilt, kLeft), normal = Rotate(tilt, kUp);
        AddBox(world, along * 20.0f - normal * 0.5f, {20.0f, 0.5f, 4.0f}, Surface::Concrete, tilt);
        CharacterDesc desc;
        desc.position = along * 6.0f + kUp * 0.05f;
        Character character(world, desc);
        Run(world, 30);
        const Vec3 settled = character.State().position;
        Run(world, 180);
        const float moved = Length(character.State().position - settled);
        if (degrees <= 45.0f)
        {
            // It stands: not a millimetre in three seconds.
            EXPECT(moved < 1e-3f);
            EXPECT(character.State().footing == Footing::Ground);
            EXPECT(Near(character.State().groundNormal, normal, 1e-3f));
            // And walks up it at its speed along the ground, and down it.
            character.SetInput({kLeft, Gait::Jog, false});
            Run(world, 30);
            const Vec3 from = character.State().position;
            Run(world, 120);
            const Vec3 climbed = character.State().position - from;
            EXPECT(Near(Length(climbed) / 2.0f, 3.2f, 0.02f));
            EXPECT(Near(Dot(Normalize(climbed), along), 1.0f, 1e-3f));
            character.SetInput({-kLeft, Gait::Jog, false});
            Run(world, 30);
            const Vec3 top = character.State().position;
            Run(world, 60);
            EXPECT(Near(Length(character.State().position - top), 3.2f, 0.02f));
            EXPECT(character.State().footing == Footing::Ground);
        }
        else
        {
            // It slides, faster and faster, and cannot walk up.
            EXPECT(character.State().footing != Footing::Ground || moved > 1.0f);
            EXPECT(character.State().position.y < settled.y - 1.0f);
            character.Teleport(along * 3.0f + kUp * 0.05f);
            character.SetInput({kLeft, Gait::Sprint, false});
            float highest = 0.0f;
            for (int i = 0; i < 120; ++i)
            {
                world.Step();
                highest = std::max(highest, character.State().position.y);
            }
            // (A sprint carries it a hand's breadth up before the slope has it.)
            EXPECT(highest < along.y * 3.0f + 0.1f);
            EXPECT(character.State().position.y < along.y * 3.0f + 0.01f);
        }
    }
}

TEST(Character_PassesThroughNothing)
{
    World world;
    AddGround(world);
    // A wall, its face at x = 5.
    AddBox(world, {5.5f, 2.0f, 0.0f}, {0.5f, 2.0f, 10.0f});
    // A sheet of two triangles at z = 6, solid on both sides.
    const Vec3 vertices[4] = {{-20.0f, 0.0f, 6.0f}, {5.0f, 0.0f, 6.0f}, {5.0f, 4.0f, 6.0f}, {-20.0f, 4.0f, 6.0f}};
    const u32 indices[6] = {0, 1, 2, 0, 2, 3};
    BodyDesc sheet;
    sheet.shape = MakeMesh({.vertices = vertices, .indices = indices, .twoSided = true});
    sheet.motion = Motion::Static;
    sheet.layer = Layer::Static;
    world.CreateBody(sheet);
    Character character(world, {});
    // Into the wall at a sprint: it stops a radius from the face, and never was nearer.
    character.SetInput({kLeft, Gait::Sprint, false});
    float furthest = 0.0f;
    for (int i = 0; i < 180; ++i)
    {
        world.Step();
        furthest = std::max(furthest, character.State().position.x);
    }
    EXPECT(furthest < 5.0f - 0.3f + 2e-3f && Near(character.State().position.x, 4.7f, 5e-3f));
    EXPECT(Length(character.State().velocity) < 0.01f);
    // Along the wall into the corner with the sheet: held by both.
    character.SetInput({Normalize(Vec3{1.0f, 0.0f, 1.0f}), Gait::Sprint, false});
    float deepest = 0.0f;
    for (int i = 0; i < 240; ++i)
    {
        world.Step();
        deepest = std::max(deepest, character.State().position.z);
        furthest = std::max(furthest, character.State().position.x);
    }
    EXPECT(furthest < 4.7f + 2e-3f && deepest < 6.0f - 0.3f + 2e-3f);
    EXPECT(Near(character.State().position, {4.7f, 0.0f, 5.7f}, 0.01f));
    // The sheet from its other side.
    character.Teleport({0.0f, 0.0f, 10.0f});
    character.SetInput({-kForward, Gait::Sprint, false});
    float nearest = 10.0f;
    for (int i = 0; i < 180; ++i)
    {
        world.Step();
        nearest = std::min(nearest, character.State().position.z);
    }
    EXPECT(nearest > 6.0f + 0.3f - 2e-3f);
    // From 200 m up it lands at 62 m/s, a metre a step, and stays above the ground.
    character.SetInput({});
    character.Teleport({-10.0f, 200.0f, -10.0f});
    float lowest = 200.0f, fastest = 0.0f;
    for (int i = 0; i < 480; ++i)
    {
        world.Step();
        lowest = std::min(lowest, character.State().position.y);
        fastest = std::max(fastest, -character.State().velocity.y);
    }
    EXPECT(fastest > 60.0f && lowest > -2e-3f);
    EXPECT(character.State().footing == Footing::Ground && Near(character.State().position.y, 0.0f, 2e-3f));
    // A parked car's worth of box does not let it through either.
    BodyDesc car;
    car.shape = MakeBox({0.9f, 0.7f, 2.2f}, Surface::Metal);
    car.pose.position = {-30.0f, 0.7f, -10.0f};
    car.mass = 1500.0f;
    car.layer = Layer::Vehicle;
    const BodyId parked = world.CreateBody(car);
    character.Teleport({-25.0f, 0.0f, -10.0f});
    character.SetInput({-kLeft, Gait::Sprint, false});
    float closest = 10.0f;
    for (int i = 0; i < 240; ++i)
    {
        world.Step();
        closest = std::min(closest, character.State().position.x - world.BodyPose(parked).position.x);
    }
    EXPECT(closest > 0.9f + 0.3f - 0.01f);
}

TEST(Character_PushesWithAPersonsForce)
{
    // 400 N. Wood on concrete grips at 0.63: a 50 kg crate takes 310 N to slide, a 200 kg crate 1240 N.
    for (const float mass : {50.0f, 200.0f})
    {
        World world;
        AddGround(world);
        BodyDesc crate;
        crate.shape = MakeBox({0.5f, 0.5f, 0.5f}, Surface::Wood);
        crate.pose.position = {2.0f, 0.5f, 0.0f};
        crate.mass = mass;
        const BodyId box = world.CreateBody(crate);
        Character character(world, {});
        character.SetInput({kLeft, Gait::Walk, false});
        float gap = 10.0f;
        for (int i = 0; i < 300; ++i)
        {
            world.Step();
            gap = std::min(gap, world.BodyPose(box).position.x - character.State().position.x);
        }
        const float moved = world.BodyPose(box).position.x - 2.0f;
        std::printf("  crate of %.0f kg: moved %.3f m in 5 s, nearest %.3f m\n", mass, moved, gap);
        EXPECT(gap > 0.5f + 0.3f - 0.02f); // never inside it
        if (mass < 100.0f)
        {
            EXPECT(moved > 3.0f);
        }
        else
        {
            EXPECT(moved < 0.02f);
            EXPECT(character.State().struckBy == box);
        }
    }
    // On ice the heavy crate does move, at no more than force / mass: 2 m/s^2.
    World world;
    AddBox(world, {0.0f, -0.5f, 0.0f}, {100.0f, 0.5f, 100.0f});
    BodyDesc crate;
    crate.shape = MakeBox({0.5f, 0.5f, 0.5f}, Surface::Wood);
    crate.pose.position = {0.85f, 0.5f, 0.0f};
    crate.mass = 200.0f;
    crate.friction = 0.0f;
    const BodyId box = world.CreateBody(crate);
    Character character(world, {});
    character.SetInput({kLeft, Gait::Sprint, false});
    float fastestGain = 0.0f, before = 0.0f;
    for (int i = 0; i < 60; ++i)
    {
        world.Step();
        const float speed = world.State(box).velocity.x;
        fastestGain = std::max(fastestGain, (speed - before) / kStepSeconds);
        before = speed;
    }
    std::printf("  crate of 200 kg on ice: %.2f m/s after 1 s, hardest push %.0f N\n", before, fastestGain * 200.0f);
    EXPECT(fastestGain * 200.0f < 400.0f * 1.05f);
    EXPECT(before > 1.5f && before < 2.1f);
}

TEST(Character_RidesAMovingDeck)
{
    World world;
    AddGround(world);
    BodyDesc deck;
    deck.shape = MakeBox({6.0f, 0.25f, 6.0f}, Surface::Wood);
    deck.pose.position = {0.0f, 1.0f, 0.0f};
    deck.motion = Motion::Kinematic;
    const BodyId raft = world.CreateBody(deck);
    CharacterDesc desc;
    desc.position = {3.0f, 1.25f, 1.0f};
    Character character(world, desc);
    // The deck travels, heaves and turns at once: 2 m/s along x, 0.4 m up and down every 4 s, 0.3 rad/s.
    const auto deckAt = [](float time)
    { return Pose{{2.0f * time, 1.0f + 0.4f * std::sin(0.5f * kPi * time), 0.0f}, FromHeading(0.3f * time)}; };
    float worst = 0.0f, worstHeight = 0.0f;
    for (int i = 1; i <= 600; ++i)
    {
        world.MoveKinematic(raft, deckAt(float(i) * kStepSeconds));
        world.Step();
        const Vec3 onDeck = ToBody(world.BodyPose(raft), character.State().position);
        worst = std::max(worst, Length(Vec3{onDeck.x, 0.0f, onDeck.z} - Vec3{3.0f, 0.0f, 1.0f}));
        worstHeight = std::max(worstHeight, std::abs(onDeck.y - 0.25f));
        EXPECT(character.State().footing == Footing::Ground && character.State().ground == raft);
    }
    std::printf("  ten seconds on a deck: drifted %.1f mm over it, %.1f mm off its planks\n", worst * 1000.0f,
                worstHeight * 1000.0f);
    EXPECT(worst < 0.03f && worstHeight < 0.02f);
    EXPECT(Near(character.State().groundYawRate, 0.3f, 1e-3f));
    EXPECT(character.State().groundSurface == Surface::Wood);
    // It went where the deck went: 20 m along x, turned 3 rad about the deck's centre.
    EXPECT(Near(character.State().position, ToWorld(deckAt(10.0f), {3.0f, 0.25f, 1.0f}), 0.05f));
    // Walking on it, its speed is over the planks. (The deck holds still in the world's turn now.)
    const Pose held = world.BodyPose(raft);
    character.SetInput({Rotate(held.orientation, -kLeft), Gait::Walk, false});
    Vec3 from;
    for (int i = 1; i <= 150; ++i)
    {
        world.MoveKinematic(raft, {held.position + Vec3{0.0f, 0.0f, 1.5f * float(i) * kStepSeconds}, held.orientation});
        world.Step();
        if (i == 30)
        {
            from = ToBody(world.BodyPose(raft), character.State().position);
        }
    }
    const Vec3 walked = ToBody(world.BodyPose(raft), character.State().position) - from;
    EXPECT(Near(walked, {-1.4f * 2.0f, 0.0f, 0.0f}, 0.02f));
    // A heavy body that is not the game's to move carries it as well: a pontoon adrift on ice.
    BodyDesc pontoon;
    pontoon.shape = MakeBox({3.0f, 0.25f, 3.0f}, Surface::Wood);
    pontoon.pose.position = {-40.0f, 0.25f, -40.0f};
    pontoon.mass = 4000.0f;
    pontoon.friction = 0.0f;
    pontoon.velocity = {1.5f, 0.0f, 0.5f};
    const BodyId adrift = world.CreateBody(pontoon);
    character.SetInput({});
    character.Teleport({-40.0f, 0.5f, -40.0f});
    Run(world, 300);
    const Vec3 onPontoon = ToBody(world.BodyPose(adrift), character.State().position);
    EXPECT(character.State().ground == adrift && Near(onPontoon, {0.0f, 0.25f, 0.0f}, 0.03f));
    EXPECT(world.BodyPose(adrift).position.x > -40.0f + 7.0f);
}

TEST(Character_JumpsAndFalls)
{
    World world;
    AddGround(world);
    AddBox(world, {-10.0f, 1.0f, 0.0f}, {5.0f, 1.0f, 5.0f}); // a ledge 2 m high, its edge at x = -5
    Character character(world, {});
    // A jump from standing lifts the feet half a metre.
    character.SetInput({{}, Gait::Jog, true});
    float apex = 0.0f;
    int airborne = 0;
    for (int i = 0; i < 90; ++i)
    {
        world.Step();
        apex = std::max(apex, character.State().position.y);
        airborne += character.State().footing == Footing::Air ? 1 : 0;
    }
    std::printf("  jump: apex %.4f m, %d steps in the air\n", apex, airborne);
    EXPECT(Near(apex, 0.5f, 0.01f));
    // Up and down take 2 sqrt(2 h / g) = 0.64 s: 38 steps.
    EXPECT(airborne >= 36 && airborne <= 40);
    EXPECT(character.State().footing == Footing::Ground && Near(character.State().position.y, 0.0f, 2e-3f));
    // Once: the wish was spent.
    Run(world, 30);
    EXPECT(Near(character.State().position.y, 0.0f, 2e-3f));
    // A running jump carries its speed: 3.2 m/s for 0.64 s is 2 m.
    character.SetInput({kLeft, Gait::Jog, false});
    Run(world, 60);
    const float takeOff = character.State().position.x;
    character.SetInput({kLeft, Gait::Jog, true});
    world.Step();
    character.SetInput({});
    int flight = 1;
    for (; flight < 90 && character.State().footing == Footing::Air; ++flight)
    {
        world.Step();
    }
    EXPECT(Near(character.State().position.x - takeOff, 3.2f * float(flight) * kStepSeconds, 0.08f));
    EXPECT(flight >= 37 && flight <= 41);
    // Off the ledge at a walk: 2 m take sqrt(2 h / g) = 0.64 s.
    character.Teleport({-6.0f, 2.0f, 0.0f});
    character.SetInput({kLeft, Gait::Walk, false});
    int falling = 0;
    bool fell = false;
    for (int i = 0; i < 240; ++i)
    {
        world.Step();
        if (character.State().footing != Footing::Ground)
        {
            ++falling;
            fell = true;
        }
        else if (fell)
        {
            break;
        }
    }
    // (Less than a body dropped from rest: a capsule does not step off an edge, it rolls over it, and is
    // on its way down by the time it lets go.)
    std::printf("  off a 2 m ledge: %d steps to the ground\n", falling);
    EXPECT(fell && falling >= 28 && falling <= 40);
    EXPECT(Near(character.State().position.y, 0.0f, 2e-3f) && character.State().position.x > -5.0f + 0.3f);
}

TEST(Character_ItsBodyIsFoundAndPushesNothing)
{
    World world;
    AddGround(world);
    CharacterDesc desc;
    desc.position = {0.0f, 0.0f, 0.0f};
    desc.userData = 1001;
    Character character(world, desc);
    const BodyId body = character.Body();
    EXPECT(world.IsValid(body) && world.LayerOf(body) == Layer::Character && world.UserData(body) == 1001);
    // A ray at chest height finds the person's own capsule, 0.3 m from its axis.
    Hit hit;
    EXPECT(world.CastRay({-5.0f, 1.0f, 0.0f}, kLeft, 10.0f, {}, hit) && hit.body == body);
    EXPECT(Near(hit.distance, 4.7f, 2e-3f) && hit.userData == 1001);
    EXPECT(world.CastRay({-5.0f, 1.0f, 0.0f}, kLeft, 10.0f, {MaskOf(Layer::Character), {}}, hit) && hit.body == body);
    EXPECT(!world.CastRay({-5.0f, 1.0f, 0.0f}, kLeft, 10.0f, {kGroundLayers, {}}, hit));
    EXPECT(world.CastRay({0.0f, 5.0f, 0.0f}, -kUp, 10.0f, {}, hit) && hit.body == body &&
           Near(hit.distance, 3.2f, 2e-3f));
    // The game cannot move or remove it behind the character's back.
    world.SetPose(body, {{50.0f, 0.0f, 0.0f}, {}});
    world.DestroyBody(body);
    EXPECT(world.IsValid(body) && Near(world.BodyPose(body).position.x, 0.0f, 1e-3f));
    // A sensor reports it coming and going.
    BodyDesc gate;
    gate.shape = MakeBox({0.5f, 1.0f, 2.0f});
    gate.pose.position = {3.0f, 1.0f, 0.0f};
    gate.motion = Motion::Static;
    gate.layer = Layer::Sensor;
    gate.sensor = true;
    const BodyId sensor = world.CreateBody(gate);
    character.SetInput({kLeft, Gait::Jog, false});
    int began = 0, ended = 0;
    for (int i = 0; i < 180; ++i)
    {
        world.Step();
        for (const Contact& contact : world.Contacts())
        {
            if ((contact.a == body && contact.b == sensor) || (contact.a == sensor && contact.b == body))
            {
                began += contact.phase == ContactPhase::Began ? 1 : 0;
                ended += contact.phase == ContactPhase::Ended ? 1 : 0;
                EXPECT(contact.userDataA == 1001 || contact.userDataB == 1001);
            }
        }
    }
    EXPECT(began == 1 && ended == 1 && character.State().position.x > 5.0f);
    // The body follows the character.
    EXPECT(Near(world.BodyPose(body).position, character.State().position, 0.03f));
    // A car at 10 m/s is not stopped by a person: it shoves them along, and the character knows by what.
    character.SetInput({});
    character.Teleport({20.0f, 0.0f, 20.0f});
    BodyDesc car;
    car.shape = MakeBox({0.9f, 0.6f, 2.2f}, Surface::Metal);
    car.pose.position = {20.0f, 0.75f, 12.0f};
    car.mass = 1500.0f;
    car.layer = Layer::Vehicle;
    car.friction = 0.0f;
    car.velocity = {0.0f, 0.0f, 10.0f};
    const BodyId vehicle = world.CreateBody(car);
    float struck = 0.0f, closest = 10.0f;
    BodyId by;
    for (int i = 0; i < 90; ++i)
    {
        world.Step();
        closest = std::min(closest, character.State().position.z - world.BodyPose(vehicle).position.z - 2.2f);
        if (character.State().struckSpeed > struck)
        {
            struck = character.State().struckSpeed;
            by = character.State().struckBy;
        }
    }
    std::printf("  hit by a car at 10 m/s: struck at %.2f m/s, the car goes on at %.2f m/s\n", struck,
                world.State(vehicle).velocity.z);
    EXPECT(by == vehicle && struck > 9.0f && struck < 10.5f);
    EXPECT(world.State(vehicle).velocity.z > 9.5f);
    // Ahead of the car's nose, not inside it.
    std::printf("  closest approach of the car's nose to the capsule axis %.3f m\n", closest);
    EXPECT(closest > 0.3f - 0.05f);
    // A ball lighter than the person is stopped by them and does not move them.
    character.Teleport({-20.0f, 0.0f, -20.0f});
    BodyDesc ball;
    ball.shape = MakeSphere(0.3f, Surface::Wood);
    ball.pose.position = {-24.0f, 0.3f, -20.0f};
    ball.mass = 8.0f;
    ball.velocity = {3.0f, 0.0f, 0.0f};
    ball.angularVelocity = {0.0f, 0.0f, -10.0f}; // rolling
    const BodyId rolling = world.CreateBody(ball);
    float deepest = -100.0f;
    for (int i = 0; i < 240; ++i)
    {
        world.Step();
        deepest = std::max(deepest, world.BodyPose(rolling).position.x);
    }
    std::printf("  a ball of 8 kg at 3 m/s: got %.3f m into the person, ends %.3f m off\n", deepest + 20.6f,
                -20.6f - world.BodyPose(rolling).position.x);
    EXPECT(Near(character.State().position, {-20.0f, 0.0f, -20.0f}, 0.01f));
    EXPECT(deepest < -20.6f + 0.15f && world.BodyPose(rolling).position.x < -20.6f + 0.01f);
}

TEST(Character_TwoRunsAgreeInEveryBit)
{
    const auto run = [](std::vector<u64>& hashes)
    {
        World world;
        AddGround(world);
        AddBox(world, {6.0f, 0.15f, 0.0f}, {1.0f, 0.15f, 3.0f});
        for (int i = 0; i < 12; ++i)
        {
            BodyDesc crate;
            crate.shape = MakeBox({0.3f, 0.3f, 0.3f}, Surface::Wood);
            const int layer = i / 4;
            crate.pose.position = {2.0f + 0.7f * float(i % 4), 0.3f + 0.6f * float(layer),
                                   -1.0f + 0.65f * float(i % 3)};
            crate.mass = 15.0f + float(i);
            world.CreateBody(crate);
        }
        Character first(world, {});
        CharacterDesc other;
        other.position = {10.0f, 0.0f, 0.5f};
        Character second(world, other);
        for (int i = 0; i < 480; ++i)
        {
            const float turn = 0.02f * float(i);
            first.SetInput(
                {{std::cos(turn), 0.0f, 0.3f * std::sin(turn)}, i < 240 ? Gait::Jog : Gait::Sprint, i % 97 == 50});
            second.SetInput({-kLeft, Gait::Walk, false});
            world.Step();
            hashes.push_back(world.StateHash());
        }
    };
    std::vector<u64> first, second;
    run(first);
    run(second);
    EXPECT(first.size() == 480 && first == second);
}

TEST(Character_StandsInTheWorldAsABody)
{
    // The world has a place for each body it may hold, a character's included, and says when none is left.
    World world({.maxBodies = 3});
    AddGround(world);
    EXPECT(!world.IsFull());
    {
        const Character first(world, {.position = {0.0f, 0.0f, 0.0f}});
        const Character second(world, {.position = {5.0f, 0.0f, 0.0f}});
        EXPECT(world.BodyCount() == 3 && world.IsFull());
        EXPECT(!AddBox(world, {0.0f, 5.0f, 0.0f}, {0.5f, 0.5f, 0.5f}).IsValid());
    }
    EXPECT(world.BodyCount() == 1 && !world.IsFull());
    EXPECT(AddBox(world, {0.0f, 5.0f, 0.0f}, {0.5f, 0.5f, 0.5f}).IsValid());
}
