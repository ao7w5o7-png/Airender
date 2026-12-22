#include "TestFramework.h"

#include "air/physics/Dynamics.h"
#include "air/physics/Physics.h"

#include <cmath>

using namespace air::physics;

namespace
{
bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}
} // namespace

TEST(Physics_StepIsSixtyHertz)
{
    static_assert(kStepSeconds * 60.0f == 1.0f);
    EXPECT(Version() >= 1);
}

TEST(Physics_HeadingTurnsForwardAboutUp)
{
    const Vec3 forward = Rotate(FromHeading(0.5f), kForward);
    EXPECT(Near(forward.x, std::sin(0.5f), 1e-6f));
    EXPECT(Near(forward.y, 0.0f, 1e-6f));
    EXPECT(Near(forward.z, std::cos(0.5f), 1e-6f));
    const Pose pose{{1.0f, 2.0f, 3.0f}, FromHeading(1.2f)};
    const Vec3 back = ToBody(pose, ToWorld(pose, {0.3f, -0.4f, 0.5f}));
    EXPECT(Near(back.x, 0.3f, 1e-5f) && Near(back.y, -0.4f, 1e-5f) && Near(back.z, 0.5f, 1e-5f));
}

TEST(Physics_FreeBodyFallsAndSpins)
{
    FreeBody body({.position = {0.0f, 100.0f, 0.0f}, .mass = 1000.0f, .inertia = {500.0f, 800.0f, 400.0f}});
    // A second of free fall at 240 Hz: semi-implicit Euler lands half a step's gain below the exact drop.
    for (int i = 0; i < 240; ++i)
    {
        body.Integrate(1.0f / 240.0f);
    }
    EXPECT(Near(body.State().velocity.y, -9.80665f, 1e-3f));
    EXPECT(Near(body.State().position.y, 100.0f - 0.5f * 9.80665f, 0.03f));
    // A push off the centre turns the body: 1000 N s at 1 m ahead of the centre, to the left, about the up axis.
    body.AddImpulse(kLeft * 1000.0f, body.State().position + kForward);
    EXPECT(Near(body.State().angularVelocity.y, 1000.0f / 800.0f, 1e-4f));
    EXPECT(Near(body.State().velocity.x, 1.0f, 1e-5f));
}

TEST(Physics_FlatGroundAnswersCasts)
{
    const FlatGround ground(2.0f, Surface::Gravel);
    const GroundHit ray = ground.CastRay({0.0f, 5.0f, 0.0f}, -kUp, 10.0f);
    EXPECT(ray.hit && Near(ray.distance, 3.0f, 1e-6f) && ray.surface == Surface::Gravel);
    const GroundHit sphere = ground.CastSphere({0.0f, 5.0f, 0.0f}, 0.3f, -kUp, 10.0f);
    EXPECT(sphere.hit && Near(sphere.distance, 2.7f, 1e-6f));
    EXPECT(!ground.CastRay({0.0f, 5.0f, 0.0f}, -kUp, 2.0f).hit);
    EXPECT(StillWater(1.5f).Sample(3.0f, 4.0f, 0.0).height == 1.5f);
}
