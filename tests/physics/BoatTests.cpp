#include "TestFramework.h"

#include "air/physics/World.h"

#include "air/physics/vehicles/BoatHelm.h"
#include "air/physics/vehicles/WaterWaves.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace air::physics;

namespace
{
constexpr int kHz = 240;
constexpr float kDt = 1.0f / kHz;
constexpr float kDeg = 57.29578f;
using Clock = std::chrono::steady_clock;

struct BoatRig
{
    Boat boat;
    FreeBody body;
    int steps = 0;

    BoatRig(BoatKind kind, const WaterSurface& water) : boat(kind, water), body(boat.InitialState({}, 0)) {}
    void Step()
    {
        boat.Step(body, kDt, double(steps++) / kHz);
        body.Integrate(kDt);
    }
    void Trace(const char* label) const
    {
        if (steps % 12 == 0 && std::getenv("AIR_SEA_HISTORY"))
        {
            const auto& t = boat.Telemetry();
            const auto& b = body.State();
            const auto& l = boat.Loads();
            std::printf("boat,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.1f,%.1f,%.2f\n", label, steps * kDt,
                        b.position.x, b.position.y, b.position.z, t.speed / kKnot, t.trim * kDeg, t.heel * kDeg,
                        l.dynamicLift / (-b.mass * kGravity.y), l.waveMaking, t.thrust, l.slamPressure / 1000.0f);
        }
    }
};
} // namespace

TEST(Boat_WaterlineHumpAndTopSpeed)
{
    StillWater still;
    for (const BoatKind kind : {BoatKind::Launch, BoatKind::Tender, BoatKind::Ferry})
    {
        const bool ferry = kind == BoatKind::Ferry;
        const char* label = ferry ? "ferry" : kind == BoatKind::Launch ? "launch" : "tender";
        BoatRig rig(kind, still);
        for (int i = 0; i < kHz * 8; ++i)
        {
            rig.Step();
        }
        const auto& b = rig.body.State();
        const auto& t = rig.boat.Telemetry();
        const float error = ToWorld(PoseOf(b), rig.boat.ModelOffset()).y;
        const float trim = t.trim * kDeg;
        EXPECT(std::abs(error) < 0.03f);
        EXPECT(std::abs(trim) < 0.3f);
        EXPECT(std::abs(t.heel) < 0.01f);
        EXPECT(!t.damaged);

        rig.boat.SetControls({1, 0});
        float hump = 0, humpSpeed = 0, planing = 0;
        const int steps = kHz * (ferry ? 60 : 30);
        double micros = 0;
        for (int i = 0; i < steps; ++i)
        {
            const auto start = Clock::now();
            rig.Step();
            micros += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            const auto& loads = rig.boat.Loads();
            if (loads.waveMaking > hump)
            {
                hump = loads.waveMaking;
                humpSpeed = t.speed / kKnot;
            }
            if (planing == 0 && loads.dynamicLift > -0.5f * b.mass * kGravity.y)
            {
                planing = t.speed / kKnot;
            }
            rig.Trace(label);
        }
        const float top = t.speed / kKnot;
        std::printf("  %s rest %+.1f mm %+.3f deg, peak wave drag %.0f N at %.2f kn, "
                    "half-weight on dynamic lift %.2f kn, top %.2f kn, %.2f us/step\n",
                    label, error * 1000, trim, hump, humpSpeed, planing, top, micros / steps);
        EXPECT(std::abs(top - (ferry ? 12 : 30)) < (ferry ? 1.2f : 3.0f));
        EXPECT(std::isfinite(b.position.z));
        EXPECT(!t.damaged);
        if (kind == BoatKind::Launch)
        {
            EXPECT(std::abs(planing - 14.0f) < 1.4f);
            EXPECT(humpSpeed < planing && rig.boat.Loads().waveMaking < hump * 0.5f);
        }
    }
}

TEST(Boat_FullHelmAtTwentyKnots)
{
    StillWater still;
    BoatRig rig(BoatKind::Launch, still);
    const auto& t = rig.boat.Telemetry();
    const auto& b = rig.body.State();
    const float speed = 20 * kKnot;
    for (int i = 0; i < 30 * kHz; ++i)
    {
        const float throttle = std::clamp(0.36f + 0.7f * (speed - t.speed), 0.0f, 1.0f);
        rig.boat.SetControls({throttle, i >= kHz * 10 ? 1.0f : 0.0f});
        rig.Step();
        rig.Trace("port");
    }
    const float radius = Length(b.velocity) / b.angularVelocity.y;
    std::printf("  port turn %.2f kn, radius %.2f m, port heel %.2f deg\n", t.speed / kKnot, radius, -t.heel * kDeg);
    EXPECT(std::abs(t.speed / kKnot - 20) < 1);
    EXPECT(radius > 0 && radius < 200);
    EXPECT(t.heel < 0 && t.heel > -0.7f);
}

TEST(Boat_HeadSeaAndBeamWind)
{
    for (int force : {4, 5})
    {
        const float wind = BeaufortWind(float(force));
        const auto sea = MakeWindSea({.windSpeed = wind, .heading = 3.14159265f, .trains = 24});
        BoatRig rig(BoatKind::Launch, sea);
        rig.body.State().position.y += sea.Sample(0, 0, 0).height;
        rig.boat.SetWind({0, 0, -wind});
        rig.boat.SetControls({0.42f, 0});
        float low = 1, high = -1, slam = 0, spray = 0;
        const auto start = Clock::now();
        for (int i = 0; i < kHz * 20; ++i)
        {
            rig.Step();
            if (i >= kHz * 5)
            {
                const auto& t = rig.boat.Telemetry();
                low = std::min(low, t.trim);
                high = std::max(high, t.trim);
                slam = std::max(slam, t.slam);
                spray = std::max(spray, t.sprayPower);
            }
            rig.Trace(force == 4 ? "B4" : "B5");
        }
        const double micros = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / rig.steps;
        std::printf("  B%d pitch %.2f to %.2f deg, peak slam %.1f kN, spray %.0f W, %.2f us/step\n", force, low * kDeg,
                    high * kDeg, slam * 0.001f, spray, micros);
        EXPECT(std::isfinite(rig.body.State().position.z));
        EXPECT(high - low > 0.04f && high < 1 && low > -1);
        EXPECT(slam > 1000 && spray > 0);
    }
    StillWater sea;
    BoatRig rig(BoatKind::Launch, sea);
    rig.boat.SetWind(kLeft * (15 * kKnot));
    for (int i = 0; i < kHz * 30; ++i)
    {
        rig.Step();
        rig.Trace("beam");
    }
    const auto& b = rig.body.State();
    std::printf("  15 kn beam wind, drift in 30 s %.2f m, final %.2f m/s, heading %.2f deg\n", b.position.x,
                b.velocity.x, kDeg * std::asin(Rotate(b.orientation, kForward).x));
    EXPECT(b.position.x > 1 && b.velocity.x > 0);
}

TEST(Boat_ControlsAndReplay)
{
    BoatHelm helm;
    const BoatControls command{-1, 1};
    const auto filtered = helm.Filter(command, kDt);
    EXPECT(filtered.throttle < 0 && filtered.throttle > -1 && filtered.helm < 1);
    helm.smoothHelm = helm.smoothThrottle = false;
    EXPECT(helm.Filter(command, kDt).throttle == -1 && helm.value.helm == 1);
    StillWater sea;
    BoatRig rig(BoatKind::Tender, sea);
    rig.boat.SetControls(command);
    BoatRig replay = rig;
    for (int i = 0; i < kHz * 2; ++i)
    {
        rig.Step();
        replay.Step();
    }
    EXPECT(rig.boat.Telemetry().speed < -0.1f);
    EXPECT(Length(rig.body.State().position - replay.body.State().position) == 0);
    rig.body.State().position.y += 5;
    rig.Step();
    EXPECT(rig.boat.Telemetry().thrust == 0);
}

TEST(Boat_DrivesIntoAQuayInTheWorld)
{
    StillWater water(1.5f);
    Boat launch(BoatKind::Launch, water);
    World world({.substeps = 4});
    BodyDesc wall;
    wall.motion = Motion::Static;
    wall.layer = Layer::Static;
    wall.shape = MakeBox({15, 3, 0.5f}, Surface::Concrete);
    wall.pose.position = {0, 1.5f, 14};
    const auto quay = world.CreateBody(wall);
    const auto state = launch.InitialState({0, 1.5f, 0}, 0);
    BodyDesc boat;
    boat.mass = state.mass;
    boat.inertia = state.inertia;
    boat.pose = PoseOf(state);
    boat.hasCentreOfMass = true;
    boat.shape = MakeConvexHull(launch.CollisionPoints(), Surface::Metal);
    const auto id = world.CreateBody(boat);
    EXPECT(id.IsValid() && quay.IsValid());
    world.AddDynamics(id, launch);
    for (int i = 0; i < 240; ++i)
        world.Step();
    const float rest = ToWorld(world.BodyPose(id), launch.ModelOffset()).y;
    EXPECT(std::abs(rest - 1.5f) < .03f);
    launch.SetControls({0.24f, 0});
    float impulse = 0;
    for (int i = 0; i < 300; ++i)
    {
        world.Step();
        for (const Contact& contact : world.Contacts())
        {
            impulse = std::max(impulse, contact.impulse);
        }
    }
    std::printf("  Jolt rest error %.1f mm, peak quay impulse %.1f Ns, final position z %.2f m\n", 1000 * (rest - 1.5f),
                impulse, world.State(id).position.z);
    EXPECT(impulse > 0);
    EXPECT(world.State(id).position.z < 10);
    world.RemoveDynamics(launch);
}

TEST(Boat_ImpactPressureDamagesTheHull)
{
    StillWater sea;
    BoatRig rig(BoatKind::Launch, sea);
    rig.body.State().position.y += 1.2f;
    rig.body.State().velocity.y = -8;
    float ratio = 0;
    for (int i = 0; i < kHz * 3; ++i)
    {
        rig.Step();
        ratio = std::max(ratio, rig.boat.Telemetry().loadRatio);
    }
    std::printf("  launch impact %.2f x pressure limit\n", ratio);
    EXPECT(ratio > 1 && rig.boat.Telemetry().damaged);
}
