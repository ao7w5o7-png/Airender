#include "TestFramework.h"
#include "air/physics/vehicles/Motorcycle.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>

using namespace air::physics;
using namespace air::physics::road;
namespace
{
constexpr float kDeg = 57.29577951f;

class Ride
{
public:
    Ride(bool inWorld, float speed, float lean = 0)
    {
        const Quat rotation = FromAxisAngle(kForward, -lean);
        const MotorcycleSetup setup = DualSport();
        const Pose pose{{}, rotation};
        if (inWorld)
        {
            world = std::make_unique<World>();
            BodyDesc road;
            road.shape = MakeBox({400, .5f, 6000}, Surface::Tarmac);
            road.pose.position.y = -.5f;
            road.motion = Motion::Static;
            road.layer = Layer::Static;
            world->CreateBody(road);
            BodyDesc body = DualSportBody(pose);
            body.velocity = speed * kForward;
            id = world->CreateBody(body);
            probe = std::make_unique<WorldGround>(*world, id);
            bike = std::make_unique<Motorcycle>(setup, *probe);
            world->AddDynamics(id, *bike);
        }
        else
        {
            BodyState state;
            state.position = ToWorld(pose, setup.CentreOfMass());
            state.orientation = rotation;
            state.velocity = speed * kForward;
            state.mass = setup.Mass();
            state.inertia = setup.inertia;
            free = std::make_unique<FreeBody>(state);
            bike = std::make_unique<Motorcycle>(setup, flat);
        }
        bike->ResetAtSpeed(speed);
    }

    ~Ride()
    {
        if (world)
            world->RemoveDynamics(*bike);
    }

    void Step(DriverInput input = {})
    {
        bike->SetInput(input);
        if (world)
            world->Step();
        else
            for (int i = 0; i < 4; ++i)
            {
                const float dt = 1.f / 240;
                bike->Step(*free, dt, 0);
                free->Integrate(dt);
            }
    }

    const MotorcycleTelemetry& Data() const { return bike->Telemetry(); }
    BodyState State() const { return world ? world->State(id) : free->State(); }
    FlatGround flat;
    std::unique_ptr<World> world;
    BodyId id;
    std::unique_ptr<WorldGround> probe;
    std::unique_ptr<FreeBody> free;
    std::unique_ptr<Motorcycle> bike;
};

struct RideLog
{
    std::ofstream trace, json, md;
    bool first = true;
    RideLog()
    {
        if (const char* dir = std::getenv("AIR_ROAD_REPORT"); dir && *dir)
        {
            const std::filesystem::path root(dir);
            std::filesystem::create_directories(root);
            trace.open(root / "lean.csv");
            json.open(root / "dual-sport.json");
            md.open(root / "dual-sport.md");
            EXPECT(trace && json && md);
        }
        trace << "in_world,request_mps,time_s,speed_mps,lean_deg,steer_deg,yaw_dps,front_N,rear_N,bar_Nm,fallen\n";
        md << "# Dual sport\n\n| Solver | Measure | Value |\n|---|---|---:|\n";
        json << "[\n";
    }
    void Record(bool world, const std::string& name, float value)
    {
        const char* solver = world ? "world" : "free";
        md << "| " << solver << " | " << name << " | " << value << " |\n";
        json << (first ? "" : ",\n") << "  {\"solver\": \"" << solver << "\", \"name\": \"" << name
             << "\", \"value\": " << value << "}";
        first = false;
    }
    ~RideLog() { json << "\n]\n"; }
};

void Corner(bool inWorld, float speed, float input, RideLog& log)
{
    Ride ride(inWorld, speed);
    float observed = 0, predicted = 0, mean = 0, radius = 0, opposite = 0;
    for (int i = 0; i < 300; ++i)
    {
        const float throttle = std::clamp(.16f + .8f * (speed - ride.Data().speed), 0.f, 1.f);
        ride.Step({.throttle = throttle, .steer = input});
        const auto& t = ride.Data();
        if (i < 18)
            opposite = std::max(opposite, input * t.steer);
        if (i >= 240)
        {
            observed += t.lean * kDeg / 60;
            predicted += std::atan(t.speed * t.yawRate / -kGravity.y) * kDeg / 60;
            mean += t.speed / 60;
            radius += t.speed / t.yawRate / 60;
        }
        log.trace << inWorld << ',' << speed << ',' << i / 60.f << ',' << t.speed << ',' << t.lean * kDeg << ','
                  << t.steer * kDeg << ',' << t.yawRate * kDeg << ',' << t.wheels[0].load << ',' << t.wheels[1].load
                  << ',' << t.steeringTorque << ',' << t.fallen << '\n';
    }
    std::printf("# bike %d v %.2f radius %.2f lean %.2f predicted %.2f opp %.2f fallen %d\n", inWorld, mean, radius,
                observed, predicted, opposite * kDeg, ride.Data().fallen);
    const std::string prefix = std::to_string(int(speed)) + "_mps_";
    log.Record(inWorld, prefix + "radius_m", radius);
    log.Record(inWorld, prefix + "lean_deg", observed);
    log.Record(inWorld, prefix + "predicted_deg", predicted);
    EXPECT(!ride.Data().fallen);
    EXPECT(opposite > .002f);
    EXPECT(observed * input < 0 && std::abs(observed) > 6 && std::abs(observed - predicted) < 4);
}

void Straight(bool inWorld, RideLog& log)
{
    Ride pull(inWorld, 0);
    float sprint = 0, top = 0;
    for (int i = 0; i < 100 * 60; ++i)
    {
        pull.Step({.throttle = 1});
        const float speed = pull.Data().speed * 3.6f;
        if (sprint == 0 && speed >= 100)
            sprint = (i + 1) / 60.f;
        top = std::max(speed, top);
    }
    Ride stop(inWorld, 100.f / 3.6f);
    const float z = stop.State().position.z;
    float lock = 0, sway = 0;
    for (int i = 0; i < 600 && stop.Data().speed > .05f; ++i)
    {
        stop.Step({.brake = 1});
        sway = std::max(sway, std::abs(stop.Data().lean));
        for (const auto& w : stop.Data().wheels)
        {
            if (w.contact && w.spin <= 0)
                lock = std::max(lock, w.groundSpeed);
        }
    }
    const float distance = stop.State().position.z - z;
    std::printf("# bike %d sprint %.2f top %.2f brake %.2f lock %.2f end %.3f pitch %.3f\n", inWorld, sprint, top,
                distance, lock, stop.Data().speed, stop.Data().pitch * kDeg);
    std::printf("# bike sway %.4f\n", sway * kDeg);
    log.Record(inWorld, "sprint_s", sprint);
    log.Record(inWorld, "top_kmh", top);
    log.Record(inWorld, "brake_m", distance);
    log.Record(inWorld, "brake_peak_lean_deg", sway * kDeg);
    log.Record(inWorld, "last_lock_mps", lock);
    EXPECT(sway < .09f);
    EXPECT(!pull.Data().fallen && !stop.Data().fallen);
    EXPECT(sprint > 5 && sprint < 16);
    EXPECT(std::abs(top - 132) <= 13.2f);
    EXPECT(distance > 30 && distance < 60 && std::abs(stop.Data().speed) < .1f && lock < .5f);
}

void Balance(bool inWorld, RideLog& log)
{
    Ride balanced(inWorld, 0, .05f);
    Ride unsupported(inWorld, 0, .05f);
    unsupported.bike->aids.footDown = false;
    bool fell = false;
    for (int i = 0; i < 180; ++i)
    {
        balanced.Step({.brake = 1});
        unsupported.Step({.brake = 1});
        fell |= unsupported.Data().fallen;
        if (!inWorld && fell)
            break;
    }
    std::printf("# bike %d balance %.3f foot %d unsupported %.2f fell %d\n", inWorld, balanced.Data().lean * kDeg,
                balanced.Data().footDown, unsupported.Data().lean * kDeg, fell);
    log.Record(inWorld, "supported_lean_deg", balanced.Data().lean * kDeg);
    log.Record(inWorld, "fell_without_foot", fell ? 1.f : 0.f);
    EXPECT(balanced.Data().footDown && std::abs(balanced.Data().lean) < .01f);
    EXPECT(fell);
}
} // namespace

TEST(Motorcycle_ProvingGround)
{
    RideLog log;
    for (bool inWorld : {false, true})
    {
        Corner(inWorld, 8, -.4f, log);
        Corner(inWorld, 12, -.55f, log);
        Corner(inWorld, 18, .5f, log);
        Straight(inWorld, log);
        Balance(inWorld, log);
    }
}

TEST(Motorcycle_RiderCanLiftAfterCollision)
{
    Ride parked(true, 0);
    for (int i = 0; i < 120; ++i)
        parked.Step({.brake = 1});
    parked.world->AddImpulse(parked.id, kLeft * 290, parked.State().position + kUp * .7f);
    bool fell = false;
    for (int i = 0; i < 240; ++i)
    {
        parked.Step({.brake = 1});
        fell |= parked.Data().fallen;
    }
    const float down = parked.Data().lean;
    parked.bike->Lift(true);
    for (int i = 0; i < 240; ++i)
    {
        parked.Step({.brake = 1});
    }
    std::printf("# bike crash %d down %.2f recovered %.2f height %.3f\n", fell, down * kDeg, parked.Data().lean * kDeg,
                parked.State().position.y);
    EXPECT(fell);
    EXPECT(std::abs(parked.Data().lean) < .08f && parked.State().position.y > .6f);
}
TEST(Motorcycle_KeyboardAndLiftLimits)
{
    for (float start : {0.f, 7.f, 15.f, 25.f})
    {
        Ride test(true, start);
        float lean = 0;
        bool fell = false;
        for (int i = 0; i < 300; ++i)
        {
            const float input = i >= 30 && i < 90 ? -1.f : 0.f;
            test.Step({.throttle = start < 7 && i < 90 ? 1.f : 0.f, .steer = input, .digital = true});
            lean = std::max(lean, std::abs(test.Data().lean));
            fell |= test.Data().fallen;
        }
        std::printf("# keys %.0f m/s peak %.2f end %.2f fall %d\n", start, lean * kDeg, test.Data().lean * kDeg, fell);
        EXPECT(!fell && std::abs(test.Data().lean) < .12f);
    }

    float peakFront = 0, peakRear = 0;
    for (bool enabled : {false, true})
    {
        Ride launch(true, 0);
        Ride stop(true, 20);
        launch.bike->aids.liftControl = enabled;
        stop.bike->aids.liftControl = enabled;
        launch.bike->aids.tractionControl = enabled;
        stop.bike->aids.antiLock = enabled;
        float front = 0, rear = 0;
        for (int i = 0; i < 90; ++i)
        {
            launch.Step({.throttle = 1});
            stop.Step({.brake = 1});
            front = std::max(front, -launch.Data().pitch);
            rear = std::max(rear, stop.Data().pitch);
        }
        if (enabled)
        {
            EXPECT(front < peakFront && rear < peakRear);
        }
        peakFront = front;
        peakRear = rear;
        std::printf("# wheel lift aids %d front %.3f rear %.3f\n", enabled, front * kDeg, rear * kDeg);
    }
}
