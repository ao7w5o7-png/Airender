#include "ProvingGround.h"
#include "RoadSetups.h"
#include "TestFramework.h"

#include "air/physics/vehicles/DriverAids.h"
#include "air/physics/vehicles/RoadSurface.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace air::physics;
using namespace air::physics::road;

namespace
{
constexpr float kDeg = 57.2957795f;
constexpr float kGravitySI = 9.80665f;
constexpr float k100 = 100.0f / 3.6f;

// Repeat the same controls on an isolated body and on a body colliding in the district solver.
class Trial
{
public:
    Trial(bool inWorld, float speed, float grade = 0, bool rough = false, Surface surface = Surface::Tarmac,
          const GroundProbe* profile = nullptr, float payload = 0)
        : ground({}, Normalize(Vec3{0, 1, -grade}), surface), world(inWorld ? std::make_unique<World>() : nullptr)
    {
        const Quat rotation = FromAxisAngle(kLeft, -std::atan(grade));
        const Pose pose{{}, rotation};
        CarSetup setup = Estate();
        setup.roadTexture = rough;
        BodyState state;
        // Carry ballast low and centred, keeping the kerb preload.
        state.mass = setup.mass + payload;
        state.inertia = setup.inertia * (state.mass / setup.mass);
        state.orientation = rotation;
        state.velocity = Rotate(rotation, kForward) * speed;
        if (world)
        {
            BodyDesc slab;
            slab.shape = MakeBox({350, 0.5f, 11000}, surface);
            slab.pose = {Rotate(rotation, -0.5f * kUp), rotation};
            slab.motion = Motion::Static;
            slab.layer = Layer::Static;
            world->CreateBody(slab);
            BodyDesc chassis = EstateBody(pose);
            chassis.velocity = state.velocity;
            chassis.mass = state.mass;
            chassis.inertia = state.inertia;
            id = world->CreateBody(chassis);
            probe = std::make_unique<WorldGround>(*world, id);
            profile = probe.get();
        }
        car = std::make_unique<Car>(setup, profile ? *profile : ground);
        controls = std::make_unique<CarAids>(*car);
        controls->switches.pedalsChooseDirection = false;
        car->SetController(controls.get());
        if (speed > 0)
        {
            car->ResetAtSpeed(speed);
        }
        if (world)
        {
            world->AddDynamics(id, *car);
        }
        else
        {
            state.position = ToWorld(pose, car->CentreOfMass());
            freeBody = std::make_unique<FreeBody>(state);
        }
    }

    ~Trial()
    {
        if (world)
        {
            world->RemoveDynamics(*car);
        }
    }

    void Step(DriverInput input)
    {
        controls->SetInput(input);
        if (world)
        {
            world->Step();
        }
        else
        {
            for (int s = 0; s < 4; ++s)
            {
                const float dt = 1.f / 240;
                car->Step(*freeBody, dt, (step * 4 + s) / 240.0);
                freeBody->Integrate(dt);
            }
        }
        ++step;
    }

    BodyState State() const { return world ? world->State(id) : freeBody->State(); }
    const CarTelemetry& Data() const { return car->Telemetry(); }
    float Speed() const { return Data().speed; }
    PlaneGround ground;
    std::unique_ptr<World> world;
    BodyId id;
    std::unique_ptr<WorldGround> probe;
    std::unique_ptr<FreeBody> freeBody;
    std::unique_ptr<Car> car;
    std::unique_ptr<CarAids> controls;
    int step = 0;
};

struct Results
{
    float sprint = 0, top = 0, brake = 0, pitch = 0, peakPitch = 0, lockSpeed = 0, turn = 0, lateral = 0;
    float frequency = 0, rise = 0, overshoot = 0, lift = 0;
    float roll = 0, understeer = 0, energy = 0, slope = 0, drift = 0, speedError = 0;
};

void Longitudinal(bool inWorld, Results& r)
{
    // The performance figures in the June 2013 sheet include 200 kg.
    Trial pull(inWorld, 0, 0, false, Surface::Tarmac, nullptr, 200);
    for (int i = 0; i < 120; ++i)
        pull.Step({.brake = 1});
    for (int i = 0; i < 115 * 60; ++i)
    {
        pull.Step({.throttle = 1});
        if (r.sprint == 0 && pull.Speed() >= k100)
        {
            r.sprint = (i + 1) / 60.f;
        }
        r.top = std::max(r.top, pull.Speed() * 3.6f);
    }

    Trial straight(inWorld, k100 * 2);
    for (int i = 0; i < 60 * 60; ++i)
    {
        straight.Step({.throttle = std::clamp(.85f + (k100 * 2 - straight.Speed()) * .1f, .0f, 1.f)});
        r.drift = std::max(r.drift, std::abs(straight.State().position.x));
        r.speedError = std::max(r.speedError, std::abs(straight.Speed() - k100 * 2));
    }

    Trial brake(inWorld, k100);
    const float start = brake.State().position.z;
    for (int i = 0; i < 8 * 60; ++i)
    {
        brake.Step({.brake = 1});
        const CarTelemetry& t = brake.Data();
        for (const WheelTelemetry& wheel : t.wheels)
        {
            if (wheel.contact && wheel.spin < .01f)
            {
                r.lockSpeed = std::max(r.lockSpeed, wheel.groundSpeed);
            }
        }
        r.peakPitch = std::max(r.peakPitch, t.pitch * kDeg);
        if (i >= 42 && i < 102)
        {
            r.pitch += t.pitch * kDeg / 60.f;
        }
        if (brake.Speed() < .05f)
        {
            r.brake = brake.State().position.z - start;
            break;
        }
    }
    for (int i = 0; i < 120; ++i)
    {
        brake.Step({.brake = 1});
    }
    r.energy = brake.Data().kineticEnergy;
    Trial parked(inWorld, 0, .15f);
    parked.controls->switches.autoHold = false;
    for (int i = 0; i < 120; ++i)
    {
        parked.Step({.handbrake = 1, .select = DriveSelect::Neutral});
    }
    r.slope = parked.Data().kineticEnergy;
    // Removing the brake on the same grade must wake the parked vehicle.
    for (int i = 0; i < 60; ++i)
    {
        parked.Step({.select = DriveSelect::Neutral});
    }
    EXPECT(parked.Speed() < -.5f);
}

void Lateral(bool inWorld, Results& r, std::ostream& circles)
{
    Trial circle(inWorld, 1.5f);
    circle.controls->switches.speedSensitiveSteering = false;
    circle.controls->switches.autoHold = false;
    for (int i = 0; i < 8 * 60; ++i)
    {
        circle.Step({.steer = -1});
    }
    const auto& turning = circle.Data();
    // Kerb-to-kerb includes the outside wall of the front outer tyre.
    const float rearRadius = turning.speed / turning.yawRate + .5f * circle.car->Setup().front.track;
    r.turn = 2 * std::hypot(rearRadius, circle.car->Setup().wheelbase) + .205f;
    Trial skid(inWorld, 18);
    skid.controls->switches.speedSensitiveSteering = false;
    skid.controls->switches.stabilityControl = false;
    float lastG = 0, lastRoll = 0;
    // Increase steer in steps with a speed servo. Average only the settled last second.
    for (int j = 1; j <= 12; ++j)
    {
        const float steer = j * .018f;
        float lateral = 0, roll = 0, extra = 0;
        for (int i = 0; i < 180; ++i)
        {
            const float throttle = std::clamp(.09f + (18 - skid.Speed()) * .55f, .0f, 1.f);
            skid.Step({.throttle = throttle, .steer = -steer / skid.car->Setup().steering.maxAngle});
            if (i >= 120)
            {
                const CarTelemetry& t = skid.Data();
                lateral += t.yawRate * t.speed / (kGravitySI * 60);
                roll += t.roll * kDeg / 60;
                extra += (steer - t.yawRate * skid.car->Setup().wheelbase / t.speed) * kDeg / 60;
            }
        }
        if (lastG < .8f && lateral >= .8f)
        {
            r.roll = std::lerp(lastRoll, roll, (.8f - lastG) / (lateral - lastG));
        }
        lastG = lateral;
        lastRoll = roll;
        circles << inWorld << ',' << steer * kDeg << ',' << lateral << ',' << roll << ',' << extra << ','
                << skid.Speed() << '\n';
        if (lateral > r.lateral)
        {
            r.lateral = lateral;
            r.understeer = extra / lateral;
        }
    }
}

void Response(bool inWorld, Results& r)
{
    Trial ride(inWorld, 0);
    const float offset = .025f;
    if (inWorld)
    {
        ride.world->SetPose(ride.id, {kUp * offset, {}});
    }
    else
    {
        ride.freeBody->State().position.y += offset;
    }
    const float rest = ride.car->Setup().centreOfMassHeight;
    float before = offset;
    float first = -1;
    for (int i = 0; i < 120; ++i)
    {
        ride.Step({.handbrake = 1, .select = DriveSelect::Neutral});
        const float after = ride.State().position.y - rest;
        if (before > 0 && after <= 0)
        {
            const float crossing = (i + before / (before - after)) / 60;
            if (first >= 0)
            {
                r.frequency = 1.f / (crossing - first);
                break;
            }
            first = crossing;
        }
        before = after;
    }

    Trial step(inWorld, 18);
    step.controls->switches.speedSensitiveSteering = false;
    const float request = -.07f / step.car->Setup().steering.maxAngle;
    std::vector<float> yaw;
    for (int i = 0; i < 180; ++i)
    {
        const float gas = std::clamp(.12f + .6f * (18 - step.Speed()), 0.f, 1.f);
        step.Step({.throttle = gas, .steer = request});
        yaw.push_back(step.Data().yawRate);
    }
    float steady = 0;
    for (int i = 120; i < 180; ++i)
    {
        steady += yaw[i] / 60;
    }
    const auto reach = [&](float fraction)
    { return std::find_if(yaw.begin(), yaw.end(), [=](float value) { return value >= fraction * steady; }); };
    r.rise = float(reach(.9f) - reach(.1f)) / 60;
    r.overshoot = (*std::max_element(yaw.begin(), yaw.end()) / steady - 1) * 100;
    for (int i = 0; i < 60; ++i)
    {
        step.Step({.steer = request});
        r.lift = std::max(r.lift, (step.Data().yawRate / steady - 1) * 100);
    }
}

struct Metric
{
    const char* name;
    float Results::*field;
};
constexpr Metric kMetrics[] = {{"sprint_s", &Results::sprint},
                               {"top_kmh", &Results::top},
                               {"brake_m", &Results::brake},
                               {"pitch_deg", &Results::pitch},
                               {"peak_pitch_deg", &Results::peakPitch},
                               {"last_lock_mps", &Results::lockSpeed},
                               {"turn_m", &Results::turn},
                               {"lateral_g", &Results::lateral},
                               {"roll_deg", &Results::roll},
                               {"understeer_deg_per_g", &Results::understeer},
                               {"ride_hz", &Results::frequency},
                               {"at_rest_J", &Results::energy},
                               {"slope_J", &Results::slope},
                               {"drift_m", &Results::drift},
                               {"speed_error_mps", &Results::speedError},
                               {"steer_rise_s", &Results::rise},
                               {"yaw_overshoot_pct", &Results::overshoot},
                               {"lift_yaw_pct", &Results::lift}};

void Check(const Results& r)
{
    EXPECT(std::abs(r.sprint - 8.9f) <= .89f);
    EXPECT(std::abs(r.top - 213) <= 21.3f);
    EXPECT(r.brake >= 36 && r.brake <= 42);
    EXPECT(r.lockSpeed <= .25f);
    EXPECT(r.pitch >= 1 && r.peakPitch <= 2);
    EXPECT(std::abs(r.turn - 10.9f) <= .545f);
    EXPECT(r.lateral >= .85f && r.lateral <= .95f && r.understeer > 0);
    EXPECT(r.roll >= 3 && r.roll <= 5);
    EXPECT(r.frequency >= 1.2f && r.frequency <= 1.6f);
    EXPECT(r.energy < .001f && r.slope < .001f);
    EXPECT(r.drift < .25f && r.speedError < .5f);
    EXPECT(r.rise > 0 && r.rise < 1 && r.overshoot < 50 && r.lift < 50);
}

struct Log
{
    std::ofstream json, markdown, circles, surfaces;
    Log()
    {
        if (const char* destination = std::getenv("AIR_ROAD_REPORT"); destination && *destination)
        {
            const std::filesystem::path root(destination);
            std::filesystem::create_directories(root);
            json.open(root / "estate.json");
            markdown.open(root / "estate.md");
            circles.open(root / "circles.csv");
            surfaces.open(root / "surfaces.csv");
            EXPECT(json && markdown && circles && surfaces);
        }
        circles << "in_world,steer_deg,lateral_g,roll_deg,extra_deg,speed_mps\n";
        surfaces << "in_world,surface,grip,rolling_resistance,brake_from_50_m,neutral_coast_loss_1s_mps\n";
    }

    void Write(const Results& free, const Results& world)
    {
        markdown << "# Estate\n\n| Measure | FreeBody | World |\n|---|---:|---:|\n";
        json << "{\n";
        bool first = true;
        for (const Metric& m : kMetrics)
        {
            const float a = free.*m.field, b = world.*m.field;
            std::printf("# %s  %.7g  %.7g\n", m.name, a, b);
            markdown << "| " << m.name << " | " << a << " | " << b << " |\n";
            json << (first ? "" : ",\n") << "  \"" << m.name << "\": {\"free\": " << a << ", \"world\": " << b << "}";
            first = false;
        }
        json << "\n}\n";
    }
};

void Surfaces(bool inWorld, std::ostream& out)
{
    for (int i = 0; i < int(Surface::Count); ++i)
    {
        const auto surface = Surface(i);
        const auto& properties = PropertiesOf(surface);
        const float speed = k100 * .5f;
        Trial coast(inWorld, speed, 0, true, surface);
        for (int j = 0; j < 60; ++j)
        {
            coast.Step({.select = DriveSelect::Neutral});
        }
        const float loss = speed - coast.Speed();
        Trial stop(inWorld, speed, 0, true, surface);
        const float z = stop.State().position.z;
        for (int j = 0; j < 720 && stop.Speed() > .05f; ++j)
        {
            stop.Step({.brake = 1});
        }
        const float distance = stop.State().position.z - z;
        EXPECT(loss > .02f && loss < speed);
        EXPECT(distance > 5 && distance < 80 && std::abs(stop.Speed()) < .2f);
        EXPECT(stop.Data().wheels[0].surface == surface);
        out << inWorld << ',' << NameOf(surface) << ',' << properties.grip << ',' << properties.rollingResistance << ','
            << distance << ',' << loss << '\n';
    }
}

Results Measure(bool inWorld, Log& log)
{
    Results r;
    Longitudinal(inWorld, r);
    Lateral(inWorld, r, log.circles);
    Response(inWorld, r);
    Surfaces(inWorld, log.surfaces);
    Check(r);
    return r;
}
} // namespace

TEST(Car_ProvingGround)
{
    Log log;
    const Results free = Measure(false, log);
    const Results world = Measure(true, log);
    log.Write(free, world);
}
TEST(Car_DigitalInputAndObstacles)
{
    const ProfileGround kerb = ProfileGround::Kerb(8, .095f, .04f, .23f);
    const ProfileGround crest = ProfileGround::Crest(12, .14f, 1.5f, .44f);
    struct Run
    {
        const char* name;
        float speed;
        int left, right;
        bool slide = false;
        const GroundProbe* ground = nullptr;
    };
    const Run runs[] = {{"tap", 60, 5, 0},
                        {"hold", 60, 90, 0},
                        {"change60", 60, 20, 26},
                        {"change100", 100, 20, 26},
                        {"hairpin", 33, 170, 0},
                        {"handbrake", 58, 55, 0, true},
                        {"kerb", 30, 0, 0, false, &kerb},
                        {"crest", 80, 0, 0, false, &crest}};
    std::ofstream log;
    if (const char* dir = std::getenv("AIR_ROAD_REPORT"); dir && *dir)
    {
        std::filesystem::create_directories(dir);
        log.open(std::filesystem::path(dir) / "traces.csv");
        EXPECT(log.good());
    }
    log << "test,seconds,key_steer,rack_deg,speed_mps,left_m,forward_m,yaw_dps,roll_deg,pitch_deg,"
           "lateral_g,vertical_g,gear,engine_rpm,front_load_N,rear_load_N,front_slip,rear_slip,airborne\n";
    for (const Run& run : runs)
    {
        Trial trial(false, run.speed / 3.6f, 0, true, Surface::Tarmac, run.ground);
        float peak = 0, load = 0;
        int flight = 0;
        for (int i = 0; i < 300; ++i)
        {
            const float key = i < run.left ? -1.f : (i < run.left + run.right ? 1.f : 0.f);
            const float brake = run.slide && i >= 14 && i < 46 ? 1.f : 0.f;
            trial.Step({.steer = key, .handbrake = brake, .digital = true});
            const CarTelemetry& t = trial.Data();
            const Vec3 p = trial.State().position;
            const auto& w = t.wheels;
            peak = std::max(peak, t.yawRate);
            load = std::max(load, w[0].load + w[1].load);
            flight += int(t.airborne);
            log << run.name << ',' << i / 60.f << ',' << key << ',' << t.steer * kDeg << ',' << t.speed << ',' << p.x
                << ',' << p.z << ',' << t.yawRate * kDeg << ',' << t.roll * kDeg << ',' << t.pitch * kDeg << ','
                << t.acceleration.x / kGravitySI << ',' << t.acceleration.y / kGravitySI << ',' << t.gear << ','
                << t.engineSpeed * kDeg / 6 << ',' << w[0].load + w[1].load << ',' << w[2].load + w[3].load << ','
                << w[0].slipRatio << ',' << w[2].slipRatio << ',' << t.airborne << '\n';
        }
        std::printf("# %s yaw %.3f load %.0f flight %d offset %.3f\n", run.name, peak * kDeg, load, flight,
                    trial.State().position.x);
        EXPECT(std::isfinite(trial.State().position.y) && !trial.Data().airborne);
        if (run.ground == &crest)
        {
            EXPECT(flight > 6);
        }
        else if (run.ground == &kerb)
        {
            EXPECT(load > 12000);
        }
        else
        {
            EXPECT(peak > .02f);
        }
    }
}

TEST(Car_ImpactTransfersMomentumAndWakesAParkedCar)
{
    auto speedAfterImpact = [](float mass)
    {
        Trial moving(true, 10);
        BodyDesc crate;
        crate.pose.position = {0, .45f, 6};
        crate.shape = MakeBox({.42f, .45f, .42f}, Surface::Wood);
        crate.mass = mass;
        const BodyId box = moving.world->CreateBody(crate);
        float speed = 0;
        for (int i = 0; i < 48; ++i)
        {
            moving.Step({});
            speed = std::max(speed, moving.world->State(box).velocity.z);
        }
        return speed;
    };
    const float light = speedAfterImpact(35);
    const float heavy = speedAfterImpact(900);
    EXPECT(light > heavy && heavy > .5f);
    auto shove = []
    {
        Trial parked(true, 0, 0, true);
        for (int i = 0; i < 120; ++i)
        {
            parked.Step({.handbrake = 1});
        }
        EXPECT(parked.world->IsAsleep(parked.id));
        EXPECT(parked.Data().kineticEnergy < .001f);
        parked.world->AddImpulse(parked.id, {0, 0, 2800});
        for (int i = 0; i < 12; ++i)
        {
            parked.Step({.handbrake = 1});
        }
        EXPECT(parked.world->BodyPose(parked.id).position.z > .1f);
        return parked.world->StateHash();
    };
    const auto first = shove();
    EXPECT(first == shove());
    std::printf("# box speed light %.3f heavy %.3f\n", light, heavy);
}

TEST(Car_TwentyActiveVehicles)
{
    World world;
    BodyDesc floor;
    floor.pose.position.y = -.5f;
    floor.shape = MakeBox({100, .5f, 1000}, Surface::Tarmac);
    floor.motion = Motion::Static;
    floor.layer = Layer::Static;
    world.CreateBody(floor);
    struct Participant
    {
        WorldGround ground;
        Car car;
        CarAids driver;
        Participant(World& scene, BodyId id) : ground(scene, id), car(Estate(), ground), driver(car)
        {
            car.SetController(&driver);
            driver.SetInput({.throttle = 1});
            scene.AddDynamics(id, car);
        }
    };
    std::vector<std::unique_ptr<Participant>> fleet;
    for (int i = 0; i < 20; ++i)
    {
        const BodyId id = world.CreateBody(EstateBody({{5.f * i - 47.5f, 0, 0}, {}}));
        fleet.push_back(std::make_unique<Participant>(world, id));
    }
    for (int i = 0; i < 60; ++i)
    {
        world.Step();
    }
    using Clock = std::chrono::steady_clock;
    const int steps = 240;
    const auto start = Clock::now();
    for (int i = 0; i < steps; ++i)
    {
        world.Step();
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / steps;
    std::printf("# 20 active World::Step %.4f ms / substep %.4f ms\n", ms, ms / 4);
    for (auto& p : fleet)
    {
        EXPECT(p->car.Telemetry().speed > 12.f);
        world.RemoveDynamics(p->car);
    }
}
