#include "TestFramework.h"

#include "air/physics/vehicles/AircraftPilot.h"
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
struct Flight
{
    Aircraft plane;
    FreeBody body;
    AircraftControls controls;
    int count = 0;
    float elevator = 0;
    float acceleration = 0;
    explicit Flight(const StillWater& sea) : plane(sea), body(plane.InitialState({}, 0)) {}
    void Air(float speed, float elevation, float alpha)
    {
        body.State().position = {0, elevation, 0};
        body.State().velocity = {0, 0, speed};
        body.State().orientation = FromAxisAngle(kLeft, -alpha);
    }
    void Step()
    {
        const float before = Length(body.State().velocity);
        plane.SetControls(controls);
        plane.Step(body, kDt, count++ / double(kHz));
        body.Integrate(kDt);
        acceleration = (Length(body.State().velocity) - before) / kDt;
    }
    void Hold(float demand)
    {
        const float error = std::clamp(demand - plane.Telemetry().load, -1.0f, 1.0f);
        const Vec3 spin = InverseRotate(body.State().orientation, body.State().angularVelocity);
        elevator = std::clamp(elevator + 0.28f * error * kDt, -1.0f, 1.0f);
        controls.elevator = elevator + 0.15f * error + 0.35f * spin.x;
    }
    float Pitch() const
    {
        return std::asin(std::clamp(Rotate(body.State().orientation, kForward).y, -1.0f, 1.0f)) * kDeg;
    }
    float Bank() const { return -std::asin(std::clamp(Rotate(body.State().orientation, kLeft).y, -1.0f, 1.0f)) * kDeg; }
    void Trace(const char* label) const
    {
        if (count % 12 == 0 && std::getenv("AIR_SEA_HISTORY"))
        {
            const auto& b = body.State();
            const auto& t = plane.Telemetry();
            std::printf("air,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%.3f\n", label,
                        count * kDt, b.position.x, b.position.y, b.position.z, t.indicatedSpeed, t.verticalSpeed,
                        Pitch(), Bank(), t.alpha * kDeg, t.load, t.thrust, t.floatResistance, t.floatLoad,
                        controls.elevator);
        }
    }
};
} // namespace

TEST(Aircraft_Takeoff)
{
    StillWater sea;
    Flight f(sea);
    f.controls = {.throttle = 1, .flaps = .5f};
    const auto& t = f.plane.Telemetry();
    const auto& b = f.body.State();
    const float waterline = b.position.y;
    float run = 0, speed = 0, hump = 0, fast = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kHz * 45 && b.position.y - waterline < 15.24f; ++i)
    {
        f.controls.elevator = run > 0 ? .04f : t.indicatedSpeed < 18 ? .08f : .28f;
        f.Step();
        if (t.afloat && t.floatResistance > hump)
        {
            hump = t.floatResistance;
            fast = t.indicatedSpeed;
        }
        if (!t.afloat && speed == 0)
        {
            run = b.position.z;
            speed = t.indicatedSpeed;
        }
        f.Trace("departure");
    }
    const double cost =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / f.count;
    std::printf("  lift-off %.2f m/s, run %.2f m, 50 ft %.2f m, peak float drag %.0f N at %.2f m/s, %.2f us/step\n",
                speed, run, b.position.z, hump, fast, cost);
    EXPECT(!t.damaged);
    EXPECT(b.position.y - waterline >= 15.24f);
    // 1,610 ft to 50 ft, of which 68% on water. Published lift-off range 55 to 65 mph IAS.
    EXPECT(std::abs(run - 333.7f) < 0.2f * 333.7f);
    EXPECT(speed > 55 * 0.44704f && speed < 65 * 0.44704f);
    EXPECT(hump > 1000 && fast < speed);
}

TEST(Aircraft_CruiseClimbGlide)
{
    StillWater sea;
    Flight initial(sea);
    for (int bhp : {240, 270, 300, 450, 0})
    {
        Flight f = initial;
        const bool level = bhp >= 240 && bhp <= 300;
        const float target = level ? 50.0f + (bhp - 240) * .0833f : 38.0f;
        const char* label = bhp == 240   ? "240"
                            : bhp == 270 ? "270"
                            : bhp == 300 ? "300"
                            : bhp == 450 ? "climb"
                                         : "glide";
        f.Air(target, level ? 40.0f : bhp == 0 ? 500.0f : 30.0f, level ? .04f : .135f);
        f.controls.throttle = float(bhp) / 450;
        const auto& b = f.body.State();
        const auto& t = f.plane.Telemetry();
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < kHz * 65; ++i)
        {
            const float error = t.indicatedSpeed - target;
            f.Hold(level ? 1 - .075f * b.velocity.y : 0.99f + 0.05f * error + 0.1f * f.acceleration);
            f.Step();
            f.Trace(label);
        }
        const double cost =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / f.count;
        EXPECT(std::isfinite(b.position.z) && !t.afloat && !t.stalled);
        if (level)
        {
            // Intermediate setting is an interpolation between the two published powers.
            const float reference = std::lerp(110.0f, 123.0f, (bhp - 240) / 60.0f) * 0.44704f;
            EXPECT(std::abs(t.indicatedSpeed - reference) < reference * .10f);
            EXPECT(std::abs(t.verticalSpeed) < 0.15f);
        }
        else if (bhp == 450)
        {
            EXPECT(std::abs(t.verticalSpeed - 4.67f) < .467f);
        }
        else
        {
            EXPECT(t.verticalSpeed < -1.0f && -b.velocity.z / b.velocity.y > 7.0f);
        }
        std::printf("  %d bhp IAS %.2f m/s, climb %.2f m/s, pitch %.2f deg, alpha %.2f deg, h %.1f, trim %.4f, glide "
                    "%.2f, %.2f us/step\n",
                    bhp, t.indicatedSpeed, t.verticalSpeed, f.Pitch(), t.alpha * kDeg, b.position.y,
                    f.controls.elevator, bhp == 0 ? -b.velocity.z / b.velocity.y : 0.0f, cost);
    }
}

TEST(Aircraft_Stall)
{
    StillWater sea;
    Flight f(sea);
    f.Air(38, 350, .125f);
    const auto& t = f.plane.Telemetry();
    float stall = 0, lowest = 90;
    int recovery = 0;
    bool warned = false;
    for (int i = 0; i < kHz * 30; ++i)
    {
        if (!stall)
            f.Hold(1 - .06f * t.verticalSpeed);
        else
            f.controls.elevator = 0;
        f.Step();
        warned |= t.stallWarning && !t.stalled;
        if (t.stalled && !stall)
        {
            stall = t.indicatedSpeed;
            recovery = i;
        }
        if (stall)
        {
            lowest = std::min(lowest, f.Pitch());
            if (i - recovery > kHz * 5)
                break;
        }
        f.Trace("stall");
    }
    EXPECT(warned && std::abs(stall - 26.82f) < 2.682f);
    EXPECT(lowest < -5 && !t.stalled && t.indicatedSpeed > stall);
    std::printf("  stall %.2f m/s, minimum pitch %.2f deg, recovered speed %.2f, alpha %.2f\n", stall, lowest,
                t.indicatedSpeed, t.alpha * kDeg);
}

TEST(Aircraft_Bank)
{
    StillWater sea;
    Flight f(sea);
    f.Air(50, 160, .05f);
    f.controls.throttle = .68f;
    AircraftPilot pilot{.autoTrim = false, .smoothThrottle = false};
    const auto& b = f.body.State();
    const auto& t = f.plane.Telemetry();
    for (int i = 0; i < kHz * 30; ++i)
    {
        f.Hold(1 / std::cos(f.Bank() / kDeg) - .075f * b.velocity.y);
        f.controls.aileron = .05f * (30 - f.Bank());
        f.controls.rudder = 0;
        f.controls = pilot.Filter(f.controls, b, t, {}, kDt);
        f.Step();
        f.Trace("bank");
    }
    EXPECT(std::abs(f.Bank() - 30) < 2 && std::abs(t.load - 1.155f) < 0.1f);
    EXPECT(std::abs(t.verticalSpeed) < 0.2f && b.angularVelocity.y > 0);
    std::printf("  %.2f deg bank, %.2f g, IAS %.1f m/s, radius %.1f m, climb %.2f\n", f.Bank(), t.load,
                t.indicatedSpeed, Length(b.velocity) / b.angularVelocity.y, t.verticalSpeed);
}

TEST(Aircraft_Approach)
{
    StillWater sea;
    Flight initial(sea);
    for (float descent : {.9f, 7.0f})
    {
        Flight f = initial;
        f.Air(24, 2.05f, .08f);
        f.body.State().velocity.y = -descent;
        f.controls = {.elevator = .07f, .flaps = .6f};
        const auto& t = f.plane.Telemetry();
        float peak = 0;
        for (int i = 0; i < kHz * 3; ++i)
        {
            f.Step();
            peak = std::max(peak, t.floatLoad);
            f.Trace(descent > 2 ? "hard" : "normal");
        }
        EXPECT(t.damaged == (descent > 2));
        EXPECT(peak > 1000);
        if (!t.damaged)
        {
            EXPECT(t.afloat);
        }
        std::printf("  %.1f m/s descent, peak float %.1f kN, damaged %d, afloat %d\n", descent, peak * .001f, t.damaged,
                    t.afloat);
    }
}

TEST(Aircraft_NaturalModes)
{
    StillWater sea;
    Flight initial(sea);
    for (bool shortMode : {true, false})
    {
        Flight f = initial;
        f.Air(shortMode ? 54.5f : 58.5f, 40.0f, .03002f);
        f.controls = {.throttle = 2.0f / 3.0f, .elevator = -.0278f};
        if (shortMode)
            f.body.State().angularVelocity.x = -.18f;
        // Consecutive positive peaks after the pulse with all surfaces fixed.
        float peak[2]{}, stamp[2]{};
        const float window = shortMode ? 1.0f : 24.0f;
        for (int i = 0; i < (shortMode ? 6 : 90) * kHz; ++i)
        {
            f.Step();
            const auto& t = f.plane.Telemetry();
            const float signal = shortMode ? (t.alpha - .03002f) * kDeg : t.verticalSpeed;
            const int bin = int(i * kDt / window);
            if (bin < 2 && signal > peak[bin])
            {
                peak[bin] = signal;
                stamp[bin] = i * kDt;
            }
            f.Trace(shortMode ? "short" : "phugoid");
        }
        std::printf("  %s period %.2f s, successive peaks %.3f and %.3f %s\n", shortMode ? "short" : "phugoid",
                    stamp[1] - stamp[0], peak[0], peak[1], shortMode ? "deg" : "m/s");
        EXPECT(peak[0] > 0 && peak[1] > 0 && peak[1] < peak[0] * 0.8f);
        EXPECT(stamp[1] - stamp[0] > window * 0.5f && stamp[1] - stamp[0] < window * 1.8f);
    }
}

TEST(Aircraft_ControlsAndReplay)
{
    StillWater sea;
    Flight initial(sea);
    initial.Air(39, 120, 0.1f);
    Flight replay = initial;
    AircraftPilot aids{false, false, false, false};
    const AircraftControls input{.throttle = .65f, .elevator = .16f, .aileron = .04f, .rudder = -.01f, .trim = .08f};
    for (int i = 0; i < kHz * 3; ++i)
    {
        initial.controls = input;
        initial.Step();
        replay.controls = aids.Filter(input, replay.body.State(), replay.plane.Telemetry(), {}, kDt);
        replay.Step();
    }
    EXPECT(Length(initial.body.State().position - replay.body.State().position) == 0);
    EXPECT(Length(initial.body.State().angularVelocity - replay.body.State().angularVelocity) == 0);
    AircraftPilot active;
    const auto assisted = active.Filter({}, initial.body.State(), initial.plane.Telemetry(), {}, kDt);
    EXPECT(assisted.trim != 0 && assisted.rudder != 0);
}
