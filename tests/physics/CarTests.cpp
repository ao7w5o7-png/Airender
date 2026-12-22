#include "ProvingGround.h"
#include "RoadSetups.h"
#include "TestFramework.h"

#include "air/physics/vehicles/Car.h"

#include <cmath>

using namespace air::physics;
using namespace air::physics::road;

namespace
{
constexpr float kStep = 1.0f / 240.0f; // the world's substep

bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}

void Run(Car& car, FreeBody& body, float seconds, float dt = kStep)
{
    const int steps = int(std::lround(seconds / dt));
    for (int i = 0; i < steps; ++i)
    {
        car.Step(body, dt, 0.0);
        body.Integrate(dt);
    }
}
} // namespace

TEST(Car_StandsStillWhereItIsPut)
{
    const FlatGround ground;
    CarSetup setup = Estate();
    setup.roadTexture = false; // The symmetry check requires a genuinely level pad under all four wheels.
    Car car(setup, ground);
    FreeBody body(car.RestState({}, 0.3f));
    const Vec3 start = body.State().position;
    Run(car, body, 2.0f);
    const CarTelemetry& telemetry = car.Telemetry();
    std::printf("  height %.5f (%.5f)  energy %.3g J  loads %.0f %.0f %.0f %.0f  travel %.4f %.4f\n",
                body.State().position.y, start.y, telemetry.kineticEnergy, telemetry.wheels[0].load,
                telemetry.wheels[1].load, telemetry.wheels[2].load, telemetry.wheels[3].load,
                telemetry.wheels[0].travel, telemetry.wheels[2].travel);
    EXPECT(Near(body.State().position.y, start.y, 0.002f));
    EXPECT(Length(body.State().position - start) < 0.002f);
    EXPECT(telemetry.kineticEnergy < 1e-3f);
    const float weight = car.Setup().mass * 9.80665f;
    EXPECT(Near(telemetry.wheels[0].load + telemetry.wheels[1].load, 0.6f * weight, 0.01f * weight));
    EXPECT(Near(telemetry.wheels[2].load + telemetry.wheels[3].load, 0.4f * weight, 0.01f * weight));
    EXPECT(Near(telemetry.wheels[0].load, telemetry.wheels[1].load, 1.0f));
    EXPECT(!telemetry.airborne);

    // In gear with the brake held it stays; with the brake released it creeps at a walking pace.
    CarControls controls;
    controls.select = DriveSelect::Drive;
    for (int i = 0; i < kCarWheels; ++i)
    {
        controls.brakeTorque[i] = car.Setup().BrakeTorque(i, 0.3f);
    }
    car.SetControls(controls);
    Run(car, body, 2.0f);
    std::printf("  held in gear: moved %.5f m, energy %.3g J\n", Length(body.State().position - start),
                telemetry.kineticEnergy);
    EXPECT(Length(body.State().position - start) < 0.002f);
    EXPECT(telemetry.kineticEnergy < 1e-3f);

    controls = {};
    controls.select = DriveSelect::Drive;
    car.SetControls(controls);
    Run(car, body, 8.0f);
    std::printf("  creeping at %.2f m/s, engine %.0f rev/min\n", telemetry.speed, telemetry.engineSpeed * 9.5493f);
    EXPECT(telemetry.speed > 0.8f && telemetry.speed < 2.5f);
}
