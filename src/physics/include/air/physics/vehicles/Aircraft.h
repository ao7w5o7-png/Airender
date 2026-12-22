#pragma once

#include "air/physics/vehicles/Hull.h"

namespace air::physics
{
struct AircraftControls
{
    float throttle = 0; // fraction of maximum shaft power
    float elevator = 0; // +1 pull
    float aileron = 0;  // +1 roll to port
    float rudder = 0;   // +1 yaw to port
    float trim = 0;     // +1 nose up
    float flaps = 0;    // 0 clean, 0.5 take-off, 1 landing
    bool waterRudder = false;
};

struct AircraftSetup
{
    float mass = 2300; // kg at gross
    Vec3 inertia{6200, 11200, 8400};
    float power = 336000;   // W
    float diameter = 2.59f; // propeller, m
    float wingArea = 23.2f;
    float span = 14.63f;
    FloatHullDesc pontoon;
    float floatSpacing = 2.52f;
    float keelBelowCentre = 1.83f;
    float strutLimit = 70000; // N on one float
};

struct AircraftTelemetry
{
    float indicatedSpeed = 0;  // m/s
    float alpha = 0;           // rad
    float load = 0;            // g along body up
    float verticalSpeed = 0;   // m/s
    float lift = 0;            // N on both wings
    float thrust = 0;          // N
    float floatResistance = 0; // N
    float floatLoad = 0;       // N, larger of the two
    float sprayPower = 0;      // W
    bool stallWarning = false;
    bool stalled = false;
    bool afloat = false;
    bool damaged = false;
};

class Aircraft final : public Dynamics
{
public:
    explicit Aircraft(const WaterSurface& water, AircraftSetup setup = {});
    BodyState InitialState(Vec3 waterlineCentre, float heading) const;
    void SetWind(Vec3 velocity) { mWind = velocity; }
    void SetControls(AircraftControls controls) { mControls = controls; }
    void Step(Body& body, float dt, double time) override;
    const AircraftTelemetry& Telemetry() const { return mTelemetry; }

private:
    const WaterSurface* mWater;
    AircraftSetup mSetup;
    Hull mFloats[2];
    Hull::State mStates[2];
    AircraftControls mControls;
    AircraftTelemetry mTelemetry;
    Vec3 mWind;
};
} // namespace air::physics
