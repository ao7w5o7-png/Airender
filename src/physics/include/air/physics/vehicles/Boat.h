#pragma once

#include "air/physics/vehicles/Hull.h"

namespace air::physics
{
enum class BoatKind
{
    Launch,
    Tender,
    Ferry
};

struct BoatControls
{
    float throttle = 0.0f; // -1 astern to +1 ahead
    float helm = 0.0f;     // -1 starboard to +1 port
};

struct BoatTelemetry
{
    float speed = 0.0f; // signed speed along the keel through the water, m/s
    float trim = 0.0f;  // rad, bow up
    float heel = 0.0f;  // rad, starboard down
    float rpm = 0.0f;
    float thrust = 0.0f;     // N
    float slam = 0.0f;       // N
    float sprayPower = 0.0f; // W
    float loadRatio = 0.0f;  // peak / structural limit this step
    bool damaged = false;    // latched
};

struct BoatSetup
{
    HullShape shape;
    float mass;       // kg
    float kg;         // centre of mass above keel, m
    float shaftPower; // W per engine
    unsigned engines;
    float diameter; // propeller, m
    float ratedRpm;
    Vec3 screw; // port screw, hull coordinates
    float efficiency;
    float helmAngle;     // rad
    float rudderArea;    // m^2 per screw, zero for vectoring
    float driveDragArea; // Cd A of immersed gear, m^2 per screw
    float skegArea;      // m^2 per screw
    Vec3 windArea;       // projected Cd A, m^2
    Vec3 windArm;        // centre of pressure relative to centre of mass
    float slamLimit;     // Pa
};
BoatSetup SetupFor(BoatKind kind);

class Boat final : public Dynamics
{
public:
    // Water outlives the boat. A new instance starts with no wake history or damage.
    Boat(BoatKind kind, const WaterSurface& water);
    Boat(BoatSetup setup, const WaterSurface& water);
    BodyState InitialState(Vec3 waterlineCentre, float heading) const;
    Vec3 ModelOffset() const;
    std::vector<Vec3> CollisionPoints() const;
    void SetWind(Vec3 velocity) { mWind = velocity; }
    void SetControls(BoatControls controls) { mControls = controls; }
    void Step(Body& body, float dt, double time) override;
    const BoatTelemetry& Telemetry() const { return mTelemetry; }
    const HullLoads& Loads() const { return mLoads; }

private:
    const WaterSurface* mWater;
    BoatSetup mSetup;
    Hull mHull;
    Hull::State mState;
    HullLoads mLoads;
    BoatControls mControls;
    BoatTelemetry mTelemetry;
    Vec3 mWind;
};
} // namespace air::physics
