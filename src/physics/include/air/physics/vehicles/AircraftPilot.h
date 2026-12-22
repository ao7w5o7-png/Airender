#pragma once

#include "air/physics/vehicles/Aircraft.h"

#include <algorithm>
#include <cmath>

namespace air::physics
{
// Optional keyboard assistance applied before SetControls. It never changes the body's state.
struct AircraftPilot
{
    bool autoTrim = true;
    bool stability = true;
    bool coordinatedTurn = true;
    bool smoothThrottle = true;
    float throttle = 0;
    float trim = 0;

    AircraftControls Filter(AircraftControls stick, const BodyState& b, const AircraftTelemetry& sensors, Vec3 wind,
                            float dt)
    {
        const Vec3 spin = InverseRotate(b.orientation, b.angularVelocity);
        const Vec3 air = InverseRotate(b.orientation, b.velocity - wind);
        throttle = smoothThrottle ? std::lerp(throttle, stick.throttle, -std::expm1(-2.6f * dt)) : stick.throttle;
        stick.throttle = throttle;
        if (!autoTrim)
        {
            trim = stick.trim;
        }
        else if (!sensors.afloat && air.z > 24.0f && !sensors.stallWarning && std::abs(stick.elevator) < 0.1f)
        {
            const float up = std::clamp(Rotate(b.orientation, kUp).y, 0.7f, 1.0f);
            trim = std::clamp(trim + (1.0f / up - sensors.load) * (0.35f * dt), -1.0f, 1.0f);
        }
        stick.trim = trim;
        if (stability)
        {
            stick.elevator += 0.45f * spin.x;
            stick.aileron += 0.28f * spin.z;
            stick.rudder -= 0.42f * spin.y;
        }
        if (coordinatedTurn && !sensors.afloat && air.z > 5)
        {
            stick.rudder += 1.5f * std::atan2(air.x, air.z);
        }
        return stick;
    }
};
} // namespace air::physics
