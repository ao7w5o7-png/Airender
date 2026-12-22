#pragma once

#include "air/physics/vehicles/Boat.h"

#include <algorithm>
#include <cmath>

namespace air::physics
{
// Optional keyboard input filtering. The dynamics accepts raw controls with neither switch on.
struct BoatHelm
{
    bool smoothThrottle = true;
    bool smoothHelm = true;
    BoatControls value;

    BoatControls Filter(BoatControls command, float dt)
    {
        const float throttle = std::clamp(command.throttle, -1.0f, 1.0f);
        const float helm = std::clamp(command.helm, -1.0f, 1.0f);
        value.throttle = smoothThrottle ? std::lerp(value.throttle, throttle, -std::expm1(-3.0f * dt)) : throttle;
        value.helm = smoothHelm ? std::lerp(value.helm, helm, -std::expm1(-5.0f * dt)) : helm;
        return value;
    }
};
} // namespace air::physics
