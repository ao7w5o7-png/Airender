#pragma once

#include "air/physics/vehicles/Hull.h"

#include <algorithm>
#include <cmath>

namespace air::physics::detail
{
// Actuator disk. P = T (V + v), T = 2 rho A v (V + v). Newton from the static induced speed.
// Negative advance is a separated-flow regime, approximated by bollard pull.
inline float DiskThrust(float power, float density, float diameter, float advance)
{
    if (power <= 0.0f)
    {
        return 0.0f;
    }
    const float v = std::max(advance, 0.0f);
    const float reduced = power / (1.57079633f * density * diameter * diameter);
    float induced = std::cbrt(reduced);
    for (int i = 0; i < 5; ++i)
    {
        const float through = v + induced;
        induced -= (induced * through * through - reduced) / (through * (v + 3.0f * induced));
    }
    return power / (v + induced);
}

inline void Apply(Body& body, const HullLoads& loads)
{
    const AddedMassReaction reaction = SolveAddedMass(body.State(), loads.addedMass, loads.force, loads.torque);
    body.AddForce(loads.force + reaction.force);
    body.AddTorque(loads.torque + reaction.torque);
}
} // namespace air::physics::detail
